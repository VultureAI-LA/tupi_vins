"""ROS-free Intel RealSense D455 source: bridge protocol, live log and bag recorder.

``zstudio_d455_bridge`` (``zstudio/d455_bridge``) owns the camera; on macOS it
must run as root because the system UVC driver holds the video interfaces. It
streams over loopback TCP and zstudio connects as the normal user:

* ``BridgeConnection`` decodes the wire format into the records below.
* ``LiveLog`` is a growing ``LogSource``: the VIO page, its config generator and
  the frame provider use it exactly like a recorded log, so OpenVINS runs live
  through ``VioRun.start_live``.
* ``BagRecorder`` writes a standard ROS 2 bag in the realsense-ros layout
  (Image, CameraInfo, Imu, ``/tf_static``). Opening it afterwards gives the
  unchanged Inspect -> Calibrate -> VIO workflow, on this machine or any other.

Wire format (little-endian), one record per message::

    header  "ZD45", u8 type, u8 stream, u16 flags, u32 payload bytes, u32 frame set, f64 stamp [s]
            (frame set, IMAGE: shared by the images captured together, e.g. the left and right IR
            of one instant; 0 none. Queues drop whole sets, never half a stereo pair.)
    0 HELLO  UTF-8 JSON: the device, the settings in use, what it "offers", and
             "config_error" when a CONFIG request could not be applied
    1 IMAGE  u32 width, height, channels, exposure [us] (0 unknown); pixels (mono8/rgb8)
    2 INFO   u32 width, height, rs2_distortion, 0; f64 fx fy cx cy; f64 coeffs[5]
    3 IMU    f64 gyro xyz [rad/s], accel xyz [m/s^2]; "interpolate": at the gyro rate,
             "copy": every gyro and accelerometer sample (HELLO "imu_method")
    4 EXTR   f64 R[9] row-major, t[3]: p_camera = R p_imu + t [m]
    5 CONFIG zstudio -> bridge: UTF-8 bridge options (``SourceSettings.d455_bridge_args``);
             the bridge restarts streaming with them and answers with a new HELLO

Streams: 0 left IR (infra1), 1 right IR (infra2), 2 RGB. IMAGE flag bit 0: the
stamp is the exposure center (manual exposure: frame timestamp - exposure/2;
IR: frame metadata), otherwise the librealsense frame timestamp. INFO flag bit 1: the stream
was rectified by the bridge to zero distortion (RGB, the same virtual camera as
the ROS ingress bridge). Stamps are librealsense global time (host clock).
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import socket
import struct
import threading
import time

import numpy as np

from .geometry import RigConfig, RigEdge, matrix_quat_xyzw
from .logs import CameraStream, ImuStream, LogError, LogSource
from .media import Picture

DEFAULT_PORT = 47455
MAGIC = b"ZD45"
HEADER = struct.Struct("<4sBBHIId")
MAX_PAYLOAD = 64 << 20
HELLO, IMAGE, INFO, IMU, EXTRINSICS, CONFIG = range(6)
FLAG_EXPOSURE_CENTER = 1
FLAG_RECTIFIED = 2
MIN_IMU_HZ = 200.0
# What a D455 offers (the bridge's HELLO "offers" replaces these once connected).
GYRO_RATES = (200, 400)
ACCEL_RATES = (100, 200)

# zstudio "topics" for this transport and the realsense-ros names used in bags.
STREAMS = {"d455://infra1": 0, "d455://infra2": 1, "d455://color": 2}
IMU_TOPIC = "d455://imu"
_STREAM_KEYS = {0: "infra1", 1: "infra2", 2: "color"}
_SENSORS = {0: "ov9282", 1: "ov9282", 2: "ov9782"}  # all global shutter
IMU_FRAME = "camera_imu_optical_frame"
BAG_NAMESPACE = "/camera/camera"
LIVE_FRAMES = 90  # decoded frames kept per camera for display (3 s at 30 fps)
COMMIT_EVERY_S = 2.0  # a recording is committed this often: a crash loses at most this much
# Calibration-weighting IMU noise (w, wb, a, ab), the same densities as the d455
# OpenVINS preset: upstream rs_d455 values inflated x5 (white) and x10 (walk).
IMU_NOISE = (1.0272083e-3, 1.110622e-4, 1.03824537e-2, 4.1327852e-3)
READY_IMU_S = 3.0  # IMU history before the live log is offered to VIO/recording
# Live calibration motion: zcalib's seed gates reject windows swept faster than
# this (a session at 2.5-5.7 rad/s lost 17 of 19 windows to blur and flow).
SMOOTH_RATE = 1.5  # rad/s, about a quarter turn per second
TOO_FAST_RATE = 2.5  # rad/s


def recent_rotation_rate(live, seconds=0.5):
    """Mean gyro magnitude [rad/s] over the live log's last ``seconds`` of IMU, or None."""
    if live is None or not live.imus:
        return None
    with live.lock:
        rows = live.imus[0].data
        if rows is None or len(rows) < 2:
            return None
        times = rows[:, 0]
        first = int(np.searchsorted(times, times[-1] - seconds))
        gyro = np.asarray(rows[first:, 1:4], float)
    return float(np.mean(np.linalg.norm(gyro, axis=1))) if len(gyro) else None


def camera_frame(stream):
    return f"camera_{_STREAM_KEYS[stream]}_optical_frame"


def imu_camera_edge(stream, extrinsics):
    """Rig/tf edge IMU (parent) -> camera (child): the camera's pose in the IMU frame.

    The bridge sends p_camera = R p_imu + t, so the camera axes in the IMU frame
    are R^T and its origin is -R^T t. One parent per frame keeps /tf_static valid.
    """
    R = np.asarray(extrinsics.R, dtype=float).T
    return RigEdge(IMU_FRAME, camera_frame(stream), R, -R @ np.asarray(extrinsics.t, float))


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------
@dataclass
class Hello:
    device: dict


@dataclass
class Image:
    stream: int
    stamp: float
    flags: int
    pixels: np.ndarray  # (h, w) mono8 or (h, w, 3) rgb8
    exposure_s: float = 0.0  # 0: unknown (auto-exposure)
    frame_set: int = 0  # shared by the images captured together (0: none)

    @property
    def exposure_centered(self):
        return bool(self.flags & FLAG_EXPOSURE_CENTER)


@dataclass
class Info:
    stream: int
    width: int
    height: int
    k: tuple  # fx, fy, cx, cy
    d: tuple  # k1, k2, p1, p2, k3 (OpenCV plumb_bob order)
    rectified: bool


@dataclass
class Imu:
    t: float
    gyro: tuple
    accel: tuple


@dataclass
class Extrinsics:
    stream: int
    R: np.ndarray  # p_camera = R p_imu + t
    t: np.ndarray


def decode(kind, stream, flags, stamp, payload, frame_set=0):
    """One wire record -> Hello | Image | Info | Imu | Extrinsics (None: unknown type)."""
    if kind == HELLO:
        return Hello(json.loads(payload.decode("utf-8")))
    if kind == IMAGE:
        width, height, channels, exposure_us = struct.unpack_from("<4I", payload)
        pixels = np.frombuffer(payload, dtype=np.uint8, offset=16)
        if channels not in (1, 3) or pixels.size != width * height * channels:
            raise ValueError("malformed image from the D455 bridge")
        shape = (height, width) if channels == 1 else (height, width, 3)
        return Image(stream, stamp, flags, pixels.reshape(shape), exposure_us * 1e-6, frame_set)
    if kind == INFO:
        width, height, _model, _ = struct.unpack_from("<4I", payload)
        values = struct.unpack_from("<9d", payload, 16)
        if not all(math.isfinite(v) for v in values) or min(values[:2]) <= 0:
            raise ValueError("invalid intrinsics from the D455 bridge")
        return Info(
            stream, width, height, values[:4], values[4:], bool(flags & FLAG_RECTIFIED)
        )
    if kind == IMU:
        values = struct.unpack("<6d", payload)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("non-finite IMU sample from the D455 bridge")
        return Imu(stamp, values[:3], values[3:])
    if kind == EXTRINSICS:
        values = np.array(struct.unpack("<12d", payload))
        return Extrinsics(stream, values[:9].reshape(3, 3), values[9:])
    return None


class BridgeConnection:
    """Loopback client of ``zstudio_d455_bridge``."""

    def __init__(self, port=DEFAULT_PORT, host="127.0.0.1", timeout=1.0):
        # A numeric address with an explicit socket: socket.create_connection
        # always runs getaddrinfo, whose stack use overflows a QThread's 512 KiB
        # default stack on macOS (the source thread reconnects in a loop).
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.sock.settimeout(timeout)
            self.sock.connect((host, int(port)))
        except OSError:
            self.sock.close()
            raise
        self.sock.settimeout(0.2)
        self._buffer = bytearray()

    def _fill(self, count, interrupted):
        """Buffer at least ``count`` bytes; False when the bridge closed or ``interrupted()``."""
        while len(self._buffer) < count:
            if interrupted():
                return False
            try:
                chunk = self.sock.recv(max(count - len(self._buffer), 1 << 20))
            except socket.timeout:
                continue
            if not chunk:
                return False
            self._buffer.extend(chunk)
        return True

    def records(self, interrupted=lambda: False):
        """Decoded records until the bridge disconnects or ``interrupted()``.

        A record is consumed only once it is complete, so an interrupted call can
        be resumed by calling ``records()`` again on the same connection.
        """
        while True:
            if not self._fill(HEADER.size, interrupted):
                return
            magic, kind, stream, flags, length, frame_set, stamp = HEADER.unpack_from(self._buffer)
            if magic != MAGIC or length > MAX_PAYLOAD:
                raise ValueError("unexpected data on the D455 bridge port")
            if not self._fill(HEADER.size + length, interrupted):
                return
            payload = bytes(self._buffer[HEADER.size : HEADER.size + length])
            del self._buffer[: HEADER.size + length]
            record = decode(kind, stream, flags, stamp, payload, frame_set)
            if record is not None:
                yield record

    def send_config(self, args):
        """Ask the bridge to stream with ``args`` (its command-line options).

        A bridge that predates CONFIG (HELLO without ``"config": true``) ignores it.
        """
        payload = " ".join(str(arg) for arg in args).encode("utf-8")
        self.sock.sendall(HEADER.pack(MAGIC, CONFIG, 0, 0, len(payload), 0, 0.0) + payload)

    def close(self):
        self.sock.close()


# ---------------------------------------------------------------------------
# Live log
# ---------------------------------------------------------------------------
class Subscription:
    """Records for one consumer, in arrival order.

    With ``max_images`` the queue never holds more than that many images: a new
    image evicts the oldest queued frame set (every image captured with it, e.g.
    both IR of a stereo pair; an image without a set goes alone), counted in
    ``dropped_images``. A consumer slower than real time thus sees the newest
    frames at bounded latency and memory, from every camera, with stereo pairs
    whole: evicting single images would starve whichever camera comes first in
    each burst and split pairs. A set the consumer has started is not evicted.
    IMU samples are never dropped.
    """

    def __init__(self, max_images=None):
        self.max_images = max_images
        self.dropped_images = 0
        self._items = deque()
        self._images = 0
        self._started = 0  # frame set of the last image taken: its partners must follow
        self._cond = threading.Condition()

    def put(self, record):
        with self._cond:
            if isinstance(record, Image):
                if self.max_images is not None:
                    while self._images >= self.max_images and self._evict(record.frame_set):
                        pass
                self._images += 1
            self._items.append(record)
            self._cond.notify()

    def _evict(self, adding):
        """Drops the oldest frame set other than ``adding`` and the started one; False if none."""
        for item in self._items:
            if not isinstance(item, Image):
                continue
            group = item.frame_set
            if group and group in (adding, self._started):
                continue
            victims = [i for i in self._items if isinstance(i, Image) and (i is item or (group and i.frame_set == group))]
            self._items = deque(i for i in self._items if not any(i is v for v in victims))
            self._images -= len(victims)
            self.dropped_images += len(victims)
            return True
        return False

    def get(self, timeout=None):
        """Next record; raises ``queue.Empty`` after ``timeout`` seconds."""
        with self._cond:
            if not self._items and not self._cond.wait_for(lambda: self._items, timeout):
                raise queue.Empty
            return self._pop()

    def get_nowait(self):
        with self._cond:
            if not self._items:
                raise queue.Empty
            return self._pop()

    def _pop(self):
        record = self._items.popleft()
        if isinstance(record, Image):
            self._images -= 1
            self._started = record.frame_set
        return record

class _Growing:
    """Append-only array with amortized O(1) growth; ``view`` never copies."""

    def __init__(self, width=None, dtype=np.float64):
        shape = (1024,) if width is None else (1024, width)
        self._data = np.empty(shape, dtype=dtype)
        self.size = 0

    def append(self, row):
        if self.size == len(self._data):
            grown = np.empty((2 * len(self._data),) + self._data.shape[1:], self._data.dtype)
            grown[: self.size] = self._data
            self._data = grown
        self._data[self.size] = row
        self.size += 1

    @property
    def view(self):
        return self._data[: self.size]


class LiveLog(LogSource):
    """A ``LogSource`` that grows while the D455 streams.

    Times are seconds since the first record (``epoch_ns``), like recorded logs.
    Camera streams keep the last ``LIVE_FRAMES`` decoded frames for display;
    older rows still have times, but ``picture`` raises ``LogError`` for them.
    ``subscribe()`` hands each later record, in arrival order, to a consumer
    such as the live VIO feeder.
    """

    kind = "d455"
    live = True

    def __init__(self, cameras, imu=True, name="D455 live", label="D455 live (zstudio_d455_bridge)"):
        super().__init__(name)
        self._label = label
        self.device = {}
        self.lock = threading.RLock()
        self._subscribers = []
        self._extrinsics = {}
        self._imu_wanted = imu
        self._times = {}
        self._stamps = {}
        self._frames = {}
        for stream, label in cameras:
            cam = CameraStream(
                label,
                np.empty(0),
                np.empty(0, np.int64),
                sensor=_SENSORS[stream],
                stamp_reference="header",
                frame=camera_frame(stream),
                camera=label,
            )
            cam._load = self._loader(stream)
            cam.stream = stream
            self._cache[label] = cam
            self.included.append(label)
            self._times[stream] = _Growing()
            self._stamps[stream] = _Growing(dtype=np.int64)
            self._frames[stream] = {}
        if imu:
            self._imu_rows = _Growing(8)
            self._imu_stamps = _Growing(dtype=np.int64)
            stream = ImuStream(
                "imu", np.empty((0, 8)), np.empty(0, np.int64), frame=IMU_FRAME
            )
            self._cache["imu"] = stream
            self.included.append("imu")
        self.epoch_ns = None

    @property
    def format_label(self):
        return self._label

    @property
    def overrides_path(self):
        return Path.home() / ".zstudio_d455_live.json"  # orientation edits are not kept live

    def camera_of_stream(self, stream):
        return next((c for c in self.cameras if c.stream == stream), None)

    @property
    def ready(self):
        """Calibration is known and enough data arrived to configure OpenVINS.

        Every camera has intrinsics and frames; with an IMU, every camera has its
        IMU extrinsics and READY_IMU_S of IMU data exists (the config generator
        reads gravity from the first seconds).
        """
        with self.lock:
            cameras = all(c.intrinsics and len(c) >= 10 for c in self.cameras)
            if not self._imu_wanted:
                return cameras
            imu = self._cache["imu"]
            extrinsics = all(c.stream in self._extrinsics for c in self.cameras)
            enough = len(imu) > 1 and imu.times[-1] - imu.times[0] >= READY_IMU_S
            return cameras and extrinsics and enough

    @property
    def imu_rate(self):
        imu = self.imus[0] if self.imus else None
        if imu is None or len(imu) < 50:
            return 0.0
        return 1.0 / float(np.median(np.diff(imu.times[-400:])))

    def _loader(self, stream):
        def load(index, preview_width=0):
            picture = self._frames[stream].get(int(index))
            if picture is None:
                raise LogError("this live frame is no longer buffered")
            return picture

        return load

    def _seconds(self, stamp_ns):
        if self.epoch_ns is None:
            self.epoch_ns = int(stamp_ns)
        return (int(stamp_ns) - self.epoch_ns) * 1e-9

    def subscribe(self, max_images=None):
        """A ``Subscription`` receiving every later Image/Imu record.

        Unbounded by default (drain it); live consumers pass ``max_images``.
        """
        q = Subscription(max_images)
        with self.lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def append(self, record):
        """Feed one decoded bridge record (called from the source thread)."""
        with self.lock:
            if isinstance(record, Hello):
                self.device = dict(record.device)
                self.meta["device"] = self.device
            elif isinstance(record, Info):
                self._info(record)
            elif isinstance(record, Extrinsics):
                self._extrinsic(record)
            elif isinstance(record, Imu):
                if not self._imu_wanted:
                    return
                stamp = int(round(record.t * 1e9))
                stamps = self._imu_stamps
                if stamps.size and stamp <= stamps.view[-1]:
                    return  # IMU rows stay strictly increasing
                self._imu_rows.append(
                    (self._seconds(stamp), *record.gyro, *record.accel, math.nan)
                )
                self._imu_stamps.append(stamp)
                imu = self._cache["imu"]
                imu.data, imu.stamps_ns = self._imu_rows.view, self._imu_stamps.view
            elif isinstance(record, Image):
                cam = self.camera_of_stream(record.stream)
                if cam is None:
                    return
                stamp = int(round(record.stamp * 1e9))
                times, stamps = self._times[record.stream], self._stamps[record.stream]
                if stamps.size and stamp <= stamps.view[-1]:
                    return  # never reorder a camera's rows
                frames = self._frames[record.stream]
                frames[times.size] = Picture(
                    "mono8" if record.pixels.ndim == 2 else "rgb", record.pixels
                )
                frames.pop(times.size - LIVE_FRAMES, None)
                times.append(self._seconds(stamp))
                stamps.append(stamp)
                cam.times, cam.stamps_ns = times.view, stamps.view
                cam.height, cam.width = record.pixels.shape[:2]
                cam.encoding = "mono8" if record.pixels.ndim == 2 else "rgb8"
            else:
                return
            subscribers = list(self._subscribers)
        if isinstance(record, (Image, Imu)):
            for q in subscribers:
                q.put(record)

    def _info(self, info):
        cam = self.camera_of_stream(info.stream)
        if cam is None:
            return
        cam.info_size = (info.width, info.height)
        # Through set_recorded: another camera's extrinsics re-apply every camera's rotation from
        # its recorded intrinsics, which must then hold these (assigned directly, they were lost
        # for every camera but the first, so a stereo pair never became ready).
        cam.set_recorded(
            info.width,
            info.height,
            {
                "k": [float(v) for v in info.k],
                "d": [float(v) for v in info.d],
                "model": "plumb_bob",
                "ros_model": "plumb_bob",
                "width": info.width,
                "height": info.height,
                "rectified": info.rectified,
                "source": "zstudio_d455_bridge (factory calibration"
                + (", rectified)" if info.rectified else ")"),
            },
        )

    def _extrinsic(self, extrinsics):
        if extrinsics.stream in self._extrinsics:
            return
        self._extrinsics[extrinsics.stream] = extrinsics
        rig = RigConfig(source="zstudio_d455_bridge (factory extrinsics)")
        rig.edges = [
            imu_camera_edge(stream, e) for stream, e in sorted(self._extrinsics.items())
        ]
        self._compose(rig)

    def extrinsics(self, stream):
        with self.lock:
            return self._extrinsics.get(stream)

    def picture_at(self, stream, index):
        return self._frames[stream].get(int(index))

    def _read(self, channels, progress, cancelled):
        pass  # everything arrives through append()


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------
def _bag_api():
    try:
        from rosbags.rosbag2 import Writer
        from rosbags.typesys import Stores, get_typestore
    except ImportError as error:
        raise RuntimeError(
            "Recording needs the rosbags package (zstudio/requirements.txt)."
        ) from error
    return Writer, get_typestore(Stores.ROS2_JAZZY)


def default_recording_path():
    return Path.home() / "ov_zcalib_sessions" / (
        "d455_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )


class BagRecorder:
    """Writes the live D455 into a ROS 2 bag in the realsense-ros layout.

    Topics: ``/camera/camera/<stream>/image_{raw,rect}``, ``.../camera_info``,
    ``/camera/camera/imu`` and ``/tf_static`` (factory IMU -> camera extrinsics).
    Header stamps keep the bridge's librealsense global time. A
    ``<bag>.capture.json`` sidecar records device, rates and stamp provenance.

    The bag (SQLite) is opened, written and closed by one writer thread that
    drains a ``LiveLog`` subscription, so any thread may start or stop it.
    ``failure`` is set when writing stops on an error; ``close()`` reports it.
    """

    def __init__(self, path, log):
        path = Path(path).expanduser()
        if path.exists() or Path(str(path) + ".capture.json").exists():
            raise FileExistsError(f"{path} already exists; recordings are never overwritten")
        if not log.ready:
            raise RuntimeError("the D455 has not delivered its calibration yet")
        _bag_api()  # fail here, in the caller, when rosbags is missing
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.log = path, log
        self.counts = {}
        self.first = self.last = None
        self.centered = {}
        self.failure = ""
        self.summary = {}
        self._stop = threading.Event()
        self._opened = threading.Event()
        self.queue = log.subscribe()  # before the thread: nothing after start is missed
        self._thread = threading.Thread(target=self._run, name="d455-bag", daemon=True)
        self._thread.start()
        self._opened.wait()
        if self.failure:
            self._thread.join()
            log.unsubscribe(self.queue)
            raise RuntimeError(f"cannot record to {path}: {self.failure}")

    def _open(self):
        Writer, self.ts = _bag_api()
        self.writer = Writer(self.path, version=9)
        self.writer.open()
        self._topics, self._infos = {}, {}
        for cam in self.log.cameras:
            intr = cam.intrinsics
            key = _STREAM_KEYS[cam.stream]
            image = f"{BAG_NAMESPACE}/{key}/" + (
                "image_rect" if intr.get("rectified") else "image_raw"
            )
            info = f"{BAG_NAMESPACE}/{key}/camera_info"
            self._topics[cam.stream] = (
                self._connection(image, "sensor_msgs/msg/Image"),
                self._connection(info, "sensor_msgs/msg/CameraInfo"),
            )
            self._infos[cam.stream] = intr
        self._imu = (
            self._connection(f"{BAG_NAMESPACE}/imu", "sensor_msgs/msg/Imu")
            if self.log.imus
            else None
        )
        self._tf = self._connection("/tf_static", "tf2_msgs/msg/TFMessage")
        self._tf_written = False

    def _commit(self):
        """Commit what is written so far. rosbags' SQLite writer otherwise keeps the whole
        recording in one transaction until close: a crash or a forced quit lost all of it."""
        conn = getattr(getattr(self.writer, "storage", None), "conn", None)
        if conn is not None:
            conn.commit()

    def _run(self):
        self.writer = None
        try:
            self._open()
            self._opened.set()
            committed = time.monotonic()
            while True:
                try:
                    record = self.queue.get(timeout=0.1)
                except queue.Empty:
                    record = None
                    if self._stop.is_set():
                        break
                if record is not None:
                    self._record(record)
                if time.monotonic() - committed >= COMMIT_EVERY_S:
                    self._commit()
                    committed = time.monotonic()
        except Exception as error:
            self.failure = f"{type(error).__name__}: {error}"
        finally:
            self._opened.set()
            if self.writer is not None:
                try:
                    self.writer.close()
                except Exception as error:
                    self.failure = self.failure or f"closing the bag failed: {error}"

    @property
    def running(self):
        return self._thread.is_alive()

    def _connection(self, topic, msgtype):
        return self.writer.add_connection(topic, msgtype, typestore=self.ts)

    def _header(self, stamp_ns, frame):
        T = self.ts.types
        return T["std_msgs/msg/Header"](
            stamp=T["builtin_interfaces/msg/Time"](
                sec=int(stamp_ns // 1_000_000_000), nanosec=int(stamp_ns % 1_000_000_000)
            ),
            frame_id=frame,
        )

    def _write(self, connection, stamp_ns, msg):
        self.writer.write(
            connection, stamp_ns, self.ts.serialize_cdr(msg, connection.msgtype)
        )
        self.counts[connection.topic] = self.counts.get(connection.topic, 0) + 1

    def _write_tf(self, stamp_ns):
        T = self.ts.types
        transforms = []
        for cam in self.log.cameras:
            e = self.log.extrinsics(cam.stream)
            if e is None:
                continue
            edge = imu_camera_edge(cam.stream, e)
            q = matrix_quat_xyzw(edge.R)
            transforms.append(
                T["geometry_msgs/msg/TransformStamped"](
                    header=self._header(stamp_ns, edge.parent),
                    child_frame_id=edge.child,
                    transform=T["geometry_msgs/msg/Transform"](
                        translation=T["geometry_msgs/msg/Vector3"](
                            x=float(edge.t[0]), y=float(edge.t[1]), z=float(edge.t[2])
                        ),
                        rotation=T["geometry_msgs/msg/Quaternion"](
                            x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3])
                        ),
                    ),
                )
            )
        if transforms:
            self._write(self._tf, stamp_ns, T["tf2_msgs/msg/TFMessage"](transforms=transforms))
        self._tf_written = True

    def _camera_info(self, stamp_ns, stream, intr):
        T = self.ts.types
        fx, fy, cx, cy = intr["k"]
        return T["sensor_msgs/msg/CameraInfo"](
            header=self._header(stamp_ns, camera_frame(stream)),
            height=int(intr["height"]),
            width=int(intr["width"]),
            distortion_model="plumb_bob",
            d=np.array(intr["d"], dtype=np.float64),
            k=np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1], dtype=np.float64),
            r=np.eye(3).ravel(),
            p=np.array([fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0], dtype=np.float64),
            binning_x=0,
            binning_y=0,
            roi=T["sensor_msgs/msg/RegionOfInterest"](
                x_offset=0, y_offset=0, height=0, width=0, do_rectify=False
            ),
        )

    def _record(self, record):
        T = self.ts.types
        if isinstance(record, Imu):
            if self._imu is None:
                return
            stamp = int(round(record.t * 1e9))
            vector = T["geometry_msgs/msg/Vector3"]
            covariance = np.zeros(9)
            orientation = np.zeros(9)
            orientation[0] = -1.0  # no orientation estimate
            msg = T["sensor_msgs/msg/Imu"](
                header=self._header(stamp, IMU_FRAME),
                orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
                orientation_covariance=orientation,
                angular_velocity=vector(x=record.gyro[0], y=record.gyro[1], z=record.gyro[2]),
                angular_velocity_covariance=covariance,
                linear_acceleration=vector(
                    x=record.accel[0], y=record.accel[1], z=record.accel[2]
                ),
                linear_acceleration_covariance=covariance,
            )
            self._stamp(stamp)
            self._write(self._imu, stamp, msg)
            return
        if not isinstance(record, Image) or record.stream not in self._topics:
            return
        stamp = int(round(record.stamp * 1e9))
        if not self._tf_written:
            self._write_tf(stamp)
        image_conn, info_conn = self._topics[record.stream]
        pixels = np.ascontiguousarray(record.pixels)
        height, width = pixels.shape[:2]
        channels = 1 if pixels.ndim == 2 else 3
        msg = T["sensor_msgs/msg/Image"](
            header=self._header(stamp, camera_frame(record.stream)),
            height=height,
            width=width,
            encoding="mono8" if channels == 1 else "rgb8",
            is_bigendian=0,
            step=width * channels,
            data=pixels.reshape(-1),
        )
        self.centered[record.stream] = record.exposure_centered
        self._stamp(stamp)
        self._write(image_conn, stamp, msg)
        self._write(
            info_conn, stamp, self._camera_info(stamp, record.stream, self._infos[record.stream])
        )

    def _stamp(self, stamp):
        self.first = stamp if self.first is None else min(self.first, stamp)
        self.last = stamp if self.last is None else max(self.last, stamp)

    def close(self, failure=""):
        """Write what is queued, finish the bag and its sidecar; returns a summary.

        A ``failure`` given here or met while writing marks the recording as
        failed in the summary and sidecar; what was written stays readable.
        """
        if self.summary:
            return self.summary
        # Unsubscribe first: the writer stops only once its queue is empty, and while the D455
        # streams it never is, so stopping before unsubscribing waited forever (Stop froze the
        # window and the bag was never finished).
        self.log.unsubscribe(self.queue)
        self._stop.set()
        self._thread.join()
        failure = failure or self.failure
        duration = 0.0 if self.first is None else (self.last - self.first) * 1e-9
        imu_count = self.counts.get(f"{BAG_NAMESPACE}/imu", 0)
        self.summary = {
            "recorder": "zstudio D455 (direct)",
            "path": str(self.path),
            "device": self.log.device,
            "duration_s": duration,
            "messages": self.counts,
            "imu_rate_hz": imu_count / duration if duration > 0 else 0.0,
            "temperature_available": False,
            "timestamp_reference": {
                cam.name: (
                    "exposure center (manual exposure: frame timestamp - exposure/2)"
                    if self.centered.get(cam.stream)
                    else "librealsense frame timestamp (global time); not exposure-centered"
                )
                for cam in self.log.cameras
            },
            "readout_s": {cam.name: 0.0 for cam in self.log.cameras},
            "exposure_ms": self.log.device.get("exposure_ms"),
            "intrinsics": {
                cam.name: (
                    "factory calibration, rectified by the bridge to zero distortion"
                    if cam.intrinsics.get("rectified")
                    else "factory calibration"
                )
                for cam in self.log.cameras
            },
            "extrinsics": "factory IMU -> camera calibration on /tf_static",
        }
        if failure:
            self.summary["failed"] = failure
        sidecar = Path(str(self.path) + ".capture.json")
        with sidecar.open("x", encoding="utf-8") as stream:
            json.dump(self.summary, stream, indent=2)
        return self.summary
