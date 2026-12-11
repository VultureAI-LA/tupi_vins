"""Optional ROS transports. The desktop and record viewer never import ROS at startup."""

from collections import deque
from dataclasses import dataclass, field
from threading import Lock
import os
import re
import struct
import time

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage
from .geometry import RigConfig, RigEdge, quat_xyzw_matrix
from .model import Camera, Frame, POINT_DTYPE

# ROS-free D455 transport (see d455_direct): zstudio_d455_bridge, run with sudo
# on macOS, streams the camera over loopback; streams are named d455://<stream>.
D455_DIRECT = "D455 (direct)"


IMU_QUEUE_DEPTH = 2000  # ROS 2 IMU samples queued for zstudio (5 s at 400 Hz)


@dataclass
class SourceSettings:
    transport: str = "ROS 2"
    image_topic: str = "/camera/image_raw"
    info_topic: str = "/camera/camera_info"
    imu_topic: str = "/imu/data_raw"
    tracks_topic: str = "/ov_zcalib/tracks"
    readout_s: float = 0.0
    exposure_s: float = 0.0
    timestamp_reference: str = "center"
    max_features: int = 200
    sigma_w: float = 1.6968e-4
    sigma_wb: float = 1.9393e-5
    sigma_a: float = 2.0e-3
    sigma_ab: float = 3.0e-3
    camera_name: str = "Camera 00"
    extra_cameras: list = field(default_factory=list)
    reliable_images: bool = False
    bridge_port: int = 47455
    # D455 (direct): what zstudio asks zstudio_d455_bridge to stream when it
    # connects (d455_bridge_args). The cameras follow the camera topics.
    d455_gyro_hz: int = 400
    d455_accel_hz: int = 200
    d455_imu_method: str = "interpolate"  # or "copy" (realsense-ros unite_imu_method)
    d455_exposure: str = "auto-gain"  # "fixed", or "camera" (the camera's auto-exposure)
    d455_exposure_ms: float = 10.0
    d455_max_exposure_ms: float = 20.0
    d455_gain: int = -1  # fixed exposure only; -1 keeps the camera's gain

    @property
    def is_ros(self):
        return self.transport in ("ROS 2", "ROS 1")

    def d455_bridge_args(self):
        """zstudio_d455_bridge options for these settings (its runtime CONFIG request)."""
        if self.d455_imu_method not in ("interpolate", "copy"):
            raise ValueError("The IMU sampling method is interpolate or copy.")
        if self.d455_exposure not in ("auto-gain", "fixed", "camera"):
            raise ValueError("Exposure is auto-gain, fixed or camera.")
        if min(int(self.d455_gyro_hz), int(self.d455_accel_hz)) <= 0:
            raise ValueError("IMU rates must be positive.")
        topics = {cam["image_topic"] for cam in self.camera_sources()}
        args = [
            "--gyro-fps", str(int(self.d455_gyro_hz)),
            "--accel-fps", str(int(self.d455_accel_hz)),
            "--imu-method", self.d455_imu_method,
        ]
        if "d455://infra2" in topics:
            args.append("--ir")  # the pair
        elif "d455://infra1" in topics:
            args.append("--left-ir")
        if "d455://color" not in topics:
            args.append("--no-color")
        if self.d455_exposure == "camera":
            return args + ["--auto-exposure"]
        exposure = float(self.d455_exposure_ms)
        if not 0.0 < exposure <= 33.3:
            raise ValueError("Exposure must be between 0 and 33 ms (one frame at 30 fps).")
        args += ["--exposure-ms", f"{exposure:g}"]
        if self.d455_exposure == "fixed":
            args.append("--fixed-exposure")
            if int(self.d455_gain) >= 0:
                args += ["--gain", str(int(self.d455_gain))]
            return args
        longest = float(self.d455_max_exposure_ms)
        if not exposure <= longest <= 33.3:
            raise ValueError("The longest exposure must be between the exposure and 33 ms.")
        return args + ["--max-exposure-ms", f"{longest:g}"]

    def camera_sources(self):
        keys = (
            "camera_name",
            "image_topic",
            "info_topic",
            "readout_s",
            "exposure_s",
            "timestamp_reference",
        )
        primary = {key: getattr(self, key) for key in keys}
        cameras = [primary]
        for index, extra in enumerate(self.extra_cameras, 1):
            if not isinstance(extra, dict) or set(extra) - set(keys):
                raise ValueError("Additional cameras contain unsupported settings.")
            cameras.append({**primary, "camera_name": f"Camera {index:02d}", **extra})
        if len(cameras) > 16:
            raise ValueError("A recording supports at most 16 cameras.")
        if len({cam["image_topic"] for cam in cameras}) != len(cameras):
            raise ValueError("Choose a different image topic for each camera.")
        for cam in cameras:
            if not cam["image_topic"] or not cam["info_topic"]:
                raise ValueError("Every camera needs an image and CameraInfo topic.")
            if cam["timestamp_reference"] not in ("center", "start"):
                raise ValueError(
                    "Image timestamps must reference center or start of exposure."
                )
            if (
                not np.isfinite([cam["readout_s"], cam["exposure_s"]]).all()
                or min(cam["readout_s"], cam["exposure_s"]) < 0
            ):
                raise ValueError(
                    "Camera readout and exposure must be finite and nonnegative."
                )
        return cameras

    def capture_parameters(self, path):
        keys = (
            "image_topic",
            "info_topic",
            "imu_topic",
            "readout_s",
            "exposure_s",
            "timestamp_reference",
            "max_features",
            "sigma_w",
            "sigma_wb",
            "sigma_a",
            "sigma_ab",
            "reliable_images",
        )
        parameters = {
            "record_path": str(path),
            **{key: getattr(self, key) for key in keys},
        }
        cameras = self.camera_sources()
        if len(cameras) > 1:
            for parameter, key in (
                ("image_topics", "image_topic"),
                ("info_topics", "info_topic"),
                ("readout_times", "readout_s"),
                ("exposure_times", "exposure_s"),
                ("timestamp_references", "timestamp_reference"),
            ):
                parameters[parameter] = [cam[key] for cam in cameras]
        return parameters


def message_time(message):
    stamp = message.header.stamp
    if hasattr(stamp, "sec"):
        return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9
    return float(stamp.secs) + float(stamp.nsecs) * 1.0e-9


def message_pixels(message):
    """Pixels of a ROS Image as a detached uint8 array: (h, w) gray, or (h, w, 3|4) RGB(A).

    Respects row stride, endian, and channel order; 16-bit gray keeps its top byte.
    """
    enc = message.encoding.lower()
    channels_of = {"mono8": 1, "8uc1": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}
    width, height, step = int(message.width), int(message.height), int(message.step)
    if (
        width <= 0
        or height <= 0
        or width * height > 40_000_000
        or step * height > len(message.data)
    ):
        raise ValueError("Invalid ROS image dimensions or row stride.")
    rows = np.frombuffer(message.data, dtype=np.uint8, count=step * height).reshape(
        height, step
    )
    if enc in ("mono16", "16uc1"):
        if step < width * 2:
            raise ValueError("Image row stride is too small.")
        dtype = np.dtype(">u2" if message.is_bigendian else "<u2")
        pixels = rows[:, : width * 2].copy().view(dtype).reshape(height, width)
        return (pixels >> 8).astype(np.uint8)
    if enc not in channels_of:
        raise ValueError(
            f"Viewer does not support {message.encoding}; publish mono8, rgb8, or bgr8."
        )
    channels = channels_of[enc]
    if step < width * channels:
        raise ValueError("Image row stride is too small.")
    pixels = rows[:, : width * channels].reshape(height, width, channels)
    if enc == "bgr8":
        pixels = pixels[:, :, ::-1]
    elif enc == "bgra8":
        pixels = pixels[:, :, [2, 1, 0, 3]]
    if channels == 1:
        pixels = pixels[:, :, 0]
    return np.ascontiguousarray(pixels)


def image_from_message(message):
    """A detached QImage of a ROS Image (see ``message_pixels``)."""
    pixels = message_pixels(message)
    height, width = pixels.shape[:2]
    if pixels.ndim == 2:
        return QImage(pixels.data, width, height, width, QImage.Format_Grayscale8).copy()
    channels = pixels.shape[2]
    fmt = QImage.Format_RGB888 if channels == 3 else QImage.Format_RGBA8888
    return QImage(pixels.data, width, height, width * channels, fmt).copy()


# realsense-ros topics, directly or through ov_zcalib_realsense_bridge, by D455 stream id.
_ROS_D455_STREAM = re.compile(r"^/(?:zcalib/d455|camera/camera)/(infra1|infra2|color)/image")


def ros_d455_stream(topic):
    """The D455 stream id (d455_direct.STREAMS order) a ROS image topic carries, or None."""
    match = _ROS_D455_STREAM.match(str(topic))
    return {"infra1": 0, "infra2": 1, "color": 2}[match.group(1)] if match else None


class RosSource(QThread):
    state = pyqtSignal(str)
    problem = pyqtSignal(str)
    live_ready = pyqtSignal(object)  # LiveLog, once a D455 source (direct or ROS 2) is ready
    # Summary dict of a bag recording the source ended on its own (write failure or
    # source shutdown); a failed one carries "failed". Not emitted for stop_recording().
    recording_ended = pyqtSignal(object)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        # Python work here (decoding, numpy, sockets) needs a normal thread stack;
        # QThread defaults to 512 KiB on macOS.
        self.setStackSize(8 * 1024 * 1024)
        self.settings = settings
        self.lock = Lock()
        self.imu = deque(maxlen=16000)
        self.camera_settings = settings.camera_sources()
        self.cameras = [
            dict(
                camera=Camera(),
                image=None,
                image_stamp=None,
                frame=None,
                info=False,
                image_times=deque(maxlen=100),
                received_at=0.0,
            )
            for _ in self.camera_settings
        ]
        self.imu_received_at = 0.0
        self._last_error = ""
        self.live_log = None
        self._live = None  # ROS 2 D455 feed into live_log (see _ros2_live_start)
        self.recorder = None
        self._recorder_lock = Lock()

    def snapshot(self, camera_index=0):
        with self.lock:
            cameras = [
                {
                    **cam,
                    "image_times": np.array(cam["image_times"]),
                    "image_age": time.monotonic() - cam["received_at"],
                }
                for cam in self.cameras
            ]
            return dict(
                **cameras[camera_index],
                cameras=cameras,
                imu=np.array(self.imu, dtype=float).reshape(-1, 8),
                imu_age=time.monotonic() - self.imu_received_at,
            )

    def _protect(self, callback):
        def wrapped(message):
            try:
                callback(message)
            except Exception as error:
                text = str(error)
                if text != self._last_error:
                    self._last_error = text
                    self.problem.emit(text)

        return wrapped

    def _image(self, message, camera_index=0):
        pixels = message_pixels(message)
        height, width = pixels.shape[:2]
        if pixels.ndim == 2:
            image = QImage(pixels.data, width, height, width, QImage.Format_Grayscale8).copy()
        else:
            channels = pixels.shape[2]
            fmt = QImage.Format_RGB888 if channels == 3 else QImage.Format_RGBA8888
            image = QImage(pixels.data, width, height, width * channels, fmt).copy()
        stamp = message_time(message)
        if self._live is not None:
            self._live_image(camera_index, stamp, pixels)
        with self.lock:
            cam = self.cameras[camera_index]
            cam.update(
                image=image,
                image_stamp=stamp,
                received_at=time.monotonic(),
                frame_id=message.header.frame_id,
            )
            cam["image_times"].append(stamp)

    def _imu(self, message):
        w, a = message.angular_velocity, message.linear_acceleration
        sample = (message_time(message), w.x, w.y, w.z, a.x, a.y, a.z, 0.0)
        if not np.isfinite(sample).all():
            raise ValueError("Non-finite IMU message.")
        with self.lock:
            self.imu.append(sample)
            self.imu_received_at = time.monotonic()
        if self._live is not None:
            self._live_imu(message, sample)

    def _info(self, message, camera_index=0):
        k = message.k if hasattr(message, "k") else message.K
        d = message.d if hasattr(message, "d") else message.D
        cam = Camera(
            width=message.width,
            height=message.height,
            k=[k[0], k[4], k[2], k[5]],
            d=(list(d) + [0.0] * 4)[:4],
            fisheye=message.distortion_model == "equidistant",
            tr=self.camera_settings[camera_index]["readout_s"],
            rolling=self.camera_settings[camera_index]["readout_s"] > 0.0,
        )
        with self.lock:
            self.cameras[camera_index].update(camera=cam, info=True)
        if self._live is not None:
            self._live_info(message, camera_index, k, d)

    def _tracks(self, message):
        points = np.zeros(len(message.points), dtype=POINT_DTYPE)
        ids = next(
            (channel.values for channel in message.channels if channel.name == "id"), []
        )
        if len(ids) != len(points):
            raise ValueError("Track cloud is missing feature IDs.")
        points["id"] = ids
        points["u"] = [p.x for p in message.points]
        points["v"] = [p.y for p in message.points]
        indices = next(
            (
                channel.values
                for channel in message.channels
                if channel.name == "camera"
            ),
            [0],
        )
        camera_index = (
            int(indices[0])
            if len(indices)
            else next(
                (
                    index
                    for index, cam in enumerate(self.cameras)
                    if cam.get("frame_id") == message.header.frame_id
                ),
                -1,
            )
        )
        if not len(points) and camera_index == -1:
            return
        if camera_index < 0 or camera_index >= len(self.cameras):
            raise ValueError("Track cloud references an unknown camera.")
        with self.lock:
            self.cameras[camera_index]["frame"] = Frame(
                message_time(message), points, cam=camera_index
            )

    def run(self):
        try:
            if self.settings.transport == D455_DIRECT:
                self._d455_direct()
            elif self.settings.transport == "ROS 2":
                self._ros2()
            else:
                self._ros1()
        except ImportError as error:
            self.problem.emit(
                f"{self.settings.transport} is unavailable in this Python environment: {error}. "
                "Source the ROS workspace before starting the studio."
            )
        except Exception as error:
            self.problem.emit(str(error))
        finally:
            self.state.emit("Disconnected")

    def _ros2(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud

        context = Context()
        node = executor = None
        try:
            rclpy.init(
                args=[], context=context, signal_handler_options=SignalHandlerOptions.NO
            )
            node = Node(f"ov_zcalib_viewer_{os.getpid()}", context=context)
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)
            callbacks = [
                (Imu, self.settings.imu_topic, self._imu),
                (PointCloud, self.settings.tracks_topic, self._tracks),
            ]
            for index, cam in enumerate(self.camera_settings):
                callbacks.extend(
                    [
                        (
                            Image,
                            cam["image_topic"],
                            lambda msg, i=index: self._image(msg, i),
                        ),
                        (
                            CameraInfo,
                            cam["info_topic"],
                            lambda msg, i=index: self._info(msg, i),
                        ),
                    ]
                )
            # The IMU keeps the publisher's best-effort reliability (a reliable reader would not
            # match realsense-ros) but a deep queue: sensor_data's 5 samples are 12.5 ms at 400 Hz,
            # and one slow image callback on this single-threaded executor dropped 10-20 % of
            # the D455 IMU (gaps up to 2 s), which the VIO then integrated across.
            imu_qos = QoSProfile(depth=IMU_QUEUE_DEPTH, reliability=ReliabilityPolicy.BEST_EFFORT)
            for typ, topic, callback in callbacks:
                qos = (
                    QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
                    if typ is Image and self.settings.reliable_images
                    else imu_qos
                    if typ is Imu
                    else qos_profile_sensor_data
                )
                node.create_subscription(typ, topic, self._protect(callback), qos)
            if self._ros2_live_start():
                from rclpy.qos import DurabilityPolicy
                from tf2_msgs.msg import TFMessage

                latched = QoSProfile(
                    depth=100,
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                )
                node.create_subscription(
                    TFMessage, "/tf_static", self._protect(self._live_tf), latched
                )
            self.state.emit("Connected · waiting for topics")
            while not self.isInterruptionRequested() and context.ok():
                executor.spin_once(timeout_sec=0.05)
        finally:
            if executor:
                executor.shutdown(timeout_sec=1.0)
            if node:
                node.destroy_node()
            if context.ok():
                context.shutdown()

    # -- D455 over ROS 2 -------------------------------------------------------
    # realsense-ros topics (directly or through ov_zcalib_realsense_bridge) feed the
    # same LiveLog as the direct bridge, so the VIO and calibration pages can use
    # them live: images, CameraInfo, IMU, and IMU -> camera extrinsics composed
    # from /tf_static.
    def _ros2_live_start(self):
        """Build live_log when the cameras are D455 streams and an IMU topic is set."""
        from . import d455_direct as d455

        streams = {}
        for index, cam in enumerate(self.camera_settings):
            stream = ros_d455_stream(cam["image_topic"])
            if stream is not None and stream not in streams.values():
                streams[index] = stream
        if not streams or not self.settings.imu_topic:
            return False
        self.live_log = d455.LiveLog(
            [(stream, self.camera_settings[i]["camera_name"]) for i, stream in streams.items()],
            imu=True,
            label="D455 live (ROS 2)",
        )
        # What the direct bridge reports in its HELLO, here from the connection profile
        # (d455.launch.py: manual exposure, exposure-centered stamps from the bridge).
        first = self.camera_settings[next(iter(streams))]
        device = {"name": "RealSense D455", "transport": "ROS 2"}
        if first["exposure_s"] > 0:
            device["exposure_ms"] = round(first["exposure_s"] * 1e3, 3)
        device["stamps"] = (
            "exposure center (connection profile)"
            if first["timestamp_reference"] == "center"
            else "frame start (connection profile)"
        )
        self.live_log.append(d455.Hello(device))
        self._live = dict(
            d455=d455,
            streams=streams,  # camera index -> D455 stream id
            frames={},  # stream -> camera optical frame (CameraInfo header)
            infos={},  # stream -> last intrinsics fed
            imu_frame=None,
            edges={},  # child frame -> RigEdge from /tf_static
            sent=set(),  # streams whose extrinsics were fed
            announced=False,
        )
        return True

    def _live_feed(self, record):
        live = self._live
        self.live_log.append(record)
        if not live["announced"] and self.live_log.ready:
            live["announced"] = True
            self.live_ready.emit(self.live_log)

    def _live_image(self, camera_index, stamp, pixels):
        live = self._live
        stream = live["streams"].get(camera_index)
        if stream is None:
            return
        if pixels.ndim == 3 and pixels.shape[2] == 4:
            pixels = np.ascontiguousarray(pixels[:, :, :3])
        cam = self.camera_settings[camera_index]
        flags = live["d455"].FLAG_EXPOSURE_CENTER if cam["timestamp_reference"] == "center" else 0
        self._live_feed(
            live["d455"].Image(stream, float(stamp), flags, pixels, float(cam["exposure_s"]))
        )

    def _live_imu(self, message, sample):
        live = self._live
        live["imu_frame"] = live["imu_frame"] or str(message.header.frame_id).lstrip("/")
        self._live_feed(live["d455"].Imu(sample[0], tuple(sample[1:4]), tuple(sample[4:7])))
        self._live_extrinsics()

    def _live_info(self, message, camera_index, k, d):
        live = self._live
        stream = live["streams"].get(camera_index)
        if stream is None:
            return
        live["frames"][stream] = str(message.header.frame_id).lstrip("/")
        coefficients = tuple(float(v) for v in (list(d) + [0.0] * 5)[:5])
        intrinsics = (
            int(message.width),
            int(message.height),
            (float(k[0]), float(k[4]), float(k[2]), float(k[5])),
            coefficients,
        )
        if live["infos"].get(stream) != intrinsics:  # CameraInfo repeats every frame
            live["infos"][stream] = intrinsics
            width, height, kk, dd = intrinsics
            self._live_feed(
                live["d455"].Info(stream, width, height, kk, dd, rectified=not any(dd))
            )
        self._live_extrinsics()

    def _live_tf(self, message):
        live = self._live
        for tf in message.transforms:
            tr, q = tf.transform.translation, tf.transform.rotation
            child = str(tf.child_frame_id).lstrip("/")
            live["edges"][child] = RigEdge(
                str(tf.header.frame_id).lstrip("/"),
                child,
                quat_xyzw_matrix([q.x, q.y, q.z, q.w]),
                np.array([tr.x, tr.y, tr.z], dtype=float),
            )
        self._live_extrinsics()

    def _live_extrinsics(self):
        """Feed each camera's IMU -> camera extrinsics once /tf_static connects them."""
        live = self._live
        pending = [s for s in live["frames"] if s not in live["sent"]]
        if not pending or not live["imu_frame"] or not live["edges"]:
            return
        rig = RigConfig(source="/tf_static", edges=list(live["edges"].values()))
        for stream in pending:
            found = rig.transform(live["imu_frame"], live["frames"][stream])
            if found is None:
                continue
            R_cam_in_imu, p_cam_in_imu = found
            # LiveLog takes p_camera = R p_imu + t
            R = R_cam_in_imu.T
            live["sent"].add(stream)
            self._live_feed(live["d455"].Extrinsics(stream, R, -R @ p_cam_in_imu))

    # -- D455 (direct) --------------------------------------------------------
    def _d455_direct(self):
        from . import d455_direct as d455

        streams = {}
        for index, cam in enumerate(self.camera_settings):
            stream = d455.STREAMS.get(cam["image_topic"])
            if stream is None:
                raise ValueError(
                    f"{cam['image_topic']} is not a D455 stream; use one of "
                    + ", ".join(d455.STREAMS)
                )
            streams[stream] = index
        self.live_log = d455.LiveLog(
            [(stream, self.camera_settings[i]["camera_name"]) for stream, i in streams.items()],
            imu=bool(self.settings.imu_topic),
        )
        port = int(self.settings.bridge_port)
        waiting_reported = False
        try:
            while not self.isInterruptionRequested():
                try:
                    connection = d455.BridgeConnection(port)
                except OSError:
                    if not waiting_reported:
                        waiting_reported = True
                        self.state.emit("Waiting for zstudio_d455_bridge")
                        self.problem.emit(
                            f"No D455 bridge on port {port}. In a terminal run: "
                            "sudo zstudio_d455_bridge"
                        )
                    self.msleep(500)
                    continue
                try:
                    self._d455_stream(connection, streams, d455)
                except (ValueError, struct.error, OSError) as error:
                    # A malformed stream drops this connection only; reconnect.
                    self.problem.emit(f"D455 bridge stream error: {error}")
                    self.msleep(500)
                finally:
                    connection.close()
                if not self.isInterruptionRequested():
                    # A recording keeps going across reconnects; the gap shows in its stamps.
                    self.state.emit("D455 bridge disconnected · reconnecting")
                    waiting_reported = False
        finally:
            self._end_recording("")

    def _d455_stream(self, connection, streams, d455):
        log, announced, stamp_kind = self.live_log, False, {}
        configured = False  # this connection's CONFIG request has been sent
        reported = {}  # HELLO facts already shown (it is sent again when they change)
        for record in connection.records(self.isInterruptionRequested):
            try:
                log.append(record)
                if isinstance(record, d455.Hello):
                    device = record.device
                    answered = configured  # a HELLO after our CONFIG streams what we asked for
                    if not configured:
                        configured = True
                        if device.get("config"):
                            # The bridge restarts streaming with these and says hello again.
                            connection.send_config(self.settings.d455_bridge_args())
                        else:
                            self.problem.emit(
                                "This zstudio_d455_bridge cannot take settings from zstudio; it "
                                "streams with its command-line options. Update and restart it to "
                                "apply the camera and IMU settings chosen in Connect."
                            )
                    usb = str(device.get("usb", ""))
                    if usb.startswith("2") and usb != reported.get("usb"):
                        self.problem.emit(
                            f"The D455 is on a USB {usb} link (480 Mb/s): it offers fewer modes and no right "
                            "IR, and RGB with IR can exceed the link. Use a USB 3 port and a USB 3 cable, "
                            "plugged in firmly in one go."
                        )
                    reported["usb"] = usb
                    error = device.get("config_error")
                    if error and error != reported.get("config_error"):  # HELLO repeats it
                        self.problem.emit("The D455 kept its previous settings: " + str(error))
                    reported["config_error"] = error
                    opened = device.get("streams")
                    if answered and not error and isinstance(opened, list):
                        # The bridge skips a requested camera librealsense does not offer; say so
                        # instead of leaving its view empty.
                        got = {s.get("stream") for s in opened if isinstance(s, dict)}
                        missing = ", ".join(
                            self.camera_settings[streams[s]]["camera_name"] for s in sorted(streams) if s not in got
                        )
                        if missing and missing != reported.get("missing"):
                            self.problem.emit(
                                f"The D455 offers no {missing} stream here, so it is not streamed"
                                + (
                                    ": it is on a USB 2 link, which leaves out the right IR. Use a USB 3 "
                                    "port and cable."
                                    if str(device.get("usb", "")).startswith("2")
                                    else " (librealsense lists none); sudo zstudio_d455_bridge --list shows "
                                    "what it offers."
                                )
                            )
                        reported["missing"] = missing
                    stamps = str(device.get("stamps", ""))
                    if stamps and stamps != reported.get("stamps") and "until the first frame" not in stamps:
                        reported["stamps"] = stamps
                        self.state.emit("D455 image stamps: " + stamps)
                        if "HOST ARRIVAL" in stamps:
                            self.problem.emit(
                                "The D455's frames carry host arrival times on this machine (no "
                                "camera timestamps): USB delay jitter limits VIO and calibration."
                            )
                    imu = (
                        f" · IMU {device['imu_hz']} Hz" if device.get("imu") else " · no IMU"
                    )
                    if device.get("imu_method"):
                        imu += f" ({device['imu_method']})"
                    self.state.emit(
                        f"Connected · {device.get('name', 'RealSense')} {device.get('serial', '')}"
                        f" · firmware {device.get('firmware', '?')}{imu}"
                    )
                    if device.get("imu") and device.get("imu_hz", 0) < d455.MIN_IMU_HZ:
                        self.problem.emit(
                            f"The D455 IMU runs at {device.get('imu_hz')} Hz; "
                            f"calibration and VIO need at least {d455.MIN_IMU_HZ:.0f} Hz."
                        )
                elif isinstance(record, d455.Imu):
                    with self.lock:
                        self.imu.append((record.t, *record.gyro, *record.accel, 0.0))
                        self.imu_received_at = time.monotonic()
                elif isinstance(record, d455.Image) and record.stream in streams:
                    self._d455_image(streams[record.stream], record)
                    centered = record.exposure_centered
                    if stamp_kind.get(record.stream) != centered:
                        stamp_kind[record.stream] = centered
                        name = self.camera_settings[streams[record.stream]]["camera_name"]
                        self.state.emit(
                            f"{name}: "
                            + (
                                "exposure-centered stamps from metadata"
                                if centered
                                else "frame timestamps (no exposure-center metadata)"
                            )
                        )
                elif isinstance(record, d455.Info) and record.stream in streams:
                    self._d455_info(streams[record.stream], record)
                self._check_recorder()
                if not announced and log.ready:
                    announced = True
                    self.live_ready.emit(log)
            except Exception as error:
                text = str(error)
                if text != self._last_error:
                    self._last_error = text
                    self.problem.emit(text)

    def _d455_image(self, index, record):
        pixels = np.ascontiguousarray(record.pixels)
        height, width = pixels.shape[:2]
        if pixels.ndim == 2:
            image = QImage(pixels.data, width, height, width, QImage.Format_Grayscale8)
        else:
            image = QImage(pixels.data, width, height, width * 3, QImage.Format_RGB888)
        image = image.copy()
        with self.lock:
            cam = self.cameras[index]
            cam.update(
                image=image,
                image_stamp=record.stamp,
                received_at=time.monotonic(),
                frame_id=self.camera_settings[index]["image_topic"],
            )
            cam["image_times"].append(record.stamp)

    def _d455_info(self, index, info):
        fx, fy, cx, cy = info.k
        readout = self.camera_settings[index]["readout_s"]
        cam = Camera(
            width=info.width,
            height=info.height,
            k=[fx, fy, cx, cy],
            d=list(info.d[:4]),
            fisheye=False,
            tr=readout,
            rolling=readout > 0.0,
        )
        with self.lock:
            self.cameras[index].update(camera=cam, info=True)

    def _check_recorder(self):
        """End a recording whose writer thread stopped on an error."""
        with self._recorder_lock:
            recorder = self.recorder
        if recorder is not None and not recorder.running:
            self._end_recording(recorder.failure or "the bag writer stopped")

    def _end_recording(self, failure):
        """The source ends a recording itself (write failure or shutdown)."""
        with self._recorder_lock:
            recorder, self.recorder = self.recorder, None
        if recorder is None:
            return
        try:
            summary = recorder.close(failure)
        except Exception as error:
            summary = {"path": str(recorder.path), "failed": f"{failure or error}"}
        self.recording_ended.emit(summary)

    def start_recording(self, path):
        """Record the direct D455 into a ROS 2 bag at ``path`` (any thread)."""
        from .d455_direct import BagRecorder

        if self.live_log is None:
            raise RuntimeError("Recording to a bag needs the D455 (direct) transport.")
        with self._recorder_lock:
            if self.recorder is not None:
                raise RuntimeError("A recording is already running.")
            self.recorder = BagRecorder(path, self.live_log)

    def stop_recording(self):
        """Finish the bag; returns its summary (None when not recording)."""
        with self._recorder_lock:
            recorder, self.recorder = self.recorder, None
        return recorder.close() if recorder is not None else None

    def _ros1(self):
        import rospy
        from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud

        if not rospy.core.is_initialized():
            rospy.init_node(
                "ov_zcalib_viewer", anonymous=True, disable_signals=True, argv=[]
            )
        subscribers = []
        try:
            callbacks = [
                (Imu, self.settings.imu_topic, self._imu),
                (PointCloud, self.settings.tracks_topic, self._tracks),
            ]
            for index, cam in enumerate(self.camera_settings):
                callbacks.extend(
                    [
                        (
                            Image,
                            cam["image_topic"],
                            lambda msg, i=index: self._image(msg, i),
                        ),
                        (
                            CameraInfo,
                            cam["info_topic"],
                            lambda msg, i=index: self._info(msg, i),
                        ),
                    ]
                )
            for typ, topic, callback in callbacks:
                subscribers.append(
                    rospy.Subscriber(
                        topic,
                        typ,
                        self._protect(callback),
                        queue_size=10,
                        buff_size=32 * 1024 * 1024,
                    )
                )
            self.state.emit("Connected · waiting for topics")
            while not self.isInterruptionRequested() and not rospy.is_shutdown():
                self.msleep(50)
        finally:
            for subscriber in subscribers:
                subscriber.unregister()


class TopicDiscovery(QThread):
    found = pyqtSignal(object)
    problem = pyqtSignal(str)

    def __init__(self, transport, parent=None):
        super().__init__(parent)
        self.transport = transport

    def run(self):
        try:
            if self.transport == "ROS 2":
                import rclpy
                from rclpy.context import Context
                from rclpy.node import Node
                from rclpy.executors import SingleThreadedExecutor
                from rclpy.signals import SignalHandlerOptions

                context = Context()
                node = executor = None
                try:
                    rclpy.init(
                        args=[],
                        context=context,
                        signal_handler_options=SignalHandlerOptions.NO,
                    )
                    node = Node(f"zcalib_discovery_{os.getpid()}", context=context)
                    executor = SingleThreadedExecutor(context=context)
                    executor.add_node(node)
                    started = time.monotonic()
                    deadline = started + 5.0
                    while time.monotonic() < deadline:
                        if self.isInterruptionRequested():
                            return
                        executor.spin_once(timeout_sec=0.05)
                        topics = node.get_topic_names_and_types()
                        if time.monotonic() - started >= 1.0 and any(
                            typ.split("/")[-1] in ("Image", "CameraInfo", "Imu")
                            for _, types in topics
                            for typ in types
                        ):
                            break
                    topics = node.get_topic_names_and_types()
                finally:
                    if executor:
                        executor.shutdown(timeout_sec=1.0)
                    if node:
                        node.destroy_node()
                    if context.ok():
                        context.shutdown()
            else:
                import xmlrpc.client

                class Transport(xmlrpc.client.Transport):
                    def make_connection(self, host):
                        connection = super().make_connection(host)
                        connection.timeout = 1.0
                        return connection

                with xmlrpc.client.ServerProxy(
                    os.environ.get("ROS_MASTER_URI", "http://localhost:11311"),
                    transport=Transport(),
                ) as master:
                    code, message, topics = master.getPublishedTopics(
                        "/zstudio", ""
                    )
                    if code != 1:
                        raise RuntimeError(message)
                    topics = [(name, [typ]) for name, typ in topics]
            self.found.emit(dict(topics))
        except Exception as error:
            self.problem.emit(str(error))
