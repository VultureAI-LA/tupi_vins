"""D455 (direct): bridge protocol, live log, bag recording, calibration and live VIO.

A fake ``zstudio_d455_bridge`` speaks the wire format over loopback, so these
tests need no camera and no root. Tests that need built binaries
(ov_zcalib_track, ov_msckf_replay, the rectifier tool) skip when absent.
"""

import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest

import numpy as np

from zstudio import d455_direct as d455

HERE = Path(__file__).resolve().parent
EXTRINSIC_R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]).T
EXTRINSIC_T = np.array([-0.0302, 0.0074, 0.016])
K = (386.5, 385.9, 321.7, 243.2)


def message(kind, stream, flags, stamp, payload, frame_set=0):
    return d455.HEADER.pack(d455.MAGIC, kind, stream, flags, len(payload), frame_set, stamp) + payload


def texture(width, height, shift):
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, (height // 8 + 2, width // 8 + 2)).astype(np.uint8)
    big = np.kron(base, np.ones((8, 8), np.uint8))
    s = int(shift)
    gray = big[:height, s % 8 : s % 8 + width]
    return np.dstack([gray, gray, gray])


def stream_records(seconds=4.0, width=320, height=240, imu_hz=400, fps=30, t0=1.7e9):
    """Wire messages for a synthetic RGB + IMU session, in arrival order."""
    hello = {
        "name": "Intel RealSense D455",
        "serial": "000",
        "firmware": "5.16.0.1",
        "imu": True,
        "imu_hz": imu_hz,
        "gyro_hz": imu_hz,
        "accel_hz": 200,
        "rgb_rectified": True,
    }
    out = [message(d455.HELLO, 0, 0, 0.0, json.dumps(hello).encode())]
    scale = width / 640
    k = (K[0] * scale, K[1] * scale, K[2] * scale, K[3] * scale)
    out.append(
        message(
            d455.INFO,
            2,
            d455.FLAG_RECTIFIED,
            0.0,
            struct.pack("<4I", width, height, 0, 0) + struct.pack("<9d", *k, 0, 0, 0, 0, 0),
        )
    )
    out.append(
        message(
            d455.EXTRINSICS,
            2,
            0,
            0.0,
            struct.pack("<12d", *EXTRINSIC_R.ravel(), *EXTRINSIC_T),
        )
    )
    events = [(t0 + i / imu_hz, "imu") for i in range(int(seconds * imu_hz))]
    events += [(t0 + 0.004 + i / fps, "frame") for i in range(int(seconds * fps))]
    for t, kind in sorted(events):
        if kind == "imu":
            out.append(
                message(d455.IMU, 0, 0, t, struct.pack("<6d", 0.01, -0.02, 0.005, 0.1, -9.78, 0.2))
            )
        else:
            pixels = texture(width, height, (t - t0) * 20)
            out.append(
                message(
                    d455.IMAGE,
                    2,
                    0,
                    t,
                    struct.pack("<4I", width, height, 3, 0) + pixels.tobytes(),
                )
            )
    return out


IR_BASELINE = 0.095  # the D455's stereo baseline [m]: right IR = left IR moved 95 mm along +x


def ir_records(seconds=4.0, width=320, height=240, imu_hz=400, fps=30, t0=1.7e9, streams=(0, 1)):
    """Wire messages for a synthetic IR + IMU session (left and right by default, or the left
    alone), as the bridge sends it: the frames of one instant share a stamp and a frame set."""
    hello = {"name": "Intel RealSense D455", "serial": "000", "firmware": "5.16.0.1", "imu": True,
             "imu_hz": imu_hz, "gyro_hz": imu_hz, "accel_hz": 200, "rgb_rectified": False}
    out = [message(d455.HELLO, 0, 0, 0.0, json.dumps(hello).encode())]
    scale = width / 640
    k = (K[0] * scale, K[1] * scale, K[2] * scale, K[3] * scale)
    for stream in streams:
        out.append(message(d455.INFO, stream, 0, 0.0, struct.pack("<4I", width, height, 0, 0) + struct.pack("<9d", *k, 0, 0, 0, 0, 0)))
        t = EXTRINSIC_T - np.array([IR_BASELINE * stream, 0.0, 0.0])
        out.append(message(d455.EXTRINSICS, stream, 0, 0.0, struct.pack("<12d", *EXTRINSIC_R.ravel(), *t)))
    events = [(t0 + i / imu_hz, "imu", 0) for i in range(int(seconds * imu_hz))]
    events += [(t0 + 0.004 + i / fps, "frame", i + 1) for i in range(int(seconds * fps))]
    for t, kind, n in sorted(events):
        if kind == "imu":
            out.append(message(d455.IMU, 0, 0, t, struct.pack("<6d", 0.01, -0.02, 0.005, 0.1, -9.78, 0.2)))
            continue
        for stream in streams:
            disparity = 12 * stream  # the right camera sees the texture shifted
            pixels = texture(width, height, (t - t0) * 20 + disparity)[..., 0].copy()
            out.append(message(d455.IMAGE, stream, d455.FLAG_EXPOSURE_CENTER, t,
                               struct.pack("<4I", width, height, 1, 10000) + pixels.tobytes(), frame_set=n))
    return out


class FakeBridge:
    """Serves wire messages to one client, optionally paced to real time."""

    def __init__(self, records, realtime=False):
        self.records, self.realtime = records, realtime
        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        client, _ = self.server.accept()
        start = None
        try:
            for raw in self.records:
                if self.realtime:
                    stamp = d455.HEADER.unpack_from(raw)[6]
                    if stamp > 0:
                        start = start or (time.monotonic() - stamp)
                        delay = start + stamp - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                client.sendall(raw)
        except OSError:
            pass
        finally:
            client.close()
            self.server.close()


_QT_APP = None


def qt_app():
    """One QApplication for the module: a test-local one is freed when the test
    returns, before addCleanup runs, and would take live windows down with it."""
    global _QT_APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    _QT_APP = QApplication.instance() or QApplication([])
    return _QT_APP


def dispose(widget):
    """Delete a top-level widget now, on the GUI thread. Left to Python's cyclic
    GC, it can be destroyed from whichever thread triggers a collection (a
    worker), and Qt widgets destroyed off the GUI thread crash."""
    from PyQt5 import sip
    from PyQt5.QtCore import QCoreApplication, QEvent

    if not sip.isdeleted(widget):
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QCoreApplication.processEvents()


def live_log_from(records):
    bridge = FakeBridge(records)
    log = d455.LiveLog([(2, "RGB")], imu=True)
    connection = d455.BridgeConnection(bridge.port)
    try:
        for record in connection.records():
            log.append(record)
    finally:
        connection.close()
    return log


class Protocol(unittest.TestCase):
    def test_decodes_every_record_type(self):
        records = stream_records(seconds=0.1)
        kinds = [type(d455.decode(*d455.HEADER.unpack_from(r)[1:4], d455.HEADER.unpack_from(r)[6], r[d455.HEADER.size :])).__name__ for r in records]
        self.assertEqual(kinds[:3], ["Hello", "Info", "Extrinsics"])
        self.assertIn("Imu", kinds)
        self.assertIn("Image", kinds)

    def test_rejects_malformed_images(self):
        payload = struct.pack("<4I", 4, 4, 3, 0) + bytes(10)
        with self.assertRaises(ValueError):
            d455.decode(d455.IMAGE, 2, 0, 1.0, payload)

    def test_unknown_record_types_are_skipped(self):
        self.assertIsNone(d455.decode(99, 0, 0, 0.0, b"future"))


class ResumableRecords(unittest.TestCase):
    def test_an_interrupted_read_resumes_without_losing_sync(self):
        data = b"".join(stream_records(seconds=0.3))

        class Chunks:  # a socket delivering small chunks: records span many reads
            def __init__(self):
                self.pos = 0

            def recv(self, size):
                chunk = data[self.pos : self.pos + min(size, 7000)]
                self.pos += len(chunk)
                return chunk

        def connection():
            conn = d455.BridgeConnection.__new__(d455.BridgeConnection)
            conn.sock, conn._buffer = Chunks(), bytearray()
            return conn

        whole = list(connection().records())
        conn, checks = connection(), [0]

        def interrupted():  # stops inside a large IMAGE payload
            checks[0] += 1
            return checks[0] == 40

        first = list(conn.records(interrupted))
        rest = list(conn.records())
        self.assertLess(len(first), len(whole))
        self.assertEqual(len(first) + len(rest), len(whole))
        self.assertEqual([type(r).__name__ for r in first + rest], [type(r).__name__ for r in whole])


class LiveCalibrationMotion(unittest.TestCase):
    """Live calibration shows the measured rotation rate against what zcalib can use."""

    def test_rotation_rate_and_its_verdict(self):
        from zstudio.calibration_page import CalibrationPage
        from PyQt5.QtCore import QSettings

        log = live_log_from(stream_records(seconds=1.0))
        rate = d455.recent_rotation_rate(log)
        self.assertAlmostEqual(rate, np.linalg.norm([0.01, -0.02, 0.005]), places=6)
        self.assertIsNone(d455.recent_rotation_rate(None))
        qt_app()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        page = CalibrationPage(QSettings(str(tmp / "prefs.ini"), QSettings.IniFormat))
        self.addCleanup(dispose, page)
        for value, words in ((0.8, "good pace"), (2.0, "a little slower"), (4.0, "too fast")):
            page.live_motion(value)
            self.assertIn(words, page.motion.text())
        page.live_motion(None)
        self.assertEqual(page.motion.text(), "")


class Subscriptions(unittest.TestCase):
    def test_bounded_subscription_drops_oldest_images_never_imu(self):
        sub = d455.Subscription(max_images=2)
        for i in range(5):
            sub.put(d455.Imu(float(i), (0, 0, 0), (0, 0, 9.8)))
            sub.put(d455.Image(2, float(i), 0, np.zeros((2, 2), np.uint8)))
        items = []
        while True:
            try:
                items.append(sub.get_nowait())
            except Exception:
                break
        imus = [r.t for r in items if isinstance(r, d455.Imu)]
        images = [r.stamp for r in items if isinstance(r, d455.Image)]
        self.assertEqual(imus, [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(images, [3.0, 4.0])
        self.assertEqual(sub.dropped_images, 3)

    def test_a_slow_consumer_gets_whole_stereo_pairs_from_both_cameras(self):
        """Evicting single images starved one IR camera and split pairs; whole frame sets go."""
        sub = d455.Subscription(max_images=4)
        image = lambda stream, k: d455.Image(stream, k / 30.0, 0, np.zeros((2, 2), np.uint8), 0.0, k)
        got = []
        for k in range(1, 301):
            for stream in (0, 1, 2):  # left IR, right IR, RGB of one instant
                sub.put(image(stream, k))
            for _ in range(2):  # the consumer takes two of every three images
                try:
                    got.append(sub.get_nowait())
                except Exception:
                    break
        while True:
            try:
                got.append(sub.get_nowait())
            except Exception:
                break
        per_camera = {s: sum(1 for r in got if r.stream == s) for s in (0, 1, 2)}
        self.assertEqual(per_camera[0], per_camera[1], per_camera)
        self.assertEqual(per_camera[1], per_camera[2], per_camera)
        self.assertGreater(per_camera[0], 190)
        sets = {}
        for r in got:
            sets.setdefault(r.frame_set, set()).add(r.stream)
        self.assertTrue(all(len(s) == 3 for s in sets.values()), "a frame set arrived incomplete")

    def test_the_bridge_header_carries_the_frame_set(self):
        payload = struct.pack("<4I", 2, 2, 1, 0) + bytes(4)
        record = d455.decode(d455.IMAGE, 1, 0, 5.0, payload, 77)
        self.assertEqual((record.stream, record.frame_set), (1, 77))
        self.assertEqual(d455.decode(d455.IMAGE, 1, 0, 5.0, payload).frame_set, 0, "an older bridge sends 0")

    def test_imu_rows_stay_strictly_increasing(self):
        log = d455.LiveLog([(2, "RGB")], imu=True)
        for t in (10.0, 10.0025, 10.001, 10.0025, 10.005):
            log.append(d455.Imu(t, (0, 0, 0), (0, 0, 9.8)))
        self.assertEqual(len(log.imus[0]), 3)
        self.assertTrue(np.all(np.diff(log.imus[0].times) > 0))


class LiveLogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log = live_log_from(stream_records())

    def test_a_live_run_waits_for_a_still_start(self):
        """A live run starts at Run, not at the log's first seconds: the d455 preset keeps its
        static initialization even when the camera was moving when zstudio connected; a recording
        that moves from its start still gets dynamic initialization."""
        from zstudio.params import ParamFile
        from zstudio.vioconfig import generate, list_templates

        if "d455" not in list_templates():
            self.skipTest("d455 preset not installed")
        moving = []
        for raw in stream_records(seconds=4.0):
            kind, stamp = raw[4], d455.HEADER.unpack_from(raw)[6]
            if kind == d455.IMU:  # waving the camera: no rest in the first seconds
                w = 1.5 * math.sin(7 * stamp)
                raw = message(d455.IMU, 0, 0, stamp, struct.pack("<6d", w, -w, 0.3, 0.1 + 3 * w, -9.78, 0.2 - w))
            moving.append(raw)
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        log = live_log_from(moving)
        config, notes = generate(log, log.cameras, log.imus[0], tmp / "live", template="d455")
        self.assertIs(ParamFile.load(config).value("init_dyn_use"), False)
        self.assertTrue(any("hold the camera steady" in n for n in notes), notes)
        log.live = False  # the same data, replayed from its start
        config, notes = generate(log, log.cameras, log.imus[0], tmp / "replay", template="d455")
        self.assertIs(ParamFile.load(config).value("init_dyn_use"), True)
        self.assertTrue(any("already moving" in n for n in notes), notes)

    def test_ready_with_calibration_and_three_seconds_of_imu(self):
        self.assertTrue(self.log.ready)
        early = d455.LiveLog([(2, "RGB")], imu=True)
        bridge = FakeBridge(stream_records(seconds=1.0))
        connection = d455.BridgeConnection(bridge.port)
        for record in connection.records():
            early.append(record)
        connection.close()
        self.assertFalse(early.ready, "1 s of IMU is too little to configure OpenVINS")

    def test_streams_grow_on_the_log_time_base(self):
        cam, imu = self.log.cameras[0], self.log.imus[0]
        self.assertEqual(len(cam), 120)
        self.assertEqual(len(imu), 1600)
        self.assertAlmostEqual(imu.times[0], 0.0)
        self.assertAlmostEqual(self.log.imu_rate, 400.0, delta=1.0)
        self.assertTrue(np.all(np.diff(cam.times) > 0))
        self.assertEqual((cam.width, cam.height), (320, 240))
        self.assertTrue(cam.global_shutter)

    def test_only_recent_frames_are_decoded_in_memory(self):
        cam = self.log.cameras[0]
        self.assertEqual(cam.picture(len(cam) - 1).kind, "rgb")
        with self.assertRaises(Exception):
            cam.picture(0)

    def test_factory_extrinsics_form_the_rig(self):
        from zstudio.logsession import camera_extrinsics

        cam, imu = self.log.cameras[0], self.log.imus[0]
        R_IC, p_CinI = self.log.rig.transform(imu.frame, cam.frame)
        # p_cam = R p_imu + t  <=>  camera pose in the IMU frame (R^T, -R^T t)
        np.testing.assert_allclose(R_IC, EXTRINSIC_R.T, atol=1e-12)
        np.testing.assert_allclose(p_CinI, -EXTRINSIC_R.T @ EXTRINSIC_T, atol=1e-12)
        self.assertIsNotNone(camera_extrinsics(self.log, imu, cam))

    def test_intrinsics_are_the_rectified_pinhole(self):
        intr = self.log.cameras[0].intrinsics
        self.assertTrue(intr["rectified"])
        self.assertEqual(intr["model"], "plumb_bob")
        self.assertEqual(intr["d"], [0.0] * 5)

    def test_d455_template_is_preferred(self):
        from zstudio.vioconfig import list_templates, default_template

        if "d455" not in list_templates():
            self.skipTest("d455 preset not installed")
        self.assertEqual(default_template(self.log), "d455")


class Recording(unittest.TestCase):
    def setUp(self):
        try:
            d455._bag_api()
        except RuntimeError:
            self.skipTest("rosbags is not installed")
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def record(self, seconds=6.0):
        records = stream_records(seconds=seconds)
        log = d455.LiveLog([(2, "RGB")], imu=True)
        bridge = FakeBridge(records)
        connection = d455.BridgeConnection(bridge.port)
        recorder = None
        for record in connection.records():
            log.append(record)
            if recorder is None and log.ready:
                recorder = d455.BagRecorder(self.tmp / "d455_bag", log)
        connection.close()
        return recorder.close()

    def test_a_recording_is_committed_while_it_runs(self):
        """A crash or forced quit must not lose a recording: the writer commits as it goes
        (rosbags' SQLite writer otherwise holds everything in one transaction until close)."""
        import sqlite3

        records = stream_records(seconds=10.0)  # 3 s to become ready, then time to commit
        log = d455.LiveLog([(2, "RGB")], imu=True)
        bridge = FakeBridge(records, realtime=True)
        connection = d455.BridgeConnection(bridge.port)
        recorder, started = None, None
        committed = 0
        for record in connection.records():
            log.append(record)
            if recorder is None and log.ready:
                recorder, started = d455.BagRecorder(self.tmp / "d455_bag", log), time.monotonic()
            if started is not None and time.monotonic() - started > d455.COMMIT_EVERY_S + 1.0 and not committed:
                # another reader sees committed rows only; the recording is still open
                db = sqlite3.connect(f"file:{self.tmp / 'd455_bag' / 'd455_bag.db3'}?mode=ro", uri=True)
                committed = db.execute("select count(*) from messages").fetchone()[0]
                db.close()
        connection.close()
        self.assertIsNotNone(recorder, "the live log never became ready")
        recorder.close()
        self.assertGreater(committed, 100, "nothing was committed while recording")

    def test_stop_returns_while_the_camera_keeps_streaming(self):
        """Stop must not wait for the stream to end: the D455 keeps streaming when a recording stops."""
        records = stream_records(seconds=20.0)
        log = d455.LiveLog([(2, "RGB")], imu=True)
        bridge = FakeBridge(records, realtime=True)
        connection = d455.BridgeConnection(bridge.port)

        def feed():
            try:
                for record in connection.records():
                    log.append(record)
            except Exception:
                pass  # the connection closes under it at the end of the test

        producer = threading.Thread(target=feed, daemon=True)
        producer.start()
        deadline = time.monotonic() + 10.0
        while not log.ready and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(log.ready, "the live log never became ready")
        recorder = d455.BagRecorder(self.tmp / "d455_bag", log)
        time.sleep(1.0)  # the camera keeps streaming
        closer = threading.Thread(target=recorder.close, daemon=True)
        closer.start()
        closer.join(timeout=5.0)
        stuck = closer.is_alive()
        connection.close()
        producer.join(timeout=5.0)
        closer.join(timeout=20.0)
        self.assertFalse(stuck, "Stop waited for the stream to end")
        self.assertTrue((self.tmp / "d455_bag" / "metadata.yaml").is_file(), "the stopped bag is finished")

    def test_a_recording_that_never_closed_opens(self):
        """No metadata.yaml (the recorder crashed before close): it is rebuilt from the database."""
        from zstudio.logs import is_log_path, open_log

        summary = self.record()
        (self.tmp / "d455_bag" / "metadata.yaml").unlink()  # as a crash leaves it
        self.assertTrue(is_log_path(self.tmp / "d455_bag"))
        log = open_log(self.tmp / "d455_bag")
        try:
            (cam,) = log.cameras
            (imu,) = log.imus
            self.assertEqual(cam.name, "/camera/camera/color/image_rect")
            self.assertGreater(len(cam), 50)
            self.assertAlmostEqual(1 / np.median(np.diff(imu.times)), 400.0, delta=1.0)
            self.assertAlmostEqual(imu.times[-1] - imu.times[0], summary["duration_s"], delta=0.5)
        finally:
            log.close()
        self.assertTrue((self.tmp / "d455_bag" / "metadata.yaml").is_file(), "the repair is kept")

    @staticmethod
    def count_messages(db):
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(db)) as con:
            return con.execute("SELECT COUNT(*) FROM messages").fetchone()[0]

    @staticmethod
    def crash_image(db, bag, rows):
        """``bag``/: the files a crash leaves while ``db`` has ``rows`` uncommitted messages."""
        import sqlite3

        con = sqlite3.connect(db, isolation_level=None)
        try:
            con.execute("PRAGMA cache_size=1")  # spill to the file, as a long recording does
            con.execute("BEGIN")
            topic = con.execute("SELECT MIN(id) FROM topics").fetchone()[0]
            for k in range(rows):
                con.execute("INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)", (topic, k, bytes(4096)))
            bag.mkdir()
            shutil.copy(db, bag / f"{bag.name}.db3")
            shutil.copy(f"{db}-journal", bag / f"{bag.name}.db3-journal")
        finally:
            con.execute("ROLLBACK")
            con.close()

    def test_a_crash_mid_recording_opens_what_was_committed(self):
        from zstudio.logs import open_log

        self.record()
        db = self.tmp / "d455_bag" / "d455_bag.db3"
        committed = self.count_messages(db)
        self.crash_image(db, self.tmp / "crashed", rows=200)
        log = open_log(self.tmp / "crashed")
        log.close()
        self.assertEqual(self.count_messages(self.tmp / "crashed" / "crashed.db3"), committed)
        self.assertIn(f"message_count: {committed}", (self.tmp / "crashed" / "metadata.yaml").read_text())

    def test_an_uncommitted_recording_is_left_untouched(self):
        """A recording held in one transaction (zstudio before it committed as it went): opening it
        would roll the whole recording back, so it is refused and its files are not touched."""
        from unittest import mock

        from zstudio import bagrepair
        from zstudio.logs import LogError, is_log_path, open_log

        import sqlite3
        from contextlib import closing

        self.record()
        db = self.tmp / "d455_bag" / "d455_bag.db3"
        with closing(sqlite3.connect(db, isolation_level=None)) as con:  # as before its first message
            con.execute("DELETE FROM messages")
            con.execute("DELETE FROM metadata")
            con.execute("VACUUM")
        bag = self.tmp / "unclosed"
        self.crash_image(db, bag, rows=300)
        before = {f.name: f.read_bytes() for f in bag.iterdir()}
        self.assertTrue(is_log_path(bag))
        with mock.patch.object(bagrepair, "_KEEP_SMALL", 0), self.assertRaisesRegex(LogError, "left untouched"):
            open_log(bag)
        self.assertEqual({f.name: f.read_bytes() for f in bag.iterdir()}, before)

    def test_bag_round_trips_through_open_log(self):
        from zstudio.logs import open_log
        from zstudio.logsession import camera_extrinsics

        summary = self.record()
        self.assertGreater(summary["duration_s"], 2.5)
        self.assertAlmostEqual(summary["imu_rate_hz"], 400.0, delta=5.0)
        sidecar = json.loads(Path(str(self.tmp / "d455_bag") + ".capture.json").read_text())
        self.assertEqual(sidecar["recorder"], "zstudio D455 (direct)")
        log = open_log(self.tmp / "d455_bag")
        try:
            self.assertEqual(log.kind, "ros2")
            (cam,) = log.cameras
            (imu,) = log.imus
            self.assertEqual(cam.name, "/camera/camera/color/image_rect")
            self.assertEqual(cam.intrinsics["d"], [0.0] * 5)
            self.assertEqual(imu.name, "/camera/camera/imu")
            self.assertAlmostEqual(1 / np.median(np.diff(imu.times)), 400.0, delta=1.0)
            R_IC, p_CinI = log.rig.transform(imu.frame, cam.frame)
            np.testing.assert_allclose(R_IC, EXTRINSIC_R.T, atol=1e-9)
            np.testing.assert_allclose(p_CinI, -EXTRINSIC_R.T @ EXTRINSIC_T, atol=1e-9)
            self.assertIsNotNone(camera_extrinsics(log, imu, cam))
            picture = cam.picture(len(cam) // 2)
            self.assertEqual(picture.kind, "rgb")
            self.assertEqual(picture.pixels.shape, (240, 320, 3))
        finally:
            log.close()

    def test_recordings_are_never_overwritten(self):
        self.record(seconds=4.0)
        log = live_log_from(stream_records())
        with self.assertRaises(FileExistsError):
            d455.BagRecorder(self.tmp / "d455_bag", log)

    def test_bag_converts_to_a_calibration_session(self):
        from zstudio.engine import find_executable
        from zstudio.logs import open_log
        from zstudio.stream import TRACK_BINARY, convert_to_session

        if not find_executable(TRACK_BINARY):
            self.skipTest(f"{TRACK_BINARY} is not built")
        self.record()
        log = open_log(self.tmp / "d455_bag")
        try:
            summary = convert_to_session(
                log, self.tmp / "session.bin", log.cameras, log.imus[0]
            )
        finally:
            log.close()
        self.assertTrue((self.tmp / "session.bin").is_file())
        self.assertTrue(summary)


class LiveVio(unittest.TestCase):
    def test_openvins_runs_on_the_live_stream(self):
        from zstudio.stream import VioRun, find_replay_binary
        from zstudio.vioconfig import generate, list_templates

        binary = find_replay_binary()
        if not binary:
            self.skipTest("ov_msckf_replay is not built")
        if "d455" not in list_templates():
            self.skipTest("d455 preset not installed")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        records = stream_records(seconds=8.0)
        bridge = FakeBridge(records, realtime=True)
        log = d455.LiveLog([(2, "RGB")], imu=True)
        connection = d455.BridgeConnection(bridge.port)
        run = None
        for record in connection.records():
            log.append(record)
            if run is None and log.ready:
                config, _notes = generate(
                    log, log.cameras, log.imus[0], tmp / "config", template="d455"
                )
                run = VioRun().start_live(
                    config, log, log.cameras, log.imus[0], binary=binary
                )
        connection.close()
        self.assertIsNotNone(run, "the live log never became ready")
        deadline = time.monotonic() + 5
        while run.running and time.monotonic() < deadline and len(run.frame_times[0]) < 100:
            time.sleep(0.05)
        run.stop()
        run.wait(5)
        streamed = len(run.frame_times[0])
        self.assertGreater(streamed, 100, "frames after readiness reach the estimator")
        self.assertEqual(run.error, "", run.error)
        records = run.poll()
        finished = [
            r.text for r in records if type(r).__name__ == "VioMessage" and r.text.startswith("finished:")
        ]
        self.assertTrue(finished, "the estimator ended its stream normally")
        # Frames must be *processed*, not only delivered. With -ffinite-math-only
        # the camera-IMU offset read as garbage and the camera buffer held every
        # frame until it overflowed: all of them "dropped by the ingest".
        import re

        match = re.search(r"(\d+) frames pushed, (\d+) updates, (\d+) dropped by the ingest", finished[0])
        pushed, updates, dropped = map(int, match.groups())
        self.assertGreater(updates, 0.9 * pushed, finished[0])
        self.assertLessEqual(dropped, 0.1 * pushed, finished[0])


class _InfraredSession:
    """A synthetic live IR session through the real protocol; ``on_ready(log)`` runs once the
    live log is ready, and its result is returned with the log."""

    def _ready_log(self, seconds, on_ready, streams=(0, 1)):
        bridge = FakeBridge(ir_records(seconds=seconds, streams=streams), realtime=on_ready is not None)
        log = d455.LiveLog([(s, ("Left IR", "Right IR")[s]) for s in streams], imu=True)
        connection = d455.BridgeConnection(bridge.port)
        result = None
        try:
            for record in connection.records():
                log.append(record)
                if on_ready is not None and result is None and log.ready:
                    result = on_ready(log)
        finally:
            connection.close()
        return log, result


class LiveInfraredPair(_InfraredSession, unittest.TestCase):
    """VIO and calibration on the D455's left + right IR pair (a USB 3 link)."""

    def test_the_ir_pair_becomes_ready_and_configures_stereo(self):
        from zstudio.vioconfig import generate, list_templates

        if "d455" not in list_templates():
            self.skipTest("d455 preset not installed")
        log, _ = self._ready_log(4.0, None)
        self.assertTrue(log.ready, "both IR cameras have intrinsics, extrinsics and frames")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        config, notes = generate(log, log.cameras, log.imus[0], tmp / "config", template="d455")
        from zstudio.params import ParamFile

        est = ParamFile.load(config)
        self.assertEqual(est.value("max_cameras"), 2, notes)
        self.assertIs(est.value("use_stereo"), True, notes)
        chain = ParamFile.load(Path(config).parent / "kalibr_imucam_chain.yaml")
        T0 = np.array(chain.value("cam0.T_imu_cam"), float)
        T1 = np.array(chain.value("cam1.T_imu_cam"), float)
        # p_I = T p_C: the right camera's origin sits 95 mm along the left camera's +x
        offset = np.linalg.inv(T0) @ T1[:, 3]
        np.testing.assert_allclose(offset[:3], [IR_BASELINE, 0.0, 0.0], atol=1e-6)

    def test_openvins_runs_on_the_live_ir_pair(self):
        from zstudio.stream import VioRun, find_replay_binary
        from zstudio.vioconfig import generate, list_templates

        binary = find_replay_binary()
        if not binary:
            self.skipTest("ov_msckf_replay is not built")
        if "d455" not in list_templates():
            self.skipTest("d455 preset not installed")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)

        def start(log):
            config, _ = generate(log, log.cameras, log.imus[0], tmp / "config", template="d455")
            return VioRun().start_live(config, log, log.cameras, log.imus[0], binary=binary)

        _, run = self._ready_log(8.0, start)
        self.assertIsNotNone(run, "the live IR pair never became ready")
        deadline = time.monotonic() + 5
        while run.running and time.monotonic() < deadline and len(run.frame_times[1]) < 100:
            time.sleep(0.05)
        run.stop()
        run.wait(5)
        self.assertEqual(run.error, "", run.error)
        self.assertGreater(min(len(run.frame_times[0]), len(run.frame_times[1])), 100, "both cameras reach the estimator")
        texts = [r.text for r in run.poll() if type(r).__name__ == "VioMessage"]
        # Stereo association is off in this estimator until its release (VioManagerOptions::
        # enforce_stereo_guard): the pair runs as two cameras, each instant's frames in one update.
        self.assertTrue(any(t.startswith("cameras: 2") for t in texts), texts[:6])
        finished = next((t for t in texts if t.startswith("finished:")), "")
        import re

        match = re.search(r"(\d+) frames pushed, (\d+) updates, (\d+) dropped by the ingest", finished)
        self.assertIsNotNone(match, texts[-6:])
        pushed, updates, dropped = map(int, match.groups())
        self.assertGreater(updates, 0.9 * pushed / 2, finished)
        self.assertLessEqual(dropped, 0.1 * pushed, finished)

    def test_live_calibration_takes_the_ir_pair(self):
        from zstudio.engine import find_executable, live_calibration_command
        from zstudio.stream import LiveCalibration

        engine = find_executable("ov_zcalibrate")
        if not engine:
            self.skipTest("ov_zcalibrate is not built")
        if "--stream" not in subprocess.run([engine], capture_output=True, text=True).stdout:
            self.skipTest("this ov_zcalibrate has no --stream mode")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)

        def start(log):
            program, args = live_calibration_command(
                engine, tmp / "live.bin", tmp / "live.yaml", tmp / "live.json", noise=d455.IMU_NOISE, stop_when_ready=False
            )
            return LiveCalibration().start([program] + args, log, log.cameras)

        _, run = self._ready_log(8.0, start)
        self.assertIsNotNone(run, "the live IR pair never became ready")
        run.finish()
        code = run.wait(120)
        output = "".join(run.poll_lines())
        statuses = [s for s in map(LiveCalibration.parse_status, output.splitlines()) if s]
        self.assertTrue(statuses, output[-2000:])
        self.assertEqual(code, 2, output[-2000:])  # synthetic data never reaches collection
        self.assertEqual(run.error, "", run.error)
        live = json.loads((tmp / "live.json").read_text())
        self.assertEqual(len(live["session"]["source"].get("cameras", [None, None])), 2, live["session"]["source"])


class LiveLeftInfrared(_InfraredSession, unittest.TestCase):
    """The left IR alone: a mono global-shutter camera (all a USB 2 link offers)."""

    def test_openvins_runs_on_the_left_ir_alone(self):
        from zstudio.params import ParamFile
        from zstudio.stream import VioRun, find_replay_binary
        from zstudio.vioconfig import generate, list_templates

        binary = find_replay_binary()
        if not binary:
            self.skipTest("ov_msckf_replay is not built")
        if "d455" not in list_templates():
            self.skipTest("d455 preset not installed")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        configs = []

        def start(log):
            config, _ = generate(log, log.cameras, log.imus[0], tmp / "config", template="d455")
            configs.append(config)
            return VioRun().start_live(config, log, log.cameras, log.imus[0], binary=binary)

        _, run = self._ready_log(8.0, start, streams=(0,))
        self.assertIsNotNone(run, "the left IR never became ready")
        est = ParamFile.load(configs[0])
        self.assertEqual(est.value("max_cameras"), 1)
        chain = ParamFile.load(Path(configs[0]).parent / "kalibr_imucam_chain.yaml")
        T = np.array(chain.value("cam0.T_imu_cam"), float)  # p_I = T p_C: the inverse of the bridge's IMU -> camera
        np.testing.assert_allclose(T[:3, :3], EXTRINSIC_R.T, atol=1e-9)
        np.testing.assert_allclose(T[:3, 3], -EXTRINSIC_R.T @ EXTRINSIC_T, atol=1e-9)
        deadline = time.monotonic() + 5
        while run.running and time.monotonic() < deadline and len(run.frame_times[0]) < 100:
            time.sleep(0.05)
        run.stop()
        run.wait(5)
        self.assertEqual(run.error, "", run.error)
        texts = [r.text for r in run.poll() if type(r).__name__ == "VioMessage"]
        self.assertTrue(any(t.startswith("cameras: 1") for t in texts), texts[:6])
        finished = next((t for t in texts if t.startswith("finished:")), "")
        import re

        match = re.search(r"(\d+) frames pushed, (\d+) updates, (\d+) dropped by the ingest", finished)
        self.assertIsNotNone(match, texts[-6:])
        pushed, updates, dropped = map(int, match.groups())
        self.assertGreater(pushed, 100, finished)
        self.assertGreater(updates, 0.9 * pushed, finished)
        self.assertLessEqual(dropped, 0.1 * pushed, finished)

    def test_live_calibration_takes_the_left_ir_alone(self):
        from zstudio.engine import find_executable, live_calibration_command
        from zstudio.stream import LiveCalibration

        engine = find_executable("ov_zcalibrate")
        if not engine:
            self.skipTest("ov_zcalibrate is not built")
        if "--stream" not in subprocess.run([engine], capture_output=True, text=True).stdout:
            self.skipTest("this ov_zcalibrate has no --stream mode")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)

        def start(log):
            program, args = live_calibration_command(
                engine, tmp / "live.bin", tmp / "live.yaml", tmp / "live.json", noise=d455.IMU_NOISE, stop_when_ready=False
            )
            return LiveCalibration().start([program] + args, log, log.cameras)

        _, run = self._ready_log(8.0, start, streams=(0,))
        self.assertIsNotNone(run, "the left IR never became ready")
        run.finish()
        code = run.wait(120)
        output = "".join(run.poll_lines())
        self.assertTrue([s for s in map(LiveCalibration.parse_status, output.splitlines()) if s], output[-2000:])
        self.assertEqual(code, 2, output[-2000:])  # synthetic data never reaches collection
        self.assertEqual(run.error, "", run.error)


class LiveCalibrationTest(unittest.TestCase):
    def test_status_lines_parse(self):
        from zstudio.stream import LiveCalibration

        status = LiveCalibration.parse_status(
            "[live] t=12.5 state=COLLECT retained=7 fusable=5 min_eig=3.200e-02 ready=1 prompt=rotate about roll\n"
        )
        self.assertEqual(status["state"], "COLLECT")
        self.assertEqual((status["retained"], status["fusable"]), (7, 5))
        self.assertTrue(status["ready"])
        self.assertEqual(status["prompt"], "rotate about roll")
        self.assertIsNone(LiveCalibration.parse_status("[session] -> COLLECT (bootstrap complete)"))

    def test_command_streams_seeds_and_weights(self):
        from zstudio.engine import live_calibration_command

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        binary = tmp / "ov_zcalibrate"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        _, args = live_calibration_command(
            str(binary), tmp / "s.bin", tmp / "c.yaml", tmp / "c.json",
            noise=d455.IMU_NOISE, seed=([0, 0, 0, 1], [0.03, 0.007, 0.016]),
        )
        self.assertEqual(args[:2], ["--stream", str(tmp / "s.bin")])
        self.assertIn("--stop-when-ready", args)
        self.assertIn("--temperature-unavailable", args)
        i = args.index("--noise")
        self.assertEqual([float(v) for v in args[i + 1 : i + 5]], list(d455.IMU_NOISE))
        i = args.index("--seed-pos")
        self.assertEqual([float(v) for v in args[i + 1 : i + 4]], [0.03, 0.007, 0.016])
        (tmp / "c.yaml").write_text("")
        with self.assertRaises(ValueError):
            live_calibration_command(str(binary), tmp / "s.bin", tmp / "c.yaml", tmp / "c.json")

    def test_live_session_matches_a_replay_of_its_record(self):
        from zstudio.engine import find_executable, live_calibration_command
        from zstudio.stream import LiveCalibration

        engine = find_executable("ov_zcalibrate")
        if not engine:
            self.skipTest("ov_zcalibrate is not built")
        if "--stream" not in subprocess.run([engine], capture_output=True, text=True).stdout:
            self.skipTest("this ov_zcalibrate has no --stream mode")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        log = d455.LiveLog([(2, "RGB")], imu=True)
        bridge = FakeBridge(stream_records(seconds=8.0))
        connection = d455.BridgeConnection(bridge.port)
        run, statuses = None, []
        for record in connection.records():
            log.append(record)
            if run is None and log.ready:
                program, args = live_calibration_command(
                    engine, tmp / "live.bin", tmp / "live.yaml", tmp / "live.json",
                    noise=d455.IMU_NOISE, stop_when_ready=False,
                )
                run = LiveCalibration().start([program] + args, log, log.cameras)
        connection.close()
        self.assertIsNotNone(run, "the live log never became ready")
        time.sleep(1.0)
        run.finish()
        code = run.wait(120)
        output = "".join(run.poll_lines())
        statuses = [s for s in map(LiveCalibration.parse_status, output.splitlines()) if s]
        self.assertTrue(statuses, output[-2000:])
        self.assertEqual(statuses[0]["state"], "SETTLE")
        self.assertIn("BOOTSTRAP", {s["state"] for s in statuses}, "a still start captures the bias")
        self.assertEqual(code, 2, output[-2000:])  # synthetic data never reaches collection
        live = json.loads((tmp / "live.json").read_text())
        self.assertEqual(live["session"]["source"]["kind"], "stream")
        self.assertTrue((tmp / "live.bin").is_file(), "the live session is recorded")
        replay = subprocess.run(
            [engine, "--replay", str(tmp / "live.bin"), "--out", str(tmp / "r.yaml"),
             "--report-json", str(tmp / "r.json"), "--temperature-unavailable"],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(replay.returncode, code, replay.stdout[-2000:])
        again = json.loads((tmp / "r.json").read_text())
        self.assertEqual(again["verdict"], live["verdict"])
        self.assertEqual(again["collection"], live["collection"])


class SourceRobustness(unittest.TestCase):
    def test_malformed_stream_reconnects_instead_of_ending_the_source(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtCore import QCoreApplication
        from zstudio.sources import RosSource, SourceSettings

        app = QCoreApplication.instance() or QCoreApplication([])
        bad = [stream_records(seconds=0.2)[0], b"XXXX" + bytes(20)]
        bridge = FakeBridge(bad)
        profile = json.loads((HERE.parent / "config" / "d455_direct.json").read_text())
        source = RosSource(SourceSettings(**{**profile, "bridge_port": bridge.port}))
        problems = []
        source.problem.connect(problems.append)
        source.start()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any("stream error" in p for p in problems):
            app.processEvents()
            time.sleep(0.02)
        self.assertTrue(source.isRunning(), "the source keeps trying to reconnect")
        source.requestInterruption()
        self.assertTrue(source.wait(5000))
        self.assertTrue(any("stream error" in p for p in problems), problems)


class DialogTest(unittest.TestCase):
    """Connect sensors: the D455 page keeps cameras, IMU and brightness choices."""

    def test_saved_d455_setup_round_trips(self):
        from zstudio.dialogs import SourceDialog
        from zstudio.sources import D455_DIRECT, SourceSettings

        qt_app()
        saved = SourceSettings(
            transport=D455_DIRECT,
            camera_name="Left IR",
            image_topic="d455://infra1",
            info_topic="d455://infra1",
            imu_topic=d455.IMU_TOPIC,
            extra_cameras=[
                {"camera_name": "Right IR", "image_topic": "d455://infra2", "info_topic": "d455://infra2"}
            ],
            d455_gyro_hz=200,
            d455_accel_hz=100,
            d455_imu_method="copy",
            d455_exposure="fixed",
            d455_exposure_ms=8.0,
            d455_gain=40,
        )
        dialog = SourceDialog(saved)
        self.addCleanup(dispose, dialog)
        self.assertFalse(dialog.d455_rgb.isChecked())
        self.assertEqual(dialog.d455_ir.value(), "pair")
        settings = dialog.settings()
        self.assertEqual([c["image_topic"] for c in settings.camera_sources()], ["d455://infra1", "d455://infra2"])
        self.assertEqual(
            settings.d455_bridge_args(),
            ["--gyro-fps", "200", "--accel-fps", "100", "--imu-method", "copy", "--ir", "--no-color",
             "--exposure-ms", "8", "--fixed-exposure", "--gain", "40"],
        )
        # A detour through ROS keeps the D455 choices; ROS edits stay on the ROS page.
        dialog.kind.set_value("ROS 2", emit=True)
        dialog.fields["image_topic"].setCurrentText("/camera/image_raw")
        ros = dialog.settings()
        self.assertEqual((ros.transport, ros.image_topic), ("ROS 2", "/camera/image_raw"))
        self.assertEqual(ros.d455_imu_method, "copy")
        dialog.kind.set_value(D455_DIRECT, emit=True)
        topics = [c["image_topic"] for c in dialog.settings().camera_sources()]
        self.assertEqual(topics, ["d455://infra1", "d455://infra2"])

    def test_d455_defaults_choices_and_validation(self):
        from zstudio.dialogs import SourceDialog
        from zstudio.sources import D455_DIRECT, SourceSettings

        qt_app()
        dialog = SourceDialog(SourceSettings(transport=D455_DIRECT))  # ROS topics: RGB by default
        self.addCleanup(dispose, dialog)
        settings = dialog.settings()
        self.assertEqual(settings.image_topic, "d455://color")
        self.assertEqual(
            settings.d455_bridge_args(),
            ["--gyro-fps", "400", "--accel-fps", "200", "--imu-method", "interpolate",
             "--exposure-ms", "10", "--max-exposure-ms", "20"],
        )
        self.assertIn("400 IMU samples", dialog.d455_imu_rate.hint.text())
        dialog.d455_method.set_value("copy", emit=True)
        self.assertIn("600", dialog.d455_imu_rate.hint.text())
        dialog.d455_exposure.set_value("camera", emit=True)
        self.assertTrue(dialog.d455_exposure_field.isHidden())
        self.assertEqual(dialog.settings().d455_bridge_args()[-1], "--auto-exposure")
        dialog.d455_rgb.setChecked(False)
        with self.assertRaises(ValueError):
            dialog.settings()  # no camera chosen

    def test_the_left_infrared_camera_alone(self):
        """Over USB 2 the D455 has no right IR: the left one streams alone (--left-ir)."""
        from zstudio.dialogs import SourceDialog
        from zstudio.sources import D455_DIRECT, SourceSettings

        qt_app()
        dialog = SourceDialog(SourceSettings(transport=D455_DIRECT), device={"name": "Intel RealSense D455", "usb": "2.1"})
        self.addCleanup(dispose, dialog)
        self.assertIn("USB 2.1", dialog.d455_ir.cards[2].description.text(), "the pair names the link")
        dialog.d455_rgb.setChecked(False)
        dialog.d455_ir.set_value("left", emit=True)
        settings = dialog.settings()
        self.assertEqual([c["image_topic"] for c in settings.camera_sources()], ["d455://infra1"])
        self.assertEqual(settings.camera_name, "Left IR")
        args = settings.d455_bridge_args()
        self.assertIn("--left-ir", args)
        self.assertNotIn("--ir", args)
        self.assertIn("--no-color", args)
        again = SourceDialog(settings)  # the choice comes back
        self.addCleanup(dispose, again)
        self.assertEqual(again.d455_ir.value(), "left")


class ConfigBridge:
    """A bridge that takes settings: says hello, records zstudio's CONFIG, answers."""

    def __init__(self, hello, reply=None, wait=3.0):
        self.hello, self.reply, self.wait = hello, reply, wait
        self.received = []
        self.done = threading.Event()
        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    @staticmethod
    def _recv(sock, size):
        data = b""
        while len(data) < size:
            chunk = sock.recv(size - len(data))
            if not chunk:
                raise OSError("closed")
            data += chunk
        return data

    def _serve(self):
        client, _ = self.server.accept()
        client.settimeout(self.wait)
        try:
            client.sendall(message(d455.HELLO, 0, 0, 0.0, json.dumps(self.hello).encode()))
            magic, kind, _stream, _flags, length, _, _stamp = d455.HEADER.unpack(
                self._recv(client, d455.HEADER.size)
            )
            payload = self._recv(client, length).decode() if length else ""
            self.received.append((magic, kind, payload))
            if self.reply is not None:
                client.sendall(message(d455.HELLO, 0, 0, 0.0, json.dumps(self.reply).encode()))
            time.sleep(0.5)
        except OSError:
            pass
        finally:
            self.done.set()
            client.close()
            self.server.close()


class BridgeSettings(unittest.TestCase):
    """zstudio sends its camera/IMU settings to the bridge each time it connects."""

    def _run_source(self, bridge, settings):
        from PyQt5.QtCore import QCoreApplication
        from zstudio.sources import RosSource

        app = QCoreApplication.instance() or QCoreApplication([])
        source = RosSource(settings)
        problems = []
        source.problem.connect(problems.append)
        source.start()
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline and not bridge.done.is_set():
            app.processEvents()
            time.sleep(0.02)
        for _ in range(20):
            app.processEvents()
            time.sleep(0.01)
        source.requestInterruption()
        self.assertTrue(source.wait(5000))
        app.processEvents()
        return problems

    def _settings(self, port, **overrides):
        from zstudio.sources import SourceSettings

        profile = json.loads((HERE.parent / "config" / "d455_direct.json").read_text())
        return SourceSettings(**{**profile, "bridge_port": port, **overrides})

    def test_bridge_args_cover_every_mode(self):
        from zstudio.sources import SourceSettings

        settings = self._settings(1, d455_exposure="auto-gain", d455_max_exposure_ms=25.0)
        self.assertEqual(settings.d455_bridge_args()[-2:], ["--max-exposure-ms", "25"])
        with self.assertRaises(ValueError):
            self._settings(1, d455_imu_method="none").d455_bridge_args()
        with self.assertRaises(ValueError):
            self._settings(1, d455_exposure_ms=40.0).d455_bridge_args()
        with self.assertRaises(ValueError):
            self._settings(1, d455_max_exposure_ms=5.0).d455_bridge_args()  # below the exposure
        self.assertEqual(SourceSettings().d455_imu_method, "interpolate")

    def test_settings_reach_the_bridge_on_connect(self):
        bridge = ConfigBridge(
            {"name": "Intel RealSense D455", "config": True, "imu": True, "imu_hz": 400},
            reply={"name": "Intel RealSense D455", "config": True, "imu": True, "imu_hz": 400,
                   "config_error": "the gyro runs at 100 Hz here"},
        )
        settings = self._settings(bridge.port, d455_gyro_hz=200, d455_imu_method="copy")
        problems = self._run_source(bridge, settings)
        self.assertEqual(len(bridge.received), 1, "one CONFIG per connection")
        magic, kind, payload = bridge.received[0]
        self.assertEqual((magic, kind), (d455.MAGIC, d455.CONFIG))
        self.assertEqual(payload, " ".join(settings.d455_bridge_args()))
        self.assertTrue(any("kept its previous settings" in p for p in problems), problems)

    def test_host_arrival_stamps_and_repeated_errors_are_reported_once(self):
        hello = {"name": "Intel RealSense D455", "config": True, "imu": True, "imu_hz": 400,
                 "stamps": "exposure center (per-frame exposure); HOST ARRIVAL TIME (no camera timestamps)",
                 "config_error": "the gyro runs at 100 Hz here"}
        bridge = ConfigBridge(hello, reply=hello)  # the same HELLO twice, as on a re-send
        problems = self._run_source(bridge, self._settings(bridge.port))
        self.assertEqual(sum("host arrival times" in p for p in problems), 1, problems)
        self.assertEqual(sum("kept its previous settings" in p for p in problems), 1, problems)

    def test_a_camera_the_bridge_could_not_open_is_named(self):
        """librealsense on a Mac may offer no right IR; the bridge skips it and zstudio says so."""
        rgb_only = {"name": "Intel RealSense D455", "config": True, "imu": True, "imu_hz": 400, "streams": [{"stream": 2}]}
        left_only = {**rgb_only, "streams": [{"stream": 0}]}
        bridge = ConfigBridge(rgb_only, reply=left_only)
        settings = self._settings(
            bridge.port, camera_name="Left IR", image_topic="d455://infra1", info_topic="d455://infra1",
            extra_cameras=[{"camera_name": "Right IR", "image_topic": "d455://infra2", "info_topic": "d455://infra2"}],
        )
        problems = self._run_source(bridge, settings)
        named = [p for p in problems if "offers no" in p]
        self.assertEqual(len(named), 1, problems)  # not for the hello before the settings applied
        self.assertIn("Right IR", named[0])
        self.assertNotIn("Left IR", named[0])

    def test_a_usb2_link_is_explained(self):
        """At 480 Mb/s the D455 offers no right IR: zstudio names the link, once."""
        hello = {"name": "Intel RealSense D455", "config": True, "imu": True, "imu_hz": 400, "usb": "2.1",
                 "streams": [{"stream": 2}]}
        bridge = ConfigBridge(hello, reply={**hello, "streams": [{"stream": 0}]})
        settings = self._settings(
            bridge.port, camera_name="Left IR", image_topic="d455://infra1", info_topic="d455://infra1",
            extra_cameras=[{"camera_name": "Right IR", "image_topic": "d455://infra2", "info_topic": "d455://infra2"}],
        )
        problems = self._run_source(bridge, settings)
        self.assertEqual(sum("USB 2.1 link" in p for p in problems), 1, problems)
        named = [p for p in problems if "offers no Right IR" in p]
        self.assertTrue(named and "USB 3" in named[0], problems)

    def test_a_bridge_without_settings_support_is_explained(self):
        bridge = ConfigBridge({"name": "Intel RealSense D455", "imu": True, "imu_hz": 400}, wait=1.0)
        problems = self._run_source(bridge, self._settings(bridge.port))
        self.assertEqual(bridge.received, [], "nothing is sent to a bridge that cannot take it")
        self.assertTrue(any("cannot take settings" in p for p in problems), problems)


class WindowIntegration(unittest.TestCase):
    """Connect -> live VIO page -> record a bag -> the bag opens for calibration."""

    def test_connect_offer_live_vio_record_and_open(self):
        try:
            d455._bag_api()
        except RuntimeError:
            self.skipTest("rosbags is not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtCore import QSettings
        from PyQt5.QtWidgets import QApplication
        import zstudio.window as window_module
        from zstudio.sources import SourceSettings

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        prefs = str(tmp / "prefs.ini")  # never touch the user's real preferences
        original = window_module.QSettings
        window_module.QSettings = lambda *args: original(prefs, QSettings.IniFormat)
        self.addCleanup(setattr, window_module, "QSettings", original)
        app = qt_app()

        def wait(condition, seconds):
            deadline = time.monotonic() + seconds
            while not condition() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            return condition()

        bridge = FakeBridge(stream_records(seconds=9.0), realtime=True)
        profile = json.loads((HERE.parent / "config" / "d455_direct.json").read_text())
        settings = SourceSettings(**{**profile, "bridge_port": bridge.port})
        window = window_module.StudioWindow()

        def teardown():
            from PyQt5 import sip

            if not sip.isdeleted(window):
                window._disconnect_source()  # joins the source thread
                window.close()
                dispose(window)

        self.addCleanup(teardown)
        window.start_source(settings)
        self.assertTrue(wait(lambda: window.live_log is not None, 8), "live log offered")
        self.assertIs(window.vio_page.log, window.live_log)
        self.assertTrue(window.vio_page.is_live)
        self.assertEqual(window.vio_page.run_button.text(), "Run VIO live")
        self.assertTrue(window.vio_page.run_button.isEnabled())
        self.assertTrue(window._can_record())
        bag = tmp / "d455_bag"
        window.start_bag_recording(bag)
        self.assertTrue(window.capture_active)
        wait(lambda: False, 1.5)
        window.stop_capture()
        self.assertFalse(window.capture_active)
        sidecar = json.loads(Path(str(bag) + ".capture.json").read_text())
        self.assertNotIn("failed", sidecar)  # written from the GUI thread, drained elsewhere
        self.assertGreater(sidecar["messages"]["/camera/camera/imu"], 300)
        self.assertTrue(
            wait(lambda: window.log_source is not None, 15), "the recording opens as a log"
        )
        self.assertEqual(window.log_source.path.resolve(), bag.resolve())
        window._disconnect_source()
        self.assertIsNone(window.live_log)


class LiveVioPage(unittest.TestCase):
    """Run VIO live from the page: playhead, 3D path and tracks follow the newest estimate.

    A live source's session is not a log, so the window never moves the VIO page's
    playhead; the page must. When it did not, the path stayed at the first estimate
    (only the faint "future" line showed) and tracks were looked up at a stale frame.
    """

    def test_page_follows_the_live_estimate(self):
        from zstudio.stream import find_replay_binary
        from zstudio.vioconfig import list_templates

        if not find_replay_binary():
            self.skipTest("ov_msckf_replay is not built")
        if "d455" not in list_templates():
            self.skipTest("d455 preset not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtCore import QSettings
        import zstudio.window as window_module
        from zstudio.sources import SourceSettings

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        prefs = str(tmp / "prefs.ini")  # never touch the user's real preferences
        original = window_module.QSettings
        window_module.QSettings = lambda *args: original(prefs, QSettings.IniFormat)
        self.addCleanup(setattr, window_module, "QSettings", original)
        app = qt_app()

        def wait(condition, seconds):
            deadline = time.monotonic() + seconds
            while not condition() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            return condition()

        bridge = FakeBridge(stream_records(seconds=12.0), realtime=True)
        profile = json.loads((HERE.parent / "config" / "d455_direct.json").read_text())
        settings = SourceSettings(**{**profile, "bridge_port": bridge.port})
        window = window_module.StudioWindow()

        def teardown():
            from PyQt5 import sip

            if not sip.isdeleted(window):
                window.vio_page.shutdown()
                window._disconnect_source()  # joins the source thread
                window.close()
                dispose(window)

        self.addCleanup(teardown)
        window.start_source(settings)
        self.assertTrue(wait(lambda: window.live_log is not None, 8), "live log offered")
        page = window.vio_page
        runs = []

        def run_dir():  # keep test runs out of ~/ov_zcalib_sessions
            path = tmp / f"run{len(runs)}"
            path.mkdir()
            runs.append(path)
            return path

        page._new_run_dir = run_dir
        page.start()
        self.assertIsNotNone(page.run, page.notes.text())
        self.assertTrue(page.run.live)
        self.assertTrue(
            wait(lambda: len(page.results.t) > 30 and bool(page.results.track_times), 10),
            "estimates and tracks arrive",
        )
        wait(lambda: False, 0.3)  # a few more polls
        newest = page.results.t[-1]
        self.assertAlmostEqual(page.range.playhead, newest, delta=0.25, msg="the playhead follows the estimate")
        self.assertGreaterEqual(
            page.view.index, len(page.view.positions) - 8, "the 3D path is drawn up to the newest estimate"
        )
        frame = page.camera_view.frame
        self.assertIsNotNone(frame, "the track view shows a frame")
        self.assertGreater(len(frame.points), 0, "the track view shows the features the filter tracked")
        # Seeking leaves live follow and moves the page itself (no window timeline).
        target = page.results.t[len(page.results.t) // 2]
        page._user_seek(target)
        self.assertFalse(page.live_check.isChecked())
        self.assertAlmostEqual(page.range.playhead, target, delta=1e-6)
        page.stop()
        self.assertTrue(wait(lambda: page.run is None, 10), "the run ends")
        # The run keeps what the estimator saw and said, so it can be repeated offline.
        folder = runs[0]
        recorded = folder / "input.ovss"
        self.assertTrue(recorded.is_file() and recorded.stat().st_size > 100000, "the live input is kept")
        self.assertIn("[vio]", (folder / "estimator.log").read_text())
        import io
        from zstudio.stream import VioState, read_results

        with recorded.open("rb") as stream:
            replay = subprocess.run(
                [find_replay_binary(), str(page.config_path), "--time-offset", "1.0"],
                stdin=stream, capture_output=True, timeout=120,
            )
        self.assertEqual(replay.returncode, 0, replay.stderr[-2000:])
        states = [r for r in read_results(io.BytesIO(replay.stdout)) if isinstance(r, VioState)]
        self.assertEqual(len(states), len(page.results.t), "the replay processes exactly the frames the live run did")
        np.testing.assert_allclose([r.t for r in states], page.results.t, atol=1e-6)

    def test_only_the_newest_live_inputs_are_kept(self):
        from zstudio.vio_page import KEEP_INPUT_RUNS, VioPage

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for i in range(KEEP_INPUT_RUNS + 2):
            folder = tmp / f"run{i}"
            folder.mkdir()
            (folder / "input.ovss").write_bytes(b"x")
            (folder / "trajectory_tum.txt").write_text("#\n")
            os.utime(folder / "input.ovss", (1000 + i, 1000 + i))
        VioPage._prune_inputs(tmp)
        kept = sorted(p.parent.name for p in tmp.glob("*/input.ovss"))
        self.assertEqual(kept, [f"run{i}" for i in range(2, KEEP_INPUT_RUNS + 2)])
        self.assertEqual(len(list(tmp.glob("*/trajectory_tum.txt"))), KEEP_INPUT_RUNS + 2, "only inputs are pruned")

    def test_a_failing_copy_never_stops_the_estimator_input(self):
        import io
        from zstudio.stream import _InputCopy

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        pipe = io.BytesIO()
        copy = _InputCopy(pipe, tmp / "input.ovss")
        copy.write(b"abc")

        class Full:
            def write(self, data):
                raise OSError(28, "No space left on device")

            def flush(self):
                pass

            def close(self):
                pass

        copy.copy.flush()
        copy.copy.close()
        copy.copy = Full()
        copy.write(b"def")
        copy.flush()
        self.assertEqual(pipe.getvalue(), b"abcdef", "the estimator still gets everything")
        self.assertIn("No space", copy.failed)
        self.assertIsNone(copy.copy)
        self.assertEqual((tmp / "input.ovss").read_bytes(), b"abc", "the copy keeps what it holds")


class LiveCalibrationWindow(unittest.TestCase):
    """Calibrate page: Live D455 source -> guidance -> Finish & solve -> report."""

    def test_calibrate_live_from_the_page(self):
        from zstudio.engine import find_executable

        engine = find_executable("ov_zcalibrate")
        if not engine or "--stream" not in subprocess.run([engine], capture_output=True, text=True).stdout:
            self.skipTest("ov_zcalibrate with --stream is not built")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtCore import QSettings
        from PyQt5.QtWidgets import QApplication
        import zstudio.window as window_module
        from zstudio.sources import SourceSettings

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        original = window_module.QSettings
        window_module.QSettings = lambda *args: original(str(tmp / "prefs.ini"), QSettings.IniFormat)
        self.addCleanup(setattr, window_module, "QSettings", original)
        app = qt_app()

        def wait(condition, seconds):
            deadline = time.monotonic() + seconds
            while not condition() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            return condition()

        bridge = FakeBridge(stream_records(seconds=12.0), realtime=True)
        profile = json.loads((HERE.parent / "config" / "d455_direct.json").read_text())
        window = window_module.StudioWindow()

        def teardown():
            from PyQt5 import sip

            if not sip.isdeleted(window):
                if window.live_calibration is not None:
                    window.live_calibration.cancel()
                    window.live_calibration.wait(10)
                window._disconnect_source()
                window.close()
                dispose(window)

        self.addCleanup(teardown)
        window.start_source(SourceSettings(**{**profile, "bridge_port": bridge.port}))
        self.assertTrue(wait(lambda: window.live_log is not None, 8), "live log offered")
        page = window.calibration_page
        self.assertTrue(any(b.value == "live" and b.isEnabled() for b in page.source.buttons))
        page.source.set_value("live", emit=True)
        page.output_dir.setText(str(tmp))
        page.live_stop_ready.setChecked(False)
        window.start_calibration()
        self.assertIsNotNone(window.live_calibration, "a live session started")
        self.assertTrue(page.finish_button.isVisible() or not window.isVisible())
        self.assertTrue(wait(lambda: page.guidance.text() != "" and window.stage in ("SETTLE", "BOOTSTRAP"), 10))
        wait(lambda: window.stage == "BOOTSTRAP", 6)
        window.finish_live_calibration()
        self.assertTrue(wait(lambda: not window.job_active, 120), "the session solved or stopped")
        self.assertIsNotNone(window.report, "the report is shown")
        self.assertTrue(Path(window.pending_report).is_file())
        self.assertTrue(list(tmp.glob("d455_live_*.bin")), "the live session was recorded")
        from zstudio import calibprofile

        profiles = list(tmp.glob("calibration_*.ov_zcalib.yaml"))
        self.assertEqual(len(profiles), 1, "the calibrator profile is written beside the results")
        written, notes = calibprofile.load(profiles[0])
        self.assertEqual((written["profile"], notes), ("library", []))
        self.assertIn("--config", page.console.toPlainText())
        self.assertFalse(page.preset_button.isVisible(), "only a finished calibration offers a preset")


class Rectifier(unittest.TestCase):
    def test_matches_opencv_initundistortrectifymap(self):
        tool = os.environ.get("ZSTUDIO_RECTIFY_TOOL", "")
        if not tool or not os.access(tool, os.X_OK):
            self.skipTest("set ZSTUDIO_RECTIFY_TOOL (built by the zstudio CMake tests)")
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV Python bindings are not installed")
        w, h = 640, 480
        D = (-0.0553, 0.0661, -0.0006, 0.0009, -0.0213)
        rng = np.random.default_rng(1)
        yy, xx = np.mgrid[0:h, 0:w]
        image = np.dstack(
            [(xx * 7 + yy * 3) % 256, np.sin(xx / 9.0) * 120 + 128, rng.integers(0, 256, (h, w))]
        ).astype(np.uint8)
        done = subprocess.run(
            [tool, str(w), str(h), "3", *map(str, K + D)],
            input=image.tobytes(),
            capture_output=True,
            check=True,
        )
        ours = np.frombuffer(done.stdout, np.uint8).reshape(h, w, 3).astype(int)
        k = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])
        maps = cv2.initUndistortRectifyMap(k, np.array(D), np.eye(3), k, (w, h), cv2.CV_32FC1)
        reference = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR).astype(int)
        self.assertLessEqual(int(np.abs(ours - reference).max()), 1)


if __name__ == "__main__":
    unittest.main()
