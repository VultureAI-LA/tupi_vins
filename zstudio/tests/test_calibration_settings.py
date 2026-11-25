"""Calibrator profiles (ov_zcalib.yaml) from the Calibrate page."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from zstudio import calibprofile

from test_d455_direct import dispose, live_log_from, qt_app, stream_records


def engine_with_config():
    from zstudio.engine import find_executable

    engine = find_executable("ov_zcalibrate")
    if not engine:
        return None
    usage = subprocess.run([engine], capture_output=True, text=True).stdout
    return engine if "--config" in usage else None


class Profiles(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_round_trip_keeps_every_named_value(self):
        profile = {
            "profile": "bench",
            "estimate_cam_intrinsics": 2,
            "estimate_imu_intrinsics": True,
            "estimate_tg": False,
            "seed_extrinsic_rotation": True,
            "seed_tg": False,
            "gyroscope_noise_density": 1.0272083e-3,
            "accelerometer_random_walk": 4.1327852e-3,
            "camera_pixel_sigma": 0.8,
            "camera_pixel_sigma_by_name": {"tracking_front": 1.5},
            "gravity_mag": 9.80665,
            "collect_budget_s": 40.0,
            "solve_budget_s": 0.0,
            "num_threads": 4,
            "tg_max_sigma": 2e-4,
        }
        path = calibprofile.save(profile, self.tmp / "ov_zcalib.yaml", note="test")
        text = path.read_text()
        self.assertTrue(text.startswith("%YAML:1.0\n---\n"))
        for line in text.splitlines():
            if not line.startswith("#") and ":" in line:
                self.assertNotIn("#", line, "never a trailing comment (OpenCV reads its colons)")
        loaded, notes = calibprofile.load(path)
        self.assertEqual(notes, [])
        self.assertEqual(loaded, profile)

    def test_problems_name_what_the_engine_would_refuse(self):
        for bad in (
            {"profile": "voxl"},
            {"gravity_mag": 5.0},
            {"verify_min_improve": 2.0},
            {"estimate_cam_intrinsics": 3},
            {"num_threads": 2.5},
            {"collect_budget_s": 0.0},
            {"seed_tg": 1},
            {"camera_pixel_sigma": float("nan")},
            {"unknown_key": 1},
        ):
            self.assertTrue(calibprofile.problems(bad), bad)
            with self.assertRaises(ValueError):
                calibprofile.render(bad)
        self.assertEqual(calibprofile.problems({"gravity_mag": 0.0, "solve_budget_s": 0.0}), [])

    def test_a_device_file_loads_and_reports_what_it_skipped(self):
        path = self.tmp / "device.yaml"
        path.write_text(
            "%YAML:1.0\n---\nprofile: flight\nestimate_tg: 0\nseed_imu_intrinsics: true\n"
            "num_threads: 4\ncollect_min_eig: 5\nnot_a_setting: 3\ngravity_mag: 4\n"
        )
        profile, notes = calibprofile.load(path)
        self.assertEqual(profile["profile"], "flight")
        self.assertIs(profile["estimate_tg"], False)
        self.assertEqual(profile["num_threads"], 4)
        self.assertEqual(profile["collect_min_eig"], 5.0)
        self.assertNotIn("not_a_setting", profile)
        self.assertNotIn("gravity_mag", profile)
        self.assertEqual(len(notes), 2, notes)

    def test_the_engine_reads_what_zstudio_writes(self):
        engine = engine_with_config()
        if engine is None:
            self.skipTest("ov_zcalibrate with --config is not built")
        profile = {
            "profile": "library",
            "estimate_cam_intrinsics": 2,
            "estimate_imu_intrinsics": False,
            "estimate_tg": False,
            "seed_imu_intrinsics": False,
            "gyroscope_noise_density": 1.0272083e-3,
            "camera_pixel_sigma": 0.9,
            "gravity_mag": 9.80665,
            "collect_budget_s": 30.0,
            "track_rate_hz": 15.0,
            "tg_max_sigma": 2e-4,
            "num_threads": 2,
        }
        config = calibprofile.save(profile, self.tmp / "p.yaml")
        run = subprocess.run(
            [engine, "--stream", str(self.tmp / "s.bin"), "--config", str(config), "--out", str(self.tmp / "o.yaml"),
             "--report-json", str(self.tmp / "o.json"), "--temperature-unavailable"],
            input=b"", capture_output=True, timeout=60,
        )
        output = run.stdout.decode(errors="replace") + run.stderr.decode(errors="replace")
        self.assertNotIn("invalid --config", output)
        self.assertIn("profile 'library' from", output)
        self.assertIn("EARN   imu_intr=0 cam_mode=2 tg=0", output)
        # A seeded axis the live stream cannot supply is refused, never silently blind.
        seeded = calibprofile.save({**profile, "seed_extrinsic_rotation": True}, self.tmp / "q.yaml")
        run = subprocess.run(
            [engine, "--stream", str(self.tmp / "t.bin"), "--config", str(seeded), "--out", str(self.tmp / "t.yaml")],
            input=b"", capture_output=True, timeout=60,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(b"seed_extrinsic_rotation needs --seed-rot", run.stdout)

    def test_a_live_session_with_a_profile_replays_identically(self):
        engine = engine_with_config()
        if engine is None:
            self.skipTest("ov_zcalibrate with --config is not built")
        from zstudio import d455_direct as d455
        from zstudio.engine import live_calibration_command
        from zstudio.stream import LiveCalibration
        from test_d455_direct import FakeBridge

        config = calibprofile.save(
            {"profile": "library", "estimate_tg": False, "collect_budget_s": 30.0,
             **dict(zip(calibprofile.NOISE_KEYS, d455.IMU_NOISE))},
            self.tmp / "p.yaml",
        )
        log = d455.LiveLog([(2, "RGB")], imu=True)
        bridge = FakeBridge(stream_records(seconds=8.0))
        connection = d455.BridgeConnection(bridge.port)
        run = None
        for record in connection.records():
            log.append(record)
            if run is None and log.ready:
                program, args = live_calibration_command(
                    engine, self.tmp / "live.bin", self.tmp / "live.yaml", self.tmp / "live.json",
                    stop_when_ready=False, config=config,
                )
                self.assertIn("--config", args)
                self.assertNotIn("--noise", args)
                run = LiveCalibration().start([program] + args, log, log.cameras)
        connection.close()
        self.assertIsNotNone(run, "the live log never became ready")
        run.finish()
        code = run.wait(120)
        live = json.loads((self.tmp / "live.json").read_text())
        replay = subprocess.run(
            [engine, "--replay", str(self.tmp / "live.bin"), "--config", str(config), "--out", str(self.tmp / "r.yaml"),
             "--report-json", str(self.tmp / "r.json"), "--temperature-unavailable"],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(replay.returncode, code, replay.stdout[-2000:])
        again = json.loads((self.tmp / "r.json").read_text())
        self.assertEqual(again["verdict"], live["verdict"])
        self.assertEqual(again["collection"], live["collection"])


class EngineCommands(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.binary = self.tmp / "ov_zcalibrate"
        self.binary.write_text("#!/bin/sh\n")
        self.binary.chmod(0o755)

    def test_a_profile_replaces_the_separate_flags(self):
        from zstudio.engine import calibration_command, live_calibration_command

        source = self.tmp / "s.bin"
        source.touch()
        _, args = calibration_command(
            str(self.binary), source, self.tmp / "o.yaml", self.tmp / "o.json", profile="voxl",
            config=self.tmp / "p.yaml", seed=([0, 0, 0, 1], None),
        )
        self.assertIn("--config", args)
        for flag in ("--cam-mode", "--solve-budget-s", "--threads", "--profile", "--seed-pos"):
            self.assertNotIn(flag, args)
        i = args.index("--seed-rot")
        self.assertEqual([float(v) for v in args[i + 1 : i + 5]], [0, 0, 0, 1])
        _, args = live_calibration_command(
            str(self.binary), self.tmp / "l.bin", self.tmp / "l.yaml", self.tmp / "l.json",
            noise=(1, 2, 3, 4), config=self.tmp / "p.yaml", seed=(None, [0.03, 0.0, 0.01]),
        )
        self.assertIn("--config", args)
        for flag in ("--cam-mode", "--noise", "--seed-rot"):
            self.assertNotIn(flag, args)
        self.assertIn("--seed-pos", args)
        # Without a profile the historical flags remain.
        _, args = calibration_command(str(self.binary), source, self.tmp / "p.yaml", self.tmp / "p.json")
        self.assertIn("--cam-mode", args)


class CalibrationPageProfile(unittest.TestCase):
    def setUp(self):
        qt_app()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def page(self):
        from PyQt5.QtCore import QSettings
        from zstudio.calibration_page import CalibrationPage

        page = CalibrationPage(QSettings(str(self.tmp / "prefs.ini"), QSettings.IniFormat))
        self.addCleanup(dispose, page)
        return page

    def test_live_profile_carries_the_d455_weights_targets_and_factory_seeds(self):
        from zstudio import d455_direct as d455
        from zstudio.logsession import camera_extrinsics

        page = self.page()
        log = live_log_from(stream_records(seconds=4.0))
        self.assertTrue(log.ready)
        page.set_live(log)
        page.source.set_value("live", emit=True)
        profile = page.calib_profile()
        self.assertEqual(profile["profile"], "library")
        self.assertEqual([profile[k] for k in calibprofile.NOISE_KEYS], list(d455.IMU_NOISE))
        for key in ("collect_budget_s", "collect_min_eig", "track_rate_hz"):
            self.assertIn(key, profile)
        self.assertTrue(profile["seed_extrinsic_rotation"] and profile["seed_extrinsic_position"])
        self.assertFalse(profile["seed_time_offset"] or profile["seed_imu_intrinsics"] or profile["seed_tg"])
        self.assertFalse(page.seed_boxes["seed_time_offset"].check.isEnabled())
        cfg = page.settings()
        self.assertEqual(cfg["seed"], camera_extrinsics(log, log.imus[0], log.cameras[0]))
        page.seed_boxes["seed_extrinsic_position"].check.setChecked(False)
        q, p = page.settings()["seed"]
        self.assertIsNotNone(q)
        self.assertIsNone(p)
        self.assertEqual(calibprofile.problems(page.calib_profile()), [])

    def test_tg_follows_the_imu_chain_and_session_files_replay_faithfully(self):
        page = self.page()
        page.set_log(None)
        self.assertEqual(page.source.value(), "session")
        profile = page.calib_profile()
        self.assertNotIn("profile", profile, "Inherit keeps the session's recorded shape")
        self.assertTrue(all(profile[key] for key, _ in __import__("zstudio.calibration_page").calibration_page.SEEDS))
        self.assertNotIn("gyroscope_noise_density", profile, "a recording keeps its own weights")
        page.imu_estimate.check.setChecked(False)
        self.assertFalse(page.tg_estimate.check.isEnabled())
        self.assertIs(page.calib_profile()["estimate_tg"], False)
        page.imu_estimate.check.setChecked(True)
        self.assertTrue(page.calib_profile()["estimate_tg"])
        page.tg_estimate.check.setChecked(False)
        self.assertIs(page.calib_profile()["estimate_tg"], False)

    def test_invalid_weights_block_the_run(self):
        page = self.page()
        page.set_log(None)
        page.custom_weights.setChecked(True)
        page.weight_edits["gyroscope_noise_density"].setText("")
        texts = [page.checks.itemAt(i).widget().text() for i in range(page.checks.count())]
        self.assertTrue(any("Calibrator profile" in t for t in texts), texts)
        self.assertFalse(page.run_button.isEnabled())
        with self.assertRaises(ValueError):
            page.settings()

    def test_a_device_profile_loads_keeps_extras_and_is_remembered(self):
        device = self.tmp / "ov_zcalib.yaml"
        device.write_text(
            "%YAML:1.0\n---\nprofile: bench\nestimate_tg: false\nestimate_cam_intrinsics: 0\n"
            "seed_extrinsic_rotation: true\nseed_tg: false\ngyroscope_noise_density: 2.0e-3\n"
            "tg_max_sigma: 3.0e-4\nmax_clones: 48\ncommit_sigma_factor: 2.5\n"
        )
        page = self.page()
        page.set_log(None)
        page.load_profile(device)
        page.source.set_value("session", emit=True)
        page.profile.set_value("voxl")
        profile = page.calib_profile()
        self.assertEqual(profile["profile"], "bench")
        self.assertIs(profile["estimate_tg"], False)
        self.assertEqual(profile["estimate_cam_intrinsics"], 0)
        self.assertEqual(profile["gyroscope_noise_density"], 2.0e-3)
        self.assertEqual(profile["tg_max_sigma"], 3.0e-4)
        self.assertEqual((profile["max_clones"], profile["commit_sigma_factor"]), (48, 2.5))
        self.assertIs(profile["seed_tg"], False)
        self.assertIn("ov_zcalib.yaml", page.profile_note.text())
        page.remember()
        again = self.page()
        again.set_log(None)
        again.profile.set_value("voxl")
        restored = again.calib_profile()
        for key in ("estimate_tg", "gyroscope_noise_density", "tg_max_sigma", "max_clones", "seed_tg"):
            self.assertEqual(restored[key], profile[key], key)


if __name__ == "__main__":
    unittest.main()
