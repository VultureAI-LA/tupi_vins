"""Calibrator profiles (ov_zcalib.yaml) from the Calibrate page, and VIO presets made
from finished calibrations."""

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


def rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def calibration_report(state="DONE", cameras=1, imu_identity=True):
    """A report.json shaped like ov_zcalibrate's (values.committed + provenance)."""
    Dw = np.eye(3) if imu_identity else np.array([[1.01, 0.002, -0.001], [0, 0.99, 0.003], [0, 0, 1.02]])
    Da = np.eye(3) if imu_identity else np.array([[0.98, -0.004, 0.002], [0, 1.03, 0.001], [0, 0, 0.995]])
    R_acc = np.eye(3) if imu_identity else rotation([1, 2, 3], 0.01)
    Tg = np.zeros((3, 3)) if imu_identity else np.arange(1, 10).reshape(3, 3) * 1e-5
    cams = []
    for n in range(cameras):
        cams.append(
            {
                "R_ItoC": rotation([0.3, -1, 0.2 + n], 0.05 + n).ravel().tolist(),
                "p_IinC": [-0.027 + n * 0.1, -0.003, -0.015],
                "timeshift_cam_imu": 0.0063 + n * 1e-3,
                "t_readout": 0.0,
                "cam_k": [380.6, 380.2, 315.6, 237.0],
                "cam_d": [0.01, -0.02, 0.001, 0.0005] if n == 0 else [0.1, -0.05, 0.01, -0.002],
                "fisheye": n == 1,
                "img_w": 640,
                "img_h": 480,
            }
        )
    committed = ["q_ItoC@0", "p_IinC@0", "td@0"] + ([] if imu_identity else ["dw", "da", "q_AtoI", "tg"])
    return {
        "verdict": {"state": state},
        "values": {
            "committed": {
                "Dw": Dw.ravel().tolist(),
                "Da": Da.ravel().tolist(),
                "R_ACCtoIMU": R_acc.ravel().tolist(),
                "Tg": Tg.ravel().tolist(),
                "cams": cams,
            }
        },
        "provenance": {"committed_blocks": committed, "seed_blocks": []},
    }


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


class Presets(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.previous = os.environ.get("ZSTUDIO_PRESETS")
        os.environ["ZSTUDIO_PRESETS"] = str(self.tmp / "presets")
        self.addCleanup(self._restore)

    def _restore(self):
        if self.previous is None:
            os.environ.pop("ZSTUDIO_PRESETS", None)
        else:
            os.environ["ZSTUDIO_PRESETS"] = self.previous

    def test_a_calibration_becomes_a_listed_preset_openvins_reads_back(self):
        from zstudio import presets
        from zstudio.params import ParamFile
        from zstudio.vioconfig import list_templates, template_path

        report = calibration_report(cameras=2, imu_identity=False)
        out = presets.preset_from_calibration(
            report, "rig_cal", "d455", report_path="r.json", topics=["/cam/left", None], source="log x"
        )
        self.assertIn("rig_cal", list_templates())
        self.assertEqual(template_path("rig_cal"), out)
        values = report["values"]["committed"]
        chain = ParamFile.load(out / "kalibr_imucam_chain.yaml")
        for n, cam in enumerate(values["cams"]):
            T = np.array(chain.value(f"cam{n}.T_imu_cam"), float)
            R_ItoC = T[:3, :3].T  # what VioManagerOptions derives from T_imu_cam
            p_IinC = -R_ItoC @ T[:3, 3]
            np.testing.assert_allclose(R_ItoC, np.reshape(cam["R_ItoC"], (3, 3)), atol=1e-12)
            np.testing.assert_allclose(p_IinC, cam["p_IinC"], atol=1e-12)
            self.assertAlmostEqual(chain.value(f"cam{n}.timeshift_cam_imu"), cam["timeshift_cam_imu"])
            self.assertEqual(chain.value(f"cam{n}.intrinsics"), cam["cam_k"])
            self.assertEqual(chain.value(f"cam{n}.distortion_coeffs"), cam["cam_d"])
        self.assertEqual(chain.value("cam0.distortion_model"), "radtan")
        self.assertEqual(chain.value("cam1.distortion_model"), "equidistant")
        self.assertEqual(chain.value("cam0.rostopic"), "/cam/left")
        imu = ParamFile.load(out / "kalibr_imu_chain.yaml")
        self.assertEqual(imu.value("imu0.model"), "rpng")
        Dw = np.linalg.inv(np.array(imu.value("imu0.Tw"), float))
        np.testing.assert_allclose(Dw, np.reshape(values["Dw"], (3, 3)), atol=1e-12)
        np.testing.assert_allclose(
            np.array(imu.value("imu0.R_IMUtoACC"), float).T, np.reshape(values["R_ACCtoIMU"], (3, 3)), atol=1e-12
        )
        np.testing.assert_allclose(np.array(imu.value("imu0.R_IMUtoGYRO"), float), np.eye(3))
        np.testing.assert_allclose(np.array(imu.value("imu0.Tg"), float), np.reshape(values["Tg"], (3, 3)), atol=1e-15)
        est = ParamFile.load(out / "estimator_config.yaml")
        self.assertEqual(est.value("max_cameras"), 2)
        info = presets.calibration_info("rig_cal")
        self.assertEqual(info["base"], "d455")
        self.assertIn("IMU: gyro intrinsics, accel intrinsics, accel alignment, Tg", info["estimated"])
        self.assertIn("cam1: rotation, translation, time offset, intrinsics, readout", info["starting_values"])
        from zstudio.vio_page import preset_summary

        self.assertIn("calibrated by ov_zcalib", preset_summary("rig_cal"))

    def test_only_finished_calibrations_and_new_names(self):
        from zstudio import presets

        with self.assertRaises(ValueError):
            presets.preset_from_calibration(calibration_report(state="ABORT"), "x1", "d455")
        presets.preset_from_calibration(calibration_report(), "x1", "d455")
        for name in ("x1", "d455", "", "../up", "a b"):
            self.assertTrue(presets.name_problem(name), name)
            with self.assertRaises(ValueError):
                presets.preset_from_calibration(calibration_report(), name, "d455")
        self.assertFalse(any(p.name.startswith(".") for p in (self.tmp / "presets").iterdir()), "no staging left")

    def test_an_identity_calibration_keeps_the_base_imu_model(self):
        from zstudio import presets
        from zstudio.params import ParamFile

        out = presets.preset_from_calibration(calibration_report(), "plain", "euroc_mav")
        imu = ParamFile.load(out / "kalibr_imu_chain.yaml")
        self.assertNotEqual(imu.value("imu0.model", "kalibr"), "rpng")
        np.testing.assert_allclose(np.array(imu.value("imu0.Tw"), float), np.eye(3))

    def test_the_vio_page_uses_a_calibrated_preset_s_own_calibration(self):
        from zstudio import presets
        from zstudio.vio_page import VioPage

        qt_app()
        presets.preset_from_calibration(calibration_report(), "d455_mine", "d455", source="live D455")
        page = VioPage(lambda: None)
        self.addCleanup(dispose, page)
        page.presets_changed(select="d455")
        self.assertFalse(page.template_cameras.isChecked())
        page.presets_changed(select="d455_mine")
        self.assertEqual(page.template.currentText(), "d455_mine")
        self.assertTrue(page.template_cameras.isChecked())
        self.assertIn("Calibrated by ov_zcalib", page.template_field.hint.text())
        page.template.setCurrentText("d455")
        self.assertFalse(page.template_cameras.isChecked(), "switching away restores the choice")

    def test_a_calibration_builds_on_the_preset_of_its_camera(self):
        from zstudio import presets
        from zstudio.dialogs import PresetDialog

        qt_app()
        report = calibration_report()  # the D455's factory intrinsics, 640x480
        self.assertEqual(presets.matching_base(report), "d455")
        other = calibration_report()
        other["values"]["committed"]["cams"][0]["cam_k"] = [1200.0, 1200.0, 640.0, 360.0]
        self.assertIsNone(presets.matching_base(other))
        presets.preset_from_calibration(report, "d455_mine", "d455")
        self.assertEqual(presets.matching_base(report), "d455", "a calibrated preset is not a default base")
        dialog = PresetDialog(report, "r.json", {}, current="voxl_sim")
        self.addCleanup(dispose, dialog)
        self.assertEqual(dialog.base.currentText(), "d455", "not the VIO page's unrelated preset")

    def test_the_dialog_creates_a_preset_under_a_new_name(self):
        from zstudio.dialogs import PresetDialog

        qt_app()
        dialog = PresetDialog(calibration_report(), "r.json", {"base": "d455", "source": "live D455"})
        self.addCleanup(dispose, dialog)
        self.assertEqual(dialog.base.currentText(), "d455")
        self.assertTrue(dialog.ok.isEnabled())
        dialog.name.setText("d455")
        self.assertFalse(dialog.ok.isEnabled(), "an existing name is refused")
        dialog.name.setText("mine")
        dialog._create()
        self.assertEqual(dialog.created, self.tmp / "presets" / "mine")
        self.assertTrue((dialog.created / "calibration.json").is_file())


if __name__ == "__main__":
    unittest.main()

    def test_a_preset_s_camera_calibration_only_fits_its_own_cameras(self):
        """A D455 RGB calibration must not be given to its left IR (centimetres apart)."""
        from types import SimpleNamespace

        from zstudio import presets

        live = lambda stream, name: SimpleNamespace(stream=stream, sensor=("ov9282", "ov9282", "ov9782")[stream], name=name)
        bag = lambda topic: SimpleNamespace(name=topic, sensor="")
        self.assertEqual(
            [presets.camera_identity(c) for c in (live(0, "Left IR"), live(1, "Right IR"), live(2, "RGB"))],
            ["infra1", "infra2", "color"],
        )
        self.assertEqual(presets.camera_identity(bag("/camera/camera/color/image_raw")), "color")
        self.assertEqual(presets.camera_identity(bag("/camera/camera/infra1/image_rect_raw")), "infra1")
        self.assertEqual(presets.camera_identity(bag("tracking")), "tracking")

        presets.preset_from_calibration(calibration_report(), "d455_rgb", "d455", source="live D455", cameras=["color"])
        self.assertEqual(presets.calibration_info("d455_rgb")["calibrated_cameras"], ["color"])
        self.assertIsNone(presets.calibrated_cameras_problem("d455_rgb", [live(2, "RGB")]))
        self.assertIsNone(presets.calibrated_cameras_problem("d455_rgb", [bag("/camera/camera/color/image_raw")]))
        problem = presets.calibrated_cameras_problem("d455_rgb", [live(0, "Left IR")])
        self.assertIn("calibrated on color, not infra1", problem)
        presets.preset_from_calibration(calibration_report(), "d455_older", "d455")  # before cameras were recorded
        self.assertIsNone(presets.calibrated_cameras_problem("d455_older", [live(0, "Left IR")]))
