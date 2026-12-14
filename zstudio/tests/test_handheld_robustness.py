"""Regression tests for the hand-held D455 robustness fixes.

- A still start initializes at any attitude: a log resting with gravity on raw +Z (a D455 set
  down lens-up, 180 deg from the -Z the initializers expect) gets a 180 deg static gate, while
  the dynamic gate keeps its 179 deg cap.
- The live VIO page restarts on slow hand-held divergence (sustained speed, accelerometer bias),
  not only on the 10 m/s / 10 m limits, and does not restart a normal walk.
- The ROS 2 IMU subscription queues enough samples to ride out a slow callback.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PyQt5.QtWidgets import QApplication

from logfixtures import make_voxl_log
from zstudio import sources, vioconfig
from zstudio import vio_page as vp
from zstudio.logs import open_log
from zstudio.params import ParamSet

CONFIG = Path(__file__).resolve().parents[2] / "config"
APP = QApplication.instance() or QApplication([])


class StillStartAnyAttitude(unittest.TestCase):
    def test_lens_up_rest_opens_the_static_gate_to_180(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = open_log(make_voxl_log(root / "log0001", accel=(0.0, 0.0, 9.81)))
            try:
                path, notes = vioconfig.generate(log, log.cameras, log.imus[0], root / "run", template="euroc_mav")
            finally:
                log.close()
            ps = ParamSet.from_estimator_config(path, reference=CONFIG / "euroc_mav" / "estimator_config.yaml")
            self.assertEqual(ps.value("init_static_gravity_max_angle"), 180.0)
            self.assertLessEqual(ps.value("init_gravity_max_angle"), 179.0)
            self.assertTrue(any("init_static_gravity_max_angle" in n for n in notes))

    def test_d455_template_accepts_any_still_attitude(self):
        ps = ParamSet.from_estimator_config(CONFIG / "d455" / "estimator_config.yaml")
        self.assertEqual(ps.value("init_static_gravity_max_angle"), 180.0)
        self.assertIs(ps.value("init_dyn_use"), False)
        self.assertGreater(ps.value("zupt_velocity_sigma"), 0.0)


class LiveDivergence(unittest.TestCase):
    def setUp(self):
        self.page = vp.VioPage(lambda: None)
        self.page._last_sigma_pos = np.array([0.1, 0.1, 0.1])
        self.page._fast_since = None

    def tearDown(self):
        self.page.shutdown()
        self.page.deleteLater()

    def state(self, ba=(0.05, 0.16, 0.0)):
        self.page.results.ba = [np.asarray(ba, float)]

    def test_normal_walk_never_restarts(self):
        self.state()
        for k in range(200):  # 20 s at 1.5 m/s
            self.assertEqual(self.page._live_divergence(1.5, k * 0.1), "")

    def test_sustained_speed_restarts_after_the_window(self):
        self.state()
        self.assertEqual(self.page._live_divergence(3.5, 10.0), "")
        self.assertEqual(self.page._live_divergence(3.5, 11.0), "")
        self.assertIn("speed above", self.page._live_divergence(3.5, 10.0 + vp.LIVE_SUSTAINED_S))

    def test_a_slow_moment_resets_the_sustained_window(self):
        self.state()
        self.page._live_divergence(3.5, 10.0)
        self.page._live_divergence(3.5, 11.5)
        self.assertEqual(self.page._live_divergence(1.0, 11.6), "")
        self.assertEqual(self.page._live_divergence(3.5, 12.0), "")
        self.assertEqual(self.page._live_divergence(3.5, 13.9), "")

    def test_accelerometer_bias_runaway_restarts(self):
        self.state(ba=(0.3, 0.6, 0.1))
        self.assertIn("accelerometer bias", self.page._live_divergence(1.0, 5.0))

    def test_hard_limits_still_apply(self):
        self.state()
        self.assertIn("speed 12.0", self.page._live_divergence(12.0, 1.0))
        self.page._last_sigma_pos = np.array([0.1, 11.0, 0.1])
        self.assertIn("position sigma", self.page._live_divergence(1.0, 2.0))

    def test_thresholds_stay_hand_held(self):
        self.assertLessEqual(vp.LIVE_SUSTAINED_SPEED, 3.0)
        self.assertLessEqual(vp.LIVE_DIVERGED_BA, 1.0)


class ImuQueue(unittest.TestCase):
    def test_imu_queue_holds_seconds_of_400_hz(self):
        # sensor_data's depth 5 is 12.5 ms at 400 Hz: one slow image callback dropped samples.
        self.assertGreaterEqual(sources.IMU_QUEUE_DEPTH, 400)


if __name__ == "__main__":
    unittest.main()
