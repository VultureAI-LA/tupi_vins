/* Copyright (C) 2026 OpenVINS Contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Sustained inertial stillness as a zero-velocity signal (UpdaterZeroVelocity::set_still_override):
 * a camera at rest whose velocity estimate has drifted past the gate, with no usable features for
 * the disparity test, is held still only with the override; a hand-held or moving IMU is not.
 */
#include <cmath>
#include <cstdio>

#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "update/UpdaterZeroVelocity.h"
#include "utils/print.h"

using namespace ov_msckf;

namespace {
int failures = 0;
void check(bool ok, const char *why) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", why);
  }
}

std::shared_ptr<State> make_state(double speed) {
  StateOptions o;
  o.do_fej = false;
  o.do_calib_camera_pose = o.do_calib_camera_intrinsics = o.do_calib_camera_timeoffset = false;
  auto s = std::make_shared<State>(o);
  Eigen::Matrix<double, 16, 1> x = Eigen::Matrix<double, 16, 1>::Zero();
  x(3) = 1.0;      // identity orientation: gravity along the IMU's +z
  x(7) = speed;    // a velocity estimate that drifted while the camera rests
  s->_imu->set_value(x);
  s->_imu->set_fej(x);
  Eigen::VectorXd sigma(15);
  sigma << 0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.01, 0.01, 0.01, 0.1, 0.1, 0.1;
  StateHelper::set_initial_covariance(s, Eigen::MatrixXd(sigma.cwiseAbs2().asDiagonal()), {s->_imu});
  s->_timestamp = 1.0;
  return s;
}

/// 200 Hz samples over [t0, t1]: a resting IMU (noise only) plus `wobble` rad/s of rotation.
void feed(UpdaterZeroVelocity &zupt, double t0, double t1, double wobble) {
  int k = 0;
  for (double t = t0; t <= t1 + 1e-9; t += 0.005, ++k) {
    ov_core::ImuData d;
    d.timestamp = t;
    d.wm = Eigen::Vector3d(0.002 * std::sin(1.3 * k), 0.002 * std::cos(1.7 * k), 0.002 * std::sin(2.9 * k)) +
           wobble * Eigen::Vector3d(std::sin(0.31 * k), std::cos(0.23 * k), std::sin(0.17 * k));
    d.am = Eigen::Vector3d(0.01 * std::cos(1.1 * k), 0.01 * std::sin(1.9 * k), 9.81 + 0.01 * std::sin(0.7 * k));
    zupt.feed_imu(d);
  }
}

struct Setup {
  NoiseManager noise;
  UpdaterOptions options;
  std::shared_ptr<ov_core::FeatureDatabase> db = std::make_shared<ov_core::FeatureDatabase>();  // no features: disparity fails
  std::shared_ptr<Propagator> prop;
  Setup() {
    noise.sigma_w = 0.003;
    noise.sigma_a = 0.03;
    noise.sigma_wb = 1e-4;
    noise.sigma_ab = 1e-3;
    options.chi2_multipler = 1.0;
    prop = std::make_shared<Propagator>(noise, 9.81);
  }
  std::shared_ptr<UpdaterZeroVelocity> zupt(bool override_on) {
    auto z = std::make_shared<UpdaterZeroVelocity>(options, noise, db, prop, 9.81, 0.1, 1.0, 1.0);
    if (override_on)
      z->set_still_override(0.5, 0.02, 0.1);
    return z;
  }
};
} // namespace

int main() {
  ov_core::Printer::setPrintLevel("ERROR");
  Setup setup;

  // The stillness signal itself
  auto still = setup.zupt(true);
  feed(*still, 0.2, 1.2, 0.0);
  check(still->sustained_still(1.1), "a resting IMU is still over the window");
  check(!still->sustained_still(0.5), "less history than the window is not enough");
  auto handheld = setup.zupt(true);
  feed(*handheld, 0.2, 1.2, 0.04);
  check(!handheld->sustained_still(1.1), "a hand-held IMU (rate varying by ~0.04 rad/s) is not still");

  // A resting camera whose velocity drifted to 2 m/s, with no features for the disparity test
  auto gated = setup.zupt(false);
  feed(*gated, 0.2, 1.2, 0.0);
  auto s0 = make_state(2.0);
  check(!gated->try_update(s0, 1.1), "without the override the velocity gate refuses the resting camera");
  auto s1 = make_state(2.0);
  check(still->try_update(s1, 1.1), "with the override the resting camera is held still");
  check(s1->_timestamp == 1.1, "an accepted update holds the state to the frame time without integrating the drift");
  auto moving = setup.zupt(true);
  feed(*moving, 0.2, 1.2, 0.3);
  auto s2 = make_state(2.0);
  check(!moving->try_update(s2, 1.1), "a moving IMU is not overridden");

  std::printf("ZUPT_SUSTAINED_STILL %s failures=%d\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
