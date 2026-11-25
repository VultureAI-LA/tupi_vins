/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2025-2026 Joao Leonardo Silva Cotta
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef OV_CORE_TRACK_GYRO_PREDICTOR_H
#define OV_CORE_TRACK_GYRO_PREDICTOR_H

#include <algorithm>
#include <deque>
#include <mutex>

#include <Eigen/Eigen>

#include "utils/quat_ops.h"

namespace ov_core {

/**
 * @brief The body rotation between two frames, from the gyro, for predicting where tracks went.
 *
 * Keeps the last couple of seconds of samples. rotation() composes the rate over [t0, t1] on SO(3):
 * each sample interval clipped to the request contributes exp((mean rate - bias) * dt), with the
 * rate linearly interpolated at the clip points, multiplied on the right because the gyro measures
 * in the body frame (R_world_body(t1) = R_world_body(t0) * R). Thread-safe: samples arrive on the
 * IMU thread while tracking reads.
 */
class GyroPredictor {
public:
  void add(double t, double wx, double wy, double wz) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!samples_.empty() && !(t > samples_.back().t))
      return; // out of order or repeated: the interpolation needs increasing stamps
    samples_.push_back({t, Eigen::Vector3d(wx, wy, wz)});
    while (samples_.size() > 2 && samples_.front().t < t - kHistory)
      samples_.pop_front();
  }

  void set_bias(double bx, double by, double bz) {
    std::lock_guard<std::mutex> lock(mtx_);
    bias_ = Eigen::Vector3d(bx, by, bz);
  }

  /// R with R_world_body(t1) = R_world_body(t0) * R; false (and identity) unless the samples
  /// cover all of [t0, t1].
  bool rotation(double t0, double t1, Eigen::Matrix3d &R) const {
    std::lock_guard<std::mutex> lock(mtx_);
    R.setIdentity();
    if (!(t1 > t0) || samples_.size() < 2 || t0 < samples_.front().t || t1 > samples_.back().t)
      return false;
    auto it = std::upper_bound(samples_.begin(), samples_.end(), t0, [](double t, const Sample &s) { return t < s.t; });
    for (--it; std::next(it) != samples_.end() && it->t < t1; ++it) {
      const Sample &a = *it, &b = *std::next(it);
      const double lo = std::max(a.t, t0), hi = std::min(b.t, t1);
      if (!(hi > lo))
        continue;
      const double span = b.t - a.t;
      const Eigen::Vector3d w_lo = a.w + (b.w - a.w) * ((lo - a.t) / span);
      const Eigen::Vector3d w_hi = a.w + (b.w - a.w) * ((hi - a.t) / span);
      R = R * ov_core::exp_so3((0.5 * (w_lo + w_hi) - bias_) * (hi - lo));
    }
    return true;
  }

private:
  struct Sample {
    double t;
    Eigen::Vector3d w;
  };
  static constexpr double kHistory = 2.0; ///< seconds of samples kept (many frame intervals)
  std::deque<Sample> samples_;
  Eigen::Vector3d bias_ = Eigen::Vector3d::Zero();
  mutable std::mutex mtx_;
};

} // namespace ov_core

#endif // OV_CORE_TRACK_GYRO_PREDICTOR_H
