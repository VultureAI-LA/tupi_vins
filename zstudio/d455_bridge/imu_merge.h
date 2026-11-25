// Gyroscope + accelerometer -> combined IMU samples, as OpenVINS consumes them.
//
// The D455 reports its gyroscope and accelerometer as separate streams at
// different rates (gyro 200/400 Hz, accelerometer 100/200 Hz). Two ways to
// pair them, named after realsense-ros's unite_imu_method:
//   Interpolate  one sample per gyroscope stamp, the accelerometer linearly
//                interpolated to it: a uniform stream at the gyro rate. Each
//                output waits for the next accelerometer sample (up to one
//                accelerometer period of latency).
//   Copy         one sample per gyroscope *and* per accelerometer stamp, each
//                paired with the latest earlier sample of the other sensor
//                (zero-order hold): gyro + accelerometer rate, unevenly spaced.
// Each stream must arrive in time order (librealsense delivers each sensor in
// order); the two may interleave arbitrarily. Output stamps strictly increase.
//
// Header-only and free of librealsense so it is unit tested
// (tests/imu_merge_test.cpp); zstudio_d455_bridge feeds it the motion frames.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace zstudio {

enum class ImuMethod { Interpolate, Copy };

inline const char *imu_method_name(ImuMethod m) { return m == ImuMethod::Copy ? "copy" : "interpolate"; }

inline bool parse_imu_method(const std::string &text, ImuMethod &out) {
  if (text == "interpolate" || text == "linear_interpolation") {
    out = ImuMethod::Interpolate;
    return true;
  }
  if (text == "copy") {
    out = ImuMethod::Copy;
    return true;
  }
  return false;
}

struct CombinedImu {
  double t;
  double gyro[3];   // rad/s
  double accel[3];  // m/s^2
};

class ImuMerger {
public:
  // `max_pending` bounds the samples waiting for the other sensor (a stalled
  // stream must not grow memory without bound); the oldest are dropped.
  explicit ImuMerger(ImuMethod method, size_t max_pending = 400) : method_(method), max_pending_(max_pending) {}

  void gyro(double t, double x, double y, double z, std::vector<CombinedImu> &out) {
    add(gyro_, t, x, y, z);
    flush(out);
  }
  void accel(double t, double x, double y, double z, std::vector<CombinedImu> &out) {
    add(accel_, t, x, y, z);
    flush(out);
  }
  // Samples discarded so far: out of order, or older than both streams' start.
  uint64_t dropped() const { return dropped_; }
  ImuMethod method() const { return method_; }

private:
  struct Sample {
    double t;
    double v[3];
  };

  void add(std::deque<Sample> &q, double t, double x, double y, double z) {
    if (!q.empty() && t <= q.back().t) {
      ++dropped_;  // each stream must move forward
      return;
    }
    q.push_back({t, {x, y, z}});
    while (q.size() > max_pending_) {
      q.pop_front();
      ++dropped_;
    }
  }

  void emit(double t, const double *g, const double *a, std::vector<CombinedImu> &out) {
    if (t <= last_out_) {
      ++dropped_;
      return;
    }
    out.push_back({t, {g[0], g[1], g[2]}, {a[0], a[1], a[2]}});
    last_out_ = t;
  }

  void flush(std::vector<CombinedImu> &out) {
    if (method_ == ImuMethod::Interpolate)
      flush_interpolate(out);
    else
      flush_copy(out);
  }

  // One output per gyro stamp, once accelerometer samples bracket it.
  void flush_interpolate(std::vector<CombinedImu> &out) {
    while (!gyro_.empty()) {
      const Sample &g = gyro_.front();
      if (accel_.empty()) return;  // wait for the first accelerometer sample
      if (g.t < accel_.front().t) {  // before the accelerometer started
        gyro_.pop_front();
        ++dropped_;
        continue;
      }
      while (accel_.size() > 2 && accel_[1].t <= g.t) accel_.pop_front();
      if (accel_.size() < 2 || accel_[1].t < g.t) return;  // wait for the next accelerometer sample
      const Sample &a0 = accel_[0], &a1 = accel_[1];
      const double s = (g.t - a0.t) / (a1.t - a0.t);
      const double a[3] = {a0.v[0] + s * (a1.v[0] - a0.v[0]), a0.v[1] + s * (a1.v[1] - a0.v[1]),
                           a0.v[2] + s * (a1.v[2] - a0.v[2])};
      emit(g.t, g.v, a, out);
      gyro_.pop_front();
    }
  }

  // Every sample of either sensor in time order, up to the watermark (no earlier
  // sample can still arrive from either stream), each with the other sensor's
  // latest earlier value. Equal stamps make one sample.
  void flush_copy(std::vector<CombinedImu> &out) {
    while (!gyro_.empty() && !accel_.empty()) {
      const double watermark = gyro_.back().t < accel_.back().t ? gyro_.back().t : accel_.back().t;
      const bool from_gyro = gyro_.front().t <= accel_.front().t;
      const Sample next = from_gyro ? gyro_.front() : accel_.front();
      if (next.t > watermark) return;
      if (from_gyro) {
        held_gyro_ = next;
        have_gyro_ = true;
        gyro_.pop_front();
        if (!accel_.empty() && accel_.front().t == next.t) {  // same stamp: one sample
          held_accel_ = accel_.front();
          have_accel_ = true;
          accel_.pop_front();
        }
      } else {
        held_accel_ = next;
        have_accel_ = true;
        accel_.pop_front();
      }
      if (have_gyro_ && have_accel_)
        emit(next.t, held_gyro_.v, held_accel_.v, out);
      else
        ++dropped_;  // before both sensors have reported once
    }
  }

  ImuMethod method_;
  size_t max_pending_;
  std::deque<Sample> gyro_, accel_;
  Sample held_gyro_{}, held_accel_{};
  bool have_gyro_ = false, have_accel_ = false;
  double last_out_ = -1e300;
  uint64_t dropped_ = 0;
};

}  // namespace zstudio
