// Unit test for imu_merge.h: pairing D455 gyroscope and accelerometer samples
// (interpolate / copy), with the two streams interleaved the way USB delivers them.
#include "../imu_merge.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

// Linear signals: interpolation is exact on them.
double gyro_x(double t) { return 0.5 + 2.0 * t; }
double accel_z(double t) { return 9.8 - 3.0 * t; }

struct Event {
  double arrival;
  bool gyro;
  double t;
};

// Gyro at 400 Hz, accelerometer at 200 Hz with a phase offset; the
// accelerometer arrives in bursts 8 ms late, so the streams interleave.
std::vector<Event> d455_events(double seconds) {
  std::vector<Event> events;
  for (int i = 0; i < static_cast<int>(seconds * 400); ++i) events.push_back({i / 400.0 + 0.001, true, i / 400.0});
  for (int i = 0; i < static_cast<int>(seconds * 200); ++i) {
    const double t = 0.0013 + i / 200.0;
    events.push_back({t + 0.008 + (i % 3) * 0.002, false, t});
  }
  std::stable_sort(events.begin(), events.end(), [](const Event &a, const Event &b) { return a.arrival < b.arrival; });
  return events;
}

std::vector<zstudio::CombinedImu> run(zstudio::ImuMethod method, const std::vector<Event> &events,
                                      zstudio::ImuMerger **merger_out = nullptr) {
  static zstudio::ImuMerger *keep = nullptr;
  delete keep;
  keep = new zstudio::ImuMerger(method);
  std::vector<zstudio::CombinedImu> out;
  for (const Event &e : events) {
    if (e.gyro)
      keep->gyro(e.t, gyro_x(e.t), 0.0, 0.0, out);
    else
      keep->accel(e.t, 0.0, 0.0, accel_z(e.t), out);
  }
  if (merger_out) *merger_out = keep;
  return out;
}

bool increasing(const std::vector<zstudio::CombinedImu> &out) {
  for (size_t i = 1; i < out.size(); ++i)
    if (!(out[i].t > out[i - 1].t)) return false;
  return true;
}

void test_interpolate() {
  const auto out = run(zstudio::ImuMethod::Interpolate, d455_events(2.0));
  check(out.size() >= 795 && out.size() <= 800, "interpolate: one sample per gyro stamp");
  check(increasing(out), "interpolate: stamps strictly increase");
  bool exact = true, on_gyro_grid = true;
  for (const auto &s : out) {
    exact &= std::abs(s.accel[2] - accel_z(s.t)) < 1e-9 && std::abs(s.gyro[0] - gyro_x(s.t)) < 1e-12;
    on_gyro_grid &= std::abs(s.t * 400.0 - std::round(s.t * 400.0)) < 1e-6;
  }
  check(exact, "interpolate: the accelerometer is interpolated exactly to each gyro stamp");
  check(on_gyro_grid, "interpolate: outputs sit on the gyro stamps");
}

void test_copy() {
  zstudio::ImuMerger *merger = nullptr;
  const auto out = run(zstudio::ImuMethod::Copy, d455_events(2.0), &merger);
  check(out.size() >= 1190 && out.size() <= 1200, "copy: one sample per gyro and per accelerometer stamp");
  check(increasing(out), "copy: stamps strictly increase despite the interleaving");
  // Zero-order hold: each value is the latest sample at or before the output stamp.
  bool held = true;
  for (const auto &s : out) {
    const double tg = std::floor(s.t * 400.0 + 1e-9) / 400.0;
    const double ta = 0.0013 + std::floor((s.t - 0.0013) * 200.0 + 1e-9) / 200.0;
    held &= std::abs(s.gyro[0] - gyro_x(tg)) < 1e-9 && std::abs(s.accel[2] - accel_z(ta)) < 1e-9;
  }
  check(held, "copy: each sample carries the other sensor's latest earlier value");
  check(merger->dropped() <= 2, "copy: only samples before both sensors started are dropped");
}

void test_equal_stamps_make_one_sample() {
  zstudio::ImuMerger merger(zstudio::ImuMethod::Copy);
  std::vector<zstudio::CombinedImu> out;
  merger.gyro(0.000, 1, 0, 0, out);
  merger.accel(0.000, 0, 0, 9, out);
  merger.gyro(0.005, 2, 0, 0, out);
  merger.accel(0.005, 0, 0, 8, out);
  merger.gyro(0.010, 3, 0, 0, out);
  merger.accel(0.010, 0, 0, 7, out);
  check(out.size() == 3 && increasing(out), "copy: coinciding stamps give one sample each");
  check(out.size() == 3 && out[1].gyro[0] == 2 && out[1].accel[2] == 8, "copy: a shared stamp pairs both values");
}

void test_out_of_order_and_stall() {
  zstudio::ImuMerger merger(zstudio::ImuMethod::Interpolate, 10);
  std::vector<zstudio::CombinedImu> out;
  merger.accel(0.0, 0, 0, 9.8, out);
  merger.gyro(0.001, 1, 0, 0, out);
  merger.gyro(0.0005, 1, 0, 0, out);  // goes back in time
  check(merger.dropped() == 1, "a sample older than its stream's last is dropped");
  for (int i = 2; i < 40; ++i) merger.gyro(i * 0.001, 1, 0, 0, out);  // accelerometer stalls
  check(out.empty(), "nothing is emitted without a bracketing accelerometer sample");
  check(merger.dropped() > 20, "a stalled accelerometer cannot grow the gyro backlog");
  zstudio::ImuMethod m;
  check(zstudio::parse_imu_method("copy", m) && m == zstudio::ImuMethod::Copy, "parses copy");
  check(zstudio::parse_imu_method("linear_interpolation", m) && m == zstudio::ImuMethod::Interpolate,
        "accepts realsense-ros's name for interpolation");
  check(!zstudio::parse_imu_method("none", m), "rejects unknown methods");
}

}  // namespace

int main() {
  test_interpolate();
  test_copy();
  test_equal_stamps_make_one_sample();
  test_out_of_order_and_stall();
  if (failures) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("IMU merge: all checks passed\n");
  return 0;
}
