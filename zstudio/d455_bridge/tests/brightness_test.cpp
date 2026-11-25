// Unit test for brightness.h: the D455 bridge's RGB brightness control law,
// run against simulated sensors whose gain response the controller does not
// know (linear or exponential in the option value), over dim to sunlit scenes.
#include "../brightness.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char *what, const char *scene = "") {
  if (!ok) {
    std::printf("FAIL: %s %s\n", what, scene);
    ++failures;
  }
}

zstudio::BrightnessLimits d455_limits() {
  zstudio::BrightnessLimits lim;
  lim.preferred_s = 0.010;
  lim.max_s = 0.020;
  lim.min_s = 0.0001;
  lim.gain_min = 0.0;
  lim.gain_max = 128.0;
  lim.exposure_unit_s = 0.0001;  // the RGB exposure option counts 100 us
  return lim;
}

typedef double (*Plant)(double scene, const zstudio::BrightnessState &);

double clamp255(double v) { return std::max(0.0, std::min(255.0, v)); }

// Linear sensor: level proportional to exposure x gain (gain 64 = x1).
double linear(double scene, const zstudio::BrightnessState &s) {
  return clamp255(scene * (s.exposure_s / 0.010) * (std::max(s.gain, 1.0) / 64.0));
}

// Exponential sensor: gain in 1/16 stops (gain 64 = x1, 128 = x16).
double exponential(double scene, const zstudio::BrightnessState &s) {
  return clamp255(scene * (s.exposure_s / 0.010) * std::pow(2.0, (s.gain - 64.0) / 16.0));
}

struct Run {
  zstudio::BrightnessState state;
  double level;
  int changes;
  bool settled;
};

// Closed loop: measure, step, apply. `lag` steps pass before a new setting
// shows in the measured level (the bridge's settle frames make it 0).
Run run_loop(Plant plant, double scene, zstudio::BrightnessState state, int lag = 0, const char *name = "") {
  const zstudio::BrightnessLimits lim = d455_limits();
  std::vector<zstudio::BrightnessState> applied(lag + 1, state);
  int quiet = 0, changes = 0;
  for (int k = 0; k < 400 && quiet < 10; ++k) {
    const bool changed = zstudio::brightness_step(lim, plant(scene, applied.front()), state);
    check(state.gain >= lim.gain_min && state.gain <= lim.gain_max, "gain stays within its range", name);
    check(state.exposure_s <= lim.max_s + 1e-12, "exposure never exceeds the ceiling", name);
    check(state.exposure_s >= lim.min_s - 1e-12, "exposure never drops below the floor", name);
    const double units = state.exposure_s / lim.exposure_unit_s;
    check(std::abs(units - std::round(units)) < 1e-6, "exposure stays on the option's grid", name);
    changes += changed;
    quiet = changed ? 0 : quiet + 1;
    applied.erase(applied.begin());
    applied.push_back(state);
  }
  return {state, plant(scene, state), changes, quiet >= 10};
}

bool at_limits(const zstudio::BrightnessState &s) {
  const zstudio::BrightnessLimits lim = d455_limits();
  return (s.gain == lim.gain_max && s.exposure_s >= lim.max_s - 1e-12) ||
         (s.gain == lim.gain_min && s.exposure_s <= lim.min_s + 1e-12);
}

bool within(double level, double band) { return level > 110.0 / band && level < 110.0 * band; }

void test_mean_level() {
  std::vector<uint8_t> rgb(64 * 48 * 3), mono(64 * 48);
  for (size_t i = 0; i < rgb.size(); i += 3) {
    rgb[i] = 40;       // R
    rgb[i + 1] = 100;  // G
    rgb[i + 2] = 160;  // B
  }
  std::fill(mono.begin(), mono.end(), 77);
  check(std::abs(zstudio::mean_level(rgb.data(), 64, 48, 64 * 3, 3) - 100.0) < 1e-9,
        "RGB level is (R + 2G + B) / 4");
  check(std::abs(zstudio::mean_level(mono.data(), 64, 48, 64, 1) - 77.0) < 1e-9, "mono level is the mean");
  check(zstudio::mean_level(mono.data(), 0, 0, 0, 1) == 0.0, "an empty image has level 0");
}

void test_scenes_settle() {
  struct Scene {
    const char *name;
    double scene;
    zstudio::BrightnessState start;
  };
  const Scene scenes[] = {
      {"dim room", 30.0, {0.010, 64.0}},       {"dark room", 5.0, {0.010, 64.0}},
      {"lights on", 400.0, {0.020, 128.0}},    {"daylight", 20000.0, {0.010, 64.0}},
      {"sunlight", 200000.0, {0.010, 64.0}},
  };
  for (Plant plant : {linear, exponential})
    for (const Scene &s : scenes) {
      const Run run = run_loop(plant, s.scene, s.start, 0, s.name);
      check(run.settled, "settles", s.name);
      check(within(run.level, 1.2) || at_limits(run.state), "ends in the dead band or at the limits", s.name);
      check(run.changes <= 30, "settles within 30 changes", s.name);
      if (run.state.gain < 128.0)
        check(run.state.exposure_s <= 0.010 + 1e-12, "exposure exceeds 10 ms only at full gain", s.name);
    }
}

void test_dark_room_stops_at_the_limits() {
  const Run run = run_loop(linear, 5.0, {0.010, 64.0});
  check(run.state.gain == 128.0, "a dark room uses the full gain");
  check(std::abs(run.state.exposure_s - 0.020) < 1e-12, "a dark room stops at the exposure ceiling");
}

void test_hold() {
  Run run = run_loop(linear, 30.0, {0.010, 64.0});
  check(run.settled && run.state.held, "a settled loop holds its setting");
  zstudio::BrightnessState state = run.state;
  // Outside the dead band but inside the hold band (110 / 1.3 .. 110 * 1.5): held.
  check(!zstudio::brightness_step(d455_limits(), 88.0, state), "level 88 is held");
  check(!zstudio::brightness_step(d455_limits(), 160.0, state), "level 160 is held");
  // Darker than the hold band (the lights dimmed): act again.
  check(zstudio::brightness_step(d455_limits(), 80.0, state), "level 80 is corrected");
}

void test_lagging_sensor_stays_bounded() {
  // Should a setting show up a step late anyway, the loop still settles near the target.
  for (double scene : {30.0, 400.0, 20000.0}) {
    const Run run = run_loop(linear, scene, scene > 100 ? zstudio::BrightnessState{0.020, 128.0}
                                                         : zstudio::BrightnessState{0.010, 64.0},
                             1, "lag 1");
    check(run.settled, "a lagging linear sensor settles");
    check(within(run.level, 1.5) || at_limits(run.state), "a lagging linear sensor ends near the target");
  }
}

}  // namespace

int main() {
  test_mean_level();
  test_scenes_settle();
  test_dark_room_stops_at_the_limits();
  test_hold();
  test_lagging_sensor_stays_bounded();
  if (failures) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("brightness control: all checks passed\n");
  return 0;
}
