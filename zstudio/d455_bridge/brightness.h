// Brightness control for a camera whose own auto-exposure is off.
//
// At 30 fps the D455 RGB auto-exposure lets exposure grow to a whole frame
// period (33 ms) indoors, which smears motion and costs feature tracks; a fixed
// short exposure at the camera's default gain leaves indoor images dark. This
// controller keeps the mean image level near a target with a bounded exposure:
//   too dark:   raise gain first (noise costs KLT less than blur), then
//               exposure up to the ceiling;
//   too bright: bring exposure back to the preferred value, lower gain, then
//               shorten exposure below the preferred value.
// Steps are multiplicative and damped. The sensor's gain response is not known
// (linear or exponential in the option value), so the largest step adapts: it
// shrinks when a step overshoots (the error changes sign) and grows back while
// the error keeps its sign. Once the level is within the dead band the setting
// is held until the level leaves a wider band (narrower on the dark side):
// tracking prefers a steady image to constant small corrections, and the hold
// also ends the cycling that coarse gain or exposure steps would cause. Each
// measurement must show the latest applied setting; zstudio_d455_bridge waits a
// few frames after every change.
//
// Header-only and free of librealsense so it is unit tested
// (tests/brightness_test.cpp); zstudio_d455_bridge applies it to the sensor.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace zstudio {

struct BrightnessLimits {
  double preferred_s;           // exposure kept while gain can compensate
  double max_s;                 // exposure ceiling (the motion-blur budget)
  double min_s;                 // shortest exposure, for scenes too bright at minimum gain
  double gain_min, gain_max;    // gain option range (integer steps)
  double exposure_unit_s = 0.0; // exposure option resolution (0: continuous)
  double target = 110.0;        // mean level on a 0..255 scale
};

struct BrightnessState {
  double exposure_s;
  double gain;
  double step = 1.5;  // largest multiplicative change of the next step (adapts)
  int direction = 0;  // +1 brightening, -1 darkening, 0 none in progress
  bool held = false;  // settled: act again only outside the hold band
};

// Mean level of an 8-bit image (mono8, or RGB8 as (R + 2G + B) / 4) sampled
// every `step` pixels in both directions: cheap enough for every frame.
inline double mean_level(const uint8_t *data, int width, int height, size_t stride, int channels,
                         int step = 8) {
  uint64_t sum = 0, count = 0;
  for (int y = step / 2; y < height; y += step) {
    const uint8_t *row = data + static_cast<size_t>(y) * stride;
    for (int x = step / 2; x < width; x += step) {
      const uint8_t *p = row + static_cast<size_t>(x) * static_cast<size_t>(channels);
      sum += channels >= 3 ? (p[0] + 2u * p[1] + p[2]) / 4u : p[0];
      ++count;
    }
  }
  return count ? static_cast<double>(sum) / static_cast<double>(count) : 0.0;
}

namespace detail {
// `wanted` on the option's grid, at least one unit away from `current` toward
// `direction`, within [lo, hi].
inline double exposure_toward(const BrightnessLimits &lim, double wanted, double current, int direction,
                              double lo, double hi) {
  double value = wanted;
  if (lim.exposure_unit_s > 0.0) {
    value = std::round(wanted / lim.exposure_unit_s) * lim.exposure_unit_s;
    if (value == current) value = current + direction * lim.exposure_unit_s;
  }
  return std::max(lo, std::min(hi, value));
}
}  // namespace detail

// The next exposure/gain for a measured mean level. Returns whether exposure or
// gain changed: false inside the dead band, while held, or when the limits
// allow no further step (the step memory in `state` is updated either way).
inline bool brightness_step(const BrightnessLimits &lim, double level, BrightnessState &state) {
  constexpr double kDeadBand = 1.2;  // settle within -17 %..+20 % of the target
  // Once settled, act again below -23 % or above +50 %: tracking degrades much
  // faster in a dark image (noise, failed stillness checks) than in a bright one.
  constexpr double kHoldDark = 1.3, kHoldBright = 1.5;
  constexpr double kMaxStep = 1.5;   // per step, either way
  constexpr double kMinStep = 1.05;
  const double ratio = lim.target / std::max(level, 1.0);
  auto settle = [&state] {
    state.held = true;
    state.direction = 0;
    state.step = kMaxStep;
    return false;
  };
  if (state.held) {
    if (ratio < kHoldDark && ratio > 1.0 / kHoldBright) return false;
    state.held = false;
    state.direction = 0;
    state.step = kMaxStep;
  }
  if (ratio < kDeadBand && ratio > 1.0 / kDeadBand) return settle();
  const int direction = ratio > 1.0 ? 1 : -1;
  double step = std::max(kMinStep, std::min(kMaxStep, state.step));
  if (state.direction == -direction) {
    if (step <= kMinStep * (1.0 + 1e-9)) return settle();  // even the finest step overshoots
    step = std::max(kMinStep, std::sqrt(step));             // overshot: halve the step (in log terms)
  } else if (state.direction == direction) {
    step = std::min(kMaxStep, step * step);  // still short: let it grow back
  }
  state.step = step;
  state.direction = direction;
  const double f = std::max(1.0 / step, std::min(step, std::sqrt(ratio)));
  BrightnessState next = state;
  if (f > 1.0) {
    if (state.gain < lim.gain_max)
      next.gain = std::min(lim.gain_max, std::round(std::max(state.gain * f, state.gain + 1.0)));
    else if (state.exposure_s < lim.max_s)
      next.exposure_s =
          detail::exposure_toward(lim, state.exposure_s * f, state.exposure_s, 1, lim.min_s, lim.max_s);
  } else {
    if (state.exposure_s > lim.preferred_s)
      next.exposure_s = detail::exposure_toward(lim, state.exposure_s * f, state.exposure_s, -1,
                                                lim.preferred_s, lim.max_s);
    else if (state.gain > lim.gain_min)
      next.gain = std::max(lim.gain_min, std::round(std::min(state.gain * f, state.gain - 1.0)));
    else if (state.exposure_s > lim.min_s)
      next.exposure_s =
          detail::exposure_toward(lim, state.exposure_s * f, state.exposure_s, -1, lim.min_s, lim.max_s);
  }
  if (next.gain == state.gain && next.exposure_s == state.exposure_s) return settle();  // at the limits
  state = next;
  return true;
}

}  // namespace zstudio
