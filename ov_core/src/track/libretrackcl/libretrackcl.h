/*
 * LibreTrackCL: an open-source OpenCL feature tracker for OpenVINS.
 * Copyright (C) 2025-2026 Joao Leonardo Silva Cotta
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef LIBRETRACKCL_H
#define LIBRETRACKCL_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

/**
 * @namespace libretrackcl
 * @brief GPU image pyramids and pyramidal Lucas-Kanade on any OpenCL 1.2 device.
 *
 * Self-contained: no vendor library and no kernel files to install (the kernels are compiled from
 * source at start-up), and OpenCL 1.2 only, so it runs wherever OpenCL does -- Apple GPUs,
 * Qualcomm Adreno (VOXL), Intel, NVIDIA, AMD, PoCL.
 *
 * The tracking is cv::calcOpticalFlowPyrLK's (window model, Scharr template gradients, stopping
 * and oscillation rules, minimum-eigenvalue test), computed in float, so a track lands where
 * OpenCV's does. Two additions carry into tracking: a forward-backward consistency check run on
 * the device, which drops the wrong tracks OpenCV reports as found, and an optional per-window
 * gain and bias (tracks survive auto-exposure and gain changes, which break the
 * brightness-constancy assumption).
 */
namespace libretrackcl {

struct Point {
  float x = 0.f, y = 0.f;
};

constexpr int kMaxWindow = 31; ///< largest window side the kernels are built for
constexpr int kMaxLevels = 8;

/// Pyramidal Lucas-Kanade settings (window and depth as in cv::calcOpticalFlowPyrLK).
struct FlowOptions {
  int window = 21;       ///< odd window side [px], at most kMaxWindow
  int levels = 4;        ///< pyramid levels used (capped by both pyramids)
  /// Finest level tracked: 0 is full resolution; 1 stops at half resolution and doubles the
  /// result (a quarter of the pixels at the last level, about twice the error).
  int finest_level = 0;
  int iterations = 30;   ///< Gauss-Newton iterations per level
  float epsilon = 0.01f; ///< stop when the update is below this [px]
  /// Smallest eigenvalue of the window's gradient matrix, per pixel, for intensities in [0, 1]
  /// and unit-pixel derivatives: 1.6e-6 is cv::calcOpticalFlowPyrLK's default minEigThreshold
  /// (1e-4 in its Scharr-scaled units, i.e. 1e-4 * 1024 / 255^2).
  float min_eigen = 1.6e-6f;
  /// Also solve each window's gain and bias, kept where a Wald test finds them changed: tracks
  /// survive exposure changes in images that are not histogram-equalized, at about a fifth more
  /// error where nothing changed. Off, the model is cv::calcOpticalFlowPyrLK's.
  bool photometric = false;
  float max_fb_error = 0.5f; ///< forward-backward round-trip limit [px]; <= 0 disables the check
};

/// One OpenCL device with LibreTrackCL's kernels built for it. Thread-safe.
class Device {
public:
  /// $LIBRETRACKCL_DEVICE (a case-insensitive substring of the device name) if set, else the first
  /// GPU, else the first device. Throws std::runtime_error saying why when none can be used.
  static std::shared_ptr<Device> open();
  ~Device();
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;

  /// "Apple A18 Pro (Apple, OpenCL 1.2)"
  const std::string &description() const { return description_; }

  struct Impl;
  std::unique_ptr<Impl> impl;

private:
  Device();
  std::string description_;
};

/// A device-resident image pyramid (8-bit), rebuilt in place for each frame.
class Pyramid {
public:
  Pyramid(std::shared_ptr<Device> device, int width, int height, int levels);
  ~Pyramid();
  Pyramid(const Pyramid &) = delete;
  Pyramid &operator=(const Pyramid &) = delete;

  /// Uploads a grayscale image (row stride in bytes) and builds every level on the device.
  void build(const uint8_t *pixels, size_t stride);
  int levels() const { return levels_; }
  int width(int level = 0) const;
  int height(int level = 0) const;
  /// Reads one level back to the host (tests, debugging).
  std::vector<uint8_t> read(int level) const;
  const std::shared_ptr<Device> &device() const { return device_; }

  struct Impl;
  std::unique_ptr<Impl> impl;

private:
  std::shared_ptr<Device> device_;
  int levels_ = 0;
  std::vector<int> widths_, heights_;
};

/**
 * @brief Tracks `prev` (positions in `from`) into `to`.
 *
 * `next` holds the initial guesses on entry (e.g. `prev`, or an IMU-predicted position) and the
 * tracked positions on exit; `status` is 1 for a track, 0 for a lost one; `error` is the final
 * mean absolute residual in gray levels. With FlowOptions::max_fb_error > 0, a track must also
 * return to within that distance of its start when tracked back.
 */
void track(const Pyramid &from, const Pyramid &to, const std::vector<Point> &prev, std::vector<Point> &next,
           std::vector<uint8_t> &status, std::vector<float> &error, const FlowOptions &options = FlowOptions());

} // namespace libretrackcl

#endif // LIBRETRACKCL_H
