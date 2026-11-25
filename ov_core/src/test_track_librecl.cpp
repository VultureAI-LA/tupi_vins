/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2025-2026 Joao Leonardo Silva Cotta
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

/*
 * TrackLibreCL's gyro prediction, end to end through TrackKLT's feed_new_camera: GyroPredictor
 * against closed forms, then a camera rotation far beyond the pyramid's reach, which is tracked
 * when (and only when) the gyro predicts it. The views are exact renderings of a textured plane,
 * so every track is checked against the rotation's homography, with the IMU frame both equal to
 * and rotated from the camera frame (the R_ItoC conjugation).
 */

#include "cam/CamRadtan.h"
#include "track/GyroPredictor.h"
#include "track/TrackLibreCL.h"
#include "utils/quat_ops.h"
#include "utils/sensor_data.h"

#include <cmath>
#include <cstdio>
#include <random>

#include <opencv2/imgproc.hpp>

using namespace ov_core;

namespace {

int failures = 0;
#define CHECK(cond, ...)                                                                                                                   \
  do {                                                                                                                                     \
    if (!(cond)) {                                                                                                                         \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__);                                                                                   \
      std::printf(__VA_ARGS__);                                                                                                            \
      std::printf("\n");                                                                                                                   \
      ++failures;                                                                                                                          \
    }                                                                                                                                      \
  } while (0)

/// GyroPredictor against closed forms: a rate varying linearly in time, bias, coverage.
void test_gyro_predictor() {
  const Eigen::Vector3d axis = Eigen::Vector3d(0.3, -0.5, 0.8).normalized();
  GyroPredictor gyro;
  const Eigen::Vector3d bias(0.01, -0.02, 0.005);
  for (int i = 0; i <= 400; ++i) { // 1 s at 400 Hz: rate 2 + 3 t (rad/s) about `axis`, plus bias
    const double t = i / 400.0;
    const Eigen::Vector3d w = (2.0 + 3.0 * t) * axis + bias;
    gyro.add(t, w.x(), w.y(), w.z());
  }
  gyro.add(0.5, 0, 0, 0); // out of order: ignored
  gyro.set_bias(bias.x(), bias.y(), bias.z());
  Eigen::Matrix3d R;
  const double t0 = 0.1234, t1 = 0.7891; // off the sample grid
  CHECK(gyro.rotation(t0, t1, R), "covered interval refused");
  const double angle = 2.0 * (t1 - t0) + 1.5 * (t1 * t1 - t0 * t0); // exact for a rate linear in t
  const Eigen::Matrix3d truth = ov_core::exp_so3(angle * axis);
  CHECK((R - truth).norm() < 1e-9, "rotation off by %.3e", (R - truth).norm());
  CHECK(!gyro.rotation(-0.1, 0.5, R) && !gyro.rotation(0.5, 1.2, R), "uncovered interval accepted");
  CHECK(R.isApprox(Eigen::Matrix3d::Identity()), "a refused interval must return identity");
}

const int W = 640, H = 480;
const double F = 1000.0, CX = 320.0, CY = 240.0;

/// A textured plane z = 1 in front of a camera at the origin; its texture pixel (OX + F X, OY + F Y)
/// is the plane point (X, Y), so the first view sees it at one texel per pixel.
const int TW = 1100, TH = 700;
const double OX = 380.0, OY = 350.0;

cv::Mat make_texture() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> ux(0, TW), uy(0, TH), us(1.5, 4.5), ua(0.3, 1.0);
  cv::Mat tex(TH, TW, CV_32F, cv::Scalar(128.f));
  for (int i = 0; i < 6000; ++i) {
    const double x = ux(rng), y = uy(rng), s = us(rng), a = (i % 2 ? 70.0 : -70.0) * ua(rng);
    const int r = (int)std::ceil(4 * s);
    for (int v = std::max(0, (int)y - r); v <= std::min(TH - 1, (int)y + r); ++v)
      for (int u = std::max(0, (int)x - r); u <= std::min(TW - 1, (int)x + r); ++u)
        tex.at<float>(v, u) += (float)(a * std::exp(-0.5 * ((u - x) * (u - x) + (v - y) * (v - y)) / (s * s)));
  }
  return tex;
}

/// The camera's view of the plane, R_WC mapping camera directions into the world.
cv::Mat render(const cv::Mat &tex, const Eigen::Matrix3d &R_WC) {
  cv::Mat mapx(H, W, CV_32F), mapy(H, W, CV_32F), view, out;
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u) {
      const Eigen::Vector3d d = R_WC * Eigen::Vector3d((u - CX) / F, (v - CY) / F, 1.0);
      mapx.at<float>(v, u) = (float)(OX + F * d.x() / d.z());
      mapy.at<float>(v, u) = (float)(OY + F * d.y() / d.z());
    }
  cv::remap(tex, view, mapx, mapy, cv::INTER_CUBIC, cv::BORDER_REFLECT);
  view.convertTo(out, CV_8U);
  return out;
}

/// Where a pixel of one view appears in another rotated by R_C1C0 (any depth: pure rotation).
cv::Point2f rotate_pixel(const cv::Point2f &px, const Eigen::Matrix3d &R_C1C0) {
  const Eigen::Vector3d d = R_C1C0 * Eigen::Vector3d((px.x - CX) / F, (px.y - CY) / F, 1.0);
  return cv::Point2f((float)(F * d.x() / d.z() + CX), (float)(F * d.y() / d.z() + CY));
}

/// TrackLibreCL recording what its optical flow receives and returns (TrackKLT's RANSAC after it
/// cannot judge a pure rotation, for which the fundamental matrix is undetermined).
class Probe : public TrackLibreCL {
public:
  using TrackLibreCL::TrackLibreCL;
  std::vector<cv::Point2f> from, guess, to;
  std::vector<uchar> found;

protected:
  void optical_flow(const std::vector<cv::Mat> &img0pyr, const std::vector<cv::Mat> &img1pyr, const std::vector<cv::Point2f> &pts0,
                    std::vector<cv::Point2f> &pts1, std::vector<uchar> &status, std::vector<float> &error) override {
    guess = pts1;
    TrackLibreCL::optical_flow(img0pyr, img1pyr, pts0, pts1, status, error);
    from = pts0;
    to = pts1;
    found = status;
  }
};

struct Outcome {
  int in_view = 0;           ///< features whose true position is inside the second view
  int predicted_exactly = 0; ///< ... whose starting guess was within 0.05 px of it
  int correct = 0, wrong = 0; ///< tracks ending within / beyond the tolerance of it
  size_t predicted = 0;      ///< TrackLibreCL::predicted_tracks()
};

Outcome run(const cv::Mat &tex, const Eigen::Matrix3d &R_ItoC, bool predict, int finest, double tolerance) {
  // 6 rad/s of yaw about the camera's y axis, sampled at 30 Hz: 0.2 rad, about 200 px of image
  // motion, against the +-30 px a three-level pyramid with a 15 px window reaches.
  const double dt = 1.0 / 30.0, rate = 6.0;
  const Eigen::Vector3d w_C(0.0, rate, 0.0);
  const Eigen::Matrix3d R_WC1 = ov_core::exp_so3(w_C * dt); // the first view is the world frame

  auto camera = std::make_shared<CamRadtan>(W, H);
  Eigen::Matrix<double, 8, 1> calib;
  calib << F, F, CX, CY, 0, 0, 0, 0;
  camera->set_value(calib);
  std::unordered_map<size_t, std::shared_ptr<CamBase>> cameras = {{0, camera}};
  Probe tracker(cameras, 200, 0, false, TrackBase::NONE, 15, 5, 5, 15);
  tracker.flow_options().levels = 3;
  tracker.flow_options().finest_level = finest;
  tracker.set_gyro_prediction(predict);
  tracker.set_cam_imu_rotation(0, R_ItoC);
  // the gyro measures the camera's rate in the IMU frame, w_I = R_ItoC^T w_C, here at 600 Hz
  const Eigen::Vector3d w_I = R_ItoC.transpose() * w_C;
  for (int i = -40; i <= 80; ++i)
    tracker.feed_imu(1.0 + i * dt / 20.0, w_I.x(), w_I.y(), w_I.z());
  const cv::Mat mask = cv::Mat::zeros(H, W, CV_8U);
  for (int k = 0; k < 2; ++k) {
    CameraData frame;
    frame.timestamp = 1.0 + k * dt;
    frame.sensor_ids = {0};
    frame.images = {render(tex, k == 0 ? Eigen::Matrix3d::Identity() : R_WC1)};
    frame.masks = {mask};
    tracker.feed_new_camera(frame);
  }

  Outcome out;
  out.predicted = tracker.predicted_tracks();
  const Eigen::Matrix3d R_C1C0 = R_WC1.transpose();
  for (size_t i = 0; i < tracker.from.size(); ++i) {
    const cv::Point2f truth = rotate_pixel(tracker.from[i], R_C1C0);
    if (!(truth.x >= 8 && truth.y >= 8 && truth.x < W - 8 && truth.y < H - 8))
      continue;
    ++out.in_view;
    out.predicted_exactly += cv::norm(tracker.guess[i] - truth) < 0.05;
    if (tracker.found[i])
      (cv::norm(tracker.to[i] - truth) < tolerance ? out.correct : out.wrong)++;
  }
  return out;
}

} // namespace

int main() {
  test_gyro_predictor();
  try {
    libretrackcl::Device::open();
  } catch (const std::exception &e) {
    std::printf("[SKIP] no OpenCL device: %s\n", e.what());
    std::printf(failures ? "[FAILED] %d checks\n" : "[PASS] GyroPredictor\n", failures);
    return failures ? 1 : 0;
  }
  const cv::Mat tex = make_texture();
  const Eigen::Matrix3d imu_is_camera = Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d imu_rotated = ov_core::exp_so3(Eigen::Vector3d(0.0, 0.0, M_PI / 2)) * ov_core::exp_so3(Eigen::Vector3d(0.2, 0.0, 0.0));
  for (const Eigen::Matrix3d &R_ItoC : {imu_is_camera, imu_rotated})
    for (int finest : {0, 1}) {
      // Translation-only windows see the rotation's local distortion (up to 9% scale and shear at the
      // image's edges) as a bias of at most that fraction of their half-width in full-resolution
      // pixels: 7 px at level 0, twice that when tracking stops at level 1 (TrackLibreCL's default).
      const double tolerance = 0.09 * (7 << finest) + 0.02;
      const Outcome with = run(tex, R_ItoC, true, finest, tolerance), without = run(tex, R_ItoC, false, finest, tolerance);
      std::printf("[gyro prediction] 200 px of yaw, IMU %s the camera, finest level %d: of %d features in view, with the gyro %d "
                  "started within 0.05 px and %d tracked within %.2f px (%d beyond); without it %d (%d beyond)\n",
                  R_ItoC.isIdentity() ? "aligned with" : "rotated from", finest, with.in_view, with.predicted_exactly, with.correct,
                  tolerance, with.wrong, without.correct, without.wrong);
      CHECK(with.in_view >= 40, "only %d features in view", with.in_view);
      CHECK(with.predicted > 0 && without.predicted == 0, "predicted tracks: %zu with, %zu without", with.predicted, without.predicted);
      CHECK(with.predicted_exactly == with.in_view, "%d of %d predictions within 0.05 px", with.predicted_exactly, with.in_view);
      CHECK(with.correct * 10 >= with.in_view * 9 && with.wrong == 0, "with the gyro, %d of %d correct and %d wrong", with.correct,
            with.in_view, with.wrong);
      CHECK(without.correct * 10 < with.in_view, "the rotation was within reach without the gyro (%d correct)", without.correct);
    }
  std::printf(failures ? "[FAILED] %d checks\n" : "[PASS] TrackLibreCL gyro prediction\n", failures);
  return failures ? 1 : 0;
}
