/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2025-2026 Joao Leonardo Silva Cotta
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "TrackLibreCL.h"

#include <opencv2/video/tracking.hpp>

#include "cam/CamBase.h"
#include "utils/print.h"

using namespace ov_core;

TrackLibreCL::TrackLibreCL(std::unordered_map<size_t, std::shared_ptr<CamBase>> cameras, int numfeats, int numaruco, bool stereo,
                           HistogramMethod histmethod, int fast_threshold, int gridx, int gridy, int minpxdist)
    : TrackKLT(cameras, numfeats, numaruco, stereo, histmethod, fast_threshold, gridx, gridy, minpxdist),
      device_(libretrackcl::Device::open()) {
  // Same window and depth as the CPU tracker. Forward-backward slack of 2 px, the RANSAC threshold
  // the matches pass next: the check removes the gross errors RANSAC cannot see (a track that
  // slid along its epipolar line, or into an occluder), RANSAC the rest. Tracking stops at half
  // resolution: tracks live longer (on D455 video about a fifth), and the ~0.03 px it costs in
  // precision is far below the estimator's pixel noise.
  flow_.window = win_size.width | 1;
  flow_.levels = pyr_levels + 1;
  flow_.max_fb_error = 2.0f;
  flow_.finest_level = 1;
  PRINT_INFO("[LibreTrackCL] OpenCL tracking on %s\n", device_->description().c_str());
}

void TrackLibreCL::feed_new_camera(const CameraData &message) {
  {
    std::lock_guard<std::mutex> lock(predict_mtx_);
    for (size_t cam_id : message.sensor_ids)
      t_newest_[cam_id] = message.timestamp;
  }
  TrackKLT::feed_new_camera(message);
  std::lock_guard<std::mutex> lock(predict_mtx_);
  for (size_t cam_id : message.sensor_ids)
    t_last_[cam_id] = message.timestamp;
}

void TrackLibreCL::set_cam_imu_rotation(size_t cam_id, const Eigen::Matrix3d &R_ItoC) {
  std::lock_guard<std::mutex> lock(predict_mtx_);
  R_ItoC_[cam_id] = R_ItoC;
}

void TrackLibreCL::build_pyramid(size_t cam_id, const cv::Mat &img, std::vector<cv::Mat> &imgpyr) {
  imgpyr.assign(1, img); // detection reads level 0 only; the device holds the rest
  if (img.type() != CV_8UC1)
    throw std::runtime_error("LibreTrackCL expects 8-bit grayscale images");
  std::lock_guard<std::mutex> lock(slots_mtx_);
  std::deque<Slot> &ring = slots_[cam_id];
  std::shared_ptr<libretrackcl::Pyramid> pyramid;
  if (ring.size() >= kSlots) {
    pyramid = ring.front().pyramid; // no frame TrackKLT holds: reuse its device memory
    ring.pop_front();
  }
  if (!pyramid || pyramid->width() != img.cols || pyramid->height() != img.rows)
    pyramid = std::make_shared<libretrackcl::Pyramid>(device_, img.cols, img.rows, flow_.levels);
  pyramid->build(img.data, img.step);
  ring.push_back({img.data, pyramid});
}

std::shared_ptr<libretrackcl::Pyramid> TrackLibreCL::pyramid_of(const cv::Mat &level0) {
  {
    std::lock_guard<std::mutex> lock(slots_mtx_);
    for (auto &camera : slots_)
      for (auto it = camera.second.rbegin(); it != camera.second.rend(); ++it)
        if (it->key == level0.data)
          return it->pyramid;
  }
  auto pyramid = std::make_shared<libretrackcl::Pyramid>(device_, level0.cols, level0.rows, flow_.levels);
  pyramid->build(level0.data, level0.step);
  return pyramid;
}

void TrackLibreCL::predict_points(size_t cam_id, const std::vector<cv::KeyPoint> &from, std::vector<cv::KeyPoint> &to) {
  to = from;
  if (!gyro_prediction_)
    return;
  double t0 = 0.0, t1 = 0.0;
  Eigen::Matrix3d R_ItoC;
  {
    std::lock_guard<std::mutex> lock(predict_mtx_);
    auto last = t_last_.find(cam_id), newest = t_newest_.find(cam_id);
    auto rotation = R_ItoC_.find(cam_id);
    if (last == t_last_.end() || newest == t_newest_.end() || rotation == R_ItoC_.end())
      return;
    t0 = last->second;
    t1 = newest->second;
    R_ItoC = rotation->second;
  }
  // dR maps directions from the newest IMU frame into the last one (R_world_last * dR = R_world_newest)
  Eigen::Matrix3d dR;
  if (!gyro_.rotation(t0, t1, dR))
    return; // the gyro does not cover the interval yet: start from the old positions
  // A distant point's direction, last camera frame -> newest camera frame (rotation only; the
  // translation over one frame is what the pyramid absorbs).
  const Eigen::Matrix3d R = R_ItoC * dR.transpose() * R_ItoC.transpose();
  const std::shared_ptr<CamBase> &camera = camera_calib.at(cam_id);
  const float w = (float)camera->w(), h = (float)camera->h();
  size_t moved = 0;
  for (size_t i = 0; i < from.size(); ++i) {
    const cv::Point2f n0 = camera->undistort_cv(from[i].pt);
    const Eigen::Vector3d b = R * Eigen::Vector3d(n0.x, n0.y, 1.0);
    if (b.z() < 0.1)
      continue;
    const cv::Point2f uv = camera->distort_cv(cv::Point2f((float)(b.x() / b.z()), (float)(b.y() / b.z())));
    if (!(uv.x >= 0.f && uv.y >= 0.f && uv.x < w && uv.y < h))
      continue; // predicted out of view: let the tracker search near the old position
    to[i].pt = uv;
    ++moved;
  }
  predicted_ += moved;
}

void TrackLibreCL::optical_flow(const std::vector<cv::Mat> &img0pyr, const std::vector<cv::Mat> &img1pyr, const std::vector<cv::Point2f> &pts0,
                                std::vector<cv::Point2f> &pts1, std::vector<uchar> &status, std::vector<float> &error) {
  if (!fell_back_) {
    try {
      const auto a = pyramid_of(img0pyr.at(0)), b = pyramid_of(img1pyr.at(0));
      std::vector<libretrackcl::Point> prev(pts0.size()), next(pts0.size());
      for (size_t i = 0; i < pts0.size(); ++i) {
        prev[i] = {pts0[i].x, pts0[i].y};
        next[i] = {pts1[i].x, pts1[i].y};
      }
      std::vector<uint8_t> found;
      libretrackcl::track(*a, *b, prev, next, found, error, flow_);
      status.assign(found.begin(), found.end());
      for (size_t i = 0; i < pts1.size(); ++i)
        pts1[i] = cv::Point2f(next[i].x, next[i].y);
      return;
    } catch (const std::exception &e) {
      // A device that fails mid-run (lost, out of resources) must not stop the estimator.
      PRINT_ERROR(RED "[LibreTrackCL] %s; tracking on the CPU from now on\n" RESET, e.what());
      fell_back_ = true;
    }
  }
  // The CPU fallback: OpenCV builds its own pyramids from the level-0 images.
  cv::TermCriteria term_crit = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
  cv::calcOpticalFlowPyrLK(img0pyr.at(0), img1pyr.at(0), pts0, pts1, status, error, win_size, pyr_levels, term_crit,
                           cv::OPTFLOW_USE_INITIAL_FLOW);
}
