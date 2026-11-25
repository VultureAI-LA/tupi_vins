/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2025-2026 Joao Leonardo Silva Cotta
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef OV_CORE_TRACK_LIBRECL_H
#define OV_CORE_TRACK_LIBRECL_H

#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "GyroPredictor.h"
#include "TrackKLT.h"
#include "libretrackcl/libretrackcl.h"

namespace ov_core {

/**
 * @brief TrackKLT's front end with its image work on an OpenCL device, by LibreTrackCL.
 *
 * Detection, RANSAC and the feature database are TrackKLT's own, so a run differs from the CPU
 * tracker only in the optical flow, which LibreTrackCL computes on the device (any OpenCL 1.2 GPU
 * or CPU, see libretrackcl/libretrackcl.h) with cv::calcOpticalFlowPyrLK's model:
 *  - pyramids are built and kept on the device; the CPU keeps only level 0, for detection;
 *  - once fed the gyro (feed_imu), each track starts from its IMU-predicted position, so fast
 *    rotation stays within the pyramid's reach;
 *  - a forward-backward check drops tracks that do not return to where they started;
 *  - tracking stops at pyramid level 1 by default (flow_options().finest_level);
 *  - optionally (flow_options().photometric) a window whose brightness changed also solves its
 *    gain and bias, for input that is not histogram-equalized.
 */
class TrackLibreCL : public TrackKLT {
public:
  /// TrackKLT's arguments. Throws std::runtime_error when no OpenCL device can be used.
  TrackLibreCL(std::unordered_map<size_t, std::shared_ptr<CamBase>> cameras, int numfeats, int numaruco, bool stereo,
               HistogramMethod histmethod, int fast_threshold, int gridx, int gridy, int minpxdist);

  void feed_new_camera(const CameraData &message) override;

  void feed_imu(double t, double gx, double gy, double gz) override { gyro_.add(t, gx, gy, gz); }
  void set_gyro_bias(double bx, double by, double bz) override { gyro_.set_bias(bx, by, bz); }
  void set_cam_imu_rotation(size_t cam_id, const Eigen::Matrix3d &R_ItoC) override;

  /// The OpenCL device, e.g. "Apple A18 Pro (Apple, OpenCL 1.2)".
  const std::string &device() const { return device_->description(); }

  /// The flow settings (window and depth follow TrackKLT's).
  libretrackcl::FlowOptions &flow_options() { return flow_; }

  /// Start tracks from their gyro-predicted positions (on by default; needs feed_imu). Off, a
  /// track starts from its last position, as in TrackKLT.
  void set_gyro_prediction(bool on) { gyro_prediction_ = on; }
  bool gyro_prediction() const { return gyro_prediction_; }

  /// Tracks started from an IMU-predicted position so far.
  size_t predicted_tracks() const { return predicted_; }

protected:
  void build_pyramid(size_t cam_id, const cv::Mat &img, std::vector<cv::Mat> &imgpyr) override;
  void predict_points(size_t cam_id, const std::vector<cv::KeyPoint> &from, std::vector<cv::KeyPoint> &to) override;
  void optical_flow(const std::vector<cv::Mat> &img0pyr, const std::vector<cv::Mat> &img1pyr, const std::vector<cv::Point2f> &pts0,
                    std::vector<cv::Point2f> &pts1, std::vector<uchar> &status, std::vector<float> &error) override;

private:
  /// The device pyramid built from this level-0 image (built now if it is not one of ours).
  std::shared_ptr<libretrackcl::Pyramid> pyramid_of(const cv::Mat &level0);

  std::shared_ptr<libretrackcl::Device> device_;
  libretrackcl::FlowOptions flow_;

  /// Per camera, the device pyramids of its newest frames, keyed by their level-0 image data.
  /// TrackKLT holds two frames per camera (last and newest), so three suffice and the oldest's
  /// device memory is reused for the next frame.
  struct Slot {
    const uchar *key = nullptr;
    std::shared_ptr<libretrackcl::Pyramid> pyramid;
  };
  static constexpr size_t kSlots = 3;
  std::map<size_t, std::deque<Slot>> slots_;
  std::mutex slots_mtx_;

  GyroPredictor gyro_;
  std::map<size_t, Eigen::Matrix3d> R_ItoC_;
  std::map<size_t, double> t_last_, t_newest_; ///< camera stamps of each camera's last and newest frames
  std::mutex predict_mtx_;
  std::atomic<size_t> predicted_{0};
  std::atomic<bool> gyro_prediction_{true};
  std::atomic<bool> fell_back_{false};
};

} // namespace ov_core

#endif // OV_CORE_TRACK_LIBRECL_H
