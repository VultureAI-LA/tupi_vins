// Plumb-bob undistortion to the same pinhole K, shared by zstudio_d455_bridge
// and its test. Matches OpenCV's initUndistortRectifyMap(K, D, I, K, CV_32FC1)
// followed by remap(INTER_LINEAR, BORDER_CONSTANT 0) without depending on OpenCV.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace zstudio {

// D = (k1, k2, p1, p2, k3), read as plumb_bob like realsense-ros does.
class Rectifier {
public:
  Rectifier(int width, int height, double fx, double fy, double cx, double cy, const double coeffs[5])
      : w_(width), h_(height) {
    map_.resize(static_cast<size_t>(w_) * h_);
    const double k1 = coeffs[0], k2 = coeffs[1], p1 = coeffs[2], p2 = coeffs[3], k3 = coeffs[4];
    for (int v = 0; v < h_; ++v) {
      for (int u = 0; u < w_; ++u) {
        double x = (u - cx) / fx, y = (v - cy) / fy;
        double r2 = x * x + y * y, radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
        double xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
        double yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
        map_[static_cast<size_t>(v) * w_ + u] = {static_cast<float>(fx * xd + cx),
                                                  static_cast<float>(fy * yd + cy)};
      }
    }
  }
  bool matches(uint32_t w, uint32_t h) const { return int(w) == w_ && int(h) == h_; }
  void apply(const uint8_t *src, size_t stride, int channels, uint8_t *dst) const {
    for (int v = 0; v < h_; ++v) {
      for (int u = 0; u < w_; ++u) {
        const auto &m = map_[static_cast<size_t>(v) * w_ + u];
        uint8_t *out = dst + (static_cast<size_t>(v) * w_ + u) * channels;
        float fx = std::floor(m.x), fy = std::floor(m.y);
        int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
        float ax = m.x - fx, ay = m.y - fy;
        for (int c = 0; c < channels; ++c) {
          float acc = 0.f;
          for (int dy = 0; dy < 2; ++dy) {
            int y = y0 + dy;
            if (y < 0 || y >= h_) continue;
            for (int dx = 0; dx < 2; ++dx) {
              int x = x0 + dx;
              if (x < 0 || x >= w_) continue;
              float weight = (dx ? ax : 1 - ax) * (dy ? ay : 1 - ay);
              acc += weight * src[static_cast<size_t>(y) * stride + static_cast<size_t>(x) * channels + c];
            }
          }
          out[c] = static_cast<uint8_t>(std::min(255.f, acc + 0.5f));
        }
      }
    }
  }

private:
  struct Source {
    float x, y;
  };
  int w_, h_;
  std::vector<Source> map_;
};

}  // namespace zstudio
