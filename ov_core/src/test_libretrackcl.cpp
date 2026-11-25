/*
 * LibreTrackCL against ground truth and OpenCV: pyramids, sub-pixel accuracy, large motion,
 * exposure changes, occlusion (forward-backward check) and texture-less windows.
 *
 * Images are rendered from an analytic texture (Gaussian blobs), so a shifted image is exact,
 * not an interpolated copy: the reference shift is the truth.
 */

#include "track/libretrackcl/libretrackcl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <tuple>
#include <vector>

#include <opencv2/core/version.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/features.hpp> // goodFeaturesToTrack moved here in OpenCV 5
#endif
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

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

struct Blob {
  float x, y, s, a;
};

std::vector<Blob> make_texture(int n, int w, int h, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ux(-80.f, w + 80.f), uy(-80.f, h + 80.f), us(1.5f, 6.f), ua(-1.f, 1.f);
  std::vector<Blob> blobs((size_t)n);
  for (auto &b : blobs)
    b = {ux(rng), uy(rng), us(rng), ua(rng)};
  return blobs;
}

/// The texture seen through a shift: content at p in the source appears at p + (dx, dy).
cv::Mat render(const std::vector<Blob> &blobs, int w, int h, float dx, float dy, float gain = 1.f, float bias = 0.f) {
  cv::Mat acc(h, w, CV_32F, cv::Scalar(0));
  for (const Blob &b : blobs) {
    const float cx = b.x + dx, cy = b.y + dy, r = 3.5f * b.s;
    const int x0 = std::max(0, (int)std::floor(cx - r)), x1 = std::min(w - 1, (int)std::ceil(cx + r));
    const int y0 = std::max(0, (int)std::floor(cy - r)), y1 = std::min(h - 1, (int)std::ceil(cy + r));
    const float k = -0.5f / (b.s * b.s);
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x)
        acc.at<float>(y, x) += b.a * std::exp(k * ((x - cx) * (x - cx) + (y - cy) * (y - cy)));
  }
  cv::Mat out;
  acc.convertTo(out, CV_8U, 40.0 * gain, 128.0 * gain + bias);
  return out;
}

struct Stats {
  double median = 0, p95 = 0;
  int tracked = 0, total = 0;
  int correct = 0; ///< tracked within 0.1 px of the truth
  int wrong = 0;   ///< tracked, but more than 1 px from the truth
};

Stats errors(const std::vector<cv::Point2f> &prev, const std::vector<cv::Point2f> &next, const std::vector<uint8_t> &status, float dx,
             float dy, const cv::Rect &exclude = cv::Rect()) {
  std::vector<double> e;
  Stats s;
  for (size_t i = 0; i < prev.size(); ++i) {
    if (exclude.contains(cv::Point((int)prev[i].x, (int)prev[i].y)))
      continue;
    ++s.total;
    if (!status[i])
      continue;
    ++s.tracked;
    e.push_back(std::hypot(next[i].x - prev[i].x - dx, next[i].y - prev[i].y - dy));
    s.correct += e.back() < 0.1;
    s.wrong += e.back() > 1.0;
  }
  if (!e.empty()) {
    std::sort(e.begin(), e.end());
    s.median = e[e.size() / 2];
    s.p95 = e[std::min(e.size() - 1, (size_t)(0.95 * (double)e.size()))];
  }
  return s;
}

std::vector<libretrackcl::Point> to_lt(const std::vector<cv::Point2f> &p) {
  std::vector<libretrackcl::Point> out(p.size());
  for (size_t i = 0; i < p.size(); ++i)
    out[i] = {p[i].x, p[i].y};
  return out;
}

std::vector<cv::Point2f> to_cv(const std::vector<libretrackcl::Point> &p) {
  std::vector<cv::Point2f> out(p.size());
  for (size_t i = 0; i < p.size(); ++i)
    out[i] = {p[i].x, p[i].y};
  return out;
}

} // namespace

int main() {
  std::shared_ptr<libretrackcl::Device> device;
  try {
    device = libretrackcl::Device::open();
  } catch (const std::exception &e) {
    std::printf("[SKIP] LibreTrackCL: %s\n", e.what());
    return 0;
  }
  std::printf("[device] %s\n", device->description().c_str());
  const int W = 640, H = 480, LEVELS = 4;
  const auto blobs = make_texture(2600, W, H, 7);
  const cv::Mat img0 = render(blobs, W, H, 0.f, 0.f);

  // ---- pyramids match cv::pyrDown ----
  libretrackcl::Pyramid a(device, W, H, LEVELS), b(device, W, H, LEVELS);
  a.build(img0.data, img0.step);
  cv::Mat level = img0;
  for (int l = 1; l < LEVELS; ++l) {
    cv::Mat down;
    cv::pyrDown(level, down);
    level = down;
    const std::vector<uint8_t> gpu = a.read(l);
    CHECK(a.width(l) == level.cols && a.height(l) == level.rows, "level %d size %dx%d vs %dx%d", l, a.width(l), a.height(l), level.cols,
          level.rows);
    int worst = 0;
    for (int y = 0; y < level.rows; ++y)
      for (int x = 0; x < level.cols; ++x)
        worst = std::max(worst, std::abs((int)gpu[(size_t)y * level.cols + x] - (int)level.at<uint8_t>(y, x)));
    CHECK(worst <= 1, "pyramid level %d differs from cv::pyrDown by %d gray levels", l, worst);
  }

  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(img0, corners, 300, 0.01, 12, cv::noArray(), 3);
  for (auto it = corners.begin(); it != corners.end();)
    it = (it->x < 60 || it->y < 60 || it->x > W - 60 || it->y > H - 60) ? corners.erase(it) : it + 1;
  CHECK(corners.size() > 150, "only %zu test corners", corners.size());
  const auto prev = to_lt(corners);

  auto run = [&](const cv::Mat &img1, float dx, float dy, const libretrackcl::FlowOptions &opt, const char *name,
                 const cv::Rect &exclude = cv::Rect()) {
    b.build(img1.data, img1.step);
    std::vector<libretrackcl::Point> next = prev;
    std::vector<uint8_t> status;
    std::vector<float> err;
    const auto t0 = std::chrono::steady_clock::now();
    libretrackcl::track(a, b, prev, next, status, err, opt);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const Stats s = errors(corners, to_cv(next), status, dx, dy, exclude);
    // OpenCV on the same pair, same window and depth
    std::vector<cv::Point2f> cv_next = corners;
    std::vector<uint8_t> cv_status;
    std::vector<float> cv_err;
    cv::calcOpticalFlowPyrLK(img0, img1, corners, cv_next, cv_status, cv_err, cv::Size(opt.window, opt.window), LEVELS - 1,
                             cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01), cv::OPTFLOW_USE_INITIAL_FLOW);
    const Stats c = errors(corners, cv_next, cv_status, dx, dy, exclude);
    std::printf("[%s] LibreTrackCL %d/%d tracked (%d correct, %d wrong), median %.4f px, %.2f ms | OpenCV %d/%d (%d correct, %d wrong), "
                "median %.4f\n",
                name, s.tracked, s.total, s.correct, s.wrong, s.median, ms, c.tracked, c.total, c.correct, c.wrong, c.median);
    return std::make_tuple(s, status, c);
  };

  libretrackcl::FlowOptions opt;
  opt.window = 21;
  opt.levels = LEVELS;

  // ---- sub-pixel accuracy, and the same tracks as OpenCV ----
  {
    const float dx = 3.37f, dy = -1.81f;
    const cv::Mat img1 = render(blobs, W, H, dx, dy);
    const Stats r = std::get<0>(run(img1, dx, dy, opt, "subpixel"));
    CHECK(r.correct >= r.total * 98 / 100, "sub-pixel: only %d of %d correct", r.correct, r.total);
    CHECK(r.median < 0.03 && r.p95 < 0.12, "sub-pixel: median %.4f p95 %.4f px", r.median, r.p95);
    // OpenCV's model and iteration: without the forward-backward check, every point lands where
    // cv::calcOpticalFlowPyrLK puts it, up to its fixed-point arithmetic
    libretrackcl::FlowOptions same = opt;
    same.max_fb_error = 0.f;
    std::vector<libretrackcl::Point> next = prev;
    std::vector<uint8_t> status, cv_status;
    std::vector<float> err, cv_err;
    b.build(img1.data, img1.step);
    libretrackcl::track(a, b, prev, next, status, err, same);
    std::vector<cv::Point2f> cv_next = corners;
    cv::calcOpticalFlowPyrLK(img0, img1, corners, cv_next, cv_status, cv_err, cv::Size(opt.window, opt.window), LEVELS - 1,
                             cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01), cv::OPTFLOW_USE_INITIAL_FLOW);
    double worst = 0.0;
    int disagree = 0;
    for (size_t i = 0; i < corners.size(); ++i) {
      disagree += status[i] != cv_status[i];
      if (status[i] && cv_status[i])
        worst = std::max(worst, (double)std::hypot(next[i].x - cv_next[i].x, next[i].y - cv_next[i].y));
    }
    std::printf("[subpixel] against cv::calcOpticalFlowPyrLK: %d status differences, largest position difference %.5f px\n", disagree,
                worst);
    CHECK(disagree == 0 && worst < 0.01, "%d status differences, positions up to %.5f px apart", disagree, worst);
  }
  // ---- large motion through the pyramid ----
  {
    const float dx = 37.6f, dy = 21.2f;
    // This texture is too fine for the coarsest levels: about half the windows converge, for
    // OpenCV too. What matters is converging as often, and not reporting the failures as tracks.
    const auto out = run(render(blobs, W, H, dx, dy), dx, dy, opt, "large");
    const Stats &r = std::get<0>(out), &c = std::get<2>(out);
    libretrackcl::FlowOptions plain = opt;
    plain.max_fb_error = 0.f;
    run(render(blobs, W, H, dx, dy), dx, dy, plain, "large, no forward-backward");
    libretrackcl::FlowOptions photometric = opt;
    photometric.photometric = true;
    run(render(blobs, W, H, dx, dy), dx, dy, photometric, "large, photometric");
    CHECK(r.correct >= c.correct * 9 / 10, "large motion: %d correct, OpenCV %d", r.correct, c.correct);
    CHECK(r.wrong * 10 <= r.tracked, "large motion: %d of %d reported tracks are wrong", r.wrong, r.tracked);
  }
  // ---- exposure change: gain and bias ----
  {
    const float dx = 2.6f, dy = 1.3f;
    const cv::Mat brighter = render(blobs, W, H, dx, dy, 1.35f, 18.f);
    libretrackcl::FlowOptions photometric = opt;
    photometric.photometric = true;
    const Stats r = std::get<0>(run(brighter, dx, dy, photometric, "exposure"));
    CHECK(r.correct >= r.total * 90 / 100 && r.wrong == 0, "exposure: %d of %d correct, %d wrong", r.correct, r.total, r.wrong);
    run(brighter, dx, dy, opt, "exposure, brightness constancy");
    // where nothing changed, the model must not move the tracks (the Wald test drops it)
    const float sx = 3.37f, sy = -1.81f;
    const Stats unchanged = std::get<0>(run(render(blobs, W, H, sx, sy), sx, sy, photometric, "subpixel, photometric"));
    CHECK(unchanged.correct >= unchanged.total * 98 / 100 && unchanged.median < 0.03, "photometric, unchanged exposure: %d of %d correct, median %.4f",
          unchanged.correct, unchanged.total, unchanged.median);
  }
  // ---- occlusion: the forward-backward check removes tracks into a different texture ----
  {
    const float dx = 1.4f, dy = 0.7f;
    cv::Mat img1 = render(blobs, W, H, dx, dy);
    const cv::Rect hole(200, 150, 160, 140);
    render(make_texture(400, hole.width, hole.height, 99), hole.width, hole.height, 0.f, 0.f).copyTo(img1(hole));
    const auto out = run(img1, dx, dy, opt, "occlusion", hole);
    const Stats &outside = std::get<0>(out);
    CHECK(outside.tracked >= outside.total * 90 / 100, "occlusion: %d of %d outside the hole tracked", outside.tracked, outside.total);
    int inside = 0, inside_kept = 0;
    const cv::Rect core(hole.x + 12, hole.y + 12, hole.width - 24, hole.height - 24);
    for (size_t i = 0; i < corners.size(); ++i)
      if (core.contains(cv::Point((int)corners[i].x, (int)corners[i].y))) {
        ++inside;
        inside_kept += std::get<1>(out)[i];
      }
    std::printf("[occlusion] %d of %d tracks inside the replaced region kept\n", inside_kept, inside);
    CHECK(inside > 5 && inside_kept * 10 <= inside, "occlusion: %d of %d tracks into the replaced texture kept", inside_kept, inside);
  }
  // ---- texture-less windows are refused ----
  {
    cv::Mat flat = img0.clone();
    flat(cv::Rect(400, 300, 120, 100)).setTo(cv::Scalar(128));
    a.build(flat.data, flat.step);
    b.build(flat.data, flat.step);
    std::vector<libretrackcl::Point> pts = {{460.f, 350.f}, {300.f, 200.f}}, next = pts;
    std::vector<uint8_t> status;
    std::vector<float> err;
    libretrackcl::track(a, b, pts, next, status, err, opt);
    CHECK(status[0] == 0, "a flat window was tracked");
    CHECK(status[1] == 1, "a textured window was lost");
  }
  std::printf(failures ? "[FAILED] %d checks\n" : "[PASS] LibreTrackCL\n", failures);
  return failures ? 1 : 0;
}
