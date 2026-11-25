// zstudio_d455_bridge: stream a RealSense D455 to zstudio without ROS.
//
// On macOS the system UVC driver owns the camera's video interfaces, so
// librealsense must run as root. Only this small process does; zstudio itself
// connects as the normal user over a loopback TCP socket ("D455 (direct)").
//
// Wire format (little-endian), one message per record:
//   header (24 B): char magic[4] = "ZD45", u8 type, u8 stream, u16 flags,
//                  u32 payload_bytes, u32 reserved, f64 stamp_s
//   type 0 HELLO : UTF-8 JSON describing the device
//   type 1 IMAGE : u32 width, u32 height, u32 channels, u32 exposure [us]
//                  (0 = unknown, e.g. auto-exposure), pixels
//   type 2 INFO  : u32 width, u32 height, u32 rs2_distortion, u32 reserved,
//                  f64 fx, fy, cx, cy, f64 coeffs[5]
//   type 3 IMU   : f64 gyro xyz [rad/s], f64 accel xyz [m/s^2], at the gyro
//                  rate with the accelerometer linearly interpolated
//   type 4 EXTR  : f64 R[9] (row-major), f64 t[3]: IMU -> camera `stream`,
//                  p_camera = R * p_imu + t [m] (factory calibration)
// Streams: 0 = left IR (infra1), 1 = right IR (infra2), 2 = RGB.
// Image flags bit 0: the stamp is the exposure center (see "Exposure");
// otherwise it is the librealsense frame timestamp.
// INFO flags bit 1: the stream was rectified here to zero distortion.
// Stamps are librealsense global time (host clock), in seconds.
//
// Exposure: manual 10 ms on RGB and IR by default, with RGB auto-exposure
// priority off, as zstudio's ROS D455 profile (d455_launch.py) sets it: less
// motion blur, and a constant camera-IMU offset. The frame timestamp marks the
// end of exposure, so with a manual exposure E the exposure center is
// stamp - E/2 (the relation the ROS ingress bridge measured from metadata,
// including the RGB 100 us unit quirk). IR uses the per-frame metadata when
// librealsense provides it. --auto-exposure keeps frame timestamps.
//
// RGB is rectified exactly as the ROS ingress bridge does
// (cv2.initUndistortRectifyMap(K, D, I, K) with D as OpenCV plumb_bob), so both
// paths hand zcalib and OpenVINS the same virtual pinhole camera.

#include <librealsense2/rs.hpp>

#include "rectify.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};

enum MsgType : uint8_t { HELLO = 0, IMAGE = 1, INFO = 2, IMU = 3, EXTRINSICS = 4 };
constexpr int kMinImuHz = 200;
enum Stream : uint8_t { LEFT_IR = 0, RIGHT_IR = 1, RGB = 2 };

struct Options {
  int port = 47455;
  int width = 640, height = 480, fps = 30;
  int gyro_fps = 400, accel_fps = 200;
  bool ir = false, color = true, imu = true, emitter = false, list = false, rectify = true;
  bool auto_exposure = false;
  double exposure_ms = 10.0;
  std::string serial;
};

void usage(const char *argv0) {
  std::printf(
      "Usage: sudo %s [options]\n"
      "  --port N          loopback TCP port (default 47455)\n"
      "  --size WxH        IR and RGB resolution (default 640x480)\n"
      "  --fps N           camera rate (default 30)\n"
      "  --gyro-fps N      gyro rate, 200 or 400 (default 400); it sets the IMU rate\n"
      "  --accel-fps N     accelerometer rate, interpolated to the gyro (default 200)\n"
      "  --ir              also stream the left/right IR pair (off by default)\n"
      "  --no-color        do not stream RGB\n"
      "  --no-imu          stream cameras only (the IMU is required otherwise)\n"
      "  --no-rectify-color  publish raw RGB with its distortion model\n"
      "  --exposure-ms X   manual exposure for RGB and IR (default 10; ROS D455 profile)\n"
      "  --auto-exposure   let the camera choose exposure (more blur, uncentered stamps)\n"
      "  --emitter         keep the IR dot projector on (off by default: the\n"
      "                    dots are static in the image and confuse tracking)\n"
      "  --serial S        pick a camera when several are connected\n"
      "  --list            print the stream profiles this camera offers and exit\n"
      "A camera stream the device does not offer is skipped with a warning; a missing or\n"
      "slower-than-200 Hz IMU is an error unless --no-imu is given.\n",
      argv0);
}

bool parse(int argc, char **argv, Options &o) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](const char *name) -> const char * {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--port") o.port = std::atoi(next("--port"));
    else if (a == "--size") {
      if (std::sscanf(next("--size"), "%dx%d", &o.width, &o.height) != 2) return false;
    } else if (a == "--fps") o.fps = std::atoi(next("--fps"));
    else if (a == "--gyro-fps") o.gyro_fps = std::atoi(next("--gyro-fps"));
    else if (a == "--accel-fps") o.accel_fps = std::atoi(next("--accel-fps"));
    else if (a == "--ir") o.ir = true;
    else if (a == "--no-color") o.color = false;
    else if (a == "--no-imu") o.imu = false;
    else if (a == "--no-rectify-color") o.rectify = false;
    else if (a == "--emitter") o.emitter = true;
    else if (a == "--auto-exposure") o.auto_exposure = true;
    else if (a == "--exposure-ms") o.exposure_ms = std::atof(next("--exposure-ms"));
    else if (a == "--serial") o.serial = next("--serial");
    else if (a == "--list") o.list = true;
    else return false;
  }
  if (!o.auto_exposure && !(o.exposure_ms > 0.0 && o.exposure_ms <= 33.0)) {
    std::fprintf(stderr, "--exposure-ms must be in (0, 33] (one frame at 30 fps)\n");
    return false;
  }
  if (o.imu && o.gyro_fps < kMinImuHz) {
    std::fprintf(stderr, "--gyro-fps must be at least %d Hz\n", kMinImuHz);
    return false;
  }
  return o.port > 0 && o.port < 65536 && o.width > 0 && o.height > 0 && o.fps > 0 &&
         o.accel_fps > 0;
}

std::vector<uint8_t> message(MsgType type, uint8_t stream, uint16_t flags, double stamp,
                             const void *payload, size_t bytes, const void *extra = nullptr,
                             size_t extra_bytes = 0) {
  std::vector<uint8_t> out(24 + bytes + extra_bytes);
  uint32_t total = static_cast<uint32_t>(bytes + extra_bytes), reserved = 0;
  std::memcpy(out.data(), "ZD45", 4);
  out[4] = type;
  out[5] = stream;
  std::memcpy(out.data() + 6, &flags, 2);
  std::memcpy(out.data() + 8, &total, 4);
  std::memcpy(out.data() + 12, &reserved, 4);
  std::memcpy(out.data() + 16, &stamp, 8);
  if (bytes) std::memcpy(out.data() + 24, payload, bytes);
  if (extra_bytes) std::memcpy(out.data() + 24 + bytes, extra, extra_bytes);
  return out;
}

// Single-client outbox. Live consumers want the newest image, not a backlog:
// at most kMaxImages images wait, and a new one replaces the oldest queued
// image. IMU and calibration messages are never dropped.
class Outbox {
public:
  void push(std::vector<uint8_t> msg, bool image) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!connected_) return;
    if (image && images_ >= kMaxImages) {
      auto oldest = std::find_if(queue_.begin(), queue_.end(), [](const Item &i) { return i.image; });
      queue_.erase(oldest);
      --images_;
      ++dropped_;
    }
    images_ += image;
    queue_.push_back({std::move(msg), image});
    cv_.notify_one();
  }
  void set_connected(bool connected) {
    std::lock_guard<std::mutex> lock(mutex_);
    connected_ = connected;
    queue_.clear();
    images_ = 0;
  }
  bool pop(std::vector<uint8_t> &msg) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, std::chrono::milliseconds(100), [&] { return !queue_.empty(); });
    if (queue_.empty()) return false;
    images_ -= queue_.front().image;
    msg = std::move(queue_.front().bytes);
    queue_.pop_front();
    return true;
  }
  uint64_t take_dropped() {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t d = dropped_;
    dropped_ = 0;
    return d;
  }

private:
  struct Item {
    std::vector<uint8_t> bytes;
    bool image;
  };
  static constexpr size_t kMaxImages = 4;  // ~2 frames per stream of slack
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Item> queue_;
  size_t images_ = 0;
  uint64_t dropped_ = 0;
  bool connected_ = false;
};

// Pairs each gyro sample with accelerometer data linearly interpolated at the
// gyro timestamp (the same convention as the ROS combined IMU profile).
// Output stamps strictly increase; samples that would go back in time are
// dropped, and a stalled accelerometer cannot grow the gyro backlog unbounded.
class ImuCombiner {
public:
  explicit ImuCombiner(Outbox &out) : out_(out) {}
  void gyro(double t, const rs2_vector &v) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!gyro_.empty() ? t <= gyro_.back().t : t <= last_out_) {
      ++dropped_;
      return;
    }
    gyro_.push_back({t, v});
    while (gyro_.size() > kMaxPending) {  // accelerometer stalled
      gyro_.pop_front();
      ++dropped_;
    }
    flush();
  }
  void accel(double t, const rs2_vector &v) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!accel_.empty() && t <= accel_.back().t) return;
    accel_.push_back({t, v});
    flush();
  }
  uint64_t take_dropped() {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t d = dropped_;
    dropped_ = 0;
    return d;
  }

private:
  struct Sample {
    double t;
    rs2_vector v;
  };
  static constexpr size_t kMaxPending = 400;  // 1 s at 400 Hz
  void flush() {
    while (!gyro_.empty()) {
      const Sample &g = gyro_.front();
      if (accel_.empty()) break;  // wait for the first accelerometer sample
      if (g.t < accel_.front().t) {  // before the first accelerometer sample
        gyro_.pop_front();
        continue;
      }
      while (accel_.size() > 2 && accel_[1].t <= g.t) accel_.pop_front();
      if (accel_.size() < 2 || accel_[1].t < g.t) break;  // wait for the next accel sample
      const Sample &a0 = accel_[0], &a1 = accel_[1];
      double s = (g.t - a0.t) / (a1.t - a0.t);
      double data[6] = {g.v.x, g.v.y, g.v.z, a0.v.x + s * (a1.v.x - a0.v.x),
                        a0.v.y + s * (a1.v.y - a0.v.y), a0.v.z + s * (a1.v.z - a0.v.z)};
      out_.push(message(IMU, 0, 0, g.t, data, sizeof(data)), false);
      last_out_ = g.t;
      gyro_.pop_front();
    }
  }
  Outbox &out_;
  std::mutex mutex_;
  std::deque<Sample> gyro_, accel_;
  double last_out_ = -1e300;
  uint64_t dropped_ = 0;
};

std::vector<uint8_t> info_message(Stream stream, const rs2_intrinsics &k, bool rectified) {
  uint32_t head[4] = {static_cast<uint32_t>(k.width), static_cast<uint32_t>(k.height),
                      static_cast<uint32_t>(k.model), 0};
  double values[9] = {k.fx, k.fy, k.ppx, k.ppy, k.coeffs[0], k.coeffs[1],
                      k.coeffs[2], k.coeffs[3], k.coeffs[4]};
  return message(INFO, stream, rectified ? 2 : 0, 0.0, head, sizeof(head), values,
                 sizeof(values));
}

std::vector<uint8_t> extrinsics_message(Stream stream, const rs2_extrinsics &e) {
  // librealsense stores the rotation column-major.
  double values[12];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) values[r * 3 + c] = e.rotation[c * 3 + r];
  for (int i = 0; i < 3; ++i) values[9 + i] = e.translation[i];
  return message(EXTRINSICS, stream, 0, 0.0, values, sizeof(values));
}

bool has_distortion(const rs2_intrinsics &k) {
  return std::any_of(std::begin(k.coeffs), std::end(k.coeffs), [](float c) { return c != 0.f; });
}



// Exposure-center stamp from per-frame metadata, as the ROS bridge does for IR:
// SENSOR_TIMESTAMP (mid-exposure) minus FRAME_TIMESTAMP, both wrapping 32-bit us.
bool exposure_center(const rs2::frame &f, double &stamp_s) {
  if (!f.supports_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP) ||
      !f.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP))
    return false;
  int64_t sensor = f.get_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP);
  int64_t frame = f.get_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP);
  int64_t delta = ((sensor - frame + (int64_t(1) << 31)) % (int64_t(1) << 32) + (int64_t(1) << 32)) %
                      (int64_t(1) << 32) -
                  (int64_t(1) << 31);
  if (delta < -200000 || delta > 200000) return false;
  stamp_s += delta * 1e-6;
  return true;
}

void send_all(int fd, const std::vector<uint8_t> &msg) {
  size_t sent = 0;
  while (sent < msg.size()) {
    ssize_t n = ::send(fd, msg.data() + sent, msg.size() - sent, 0);
    if (n <= 0) throw std::runtime_error("client disconnected");
    sent += static_cast<size_t>(n);
  }
}

std::string json_escape(const std::string &s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    if (static_cast<unsigned char>(c) >= 0x20) out += c;
  }
  return out;
}

struct Wanted {
  rs2_stream type;
  int index;
  rs2_format format;
  int width, height, fps;
  const char *label;
};

// Profile choice: exact request, else same stream at the requested size with
// any rate, else the closest size (video) / nearest rate (motion).
bool choose(const std::vector<rs2::stream_profile> &all, const Wanted &w, rs2::stream_profile &out) {
  const rs2::stream_profile *best = nullptr;
  double best_cost = 1e300;
  for (auto &p : all) {
    if (p.stream_type() != w.type || p.format() != w.format) continue;
    if (w.index > 0 && p.stream_index() != w.index) continue;
    double cost = std::abs(p.fps() - w.fps);
    if (auto v = p.as<rs2::video_stream_profile>())
      cost += 1000.0 * (std::abs(v.width() - w.width) + std::abs(v.height() - w.height));
    if (cost < best_cost) {
      best_cost = cost;
      best = &p;
    }
  }
  if (!best) return false;
  out = *best;
  return true;
}

std::string describe(const rs2::stream_profile &p) {
  std::ostringstream o;
  o << p.stream_name() << " " << rs2_format_to_string(p.format());
  if (auto v = p.as<rs2::video_stream_profile>()) o << " " << v.width() << "x" << v.height();
  o << " @ " << p.fps() << " Hz";
  return o.str();
}

}  // namespace

int main(int argc, char **argv) {
  Options opt;
  if (!parse(argc, argv, opt)) {
    usage(argv[0]);
    return 2;
  }
  std::signal(SIGINT, [](int) { g_stop = true; });
  std::signal(SIGTERM, [](int) { g_stop = true; });
  std::signal(SIGPIPE, SIG_IGN);

  try {
    rs2::context ctx;
    auto devices = ctx.query_devices();
    if (devices.size() == 0) {
      std::fprintf(stderr,
                   "No RealSense camera found. On macOS run this bridge with sudo; "
                   "a camera already opened by another program is also unavailable.\n");
      return 1;
    }
    rs2::device dev;
    for (auto &&d : devices) {
      if (opt.serial.empty() || opt.serial == d.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)) {
        dev = d;
        break;
      }
    }
    if (!dev) {
      std::fprintf(stderr, "No camera with serial %s.\n", opt.serial.c_str());
      return 1;
    }
    std::string name = dev.get_info(RS2_CAMERA_INFO_NAME);
    std::string serial = dev.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
    std::string firmware = dev.supports(RS2_CAMERA_INFO_FIRMWARE_VERSION)
                               ? dev.get_info(RS2_CAMERA_INFO_FIRMWARE_VERSION)
                               : "unknown";
    for (auto &&sensor : dev.query_sensors()) {
      if (sensor.supports(RS2_OPTION_GLOBAL_TIME_ENABLED))
        sensor.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, 1.f);
      if (sensor.supports(RS2_OPTION_EMITTER_ENABLED))
        sensor.set_option(RS2_OPTION_EMITTER_ENABLED, opt.emitter ? 1.f : 0.f);
    }
    // Exposure (seconds) actually applied per stream kind; 0 = automatic.
    double rgb_exposure_s = 0.0, ir_exposure_s = 0.0;
    for (auto &&sensor : dev.query_sensors()) {
      const bool color = sensor.is<rs2::color_sensor>(), depth = sensor.is<rs2::depth_sensor>();
      if (!(color || depth) || !sensor.supports(RS2_OPTION_ENABLE_AUTO_EXPOSURE)) continue;
      sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, opt.auto_exposure ? 1.f : 0.f);
      if (color && sensor.supports(RS2_OPTION_AUTO_EXPOSURE_PRIORITY))
        sensor.set_option(RS2_OPTION_AUTO_EXPOSURE_PRIORITY, 0.f);  // keep the frame rate fixed
      if (opt.auto_exposure || !sensor.supports(RS2_OPTION_EXPOSURE)) continue;
      // Units: RGB 100 us (UVC absolute exposure), the stereo module 1 us.
      const double unit_s = color ? 1e-4 : 1e-6;
      const rs2::option_range range = sensor.get_option_range(RS2_OPTION_EXPOSURE);
      float value = static_cast<float>(std::round(opt.exposure_ms * 1e-3 / unit_s));
      value = std::max(range.min, std::min(range.max, value));
      sensor.set_option(RS2_OPTION_EXPOSURE, value);
      const double applied = sensor.get_option(RS2_OPTION_EXPOSURE) * unit_s;
      (color ? rgb_exposure_s : ir_exposure_s) = applied;
      std::printf("%-8s exposure %.1f ms (manual)\n", color ? "RGB" : "IR", applied * 1e3);
    }
    if (opt.auto_exposure) std::printf("exposure automatic: frame timestamps, not exposure centers\n");

    std::vector<rs2::stream_profile> available;
    for (auto &&sensor : dev.query_sensors())
      for (auto &&p : sensor.get_stream_profiles()) available.push_back(p);
    if (opt.list) {
      std::printf("%s %s firmware %s offers:\n", name.c_str(), serial.c_str(), firmware.c_str());
      for (auto &p : available) std::printf("  %s\n", describe(p).c_str());
      return 0;
    }

    std::vector<Wanted> wanted;
    if (opt.ir) {
      wanted.push_back({RS2_STREAM_INFRARED, 1, RS2_FORMAT_Y8, opt.width, opt.height, opt.fps, "left IR"});
      wanted.push_back({RS2_STREAM_INFRARED, 2, RS2_FORMAT_Y8, opt.width, opt.height, opt.fps, "right IR"});
    }
    if (opt.color)
      wanted.push_back({RS2_STREAM_COLOR, 0, RS2_FORMAT_RGB8, opt.width, opt.height, opt.fps, "RGB"});
    if (opt.imu) {
      wanted.push_back({RS2_STREAM_GYRO, 0, RS2_FORMAT_MOTION_XYZ32F, 0, 0, opt.gyro_fps, "gyro"});
      wanted.push_back({RS2_STREAM_ACCEL, 0, RS2_FORMAT_MOTION_XYZ32F, 0, 0, opt.accel_fps, "accel"});
    }
    std::vector<rs2::stream_profile> chosen;
    rs2::stream_profile gyro_profile, accel_profile;
    for (auto &w : wanted) {
      rs2::stream_profile p;
      if (!choose(available, w, p)) {
        if (w.type == RS2_STREAM_GYRO || w.type == RS2_STREAM_ACCEL) {
          std::fprintf(stderr,
                       "This camera offers no %s stream here. On macOS the D455 motion module "
                       "needs librealsense built with HID support. Run with --list to see the "
                       "offered streams, or --no-imu to stream cameras only.\n",
                       w.label);
          return 1;
        }
        std::printf("warning: camera offers no %s stream; skipping it\n", w.label);
        continue;
      }
      std::printf("%-8s %s\n", w.label, describe(p).c_str());
      if (w.type == RS2_STREAM_GYRO) gyro_profile = p;
      if (w.type == RS2_STREAM_ACCEL) accel_profile = p;
      chosen.push_back(p);
    }
    if (opt.imu && gyro_profile.fps() < kMinImuHz) {
      std::fprintf(stderr, "The gyro runs at %d Hz here; zstudio needs at least %d Hz.\n",
                   gyro_profile.fps(), kMinImuHz);
      return 1;
    }
    if (chosen.empty()) {
      std::fprintf(stderr, "Nothing to stream. Run with --list to see what the camera offers.\n");
      return 1;
    }
    rs2::config cfg;
    cfg.enable_device(serial);
    for (auto &p : chosen) {
      if (auto v = p.as<rs2::video_stream_profile>())
        cfg.enable_stream(p.stream_type(), p.stream_index(), v.width(), v.height(), p.format(), p.fps());
      else
        cfg.enable_stream(p.stream_type(), p.stream_index(), p.format(), p.fps());
    }
    rs2::pipeline probe(ctx);
    if (!cfg.can_resolve(probe)) {
      std::fprintf(stderr,
                   "librealsense cannot run these streams together. Run with --list, then "
                   "adjust --size/--fps/--gyro-fps/--accel-fps (or --no-imu).\n");
      return 1;
    }

    // Per-stream calibration, all known before the first frame arrives.
    auto stream_of = [](const rs2::stream_profile &p) {
      return p.stream_type() == RS2_STREAM_COLOR ? RGB : p.stream_index() == 1 ? LEFT_IR : RIGHT_IR;
    };
    std::unique_ptr<zstudio::Rectifier> rectifier;
    std::vector<std::vector<uint8_t>> calibration;
    std::ostringstream streams_json;
    bool first = true, rgb_rectified = false;
    for (auto &p : chosen) {
      auto vp = p.as<rs2::video_stream_profile>();
      if (!vp) continue;
      Stream s = stream_of(p);
      rs2_intrinsics k = vp.get_intrinsics();
      bool rectify = s == RGB && opt.rectify && has_distortion(k);
      if (rectify) {
        const double d[5] = {k.coeffs[0], k.coeffs[1], k.coeffs[2], k.coeffs[3], k.coeffs[4]};
        rectifier.reset(new zstudio::Rectifier(k.width, k.height, k.fx, k.fy, k.ppx, k.ppy, d));
        rgb_rectified = true;
        std::fill(std::begin(k.coeffs), std::end(k.coeffs), 0.f);
        k.model = RS2_DISTORTION_NONE;
      }
      calibration.push_back(info_message(s, k, rectify));
      if (opt.imu) calibration.push_back(extrinsics_message(s, gyro_profile.get_extrinsics_to(p)));
      streams_json << (first ? "" : ",") << "{\"stream\":" << int(s) << ",\"width\":" << vp.width()
                   << ",\"height\":" << vp.height() << ",\"fps\":" << vp.fps()
                   << ",\"rectified\":" << (rectify ? "true" : "false") << "}";
      first = false;
    }

    Outbox outbox;
    ImuCombiner imu(outbox);
    std::atomic<uint64_t> frames{0}, imu_samples{0};
    std::atomic<bool> centered_ir{false};

    auto on_video = [&](const rs2::video_frame &f) {
      Stream stream = stream_of(f.get_profile());
      double stamp = f.get_timestamp() * 1e-3;
      uint16_t flags = 0;
      const double exposure_s = stream == RGB ? rgb_exposure_s : ir_exposure_s;
      if (stream != RGB && exposure_center(f, stamp)) {
        flags |= 1;  // IR: per-frame metadata
        centered_ir = true;
      } else if (exposure_s > 0.0) {
        stamp -= 0.5 * exposure_s;  // manual exposure: the stamp marks its end
        flags |= 1;
        if (stream != RGB) centered_ir = true;
      }
      uint32_t w = f.get_width(), h = f.get_height(), c = f.get_bytes_per_pixel();
      std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * c);
      const uint8_t *src = static_cast<const uint8_t *>(f.get_data());
      size_t stride = static_cast<size_t>(f.get_stride_in_bytes());
      if (stream == RGB && rectifier && rectifier->matches(w, h)) {
        rectifier->apply(src, stride, static_cast<int>(c), pixels.data());
      } else {
        for (uint32_t row = 0; row < h; ++row)
          std::memcpy(pixels.data() + static_cast<size_t>(row) * w * c, src + row * stride, w * c);
      }
      uint32_t head[4] = {w, h, c, static_cast<uint32_t>(std::lround(exposure_s * 1e6))};
      outbox.push(message(IMAGE, stream, flags, stamp, head, sizeof(head), pixels.data(),
                          pixels.size()),
                  true);
      ++frames;
    };
    auto on_frame = [&](const rs2::frame &frame) {
      if (auto set = frame.as<rs2::frameset>()) {
        for (auto &&f : set)
          if (auto v = f.as<rs2::video_frame>()) on_video(v);
      } else if (auto m = frame.as<rs2::motion_frame>()) {
        double t = m.get_timestamp() * 1e-3;
        if (m.get_profile().stream_type() == RS2_STREAM_GYRO) {
          imu.gyro(t, m.get_motion_data());
          ++imu_samples;
        } else {
          imu.accel(t, m.get_motion_data());
        }
      } else if (auto v = frame.as<rs2::video_frame>()) {
        on_video(v);
      }
    };

    rs2::pipeline pipe(ctx);
    pipe.start(cfg, on_frame);

    std::ostringstream hello;
    hello << "{\"name\":\"" << json_escape(name) << "\",\"serial\":\"" << json_escape(serial)
          << "\",\"firmware\":\"" << json_escape(firmware) << "\",\"librealsense\":\""
          << RS2_API_VERSION_STR << "\",\"emitter\":" << (opt.emitter ? "true" : "false")
          << ",\"rgb_rectified\":" << (rgb_rectified ? "true" : "false")
          << ",\"exposure_ms\":";
    if (opt.auto_exposure) hello << "null";
    else hello << rgb_exposure_s * 1e3;
    hello << ",\"stamps\":\"" << (opt.auto_exposure ? "frame timestamp" : "exposure center") << "\""
          << ",\"imu\":" << (opt.imu ? "true" : "false");
    if (opt.imu)
      hello << ",\"imu_hz\":" << gyro_profile.fps() << ",\"gyro_hz\":" << gyro_profile.fps()
            << ",\"accel_hz\":" << accel_profile.fps();
    hello << ",\"streams\":[" << streams_json.str() << "]}";
    const std::string hello_text = hello.str();

    int server = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(opt.port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // never exposed beyond this machine
    if (::bind(server, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::listen(server, 1) != 0) {
      std::perror("bind 127.0.0.1");
      pipe.stop();
      return 1;
    }
    std::printf("%s %s (firmware %s) streaming. In zstudio: Connect sensors -> "
                "Transport \"D455 (direct)\", port %d. Ctrl+C to stop.\n",
                name.c_str(), serial.c_str(), firmware.c_str(), opt.port);
    std::fflush(stdout);

    auto last_report = std::chrono::steady_clock::now();
    while (!g_stop) {
      pollfd p{server, POLLIN, 0};
      if (::poll(&p, 1, 500) <= 0) continue;
      int client = ::accept(server, nullptr, nullptr);
      if (client < 0) continue;
#ifdef SO_NOSIGPIPE  // macOS/BSD; Linux relies on SIGPIPE being ignored above
      ::setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
      ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      std::printf("zstudio connected\n");
      std::fflush(stdout);
      outbox.set_connected(true);
      try {
        send_all(client, message(HELLO, 0, 0, 0.0, hello_text.data(), hello_text.size()));
        for (auto &m : calibration) send_all(client, m);
        auto last_info = std::chrono::steady_clock::now();
        std::vector<uint8_t> msg;
        while (!g_stop) {
          if (outbox.pop(msg)) send_all(client, msg);
          auto now = std::chrono::steady_clock::now();
          if (now - last_info > std::chrono::seconds(2)) {
            for (auto &m : calibration) send_all(client, m);
            last_info = now;
          }
          if (now - last_report > std::chrono::seconds(10)) {
            double seconds = std::chrono::duration<double>(now - last_report).count();
            uint64_t dropped = outbox.take_dropped();
            std::printf("camera %.1f fps  IMU %.0f Hz  dropped images %llu  dropped IMU %llu%s\n",
                        frames.exchange(0) / seconds / std::max<size_t>(1, calibration.size() / (opt.imu ? 2 : 1)),
                        imu_samples.exchange(0) / seconds, (unsigned long long)dropped,
                        (unsigned long long)imu.take_dropped(),
                        opt.ir ? (centered_ir ? "  IR stamps exposure-centered" : "  IR stamps frame time") : "");
            std::fflush(stdout);
            last_report = now;
          }
        }
      } catch (const std::exception &) {
        std::printf("zstudio disconnected\n");
        std::fflush(stdout);
      }
      outbox.set_connected(false);
      ::close(client);
    }
    ::close(server);
    pipe.stop();
  } catch (const rs2::error &e) {
    std::fprintf(stderr, "RealSense error: %s (%s)\n", e.what(), e.get_failed_function().c_str());
    std::fprintf(stderr, "On macOS this bridge must run with sudo.\n");
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
