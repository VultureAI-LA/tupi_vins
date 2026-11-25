// zstudio_d455_bridge: stream a RealSense D455 to zstudio without ROS.
//
// On macOS the system UVC driver owns the camera's video interfaces, so
// librealsense must run as root. Only this small process does; zstudio itself
// connects as the normal user over a loopback TCP socket ("D455 (direct)").
//
// Wire format (little-endian), one message per record:
//   header (24 B): char magic[4] = "ZD45", u8 type, u8 stream, u16 flags,
//                  u32 payload_bytes, u32 frame_set, f64 stamp_s
//                  frame_set (IMAGE): images delivered together share it (the
//                  left and right IR of one instant, RGB when synchronized);
//                  a slow client loses whole frame sets (outbox.h). 0 = none.
//   type 0 HELLO : UTF-8 JSON describing the device and the settings in use
//                  (also what it offers: "offers", and "config_error" when a
//                  CONFIG request could not be applied)
//   type 1 IMAGE : u32 width, u32 height, u32 channels, u32 exposure [us]
//                  (0 = unknown, e.g. auto-exposure), pixels
//   type 2 INFO  : u32 width, u32 height, u32 rs2_distortion, u32 reserved,
//                  f64 fx, fy, cx, cy, f64 coeffs[5]
//   type 3 IMU   : f64 gyro xyz [rad/s], f64 accel xyz [m/s^2] (imu_merge.h:
//                  "interpolate" = at the gyro rate, accelerometer linearly
//                  interpolated; "copy" = every gyro and accelerometer sample,
//                  each with the other's latest value)
//   type 4 EXTR  : f64 R[9] (row-major), f64 t[3]: IMU -> camera `stream`,
//                  p_camera = R * p_imu + t [m] (factory calibration)
//   type 5 CONFIG (client -> bridge): UTF-8 options, as on the command line
//                  (--port, --serial and --list excepted). They replace the
//                  streaming settings: options left out take their defaults.
//                  The bridge restarts streaming with them and answers with a
//                  new HELLO and calibration; a request it cannot apply keeps
//                  the previous settings and is named in HELLO "config_error".
// Streams: 0 = left IR (infra1), 1 = right IR (infra2), 2 = RGB.
// Image flags bit 0: the stamp is the exposure center (see "Exposure");
// otherwise it is the librealsense frame timestamp.
// INFO flags bit 1: the stream was rectified here to zero distortion.
// Stamps are librealsense global time (host clock), in seconds.
//
// Exposure: the camera's auto-exposure stays off; at 30 fps it lets RGB exposure
// grow to a whole frame (33 ms) and smears motion. RGB starts at --exposure-ms
// (10 ms, as zstudio's ROS D455 profile d455_launch.py sets it) and the bridge
// keeps the image bright itself (brightness.h): gain first, then exposure up to
// --max-exposure-ms (20 ms). --fixed-exposure or --gain hold RGB fixed; IR keeps
// the fixed --exposure-ms. --auto-exposure hands exposure back to the camera.
//
// Timestamps: the frame timestamp marks the end of exposure, so with exposure E
// the exposure center is stamp - E/2 (the relation the ROS ingress bridge
// measured from metadata). E is each frame's own exposure from its metadata
// when the camera reports it (RGB in 100 us units, the quirk that bridge
// verified), in every exposure mode, so it is exact even mid brightness change
// and under auto-exposure; otherwise E is the exposure set here, and under the
// camera's auto-exposure the stamps stay frame times. IR prefers its
// SENSOR_TIMESTAMP metadata. Each stream's clock and stamp source are printed
// when streaming starts and reported in HELLO "stamps".
//
// RGB is rectified exactly as the ROS ingress bridge does
// (cv2.initUndistortRectifyMap(K, D, I, K) with D as OpenCV plumb_bob), so both
// paths hand zcalib and OpenVINS the same virtual pinhole camera.

#include <librealsense2/rs.hpp>

#include "brightness.h"
#include "imu_merge.h"
#include "outbox.h"
#include "rectify.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};

enum MsgType : uint8_t { HELLO = 0, IMAGE = 1, INFO = 2, IMU = 3, EXTRINSICS = 4, CONFIG = 5 };
constexpr int kMinImuHz = 200;
constexpr size_t kMaxConfigBytes = 4096;
enum Stream : uint8_t { LEFT_IR = 0, RIGHT_IR = 1, RGB = 2 };

struct Options {
  int port = 47455;
  int width = 640, height = 480, fps = 30;
  int gyro_fps = 400, accel_fps = 200;
  zstudio::ImuMethod imu_method = zstudio::ImuMethod::Interpolate;
  bool ir = false, color = true, imu = true, emitter = false, list = false, rectify = true;
  bool right_ir = true;  // with ir: also the right IR (--left-ir streams the left one alone)
  bool auto_exposure = false, fixed_exposure = false;
  double exposure_ms = 10.0, max_exposure_ms = 20.0;
  int gain = -1;  // --gain: fixed RGB gain; -1 = brightness control (or the camera's gain)
  std::string serial;

  // The settings a CONFIG request may change.
  bool same_streaming(const Options &o) const {
    return width == o.width && height == o.height && fps == o.fps && gyro_fps == o.gyro_fps &&
           accel_fps == o.accel_fps && imu_method == o.imu_method && ir == o.ir && right_ir == o.right_ir &&
           color == o.color &&
           imu == o.imu && emitter == o.emitter && rectify == o.rectify && auto_exposure == o.auto_exposure &&
           fixed_exposure == o.fixed_exposure && exposure_ms == o.exposure_ms &&
           max_exposure_ms == o.max_exposure_ms && gain == o.gain;
  }
};

void usage(const char *argv0) {
  std::printf(
      "Usage: sudo %s [options]\n"
      "  --port N          loopback TCP port (default 47455)\n"
      "  --size WxH        IR and RGB resolution (default 640x480)\n"
      "  --fps N           camera rate (default 30)\n"
      "  --gyro-fps N      gyro rate, 200 or 400 (default 400)\n"
      "  --accel-fps N     accelerometer rate, 100 or 200 (default 200)\n"
      "  --imu-method M    interpolate: the accelerometer interpolated to each gyro sample,\n"
      "                    at the gyro rate (default); copy: every gyro and accelerometer\n"
      "                    sample with the other's latest value (realsense-ros \"copy\")\n"
      "  --ir              also stream the left/right IR pair (off by default)\n"
      "  --left-ir         also stream the left IR alone (a USB 2 link offers no right IR)\n"
      "  --no-color        do not stream RGB\n"
      "  --no-imu          stream cameras only (the IMU is required otherwise)\n"
      "  --no-rectify-color  publish raw RGB with its distortion model\n"
      "  --exposure-ms X   RGB and IR exposure (default 10, as the ROS D455 profile); the\n"
      "                    bridge keeps RGB bright with gain, then longer exposure\n"
      "  --max-exposure-ms X  longest RGB exposure brightness control may use (default 20;\n"
      "                    more light, more motion blur)\n"
      "  --gain G          fixed RGB gain, no brightness control\n"
      "  --fixed-exposure  no brightness control: --exposure-ms at the camera's gain\n"
      "  --auto-exposure   let the camera choose exposure (more blur, uncentered stamps)\n"
      "  --emitter         keep the IR dot projector on (off by default: the\n"
      "                    dots are static in the image and confuse tracking)\n"
      "  --serial S        pick a camera when several are connected\n"
      "  --list            print the stream profiles this camera offers and exit\n"
      "zstudio can change the streaming settings while the bridge runs (Connect\n"
      "sensors -> RealSense D455). A camera stream the device does not offer is\n"
      "skipped with a warning; a missing or slower-than-200 Hz IMU is an error unless\n"
      "--no-imu is given.\n",
      argv0);
}

// Command-line options (or a CONFIG request: `runtime`, which may not change the
// port, the camera or --list). On failure `error` says why.
bool parse(const std::vector<std::string> &args, Options &o, bool runtime, std::string &error) {
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &a = args[i];
    const char *value = nullptr;
    auto take = [&]() {
      if (i + 1 >= args.size()) {
        error = a + " needs a value";
        return false;
      }
      value = args[++i].c_str();
      return true;
    };
    if (runtime && (a == "--port" || a == "--serial" || a == "--list")) {
      error = a + " is a start-up option";
      return false;
    }
    if (a == "--port") {
      if (!take()) return false;
      o.port = std::atoi(value);
    } else if (a == "--size") {
      if (!take() || std::sscanf(value, "%dx%d", &o.width, &o.height) != 2) {
        error = "--size needs WxH";
        return false;
      }
    } else if (a == "--fps") {
      if (!take()) return false;
      o.fps = std::atoi(value);
    } else if (a == "--gyro-fps") {
      if (!take()) return false;
      o.gyro_fps = std::atoi(value);
    } else if (a == "--accel-fps") {
      if (!take()) return false;
      o.accel_fps = std::atoi(value);
    } else if (a == "--imu-method") {
      if (!take()) return false;
      if (!zstudio::parse_imu_method(value, o.imu_method)) {
        error = std::string("--imu-method is interpolate or copy, not ") + value;
        return false;
      }
    } else if (a == "--ir") {
      o.ir = true;
      o.right_ir = true;
    } else if (a == "--left-ir") {
      o.ir = true;
      o.right_ir = false;
    } else if (a == "--no-color") o.color = false;
    else if (a == "--no-imu") o.imu = false;
    else if (a == "--no-rectify-color") o.rectify = false;
    else if (a == "--emitter") o.emitter = true;
    else if (a == "--auto-exposure") o.auto_exposure = true;
    else if (a == "--exposure-ms") {
      if (!take()) return false;
      o.exposure_ms = std::atof(value);
    } else if (a == "--max-exposure-ms") {
      if (!take()) return false;
      o.max_exposure_ms = std::atof(value);
    } else if (a == "--fixed-exposure") o.fixed_exposure = true;
    else if (a == "--gain") {
      if (!take()) return false;
      o.gain = std::atoi(value);
    } else if (a == "--serial") {
      if (!take()) return false;
      o.serial = value;
    } else if (a == "--list") o.list = true;
    else {
      error = "unknown option " + a;
      return false;
    }
  }
  if (!(o.port > 0 && o.port < 65536 && o.width > 0 && o.height > 0 && o.fps > 0 && o.accel_fps > 0)) {
    error = "port, size, fps and rates must be positive";
    return false;
  }
  char text[160];
  const double frame_ms = 1000.0 / o.fps;
  if (o.auto_exposure && (o.fixed_exposure || o.gain >= 0)) {
    error = "--fixed-exposure and --gain set a manual exposure; drop --auto-exposure";
    return false;
  }
  if (!o.auto_exposure && !(o.exposure_ms > 0.0 && o.exposure_ms <= frame_ms)) {
    std::snprintf(text, sizeof(text), "--exposure-ms must be in (0, %.1f] (one frame at %d fps)", frame_ms, o.fps);
    error = text;
    return false;
  }
  if (!o.auto_exposure && !o.fixed_exposure && o.gain < 0 &&
      !(o.max_exposure_ms >= o.exposure_ms && o.max_exposure_ms <= frame_ms)) {
    std::snprintf(text, sizeof(text), "--max-exposure-ms must be in [--exposure-ms, %.1f] at %d fps", frame_ms,
                  o.fps);
    error = text;
    return false;
  }
  if (o.imu && o.gyro_fps < kMinImuHz) {
    std::snprintf(text, sizeof(text), "--gyro-fps must be at least %d Hz", kMinImuHz);
    error = text;
    return false;
  }
  return true;
}

// A CONFIG request: the startup port and camera, every other setting from `text`.
bool runtime_options(const std::string &text, const Options &startup, Options &out, std::string &error) {
  std::vector<std::string> args;
  std::istringstream words(text);
  for (std::string w; words >> w;) args.push_back(w);
  Options o;
  o.port = startup.port;
  o.serial = startup.serial;
  if (!parse(args, o, true, error)) return false;
  out = o;
  return true;
}

std::vector<uint8_t> message(MsgType type, uint8_t stream, uint16_t flags, double stamp,
                             const void *payload, size_t bytes, const void *extra = nullptr,
                             size_t extra_bytes = 0, uint32_t frame_set = 0) {
  std::vector<uint8_t> out(24 + bytes + extra_bytes);
  uint32_t total = static_cast<uint32_t>(bytes + extra_bytes), reserved = frame_set;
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

using zstudio::Outbox;

// Pairs the motion frames into IMU records (imu_merge.h) for the outbox.
class ImuCombiner {
public:
  explicit ImuCombiner(Outbox &out) : out_(out) {}
  void reset(zstudio::ImuMethod method) {
    std::lock_guard<std::mutex> lock(mutex_);
    dropped_before_ += merger_.dropped();
    merger_ = zstudio::ImuMerger(method);
  }
  void gyro(double t, const rs2_vector &v) {
    std::lock_guard<std::mutex> lock(mutex_);
    merger_.gyro(t, v.x, v.y, v.z, ready_);
    flush();
  }
  void accel(double t, const rs2_vector &v) {
    std::lock_guard<std::mutex> lock(mutex_);
    merger_.accel(t, v.x, v.y, v.z, ready_);
    flush();
  }
  uint64_t take_dropped() {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t total = dropped_before_ + merger_.dropped();
    const uint64_t d = total - reported_;
    reported_ = total;
    return d;
  }

private:
  void flush() {
    for (const zstudio::CombinedImu &s : ready_) {
      const double data[6] = {s.gyro[0], s.gyro[1], s.gyro[2], s.accel[0], s.accel[1], s.accel[2]};
      out_.push(message(IMU, 0, 0, s.t, data, sizeof(data)), false);
    }
    ready_.clear();
  }
  Outbox &out_;
  std::mutex mutex_;
  zstudio::ImuMerger merger_{zstudio::ImuMethod::Interpolate};
  std::vector<zstudio::CombinedImu> ready_;
  uint64_t dropped_before_ = 0, reported_ = 0;
};

// Keeps the RGB image near the target level with zstudio::brightness_step().
// The frame callback hands over a mean level every few frames; set_option is a
// USB control transfer, so this thread applies it and the callback never
// blocks on the camera. Levels measured while a change is being applied are
// discarded, and kSettle frames pass before the next measurement, so every
// level the controller sees shows the latest setting (brightness.h needs that).
//
// Options must be changed on the device instance the pipeline streams from
// (attach() takes its color sensor): the instance queried before
// pipeline::start cannot power the camera while the pipeline holds it, and
// librealsense then fails with "failed to set power state".
class RgbBrightness {
public:
  RgbBrightness(const zstudio::BrightnessLimits &limits, double unit_s, double exposure_s, double gain)
      : limits_(limits), unit_s_(unit_s) {
    state_.exposure_s = exposure_s;
    state_.gain = gain;
    exposure_s_ = exposure_s;
    gain_ = gain;
    thread_ = std::thread([this] { run(); });
  }
  ~RgbBrightness() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }
  // The streaming device's color sensor. False (and why()) when this host
  // cannot change it while streaming; the level is still measured then.
  bool attach(rs2::sensor sensor) {
    try {
      const double exposure = sensor.get_option(RS2_OPTION_EXPOSURE) * unit_s_;
      const double gain = sensor.get_option(RS2_OPTION_GAIN);
      sensor.set_option(RS2_OPTION_GAIN, static_cast<float>(gain));  // proves runtime control works
      state_.exposure_s = exposure;
      state_.gain = gain;
      exposure_s_ = exposure;
      gain_ = gain;
    } catch (const rs2::error &e) {
      why_ = e.what();
      return false;
    }
    sensor_ = std::move(sensor);
    attached_ = true;
    return true;
  }
  const std::string &why() const { return why_; }
  // From the frame callback, with the frame as the camera delivered it.
  void frame(const uint8_t *data, int width, int height, size_t stride, int channels) {
    const uint64_t n = ++frames_;
    if (n % kEvery != 0) return;
    const double level = zstudio::mean_level(data, width, height, stride, channels);
    level_now_ = level;
    if (!attached_ || disabled_ || n < settle_until_.load()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      level_ = level;
      fresh_ = true;
    }
    cv_.notify_one();
  }
  uint64_t frames() const { return frames_.load(); }
  double level_now() const { return level_now_.load(); }
  // Exposure applied to the frames arriving now (stamp centering, IMAGE header).
  double exposure_s() const { return exposure_s_.load(); }
  std::string report(bool fixed_at_start) const {
    const double level = level_now_.load(), exposure = exposure_s_.load(), gain = gain_.load();
    const bool limited = level > 0.0 && level * 1.2 < limits_.target && gain >= limits_.gain_max &&
                         exposure >= limits_.max_s - 0.5 * unit_s_;
    char text[240];
    std::snprintf(text, sizeof(text), "  RGB %.1f ms gain %.0f level %.0f/255%s", exposure * 1e3, gain, level,
                  disabled_          ? " (brightness control off after errors)"
                  : fixed_at_start   ? " (set at start-up; it cannot change while streaming here)"
                  : limited          ? " (darker than wanted at the limits; --max-exposure-ms allows more)"
                                     : "");
    return text;
  }

private:
  static constexpr uint64_t kEvery = 3;   // measure every 3rd frame (10 Hz at 30 fps)
  static constexpr uint64_t kSettle = 6;  // frames between a change and the next measurement
  void run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      cv_.wait(lock, [this] { return stop_ || fresh_; });
      if (stop_) return;
      fresh_ = false;
      const double level = level_;
      settle_until_ = std::numeric_limits<uint64_t>::max();  // no measurements while the camera changes
      lock.unlock();
      const bool changed = adjust(level);
      lock.lock();
      fresh_ = false;  // a level measured meanwhile predates the change
      settle_until_ = frames_.load() + (changed ? kSettle : 0);
    }
  }
  // One control step; returns whether the camera setting (may have) changed.
  bool adjust(double level) {
    level_seen_ = level;
    zstudio::BrightnessState next = state_;
    if (!zstudio::brightness_step(limits_, level, next)) {
      state_ = next;  // the controller's memory (hold, step size) moves on regardless
      return false;
    }
    try {
      if (next.gain != state_.gain) sensor_.set_option(RS2_OPTION_GAIN, static_cast<float>(next.gain));
      if (next.exposure_s != state_.exposure_s)  // on the option's 100 us grid already
        sensor_.set_option(RS2_OPTION_EXPOSURE, static_cast<float>(std::round(next.exposure_s / unit_s_)));
      state_ = next;
    } catch (const rs2::error &e) {
      std::printf("RGB brightness control: %s\n", e.what());
      try {  // a partial change: continue from what the camera reports
        state_.exposure_s = sensor_.get_option(RS2_OPTION_EXPOSURE) * unit_s_;
        state_.gain = sensor_.get_option(RS2_OPTION_GAIN);
      } catch (const rs2::error &) {
      }
      if (++failures_ >= 5) {
        disabled_ = true;
        std::printf("RGB brightness control off after repeated errors; RGB keeps %.1f ms gain %.0f\n",
                    state_.exposure_s * 1e3, state_.gain);
      }
      std::fflush(stdout);
    }
    exposure_s_ = state_.exposure_s;
    gain_ = state_.gain;
    return true;
  }

  rs2::sensor sensor_;
  const zstudio::BrightnessLimits limits_;
  const double unit_s_;
  zstudio::BrightnessState state_{};  // the controller thread's view
  std::atomic<double> exposure_s_{0.0}, gain_{0.0}, level_seen_{0.0}, level_now_{0.0};
  std::atomic<uint64_t> frames_{0}, settle_until_{0};
  std::atomic<bool> disabled_{false}, attached_{false};
  std::string why_;
  int failures_ = 0;
  std::mutex mutex_;
  std::condition_variable cv_;
  double level_ = 0.0;
  bool fresh_ = false, stop_ = false;
  std::thread thread_;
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

// The exposure a frame was actually taken with, from its metadata. The RGB
// (UVC) camera reports it in 100 us units, the stereo module in us: the unit
// quirk zstudio's ROS bridge verified against SENSOR_TIMESTAMP on hardware.
bool frame_exposure(const rs2::frame &f, bool rgb, double &seconds) {
  if (!f.supports_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE)) return false;
  seconds = static_cast<double>(f.get_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE)) * (rgb ? 1e-4 : 1e-6);
  return seconds > 0.0 && seconds < 0.2;
}

const char *domain_name(rs2_timestamp_domain domain) {
  switch (domain) {
  case RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME: return "global time (camera clock mapped to the host)";
  case RS2_TIMESTAMP_DOMAIN_HARDWARE_CLOCK: return "camera hardware clock";
  case RS2_TIMESTAMP_DOMAIN_SYSTEM_TIME: return "HOST ARRIVAL TIME (no camera timestamps: USB delay and jitter)";
  default: return "unknown clock";
  }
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

// Reads exactly `size` bytes the client has started sending; false when it
// closed the connection or stalled for `timeout_ms`.
bool recv_all(int fd, void *data, size_t size, int timeout_ms) {
  auto *out = static_cast<uint8_t *>(data);
  size_t got = 0;
  while (got < size) {
    pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, timeout_ms) <= 0) return false;
    const ssize_t n = ::recv(fd, out + got, size - got, 0);
    if (n <= 0) return false;
    got += static_cast<size_t>(n);
  }
  return true;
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

std::string json_list(const std::set<int> &values) {
  std::ostringstream o;
  o << "[";
  bool first = true;
  for (int v : values) {
    o << (first ? "" : ",") << v;
    first = false;
  }
  o << "]";
  return o.str();
}

// One streaming configuration of the camera. start() applies Options to the
// sensors and starts the pipeline; stop() ends it. A CONFIG request from
// zstudio re-runs start() with new Options: start-up takes the same path.
class Camera {
public:
  Camera(rs2::context &ctx, rs2::device dev, Outbox &outbox) : ctx_(ctx), dev_(std::move(dev)), outbox_(outbox) {
    name_ = dev_.get_info(RS2_CAMERA_INFO_NAME);
    serial_ = dev_.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
    firmware_ = dev_.supports(RS2_CAMERA_INFO_FIRMWARE_VERSION) ? dev_.get_info(RS2_CAMERA_INFO_FIRMWARE_VERSION)
                                                                 : "unknown";
    // "3.2", "2.1", ...: on a USB 2 link the camera offers fewer modes, and no right IR.
    usb_ = dev_.supports(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR) ? dev_.get_info(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR) : "";
    for (auto &&sensor : dev_.query_sensors())
      for (auto &&p : sensor.get_stream_profiles()) available_.push_back(p);
  }
  ~Camera() { stop(); }
  Camera(const Camera &) = delete;
  Camera &operator=(const Camera &) = delete;

  const std::string &name() const { return name_; }
  const std::string &serial() const { return serial_; }
  const std::string &firmware() const { return firmware_; }
  const std::string &usb() const { return usb_; }
  bool usb2() const { return !usb_.empty() && usb_[0] == '2'; }
  const std::vector<rs2::stream_profile> &available() const { return available_; }
  bool streaming() const { return streaming_; }

  // Applies `opt` and starts streaming; on failure nothing streams and `error` says why.
  bool start(const Options &opt, std::string &error) {
    stop();
    try {
      if (!configure(opt, error)) return false;
      if (brightness_ && !runtime_brightness_) settle_by_restart(opt);
    } catch (const rs2::error &e) {
      error = std::string("RealSense: ") + e.what();
      brightness_.reset();
      return false;
    }
    return true;
  }

  void stop() {
    if (streaming_) {
      try {
        pipe_.stop();
      } catch (const rs2::error &) {
      }
      streaming_ = false;
    }
    brightness_.reset();  // after the pipeline: no callback uses it any more
  }

  // HELLO for the settings in use; `config_error` names a rejected CONFIG request.
  // "stamps" says how the image stamps were made, once the first frame showed it.
  std::vector<uint8_t> hello(const std::string &config_error) const {
    std::string text = hello_;
    const std::string token = "@STAMPS@";
    const size_t at = text.find(token);
    if (at != std::string::npos) text.replace(at, token.size(), json_escape(stamps_summary()));
    if (!config_error.empty()) text.insert(text.size() - 1, ",\"config_error\":\"" + json_escape(config_error) + "\"");
    return message(HELLO, 0, 0, 0.0, text.data(), text.size());
  }
  const std::vector<std::vector<uint8_t>> &calibration() const { return calibration_; }

  std::string report(double seconds) {
    char text[512], ir[96] = "";
    if (opt_.ir) {
      // The IR exposure is fixed (no brightness control): a dark image costs features, so show it.
      const double level = ir_level_.load();
      std::snprintf(ir, sizeof(ir), "  IR %s, %.1f ms, level %.0f/255%s",
                    centered_ir_ ? "stamps exposure-centered" : "stamps frame time", ir_exposure_s_ * 1e3, level,
                    level > 0.0 && level < 50.0 ? " (dark: raise --exposure-ms or add light)" : "");
    }
    std::snprintf(text, sizeof(text), "camera %.1f fps  IMU %.0f Hz  dropped images %llu  dropped IMU %llu%s%s",
                  frames_.exchange(0) / seconds / std::max<size_t>(1, video_streams_),
                  imu_samples_.exchange(0) / seconds, (unsigned long long)outbox_.take_dropped(),
                  (unsigned long long)imu_.take_dropped(), ir,
                  brightness_ ? brightness_->report(!runtime_brightness_).c_str() : "");
    return text;
  }

private:
  // Mean RGB level once a restarted stream has settled: skips ~10 frames, then
  // averages the controller's measurements for ~0.3 s. Negative without frames.
  double measure_level() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    const uint64_t first = brightness_->frames() + 10;
    while (brightness_->frames() < first) {
      if (std::chrono::steady_clock::now() > deadline) return -1.0;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    double sum = 0.0;
    for (int i = 0; i < 4; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(80));
      sum += brightness_->level_now();
    }
    return sum / 4.0;
  }

  // This host's librealsense cannot change RGB options while streaming, so the
  // controller cannot run: settle the brightness once, at start-up, restarting
  // the stream with the next setting (at most twice; each restart is a gap of
  // about a second). Too dark: full gain first, then the exposure that reaches
  // the target within the blur budget. Too bright: less gain, then shorter
  // exposure. The steps use the D455's measured response: the level grows about
  // as gain^1.3 and, after the camera's gamma, exposure^0.65.
  void settle_by_restart(const Options &opt) {
    std::printf("RGB brightness: options cannot change while streaming here (%s); setting them at start-up\n",
                brightness_->why().c_str());
    for (int attempt = 0; attempt < 2; ++attempt) {
      const double level = measure_level();
      if (level <= 0.0) return;
      const double ratio = limits_.target / level;
      if (ratio < 1.3 && ratio > 1.0 / 1.5) return;  // within the controller's hold band
      double gain = rgb_gain_, exposure = rgb_exposure_s_;
      if (ratio > 1.0) {
        if (gain < limits_.gain_max)
          gain = limits_.gain_max;
        else
          exposure = std::min(limits_.max_s, exposure * std::pow(ratio, 1.0 / 0.65));
      } else {
        if (gain > limits_.gain_min)
          gain = std::max(limits_.gain_min, std::round(gain * std::pow(ratio, 1.0 / 1.3)));
        else
          exposure = std::max(limits_.min_s, exposure * std::pow(ratio, 1.0 / 0.65));
      }
      exposure = std::round(exposure / limits_.exposure_unit_s) * limits_.exposure_unit_s;
      if (gain == rgb_gain_ && std::abs(exposure - rgb_exposure_s_) < 0.5 * limits_.exposure_unit_s) return;
      std::printf("RGB brightness: level %.0f/255 at %.1f ms gain %.0f; restarting with %.1f ms gain %.0f\n", level,
                  rgb_exposure_s_ * 1e3, rgb_gain_, exposure * 1e3, gain);
      std::fflush(stdout);
      start_gain_ = gain;
      start_exposure_s_ = exposure;
      std::string error;
      stop();
      if (!configure(opt, error)) throw std::runtime_error("camera restart failed: " + error);
      if (runtime_brightness_) return;  // the controller can take over after all
    }
  }

  bool configure(const Options &opt, std::string &error) {
    imu_corrected_ = false;
    for (auto &&sensor : dev_.query_sensors()) {
      if (sensor.supports(RS2_OPTION_GLOBAL_TIME_ENABLED)) sensor.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, 1.f);
      if (sensor.supports(RS2_OPTION_EMITTER_ENABLED))
        sensor.set_option(RS2_OPTION_EMITTER_ENABLED, opt.emitter ? 1.f : 0.f);
      // The IMU's factory calibration (scale, bias, axis alignment), applied by
      // librealsense. Uncorrected, an accelerometer scale error of ~1 % looks like
      // a bias that changes as the camera turns, and VIO drifts with it.
      if (opt.imu && sensor.is<rs2::motion_sensor>() && sensor.supports(RS2_OPTION_ENABLE_MOTION_CORRECTION)) {
        sensor.set_option(RS2_OPTION_ENABLE_MOTION_CORRECTION, 1.f);
        imu_corrected_ = sensor.get_option(RS2_OPTION_ENABLE_MOTION_CORRECTION) > 0.5f;
      }
    }
    if (opt.imu)
      std::printf("IMU      %s\n", imu_corrected_ ? "factory calibration applied (motion correction on)"
                                                  : "raw: this camera offers no motion correction");
    // Exposure (seconds) actually applied per stream kind; 0 = automatic.
    rgb_exposure_s_ = ir_exposure_s_ = 0.0;
    rgb_gain_ = -1.0;
    bool controlled = false;  // the bridge keeps RGB bright (brightness.h)
    for (auto &&sensor : dev_.query_sensors()) {
      const bool color = sensor.is<rs2::color_sensor>(), depth = sensor.is<rs2::depth_sensor>();
      if (!(color || depth) || !sensor.supports(RS2_OPTION_ENABLE_AUTO_EXPOSURE)) continue;
      sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, opt.auto_exposure ? 1.f : 0.f);
      if (color && sensor.supports(RS2_OPTION_AUTO_EXPOSURE_PRIORITY))
        sensor.set_option(RS2_OPTION_AUTO_EXPOSURE_PRIORITY, 0.f);  // keep the frame rate fixed
      if (opt.auto_exposure || !sensor.supports(RS2_OPTION_EXPOSURE)) continue;
      // Units: RGB 100 us (UVC absolute exposure), the stereo module 1 us.
      const double unit_s = color ? 1e-4 : 1e-6;
      const rs2::option_range range = sensor.get_option_range(RS2_OPTION_EXPOSURE);
      auto units = [&](double seconds) {
        return std::max(range.min, std::min(range.max, static_cast<float>(std::round(seconds / unit_s))));
      };
      const bool has_gain = color && sensor.supports(RS2_OPTION_GAIN);
      controlled = has_gain && opt.gain < 0 && !opt.fixed_exposure;
      // A controlled RGB camera may start from where the last start-up settled
      // (never beyond this configuration's longest exposure).
      const double longest_s = std::max(opt.exposure_ms, opt.max_exposure_ms) * 1e-3;
      const double start_s = controlled && start_exposure_s_ > 0.0 ? std::min(start_exposure_s_, longest_s)
                                                                   : opt.exposure_ms * 1e-3;
      sensor.set_option(RS2_OPTION_EXPOSURE, units(start_s));
      const double applied = sensor.get_option(RS2_OPTION_EXPOSURE) * unit_s;
      (color ? rgb_exposure_s_ : ir_exposure_s_) = applied;
      if (!color) {
        std::printf("IR       exposure %.1f ms (fixed)\n", applied * 1e3);
        continue;
      }
      const rs2::option_range gain = has_gain ? sensor.get_option_range(RS2_OPTION_GAIN) : rs2::option_range{};
      if (has_gain && opt.gain >= 0)
        sensor.set_option(RS2_OPTION_GAIN, std::max(gain.min, std::min(gain.max, static_cast<float>(opt.gain))));
      if (controlled && start_gain_ >= 0.0)
        sensor.set_option(RS2_OPTION_GAIN, std::max(gain.min, std::min(gain.max, static_cast<float>(start_gain_))));
      if (has_gain) rgb_gain_ = sensor.get_option(RS2_OPTION_GAIN);
      if (controlled) {
        // All on the option's grid: brightness_step() moves in whole units.
        const double preferred = units(opt.exposure_ms * 1e-3) * unit_s;
        const double ceiling = std::round(opt.max_exposure_ms * 1e-3 / unit_s) * unit_s;
        limits_ = zstudio::BrightnessLimits{};
        limits_.preferred_s = preferred;
        limits_.max_s = std::max(preferred, std::min(static_cast<double>(range.max) * unit_s, ceiling));
        limits_.min_s = std::min(preferred, std::max(static_cast<double>(range.min), 1.0) * unit_s);
        limits_.gain_min = gain.min;
        limits_.gain_max = gain.max;
        limits_.exposure_unit_s = unit_s;
        std::printf("RGB      exposure %.1f ms gain %.0f; brightness control: gain %.0f-%.0f, then exposure up "
                    "to %.1f ms\n",
                    applied * 1e3, rgb_gain_, gain.min, gain.max, limits_.max_s * 1e3);
      } else if (has_gain) {
        std::printf("RGB      exposure %.1f ms, gain %.0f (fixed)\n", applied * 1e3,
                    sensor.get_option(RS2_OPTION_GAIN));
      } else {
        std::printf("RGB      exposure %.1f ms (fixed; no gain control on this camera)\n", applied * 1e3);
      }
    }
    if (opt.auto_exposure) std::printf("exposure automatic: frame timestamps, not exposure centers\n");

    std::vector<Wanted> wanted;
    if (opt.ir) {
      wanted.push_back({RS2_STREAM_INFRARED, 1, RS2_FORMAT_Y8, opt.width, opt.height, opt.fps, "left IR"});
      if (opt.right_ir)
        wanted.push_back({RS2_STREAM_INFRARED, 2, RS2_FORMAT_Y8, opt.width, opt.height, opt.fps, "right IR"});
    }
    if (opt.color) wanted.push_back({RS2_STREAM_COLOR, 0, RS2_FORMAT_RGB8, opt.width, opt.height, opt.fps, "RGB"});
    if (opt.imu) {
      wanted.push_back({RS2_STREAM_GYRO, 0, RS2_FORMAT_MOTION_XYZ32F, 0, 0, opt.gyro_fps, "gyro"});
      wanted.push_back({RS2_STREAM_ACCEL, 0, RS2_FORMAT_MOTION_XYZ32F, 0, 0, opt.accel_fps, "accel"});
    }
    std::vector<rs2::stream_profile> chosen;
    rs2::stream_profile gyro_profile, accel_profile;
    for (auto &w : wanted) {
      rs2::stream_profile p;
      if (!choose(available_, w, p)) {
        if (w.type == RS2_STREAM_GYRO || w.type == RS2_STREAM_ACCEL) {
          error = std::string("this camera offers no ") + w.label +
                  " stream here. On macOS the D455 motion module needs librealsense built with HID "
                  "support. Run with --list to see the offered streams, or --no-imu to stream cameras only";
          return false;
        }
        // Name what librealsense does offer for it (another format, or nothing at all).
        std::string offered;
        for (auto &q : available_)
          if (q.stream_type() == w.type && (w.index <= 0 || q.stream_index() == w.index))
            offered += (offered.empty() ? "" : ", ") + describe(q);
        std::string note = offered.empty() ? " (librealsense lists no such stream)" : " (offered: " + offered + ")";
        if (usb2()) note += "; the camera is on a USB " + usb_ + " link, use a USB 3 port and cable";
        std::printf("warning: camera offers no %s stream in %s; skipping it%s\n", w.label, rs2_format_to_string(w.format),
                    note.c_str());
        continue;
      }
      std::printf("%-8s %s\n", w.label, describe(p).c_str());
      if (w.type == RS2_STREAM_GYRO) gyro_profile = p;
      if (w.type == RS2_STREAM_ACCEL) accel_profile = p;
      chosen.push_back(p);
    }
    if (opt.imu && gyro_profile.fps() < kMinImuHz) {
      error = "the gyro runs at " + std::to_string(gyro_profile.fps()) + " Hz here; zstudio needs at least " +
              std::to_string(kMinImuHz) + " Hz";
      return false;
    }
    if (chosen.empty()) {
      error = "nothing to stream; run with --list to see what the camera offers";
      return false;
    }
    rs2::config cfg;
    cfg.enable_device(serial_);
    for (auto &p : chosen) {
      if (auto v = p.as<rs2::video_stream_profile>())
        cfg.enable_stream(p.stream_type(), p.stream_index(), v.width(), v.height(), p.format(), p.fps());
      else
        cfg.enable_stream(p.stream_type(), p.stream_index(), p.format(), p.fps());
    }
    rs2::pipeline probe(ctx_);
    if (!cfg.can_resolve(probe)) {
      error = "librealsense cannot run these streams together; run with --list, then adjust "
              "--size/--fps/--gyro-fps/--accel-fps (or --no-imu)";
      return false;
    }

    // Per-stream calibration, all known before the first frame arrives.
    rectifier_.reset();
    calibration_.clear();
    video_streams_ = 0;
    std::ostringstream streams_json;
    bool first = true, rgb_rectified = false;
    for (auto &p : chosen) {
      auto vp = p.as<rs2::video_stream_profile>();
      if (!vp) continue;
      ++video_streams_;
      Stream s = stream_of(p);
      rs2_intrinsics k = vp.get_intrinsics();
      bool rectify = s == RGB && opt.rectify && has_distortion(k);
      if (rectify) {
        const double d[5] = {k.coeffs[0], k.coeffs[1], k.coeffs[2], k.coeffs[3], k.coeffs[4]};
        rectifier_.reset(new zstudio::Rectifier(k.width, k.height, k.fx, k.fy, k.ppx, k.ppy, d));
        rgb_rectified = true;
        std::fill(std::begin(k.coeffs), std::end(k.coeffs), 0.f);
        k.model = RS2_DISTORTION_NONE;
      }
      calibration_.push_back(info_message(s, k, rectify));
      if (opt.imu) calibration_.push_back(extrinsics_message(s, gyro_profile.get_extrinsics_to(p)));
      streams_json << (first ? "" : ",") << "{\"stream\":" << int(s) << ",\"width\":" << vp.width()
                   << ",\"height\":" << vp.height() << ",\"fps\":" << vp.fps()
                   << ",\"rectified\":" << (rectify ? "true" : "false") << "}";
      first = false;
    }

    imu_.reset(opt.imu_method);
    centered_ir_ = false;
    {
      std::lock_guard<std::mutex> lock(notes_mutex_);
      for (StampNote &note : notes_) note = StampNote{};  // report the new streams' stamps afresh
    }
    // Created before the pipeline so the frame callback always sees it.
    if (controlled && opt.color) brightness_.reset(new RgbBrightness(limits_, 1e-4, rgb_exposure_s_, rgb_gain_));
    opt_ = opt;
    pipe_ = rs2::pipeline(ctx_);
    rs2::pipeline_profile active = pipe_.start(cfg, [this](const rs2::frame &frame) { on_frame(frame); });
    streaming_ = true;
    runtime_brightness_ = true;
    if (brightness_) {
      // Options change on the streaming device instance, not on dev_ (see RgbBrightness).
      rs2::sensor color;
      for (auto &&sensor : active.get_device().query_sensors())
        if (sensor.is<rs2::color_sensor>()) color = sensor;
      runtime_brightness_ = color && brightness_->attach(color);
    }

    // What zstudio needs to know about the stream, and what it may ask for.
    std::set<int> gyro_rates, accel_rates;
    bool infrared = false;
    for (auto &p : available_) {
      if (p.stream_type() == RS2_STREAM_GYRO) gyro_rates.insert(p.fps());
      if (p.stream_type() == RS2_STREAM_ACCEL) accel_rates.insert(p.fps());
      infrared |= p.stream_type() == RS2_STREAM_INFRARED;
    }
    const int imu_hz = opt.imu_method == zstudio::ImuMethod::Copy ? gyro_profile.fps() + accel_profile.fps()
                                                                  : gyro_profile.fps();
    std::ostringstream hello;
    hello << "{\"name\":\"" << json_escape(name_) << "\",\"serial\":\"" << json_escape(serial_)
          << "\",\"firmware\":\"" << json_escape(firmware_) << "\",\"usb\":\"" << json_escape(usb_)
          << "\",\"librealsense\":\"" << RS2_API_VERSION_STR
          << "\",\"config\":true,\"emitter\":" << (opt.emitter ? "true" : "false")
          << ",\"rgb_rectified\":" << (rgb_rectified ? "true" : "false") << ",\"exposure_ms\":";
    if (opt.auto_exposure)
      hello << "null";
    else
      hello << rgb_exposure_s_ * 1e3;
    hello << ",\"exposure_control\":\"" << (opt.auto_exposure ? "camera" : brightness_ ? "auto-gain" : "fixed")
          << "\"";
    if (brightness_) hello << ",\"max_exposure_ms\":" << limits_.max_s * 1e3;
    hello << ",\"stamps\":\"@STAMPS@\""  // filled in by hello() from the frames seen
          << ",\"imu\":" << (opt.imu ? "true" : "false");
    if (opt.imu)
      hello << ",\"imu_hz\":" << imu_hz << ",\"gyro_hz\":" << gyro_profile.fps()
            << ",\"accel_hz\":" << accel_profile.fps() << ",\"imu_method\":\""
            << zstudio::imu_method_name(opt.imu_method) << "\""
            << ",\"imu_corrected\":" << (imu_corrected_ ? "true" : "false");
    hello << ",\"streams\":[" << streams_json.str() << "]"
          << ",\"offers\":{\"gyro_hz\":" << json_list(gyro_rates) << ",\"accel_hz\":" << json_list(accel_rates)
          << ",\"infrared\":" << (infrared ? "true" : "false") << "}}";
    hello_ = hello.str();
    return true;
  }

  // How a stream's stamps are made (clock + centering), printed when it changes.
  void note_stamps(Stream stream, rs2_timestamp_domain domain, const char *source) {
    std::lock_guard<std::mutex> lock(notes_mutex_);
    StampNote &note = notes_[stream];
    if (note.source == source && note.domain == domain) return;
    note.source = source;
    note.domain = domain;
    if (++note.changes > 8) return;  // a camera that alternates must not flood the console
    std::printf("%-8s stamps: %s; %s\n", stream == RGB ? "RGB" : stream == LEFT_IR ? "left IR" : "right IR",
                note.source.c_str(), domain_name(domain));
    std::fflush(stdout);
  }

  std::string stamps_summary() const {
    std::lock_guard<std::mutex> lock(notes_mutex_);
    for (Stream s : {RGB, LEFT_IR, RIGHT_IR}) {
      const StampNote &note = notes_[s];
      if (note.domain >= 0)
        return note.source + "; " + domain_name(static_cast<rs2_timestamp_domain>(note.domain));
    }
    return opt_.auto_exposure ? "frame timestamp (until the first frame)" : "exposure center (until the first frame)";
  }

  static Stream stream_of(const rs2::stream_profile &p) {
    return p.stream_type() == RS2_STREAM_COLOR ? RGB : p.stream_index() == 1 ? LEFT_IR : RIGHT_IR;
  }

  // frame_set: shared by the images librealsense delivered together (0: none).
  void on_video(const rs2::video_frame &f, uint32_t frame_set) {
    Stream stream = stream_of(f.get_profile());
    const bool rgb = stream == RGB;
    double stamp = f.get_timestamp() * 1e-3;
    uint16_t flags = 0;
    // The exposure this frame was taken with: its metadata when the camera
    // reports it (exact in every exposure mode, also mid brightness change),
    // else the exposure set here (none under the camera's auto-exposure).
    double exposure_s = 0.0;
    const bool measured = frame_exposure(f, rgb, exposure_s);
    if (!measured) exposure_s = !rgb ? ir_exposure_s_ : brightness_ ? brightness_->exposure_s() : rgb_exposure_s_;
    const char *source = "frame timestamp (exposure unknown)";
    if (!rgb && exposure_center(f, stamp)) {
      flags |= 1;
      source = "exposure center (sensor timestamp)";
    } else if (exposure_s > 0.0) {
      stamp -= 0.5 * exposure_s;  // the frame timestamp marks the end of exposure
      flags |= 1;
      source = measured ? "exposure center (per-frame exposure)" : "exposure center (set exposure)";
    }
    if (!rgb && (flags & 1)) centered_ir_ = true;
    note_stamps(stream, f.get_frame_timestamp_domain(), source);
    uint32_t w = f.get_width(), h = f.get_height(), c = f.get_bytes_per_pixel();
    std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * c);
    const uint8_t *src = static_cast<const uint8_t *>(f.get_data());
    size_t stride = static_cast<size_t>(f.get_stride_in_bytes());
    if (stream == RGB && brightness_)
      brightness_->frame(src, static_cast<int>(w), static_cast<int>(h), stride, static_cast<int>(c));
    if (stream == LEFT_IR && ir_frames_++ % 3 == 0)  // the IR brightness the report shows
      ir_level_ = zstudio::mean_level(src, static_cast<int>(w), static_cast<int>(h), stride, static_cast<int>(c));
    if (stream == RGB && rectifier_ && rectifier_->matches(w, h)) {
      rectifier_->apply(src, stride, static_cast<int>(c), pixels.data());
    } else {
      for (uint32_t row = 0; row < h; ++row)
        std::memcpy(pixels.data() + static_cast<size_t>(row) * w * c, src + row * stride, w * c);
    }
    uint32_t head[4] = {w, h, c, static_cast<uint32_t>(std::lround(exposure_s * 1e6))};
    outbox_.push(message(IMAGE, stream, flags, stamp, head, sizeof(head), pixels.data(), pixels.size(), frame_set), true,
                 frame_set);
    ++frames_;
  }

  // A new frame-set number (never 0): the images of one set are kept or dropped together.
  uint32_t next_frame_set() {
    uint32_t id = ++frame_sets_;
    return id != 0 ? id : ++frame_sets_;
  }

  void on_frame(const rs2::frame &frame) {
    if (auto set = frame.as<rs2::frameset>()) {
      const uint32_t id = next_frame_set();
      for (auto &&f : set)
        if (auto v = f.as<rs2::video_frame>()) on_video(v, id);
    } else if (auto m = frame.as<rs2::motion_frame>()) {
      double t = m.get_timestamp() * 1e-3;
      if (m.get_profile().stream_type() == RS2_STREAM_GYRO) {
        imu_.gyro(t, m.get_motion_data());
        ++imu_samples_;
      } else {
        imu_.accel(t, m.get_motion_data());
      }
    } else if (auto v = frame.as<rs2::video_frame>()) {
      on_video(v, next_frame_set());
    }
  }

  rs2::context &ctx_;
  rs2::device dev_;
  Outbox &outbox_;
  std::string name_, serial_, firmware_, usb_;
  std::vector<rs2::stream_profile> available_;
  Options opt_;
  rs2::pipeline pipe_;
  bool streaming_ = false;
  ImuCombiner imu_{outbox_};
  std::unique_ptr<zstudio::Rectifier> rectifier_;
  std::atomic<uint32_t> frame_sets_{0};
  std::atomic<uint64_t> ir_frames_{0};
  std::atomic<double> ir_level_{0.0};
  std::unique_ptr<RgbBrightness> brightness_;
  std::vector<std::vector<uint8_t>> calibration_;
  std::string hello_;
  struct StampNote {
    std::string source;
    int domain = -1;
    int changes = 0;
  };
  mutable std::mutex notes_mutex_;
  StampNote notes_[3];  // by Stream
  size_t video_streams_ = 0;
  double rgb_exposure_s_ = 0.0, ir_exposure_s_ = 0.0, rgb_gain_ = -1.0;
  bool imu_corrected_ = false;  // librealsense applies the IMU's factory calibration
  zstudio::BrightnessLimits limits_{};
  bool runtime_brightness_ = true;  // options can change while streaming (else: set at start-up)
  // Where a start-up without runtime control settled (kept across restarts: same room).
  double start_gain_ = -1.0, start_exposure_s_ = 0.0;
  std::atomic<uint64_t> frames_{0}, imu_samples_{0};
  std::atomic<bool> centered_ir_{false};
};

// Applies a CONFIG request: restart streaming with its settings, or keep the
// previous ones (and say why in `config_error`) when they cannot be applied.
void apply_config(Camera &camera, Options &current, const Options &startup, const std::string &text,
                  std::string &config_error) {
  Options next;
  std::string error;
  if (!runtime_options(text, startup, next, error)) {
    std::printf("zstudio settings rejected (%s): %s\n", error.c_str(), text.c_str());
    config_error = error;
    return;
  }
  config_error.clear();
  if (next.same_streaming(current) && camera.streaming()) return;
  std::printf("zstudio settings: %s\n", text.empty() ? "(defaults)" : text.c_str());
  if (camera.start(next, error)) {
    current = next;
    return;
  }
  std::printf("could not apply them (%s); restoring the previous settings\n", error.c_str());
  config_error = error;
  std::string again;
  if (!camera.start(current, again)) throw std::runtime_error("camera restart failed: " + again);
}

}  // namespace

int main(int argc, char **argv) {
  Options opt;
  std::string error;
  const std::vector<std::string> args(argv + 1, argv + argc);
  if (std::find(args.begin(), args.end(), "--help") != args.end() ||
      std::find(args.begin(), args.end(), "-h") != args.end()) {
    usage(argv[0]);
    return 0;
  }
  if (!parse(args, opt, false, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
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
    Outbox outbox;
    Camera camera(ctx, dev, outbox);
    if (opt.list) {
      std::printf("%s %s firmware %s offers:\n", camera.name().c_str(), camera.serial().c_str(),
                  camera.firmware().c_str());
      for (auto &p : camera.available()) std::printf("  %s\n", describe(p).c_str());
      return 0;
    }
    if (!camera.start(opt, error)) {
      std::fprintf(stderr, "%s.\n", error.c_str());
      return 1;
    }
    const Options startup = opt;
    std::string config_error;

    int server = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(opt.port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // never exposed beyond this machine
    if (::bind(server, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(server, 1) != 0) {
      std::perror("bind 127.0.0.1");
      return 1;
    }
    std::printf("%s %s (firmware %s, USB %s) streaming. In zstudio: Connect sensors -> "
                "RealSense D455, port %d. Ctrl+C to stop.\n",
                camera.name().c_str(), camera.serial().c_str(), camera.firmware().c_str(),
                camera.usb().empty() ? "?" : camera.usb().c_str(), opt.port);
    if (camera.usb2())
      std::printf("warning: the camera is on a USB %s link (480 Mb/s): it offers fewer modes and no right IR. Use a "
                  "USB 3 port and a USB 3 cable, plugged in firmly in one go.\n",
                  camera.usb().c_str());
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
        std::vector<uint8_t> hello_sent = camera.hello(config_error);
        send_all(client, hello_sent);
        for (auto &m : camera.calibration()) send_all(client, m);
        auto last_info = std::chrono::steady_clock::now();
        std::vector<uint8_t> msg;
        while (!g_stop) {
          // zstudio may send its camera settings (CONFIG) at any time.
          pollfd in{client, POLLIN, 0};
          if (::poll(&in, 1, 0) > 0) {
            uint8_t head[24];
            if (!recv_all(client, head, sizeof(head), 1000) || std::memcmp(head, "ZD45", 4) != 0)
              throw std::runtime_error("client disconnected");
            uint32_t bytes = 0;
            std::memcpy(&bytes, head + 8, 4);
            if (bytes > kMaxConfigBytes) throw std::runtime_error("oversized client message");
            std::string payload(bytes, '\0');
            if (bytes && !recv_all(client, &payload[0], bytes, 1000)) throw std::runtime_error("client disconnected");
            if (head[4] == CONFIG) {
              outbox.set_connected(false);  // nothing from the old settings after the new HELLO
              apply_config(camera, opt, startup, payload, config_error);
              outbox.set_connected(true);
              hello_sent = camera.hello(config_error);
              send_all(client, hello_sent);
              for (auto &m : camera.calibration()) send_all(client, m);
              std::fflush(stdout);
            }
          }
          if (outbox.pop(msg)) send_all(client, msg);
          auto now = std::chrono::steady_clock::now();
          if (now - last_info > std::chrono::seconds(2)) {
            std::vector<uint8_t> hello_now = camera.hello(config_error);
            if (hello_now != hello_sent) {  // e.g. the first frame showed how stamps are made
              send_all(client, hello_now);
              hello_sent = std::move(hello_now);
            }
            for (auto &m : camera.calibration()) send_all(client, m);
            last_info = now;
          }
          if (now - last_report > std::chrono::seconds(10)) {
            const double seconds = std::chrono::duration<double>(now - last_report).count();
            std::printf("%s\n", camera.report(seconds).c_str());
            std::fflush(stdout);
            last_report = now;
          }
        }
      } catch (const rs2::error &) {
        throw;
      } catch (const std::exception &e) {
        const std::string why = e.what();
        if (why.rfind("camera restart failed", 0) == 0) throw;
        std::printf("zstudio disconnected\n");
        std::fflush(stdout);
      }
      outbox.set_connected(false);
      ::close(client);
    }
    ::close(server);
    camera.stop();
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
