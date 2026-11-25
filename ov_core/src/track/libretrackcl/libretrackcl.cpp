/*
 * LibreTrackCL: an open-source OpenCL feature tracker for OpenVINS.
 * Copyright (C) 2025-2026 Joao Leonardo Silva Cotta
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "libretrackcl.h"

#define CL_TARGET_OPENCL_VERSION 120
#define CL_SILENCE_DEPRECATION // Apple marks OpenCL deprecated; it is still the portable choice
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "kernels.h"

namespace libretrackcl {

namespace {

constexpr int kWorkGroup = 64; ///< threads per tracked point (lk_track's reqd_work_group_size)

const char *error_name(cl_int code) {
  switch (code) {
  case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
  case CL_DEVICE_NOT_AVAILABLE: return "CL_DEVICE_NOT_AVAILABLE";
  case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
  case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
  case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
  case CL_IMAGE_FORMAT_NOT_SUPPORTED: return "CL_IMAGE_FORMAT_NOT_SUPPORTED";
  case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
  case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
  case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
  case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
  case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
  case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
  case CL_INVALID_IMAGE_SIZE: return "CL_INVALID_IMAGE_SIZE";
  case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
  case CL_INVALID_ARG_INDEX: return "CL_INVALID_ARG_INDEX";
  case CL_INVALID_ARG_VALUE: return "CL_INVALID_ARG_VALUE";
  case CL_INVALID_ARG_SIZE: return "CL_INVALID_ARG_SIZE";
  case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
  case CL_INVALID_WORK_ITEM_SIZE: return "CL_INVALID_WORK_ITEM_SIZE";
  case CL_INVALID_GLOBAL_WORK_SIZE: return "CL_INVALID_GLOBAL_WORK_SIZE";
  case CL_INVALID_OPERATION: return "CL_INVALID_OPERATION";
  default: return "CL error";
  }
}

void check(cl_int code, const char *what) {
  if (code != CL_SUCCESS)
    throw std::runtime_error(std::string("LibreTrackCL: ") + what + " failed: " + error_name(code) + " (" + std::to_string(code) +
                             ")");
}

std::string device_text(cl_device_id device, cl_device_info what) {
  size_t size = 0;
  clGetDeviceInfo(device, what, 0, nullptr, &size);
  std::string text(size, '\0');
  clGetDeviceInfo(device, what, size, &text[0], nullptr);
  while (!text.empty() && (text.back() == '\0' || std::isspace((unsigned char)text.back())))
    text.pop_back();
  return text;
}

std::string lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return (char)std::tolower(c); });
  return text;
}

/// A device buffer that only grows (per-call point arrays without per-frame allocations).
struct Buffer {
  cl_mem mem = nullptr;
  size_t bytes = 0;
  ~Buffer() {
    if (mem)
      clReleaseMemObject(mem);
  }
  void reserve(cl_context context, size_t need) {
    if (need <= bytes)
      return;
    if (mem)
      clReleaseMemObject(mem);
    cl_int err = CL_SUCCESS;
    mem = clCreateBuffer(context, CL_MEM_READ_WRITE, need, nullptr, &err);
    check(err, "clCreateBuffer");
    bytes = need;
  }
};

} // namespace

struct Device::Impl {
  cl_device_id device = nullptr;
  cl_context context = nullptr;
  cl_command_queue queue = nullptr;
  cl_program program = nullptr;
  cl_kernel pyr_down = nullptr;
  cl_kernel lk_track = nullptr;
  std::mutex mutex; ///< kernel arguments and the scratch buffers are shared state
  Buffer prev, next, status, error; ///< the point arrays of one track() call
  ~Impl() {
    if (lk_track)
      clReleaseKernel(lk_track);
    if (pyr_down)
      clReleaseKernel(pyr_down);
    if (program)
      clReleaseProgram(program);
    if (queue)
      clReleaseCommandQueue(queue);
    if (context)
      clReleaseContext(context);
  }
};

Device::Device() : impl(new Impl) {}
Device::~Device() = default;

std::shared_ptr<Device> Device::open() {
  cl_uint platforms = 0;
  if (clGetPlatformIDs(0, nullptr, &platforms) != CL_SUCCESS || platforms == 0)
    throw std::runtime_error("LibreTrackCL: no OpenCL platform (install a driver or an ICD such as PoCL)");
  std::vector<cl_platform_id> ids(platforms);
  check(clGetPlatformIDs(platforms, ids.data(), nullptr), "clGetPlatformIDs");
  struct Candidate {
    cl_device_id device;
    cl_platform_id platform;
    bool gpu;
    std::string name;
  };
  std::vector<Candidate> candidates;
  for (cl_platform_id platform : ids) {
    cl_uint count = 0;
    if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &count) != CL_SUCCESS || count == 0)
      continue;
    std::vector<cl_device_id> devices(count);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, count, devices.data(), nullptr);
    for (cl_device_id d : devices) {
      cl_device_type type = 0;
      cl_bool images = CL_FALSE;
      clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof type, &type, nullptr);
      clGetDeviceInfo(d, CL_DEVICE_IMAGE_SUPPORT, sizeof images, &images, nullptr);
      if (images) // the pyramids are images
        candidates.push_back({d, platform, (type & CL_DEVICE_TYPE_GPU) != 0, device_text(d, CL_DEVICE_NAME)});
    }
  }
  if (candidates.empty())
    throw std::runtime_error("LibreTrackCL: no OpenCL device with image support");
  const char *wanted = std::getenv("LIBRETRACKCL_DEVICE");
  const Candidate *pick = nullptr;
  if (wanted && *wanted) {
    for (const auto &c : candidates)
      if (lower(c.name).find(lower(wanted)) != std::string::npos) {
        pick = &c;
        break;
      }
    if (!pick)
      throw std::runtime_error(std::string("LibreTrackCL: no OpenCL device matches LIBRETRACKCL_DEVICE=") + wanted);
  } else {
    for (const auto &c : candidates)
      if (c.gpu) {
        pick = &c;
        break;
      }
    if (!pick)
      pick = &candidates.front();
  }

  std::shared_ptr<Device> device(new Device());
  Impl &d = *device->impl;
  d.device = pick->device;
  cl_int err = CL_SUCCESS;
  d.context = clCreateContext(nullptr, 1, &d.device, nullptr, nullptr, &err);
  check(err, "clCreateContext");
  d.queue = clCreateCommandQueue(d.context, d.device, 0, &err);
  check(err, "clCreateCommandQueue");
  const char *source = kKernelSource;
  d.program = clCreateProgramWithSource(d.context, 1, &source, nullptr, &err);
  check(err, "clCreateProgramWithSource");
  // 8x8 threads per point, each owning GRID x GRID window pixels: windows up to 8 * GRID
  static_assert(kWorkGroup == 64 && kMaxWindow <= 32, "the kernels' thread layout covers 32 x 32 windows");
  const std::string options = "-cl-std=CL1.2 -DWG=" + std::to_string(kWorkGroup) + " -DMAX_WIN=" + std::to_string(kMaxWindow) + " -DGRID=4";
  if (clBuildProgram(d.program, 1, &d.device, options.c_str(), nullptr, nullptr) != CL_SUCCESS) {
    size_t size = 0;
    clGetProgramBuildInfo(d.program, d.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
    std::string log(size, '\0');
    clGetProgramBuildInfo(d.program, d.device, CL_PROGRAM_BUILD_LOG, size, &log[0], nullptr);
    throw std::runtime_error("LibreTrackCL: kernels do not build on " + pick->name + ":\n" + log);
  }
  d.pyr_down = clCreateKernel(d.program, "pyr_down", &err);
  check(err, "clCreateKernel(pyr_down)");
  d.lk_track = clCreateKernel(d.program, "lk_track", &err);
  check(err, "clCreateKernel(lk_track)");
  size_t group = 0;
  clGetKernelWorkGroupInfo(d.lk_track, d.device, CL_KERNEL_WORK_GROUP_SIZE, sizeof group, &group, nullptr);
  if (group < (size_t)kWorkGroup)
    throw std::runtime_error("LibreTrackCL: " + pick->name + " runs at most " + std::to_string(group) +
                             " threads per group for the tracking kernel (needs " + std::to_string(kWorkGroup) + ")");
  char vendor[256] = {0}, version[256] = {0};
  clGetPlatformInfo(pick->platform, CL_PLATFORM_NAME, sizeof vendor - 1, vendor, nullptr);
  clGetDeviceInfo(d.device, CL_DEVICE_VERSION, sizeof version - 1, version, nullptr);
  std::string ver(version);
  while (!ver.empty() && std::isspace((unsigned char)ver.back()))
    ver.pop_back();
  device->description_ = pick->name + " (" + vendor + ", " + ver + ")";
  return device;
}

struct Pyramid::Impl {
  std::vector<cl_mem> levels;
  ~Impl() {
    for (cl_mem m : levels)
      if (m)
        clReleaseMemObject(m);
  }
};

Pyramid::Pyramid(std::shared_ptr<Device> device, int width, int height, int levels)
    : impl(new Impl), device_(std::move(device)) {
  if (!device_)
    throw std::invalid_argument("LibreTrackCL: Pyramid needs a device");
  if (width < 1 || height < 1)
    throw std::invalid_argument("LibreTrackCL: empty image");
  levels_ = std::max(1, std::min(levels, kMaxLevels));
  cl_image_format format;
  format.image_channel_order = CL_R;
  format.image_channel_data_type = CL_UNORM_INT8;
  int w = width, h = height;
  for (int l = 0; l < levels_; ++l) {
    if (l > 0) {
      // cv::pyrDown's size rule
      w = (w + 1) / 2;
      h = (h + 1) / 2;
    }
    if (w < 2 || h < 2) {
      levels_ = l;
      break;
    }
    cl_image_desc desc = {};
    desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    desc.image_width = (size_t)w;
    desc.image_height = (size_t)h;
    cl_int err = CL_SUCCESS;
    cl_mem mem = clCreateImage(device_->impl->context, CL_MEM_READ_WRITE, &format, &desc, nullptr, &err);
    check(err, "clCreateImage");
    impl->levels.push_back(mem);
    widths_.push_back(w);
    heights_.push_back(h);
  }
}

Pyramid::~Pyramid() = default;

int Pyramid::width(int level) const { return widths_.at((size_t)level); }
int Pyramid::height(int level) const { return heights_.at((size_t)level); }

void Pyramid::build(const uint8_t *pixels, size_t stride) {
  Device::Impl &d = *device_->impl;
  std::lock_guard<std::mutex> lock(d.mutex);
  const size_t origin[3] = {0, 0, 0};
  const size_t region[3] = {(size_t)widths_[0], (size_t)heights_[0], 1};
  check(clEnqueueWriteImage(d.queue, impl->levels[0], CL_TRUE, origin, region, stride, 0, pixels, 0, nullptr, nullptr),
        "clEnqueueWriteImage");
  for (int l = 1; l < levels_; ++l) {
    check(clSetKernelArg(d.pyr_down, 0, sizeof(cl_mem), &impl->levels[(size_t)l - 1]), "clSetKernelArg");
    check(clSetKernelArg(d.pyr_down, 1, sizeof(cl_mem), &impl->levels[(size_t)l]), "clSetKernelArg");
    const size_t local[2] = {8, 8};
    const size_t global[2] = {(size_t)(widths_[(size_t)l] + 7) / 8 * 8, (size_t)(heights_[(size_t)l] + 7) / 8 * 8};
    check(clEnqueueNDRangeKernel(d.queue, d.pyr_down, 2, nullptr, global, local, 0, nullptr, nullptr), "pyr_down");
  }
  // No wait: the queue is in order, so tracking that reads these levels runs after them; the
  // upload above is blocking, so the caller's pixels are no longer needed.
  check(clFlush(d.queue), "clFlush");
}

std::vector<uint8_t> Pyramid::read(int level) const {
  Device::Impl &d = *device_->impl;
  std::lock_guard<std::mutex> lock(d.mutex);
  std::vector<uint8_t> out((size_t)width(level) * (size_t)height(level));
  const size_t origin[3] = {0, 0, 0};
  const size_t region[3] = {(size_t)width(level), (size_t)height(level), 1};
  check(clEnqueueReadImage(d.queue, impl->levels.at((size_t)level), CL_TRUE, origin, region, (size_t)width(level), 0, out.data(), 0,
                           nullptr, nullptr),
        "clEnqueueReadImage");
  return out;
}

void track(const Pyramid &from, const Pyramid &to, const std::vector<Point> &prev, std::vector<Point> &next,
           std::vector<uint8_t> &status, std::vector<float> &error, const FlowOptions &options) {
  const size_t n = prev.size();
  next.resize(n, Point());
  status.assign(n, 0);
  error.assign(n, 0.f);
  if (n == 0)
    return;
  if (options.window < 3 || options.window > kMaxWindow || options.window % 2 == 0)
    throw std::invalid_argument("LibreTrackCL: the window must be odd, 3.." + std::to_string(kMaxWindow));
  if (from.device() != to.device())
    throw std::invalid_argument("LibreTrackCL: pyramids on different devices");
  if (from.width() != to.width() || from.height() != to.height())
    throw std::invalid_argument("LibreTrackCL: pyramids of different sizes");
  const int levels = std::max(1, std::min({options.levels, from.levels(), to.levels()}));
  if (options.finest_level < 0 || options.finest_level >= levels)
    throw std::invalid_argument("LibreTrackCL: finest_level must be below the levels used");
  Device::Impl &d = *from.device()->impl;
  std::lock_guard<std::mutex> lock(d.mutex);
  d.prev.reserve(d.context, n * sizeof(cl_float2));
  d.next.reserve(d.context, n * sizeof(cl_float2));
  d.status.reserve(d.context, n * sizeof(cl_uchar));
  d.error.reserve(d.context, n * sizeof(cl_float));

  std::vector<cl_float2> start(n), found(n);
  for (size_t i = 0; i < n; ++i) {
    start[i].s[0] = prev[i].x;
    start[i].s[1] = prev[i].y;
    found[i].s[0] = next[i].x; // the guesses go in, the tracks come out
    found[i].s[1] = next[i].y;
  }
  // One dispatch: each work-group runs its point through the whole pyramid, then back for the
  // forward-backward check. The host arrays outlive the single wait at the end, so nothing in
  // between blocks (every blocking call costs a full submit-and-wait).
  cl_kernel k = d.lk_track;
  cl_uint arg = 0;
  for (const Pyramid *pyramid : {&from, &to})
    for (int l = 0; l < 8; ++l) // unused slots repeat the coarsest level used; they are never read
      check(clSetKernelArg(k, arg++, sizeof(cl_mem), &pyramid->impl->levels[(size_t)std::min(l, levels - 1)]), "clSetKernelArg");
  const cl_int lv = levels, half = options.window / 2, iterations = options.iterations, photometric = options.photometric ? 1 : 0;
  const cl_float epsilon = options.epsilon, min_eigen = options.min_eigen, max_fb = options.max_fb_error > 0.f ? options.max_fb_error : 0.f;
  check(clSetKernelArg(k, arg++, sizeof(cl_int), &lv), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_mem), &d.prev.mem), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_mem), &d.next.mem), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_mem), &d.status.mem), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_mem), &d.error.mem), "clSetKernelArg");
  const cl_int finest = options.finest_level;
  check(clSetKernelArg(k, arg++, sizeof(cl_int), &finest), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_int), &half), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_int), &iterations), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_float), &epsilon), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_float), &min_eigen), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_int), &photometric), "clSetKernelArg");
  check(clSetKernelArg(k, arg++, sizeof(cl_float), &max_fb), "clSetKernelArg");
  try {
    check(clEnqueueWriteBuffer(d.queue, d.prev.mem, CL_FALSE, 0, n * sizeof(cl_float2), start.data(), 0, nullptr, nullptr), "write prev");
    check(clEnqueueWriteBuffer(d.queue, d.next.mem, CL_FALSE, 0, n * sizeof(cl_float2), found.data(), 0, nullptr, nullptr), "write next");
    const size_t local = kWorkGroup, global = n * (size_t)kWorkGroup;
    check(clEnqueueNDRangeKernel(d.queue, k, 1, nullptr, &global, &local, 0, nullptr, nullptr), "lk_track");
    check(clEnqueueReadBuffer(d.queue, d.next.mem, CL_FALSE, 0, n * sizeof(cl_float2), found.data(), 0, nullptr, nullptr), "read next");
    check(clEnqueueReadBuffer(d.queue, d.status.mem, CL_FALSE, 0, n, status.data(), 0, nullptr, nullptr), "read status");
    check(clEnqueueReadBuffer(d.queue, d.error.mem, CL_FALSE, 0, n * sizeof(cl_float), error.data(), 0, nullptr, nullptr), "read error");
    check(clFinish(d.queue), "clFinish");
  } catch (...) {
    clFinish(d.queue); // the queued copies use these host arrays: let them finish before they go
    throw;
  }
  for (size_t i = 0; i < n; ++i) {
    next[i].x = found[i].s[0];
    next[i].y = found[i].s[1];
  }
}

} // namespace libretrackcl
