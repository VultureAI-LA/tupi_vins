// The D455 bridge's single-client send queue.
//
// Live consumers want the newest images, not a backlog, so images are bounded:
// at most max_images wait, and when a slower client lets them pile up the
// oldest *frame set* goes -- every image librealsense delivered together (the
// left and right IR of one instant, with RGB when the pipeline synchronized
// it). Dropping the single oldest image instead starves whichever stream lands
// first in each burst and splits stereo pairs, which stereo tracking cannot
// use. A frame set already partly sent is never dropped, so the client never
// gets half of one. Calibration and IMU messages are never dropped.
//
// Header-only and free of librealsense so it is unit tested
// (tests/outbox_test.cpp); zstudio_d455_bridge pushes from the librealsense
// callbacks and its network thread pops.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

namespace zstudio {

class Outbox {
public:
  /// max_images: images allowed to wait, at least one frame set (3: two IR and RGB).
  explicit Outbox(size_t max_images = 6) : max_images_(max_images < 3 ? 3 : max_images) {}

  /// Queues a message. group: the frame set an image belongs to (0: none, the image alone).
  void push(std::vector<uint8_t> msg, bool image, uint32_t group = 0) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!connected_) return;
    if (image) {
      while (images_ >= max_images_ && drop_oldest_set(group)) {
      }
      ++images_;
    }
    queue_.push_back({std::move(msg), image, image ? group : 0});
    cv_.notify_one();
  }

  void set_connected(bool connected) {
    std::lock_guard<std::mutex> lock(mutex_);
    connected_ = connected;
    queue_.clear();
    images_ = 0;
    sending_ = 0;
  }

  /// The next message; false after 100 ms without one.
  bool pop(std::vector<uint8_t> &msg) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, std::chrono::milliseconds(100), [&] { return !queue_.empty(); });
    if (queue_.empty()) return false;
    Item &front = queue_.front();
    if (front.image) {
      --images_;
      sending_ = front.group;  // the rest of this frame set must follow
    }
    msg = std::move(front.bytes);
    queue_.pop_front();
    return true;
  }

  /// Images dropped since the last call.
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
    uint32_t group;
  };

  // Drops every queued image of the oldest frame set that is neither being sent nor the one
  // being added (`adding`); an image without a set (group 0) goes alone. False if none is left.
  bool drop_oldest_set(uint32_t adding) {
    for (const Item &item : queue_) {
      if (!item.image || (item.group != 0 && (item.group == adding || item.group == sending_))) continue;
      const uint32_t victim = item.group;
      const Item *single = &item;
      for (auto it = queue_.begin(); it != queue_.end();) {
        if (it->image && (victim != 0 ? it->group == victim : &*it == single)) {
          it = queue_.erase(it);
          --images_;
          ++dropped_;
          if (victim == 0) break;
        } else {
          ++it;
        }
      }
      return true;
    }
    return false;
  }

  const size_t max_images_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Item> queue_;
  size_t images_ = 0;
  uint32_t sending_ = 0;  // the frame set whose first image was popped last
  uint64_t dropped_ = 0;
  bool connected_ = false;
};

}  // namespace zstudio
