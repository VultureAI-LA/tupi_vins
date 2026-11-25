// The D455 bridge's send queue (outbox.h): a client slower than the cameras gets complete frame
// sets from every stream, never one IR camera starved or a stereo pair split.
#include "../outbox.h"

#include <cstdio>
#include <map>
#include <set>
#include <utility>

namespace {

int failures = 0;
#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__);                       \
      std::printf(__VA_ARGS__);                                                \
      std::printf("\n");                                                       \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

enum : uint8_t { LEFT = 0, RIGHT = 1, RGB = 2, IMU = 9 };

std::vector<uint8_t> msg(uint8_t stream, uint32_t group) {
  return {stream, static_cast<uint8_t>(group), static_cast<uint8_t>(group >> 8), static_cast<uint8_t>(group >> 16)};
}
uint8_t stream_of(const std::vector<uint8_t> &m) { return m[0]; }
uint32_t group_of(const std::vector<uint8_t> &m) { return m[1] | (m[2] << 8) | (m[3] << 16); }

void push_set(zstudio::Outbox &box, uint32_t group) {
  box.push(msg(LEFT, group), true, group);
  box.push(msg(RIGHT, group), true, group);
  box.push(msg(RGB, group), true, group);
}

// A backlog keeps the newest frame sets whole, and nothing but images is ever dropped.
void test_backlog() {
  zstudio::Outbox box(6);
  box.set_connected(true);
  for (uint32_t g = 1; g <= 10; ++g) {
    push_set(box, g);
    box.push(msg(IMU, 0), false);
  }
  CHECK(box.take_dropped() == 24, "8 sets of 3 dropped");
  std::map<uint32_t, int> images;
  int imu = 0;
  std::vector<uint8_t> m;
  while (box.pop(m)) {
    if (stream_of(m) == IMU) ++imu;
    else ++images[group_of(m)];
  }
  CHECK(imu == 10, "%d of 10 IMU messages", imu);
  CHECK(images.size() == 2 && images[9] == 3 && images[10] == 3, "kept: %zu sets, the newest two whole", images.size());
}

// The frame set being sent is finished even when newer sets crowd the queue.
void test_partly_sent_set_is_finished() {
  zstudio::Outbox box(6);
  box.set_connected(true);
  push_set(box, 1);
  push_set(box, 2);
  std::vector<uint8_t> m;
  box.pop(m);  // left IR of set 1 is on its way
  CHECK(stream_of(m) == LEFT && group_of(m) == 1, "first out: left IR of set 1");
  push_set(box, 3);
  push_set(box, 4);
  box.pop(m);
  CHECK(group_of(m) == 1 && stream_of(m) == RIGHT, "the right IR of set 1 follows (got stream %d of set %u)", stream_of(m),
        group_of(m));
  box.pop(m);
  CHECK(group_of(m) == 1 && stream_of(m) == RGB, "then its RGB");
}

// A client slower than 90 images/s still gets every stream in complete sets.
void test_slow_client_is_served_fairly() {
  for (int per_period : {1, 2}) {  // the client takes 1 or 2 images while 3 arrive
    zstudio::Outbox box(6);
    box.set_connected(true);
    std::map<uint8_t, int> got;
    std::map<uint32_t, std::set<uint8_t>> sets;
    const int periods = 3000;
    std::vector<uint8_t> m;
    for (int k = 1; k <= periods; ++k) {
      push_set(box, static_cast<uint32_t>(k));
      for (int i = 0; i < per_period && box.pop(m); ++i) {
        ++got[stream_of(m)];
        sets[group_of(m)].insert(stream_of(m));
      }
    }
    while (box.pop(m)) {
      ++got[stream_of(m)];
      sets[group_of(m)].insert(stream_of(m));
    }
    int split = 0;
    for (auto &s : sets) split += s.second.size() != 3;
    std::printf("[outbox] client at %d of 3 images per frame: left %d right %d RGB %d of %d, %d split sets\n", per_period,
                got[LEFT], got[RIGHT], got[RGB], periods, split);
    CHECK(got[LEFT] == got[RIGHT] && got[RIGHT] == got[RGB], "streams served unequally: %d %d %d", got[LEFT], got[RIGHT],
          got[RGB]);
    CHECK(got[LEFT] * 3 >= periods * per_period - 3, "the client was not kept busy: %d sets", got[LEFT]);
    CHECK(split == 0, "%d frame sets arrived incomplete", split);
  }
}

// Images without a set (group 0, e.g. RGB the pipeline did not synchronize) go one at a time,
// and a disconnected outbox takes nothing.
void test_ungrouped_and_disconnected() {
  zstudio::Outbox box(3);
  box.push(msg(RGB, 0), true, 0);
  std::vector<uint8_t> m;
  CHECK(!box.pop(m), "queued while disconnected");
  box.set_connected(true);
  for (int i = 0; i < 5; ++i) box.push(msg(RGB, 0), true, 0);
  CHECK(box.take_dropped() == 2, "two single images dropped");
}

}  // namespace

int main() {
  test_backlog();
  test_partly_sent_set_is_finished();
  test_slow_client_is_served_fairly();
  test_ungrouped_and_disconnected();
  std::printf(failures ? "[FAILED] %d checks\n" : "[PASS] D455 bridge outbox\n", failures);
  return failures ? 1 : 0;
}
