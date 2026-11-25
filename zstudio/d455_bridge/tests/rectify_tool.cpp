// Test helper: rectify a raw interleaved 8-bit image with zstudio::Rectifier.
// Usage: rectify_tool W H C fx fy cx cy k1 k2 p1 p2 k3 < in.raw > out.raw
#include "../rectify.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 13) {
    std::fprintf(stderr, "usage: %s W H C fx fy cx cy k1 k2 p1 p2 k3 < in > out\n", argv[0]);
    return 2;
  }
  int w = std::atoi(argv[1]), h = std::atoi(argv[2]), c = std::atoi(argv[3]);
  double v[9];
  for (int i = 0; i < 9; ++i) v[i] = std::strtod(argv[4 + i], nullptr);
  std::vector<uint8_t> in(static_cast<size_t>(w) * h * c), out(in.size());
  if (std::fread(in.data(), 1, in.size(), stdin) != in.size()) return 1;
  zstudio::Rectifier(w, h, v[0], v[1], v[2], v[3], v + 4).apply(in.data(), static_cast<size_t>(w) * c, c, out.data());
  return std::fwrite(out.data(), 1, out.size(), stdout) == out.size() ? 0 : 1;
}
