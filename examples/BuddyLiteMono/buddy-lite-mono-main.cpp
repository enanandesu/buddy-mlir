//===- buddy-lite-mono-main.cpp - Lite-Mono Tiny inference ----------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "mlir/ExecutionEngine/CRunnerUtils.h"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "lite-mono-config.h"

namespace {
using Clock = std::chrono::steady_clock;
using Tensor = StridedMemRefType<float, 4>;
using Parameters = StridedMemRefType<float, 1>;
constexpr int64_t PIXELS = HEIGHT * WIDTH;

extern "C" void _mlir_ciface_forward(Tensor *, Parameters *, Tensor *);

std::vector<float> readTensor(const std::string &path, int64_t count) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
  if (!file || file.tellg() != bytes)
    throw std::runtime_error("Missing or wrong length: " + path);
  std::vector<float> data(count);
  if (!file.seekg(0).read(reinterpret_cast<char *>(data.data()), bytes))
    throw std::runtime_error("Cannot read " + path);
  return data;
}

void checkDisparity(const Tensor &disp) {
  if (!disp.basePtr || !disp.data || disp.offset != 0)
    throw std::runtime_error("Invalid disparity buffer");
  const int64_t shape[] = {1, 1, HEIGHT, WIDTH};
  int64_t stride = 1;
  for (int i = 3; i >= 0; --i) {
    if (disp.sizes[i] != shape[i] || disp.strides[i] != stride)
      throw std::runtime_error("Expected contiguous NCHW disparity");
    stride *= shape[i];
  }
}

double elapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}
} // namespace

int main(int argc, char **argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--params-sha256") {
    std::cout << PARAMETER_SHA256 << '\n';
    return 0;
  }
  int repeat = 0;
  if (argc == 6 && std::string_view(argv[4]) == "--repeat") {
    std::string_view value(argv[5]);
    auto result = std::from_chars(value.begin(), value.end(), repeat);
    if (result.ec != std::errc{} || result.ptr != value.end() || repeat < 1)
      throw std::invalid_argument("--repeat expects a positive integer");
  } else if (argc != 4) {
    throw std::invalid_argument(
        "Usage: buddy-lite-mono-run PARAMS INPUT DISP0 [--repeat N]\n"
        "       buddy-lite-mono-run --params-sha256");
  }

  auto start = Clock::now();
  auto params = readTensor(argv[1], PARAMETER_COUNT);
  std::cout << "weights_ms=" << elapsedMs(start) << '\n';
  auto input = readTensor(argv[2], 3 * PIXELS);
  Parameters packed{params.data(), params.data(), 0, {PARAMETER_COUNT}, {1}};
  Tensor image{input.data(),
               input.data(),
               0,
               {1, 3, HEIGHT, WIDTH},
               {3 * PIXELS, PIXELS, WIDTH, 1}};

  for (int run = 0;; ++run) {
    Tensor disp{};
    start = Clock::now();
    _mlir_ciface_forward(&disp, &packed, &image);
    double ms = elapsedMs(start);
    // Bufferization transfers ownership of the allocation, whose aligned
    // data pointer may differ from the base pointer returned by malloc.
    std::unique_ptr<float, decltype(&std::free)> owner(disp.basePtr, std::free);
    checkDisparity(disp);
    std::cout << (run == 0 ? "first_ms=" : "network_ms=") << ms << '\n';
    if (run == repeat) {
      std::ofstream output(argv[3], std::ios::binary);
      output.write(reinterpret_cast<const char *>(disp.data),
                   PIXELS * sizeof(float));
      output.close();
      if (!output)
        throw std::runtime_error("Cannot write " + std::string(argv[3]));
      break;
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
