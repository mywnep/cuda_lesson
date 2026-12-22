#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <vector>

constexpr int BLOCK_X = 32, BLOCK_Y = 16;
constexpr int WARMUP = 50, REPEAT = 200;

// 行优先，in 为 [rows, cols]，out 为 [cols, rows]，两者不共用内存。
// grid 的 x、y 方向分别覆盖输入矩阵的列、行。
__global__ void transpose_naive_kernel(const float *in, float *out, int rows,
                                       int cols) {
  int rid = blockIdx.y * blockDim.y + threadIdx.y;
  int cid = blockIdx.x * blockDim.x + threadIdx.x;
  if (rid < rows && cid < cols) {
    out[cid * rows + rid] = in[rid * cols + cid];
  }
}

// 对照组使用相同的 grid 和 block，每个线程复制一个元素。
__global__ void copy_kernel(const float *in, float *out, int rows, int cols) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < cols && y < rows) {
    int i = y * cols + x;
    out[i] = in[i];
  }
}

void transpose_cpu(const float *in, float *out, int rows, int cols) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      out[c * rows + r] = in[r * cols + c];
}

void print_matrix(const char *name, const float *data, int rows, int cols) {
  std::printf("%s [%d x %d]\n", name, rows, cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c)
      std::printf("%6.0f", data[r * cols + c]);
    std::printf("\n");
  }
}

void check_cuda(cudaError_t status, const char *call, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, line, call,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) check_cuda((call), #call, __LINE__)

// 只计 kernel 时间。有效带宽按整个输入读一次、输出写一次计算。
template <typename Launch>
double benchmark(const char *name, Launch launch, size_t bytes) {
  for (int i = 0; i < WARMUP; ++i)
    launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < REPEAT; ++i)
    launch();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(stop));
  float total_ms;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  const double avg_us = total_ms * 1000.0 / REPEAT;
  const double gb_s = 2.0 * bytes / (avg_us * 1000.0);
  std::printf("%-10s GPU_avg=%9.3f us  BW=%8.2f GB/s\n", name, avg_us, gb_s);
  return avg_us;
}

bool parse_dim(const char *arg, int &dim) {
  char *end;
  const long value = std::strtol(arg, &end, 10);
  if (*end != '\0' || value <= 0 || value > INT_MAX)
    return false;
  dim = static_cast<int>(value);
  return true;
}

int main(int argc, char **argv) {
  int rows = 4096, cols = 4096;
  const bool debug = argc == 2 && std::strcmp(argv[1], "--debug") == 0;
  if (debug) {
    rows = 3;
    cols = 5;
  } else if (argc != 1 && (argc != 3 || !parse_dim(argv[1], rows) ||
                           !parse_dim(argv[2], cols) || rows > INT_MAX / cols ||
                           rows > 65535 * BLOCK_Y)) {
    std::fprintf(stderr, "Usage: %s [--debug | rows cols]\n", argv[0]);
    return EXIT_FAILURE;
  }

  const dim3 block(BLOCK_X, BLOCK_Y);
  const dim3 grid((cols - 1) / BLOCK_X + 1, (rows - 1) / BLOCK_Y + 1);
  const size_t count = size_t(rows) * cols;
  const size_t bytes = count * sizeof(float);
  std::vector<float> in(count), ref(count), out(count);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (size_t i = 0; i < count; ++i)
    in[i] = debug ? float(i + 1) : dist(rng);

  const auto begin = std::chrono::steady_clock::now();
  transpose_cpu(in.data(), ref.data(), rows, cols);
  const auto elapsed = std::chrono::steady_clock::now() - begin;
  const double cpu_us =
      std::chrono::duration<double, std::micro>(elapsed).count();

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, in.data(), bytes, cudaMemcpyHostToDevice));
  auto copy = [&] { copy_kernel<<<grid, block>>>(d_in, d_out, rows, cols); };
  auto transpose = [&] {
    transpose_naive_kernel<<<grid, block>>>(d_in, d_out, rows, cols);
  };

  auto verify = [&](const char *name, auto launch, const float *expected,
                    int out_cols) {
    // 每次独立预填 NaN，防止空 kernel 或漏写的元素沿用上一次结果。
    CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    if (debug) {
      print_matrix("Input", in.data(), rows, cols);
      print_matrix("CPU", ref.data(), cols, rows);
      print_matrix("GPU", out.data(), cols, rows);
    }
    // 只搬运数据，无舍入误差。坐标按输出矩阵的行宽计算。
    for (size_t i = 0; i < count; ++i) {
      if (out[i] != expected[i]) {
        std::fprintf(stderr, "%s FAIL row=%zu col=%zu CPU=%.9g GPU=%.9g\n",
                     name, i / out_cols, i % out_cols, expected[i], out[i]);
        return false;
      }
    }
    std::printf("%s PASS\n", name);
    return true;
  };

  const bool ok = verify("Transpose", transpose, ref.data(), rows) &&
                  (debug || verify("Copy", copy, in.data(), cols));
  if (ok && !debug) {
    std::printf("Input=%dx%d Grid=(%u,%u) Block=(%u,%u) CPU_ref=%.3f us "
                "Warmup=%d Repeat=%d\n",
                rows, cols, grid.x, grid.y, block.x, block.y, cpu_us, WARMUP,
                REPEAT);
    const double copy_us = benchmark("Copy", copy, bytes);
    const double trans_us = benchmark("Transpose", transpose, bytes);
    std::printf("Transpose BW = %.1f%% of Copy BW\n",
                100.0 * copy_us / trans_us);
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
