#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <vector>

constexpr int WARP_SIZE = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

// 一个完整的 warp 负责一行，同一 block 中的各个 warp 独立工作。
__global__ void softmax_warp_per_row(const float *in, float *out, int N, int C) {
  const int lane = threadIdx.x % WARP_SIZE;
  const int row = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
  if (row >= N)
    return;  // 同一个 warp 的所有线程一起退出

  const float *x = in + row * C;
  float *y = out + row * C;

  // 第一遍：没有分到列的 lane 仍然参与归约和广播。
  float row_max = -INFINITY;
  for (int col = lane; col < C; col += WARP_SIZE)
    row_max = fmaxf(row_max, x[col]);
  for (int delta = WARP_SIZE / 2; delta > 0; delta >>= 1)
    row_max = fmaxf(row_max, __shfl_down_sync(FULL_MASK, row_max, delta));
  row_max = __shfl_sync(FULL_MASK, row_max, 0);

  // 第二遍：只累加指数和，不把中间结果写回显存。
  float row_sum = 0.0f;
  for (int col = lane; col < C; col += WARP_SIZE)
    row_sum += expf(x[col] - row_max);
  for (int delta = WARP_SIZE / 2; delta > 0; delta >>= 1)
    row_sum += __shfl_down_sync(FULL_MASK, row_sum, delta);
  row_sum = __shfl_sync(FULL_MASK, row_sum, 0);

  // 第三遍：和 V1 一样，再算一次指数并归一化。
  for (int col = lane; col < C; col += WARP_SIZE)
    y[col] = expf(x[col] - row_max) / row_sum;
}

// 用 double 计算稳定版 Softmax，作为 GPU 的校验基准。
void softmax_cpu(const float *in, double *out, int N, int C) {
  for (int row = 0; row < N; ++row) {
    const float *x = in + row * C;
    double *y = out + row * C;
    const double max_val = *std::max_element(x, x + C);
    double sum = 0.0;
    for (int col = 0; col < C; ++col) {
      y[col] = std::exp(x[col] - max_val);
      sum += y[col];
    }
    for (int col = 0; col < C; ++col)
      y[col] /= sum;
  }
}

bool verify(const double *ref, const float *out, int N, int C) {
  constexpr double ATOL = 1e-7, RTOL = 1e-4, SUM_TOL = 1e-4;
  double max_error = 0.0, max_sum_error = 0.0;
  for (int row = 0; row < N; ++row) {
    double sum = 0.0;
    for (int col = 0; col < C; ++col) {
      const int i = row * C + col;
      const double error = std::abs(out[i] - ref[i]);
      if (!std::isfinite(out[i]) || out[i] < 0.0f || out[i] > 1.0f ||
          error > ATOL + RTOL * ref[i]) {
        std::fprintf(stderr, "FAIL row=%d col=%d CPU=%.9g GPU=%.9g\n", row, col,
                     ref[i], out[i]);
        return false;
      }
      sum += out[i];
      max_error = std::max(max_error, error);
    }
    if (std::abs(sum - 1.0) > SUM_TOL) {
      std::fprintf(stderr, "FAIL row=%d sum=%.9g (expected 1)\n", row, sum);
      return false;
    }
    max_sum_error = std::max(max_sum_error, std::abs(sum - 1.0));
  }
  std::printf("PASS max_abs_error=%.3e max_row_sum_error=%.3e\n", max_error,
              max_sum_error);
  return true;
}

void check_cuda(cudaError_t status, const char *call, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, line, call,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) check_cuda((call), #call, __LINE__)

int main(int argc, char **argv) {
  const bool debug = argc == 2 && std::strcmp(argv[1], "--debug") == 0;
  if (argc > 1 && !debug) {
    std::fprintf(stderr, "Usage: %s [--debug]\n", argv[0]);
    return EXIT_FAILURE;
  }
  const int N = debug ? 3 : 32;
  const int C = debug ? 5 : 4096;
  constexpr int BLOCK = 128, WARMUP = 50, REPEAT = 200;
  static_assert(BLOCK % WARP_SIZE == 0, "Use complete warps");
  constexpr int ROWS_PER_BLOCK = BLOCK / WARP_SIZE;
  const int GRID = (N + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  const size_t count = size_t(N) * C;
  const size_t bytes = count * sizeof(float);
  std::vector<float> in(count), out(count);
  std::vector<double> ref(count);
  if (debug) {
    in = {1, 2, 3, 4, 5, 7, 7, 7, 7, 7, -1000, -999, -998, -997, -996};
  } else {
    // 固定随机种子。前两行加入大偏移，检查指数溢出和下溢。
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (int row = 0; row < N; ++row) {
      const float offset = row == 0 ? 1000.f : (row == 1 ? -1000.f : 0.f);
      for (int col = 0; col < C; ++col)
        in[row * C + col] = offset + dist(rng);
    }
  }

  const auto begin = std::chrono::steady_clock::now();
  softmax_cpu(in.data(), ref.data(), N, C);
  const auto elapsed = std::chrono::steady_clock::now() - begin;
  const double cpu_us =
      std::chrono::duration<double, std::micro>(elapsed).count();

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, in.data(), bytes, cudaMemcpyHostToDevice));
  // 用 NaN 标记未写入的元素，空 kernel 或漏写也会被检出。
  CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));
  auto launch = [&] {
    softmax_warp_per_row<<<GRID, BLOCK>>>(d_in, d_out, N, C);
  };

  float total_ms = 0.0f;
  if (debug) {
    launch();
    CUDA_CHECK(cudaGetLastError());
  } else {
    for (int i = 0; i < WARMUP; ++i)
      launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 只计 kernel 时间，不包含数据传输和校验。
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < REPEAT; ++i)
      launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
  }
  CUDA_CHECK(cudaMemcpy(out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  if (debug) {
    for (int i = 0; i < N * C; ++i)
      std::printf("[%d,%d] input=%7.1f CPU=%.7f GPU=%.7f\n", i / C, i % C,
                  in[i], ref[i], out[i]);
  }
  if (!verify(ref.data(), out.data(), N, C))
    return EXIT_FAILURE;
  if (!debug)
    std::printf("N=%d C=%d Grid=%d Block=%d CPU_ref=%.3f us "
                "Warmup=%d Repeat=%d GPU_avg=%.3f us\n",
                N, C, GRID, BLOCK, cpu_us, WARMUP, REPEAT,
                total_ms * 1000.0 / REPEAT);
  return 0;
}
