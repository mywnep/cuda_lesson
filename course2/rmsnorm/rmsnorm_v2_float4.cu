#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <vector>

constexpr int BLOCK = 128, WARMUP = 50, REPEAT = 200;
constexpr float EPS = 1e-5f;

// 复用 Softmax V1 的归约和广播。所有线程都要参与这两个 block 操作。
constexpr int WARP_SIZE = 32;

__device__ float warp_sum(float x, int lane, int lanes) {
  const unsigned mask = 0xffffffffu >> (WARP_SIZE - lanes);
  for (int stride = WARP_SIZE / 2; stride > 0; stride >>= 1) {
    float other = __shfl_down_sync(mask, x, stride);
    if (lane + stride < lanes)
      x += other;
  }
  return x;
}

// 只有 threadIdx.x == 0 的返回值是整个 block 的和。
__device__ float block_sum(float x) {
  __shared__ float warp_results[32];
  int tid = threadIdx.x;
  int wid = tid / WARP_SIZE;
  int lane = tid % WARP_SIZE;
  int lanes = min(WARP_SIZE, int(blockDim.x - wid * WARP_SIZE));
  float tmp = warp_sum(x, lane, lanes);
  if (lane == 0)
    warp_results[wid] = tmp;
  __syncthreads();
  if (wid == 0) {
    int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    float y = lane < num_warps ? warp_results[lane] : 0.0f;
    float result = warp_sum(y, lane, lanes);
    if (lane == 0)
      x = result;
  }
  return x;
}

__device__ float block_broadcast(float x) {
  __shared__ float result;
  if (threadIdx.x == 0)
    result = x;
  __syncthreads();
  return result;
}

// in、out 按行连续存储，形状为 [N, C]。所有行共用 weight[C]。
__global__ void rmsnorm_v2_kernel(const float *in, const float *weight,
                                  float *out, int N, int C, float eps) {
  int row = blockIdx.x;
  if (row >= N)
    return;

  int tid = threadIdx.x;
  int offset = row * C;

  float partial = 0.0f;
  bool aligned = reinterpret_cast<uintptr_t>(in + offset) % 16 == 0;
  if (aligned) {
    const float4 *in4 = reinterpret_cast<const float4 *>(in + offset);
    for (int i = tid; i < C / 4; i += blockDim.x) {
      float4 v = in4[i];
      partial += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    // 额外处理尾部元素
    int col = C / 4 * 4 + tid;
    if (col < C) {
      float x = in[offset + col];
      partial += x * x;
    }
  } else {
    for (int i = tid; i < C; i += blockDim.x) {
      float x = in[offset + i];
      partial += x * x;
    }
  }
  float glb_sum = block_broadcast(block_sum(partial));

  float div = rsqrtf(glb_sum / C + eps);

  if (aligned) {
    const float4 *in4 = reinterpret_cast<const float4 *>(in + offset);
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
    float4 *out4 = reinterpret_cast<float4 *>(out + offset);
    for (int i = tid; i < C / 4; i += blockDim.x) {
      float4 v = in4[i];
      float4 w = w4[i];
      out4[i] = make_float4(v.x * w.x * div, v.y * w.y * div, v.z * w.z * div,
                            v.w * w.w * div);
    }
    // 额外处理尾部元素
    int col = C / 4 * 4 + tid;
    if (col < C) {
      float x = in[offset + col];
      out[offset + col] = x * weight[col] * div;
    }
  } else {
    for (int i = tid; i < C; i += blockDim.x) {
      float x = in[offset + i];
      float w = weight[i];
      out[offset + i] = x * w * div;
    }
  }
}

// CPU 参考实现用 double 累加平方和并计算输出。
void rmsnorm_cpu(const float *in, const float *weight, double *out, int N,
                 int C, float eps) {
  for (int row = 0; row < N; ++row) {
    const float *x = in + row * C;
    double sum_sq = 0.0;
    for (int col = 0; col < C; ++col) {
      const double v = x[col];
      sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / C + eps);
    for (int col = 0; col < C; ++col)
      out[row * C + col] = x[col] * inv_rms * weight[col];
  }
}

bool verify(const double *ref, const float *out, int N, int C) {
  constexpr double ATOL = 1e-6, RTOL = 1e-4;
  double max_error = 0.0;
  for (int i = 0; i < N * C; ++i) {
    const double error = std::abs(out[i] - ref[i]);
    if (!std::isfinite(out[i]) || error > ATOL + RTOL * std::abs(ref[i])) {
      std::fprintf(stderr, "FAIL row=%d col=%d CPU=%.9g GPU=%.9g\n", i / C,
                   i % C, ref[i], out[i]);
      return false;
    }
    max_error = std::max(max_error, error);
  }
  std::printf("PASS max_abs_error=%.3e\n", max_error);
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

bool parse_dim(const char *arg, int &dim) {
  char *end;
  const long value = std::strtol(arg, &end, 10);
  if (*end != '\0' || value <= 0 || value > INT_MAX)
    return false;
  dim = static_cast<int>(value);
  return true;
}

int main(int argc, char **argv) {
  int N = 32, C = 4096;
  const bool debug = argc == 2 && std::strcmp(argv[1], "--debug") == 0;
  if (debug) {
    N = 3;
    C = 5;
  } else if (argc != 1 && (argc != 3 || !parse_dim(argv[1], N) ||
                           !parse_dim(argv[2], C) || N > INT_MAX / C)) {
    std::fprintf(stderr, "Usage: %s [--debug | N C]\n", argv[0]);
    return EXIT_FAILURE;
  }

  const int GRID = N;
  const size_t count = size_t(N) * C;
  const size_t bytes = count * sizeof(float);
  const size_t weight_bytes = C * sizeof(float);
  std::vector<float> in(count), weight(C), out(count);
  std::vector<double> ref(count);
  if (debug) {
    // 每行只有 5 列，没分到列的线程也要参与 block 归约。
    in = {3,      -4,      0,      1,       -2,      // 正负混合
          0,      0,       0,      0,       0,       // 全零行
          0.001f, -0.002f, 0.003f, -0.004f, 0.005f}; // 均方与 eps 同量级
    weight = {1.0f, 0.5f, -1.0f, 2.0f, 1.5f};
  } else {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> x_dist(-5.0f, 5.0f);
    std::uniform_real_distribution<float> w_dist(0.5f, 1.5f);
    for (float &w : weight)
      w = w_dist(rng);
    for (float &x : in)
      x = x_dist(rng);
  }

  const auto begin = std::chrono::steady_clock::now();
  rmsnorm_cpu(in.data(), weight.data(), ref.data(), N, C, EPS);
  const auto elapsed = std::chrono::steady_clock::now() - begin;
  const double cpu_us =
      std::chrono::duration<double, std::micro>(elapsed).count();

  float *d_in, *d_weight, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_weight, weight_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, in.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_weight, weight.data(), weight_bytes,
                        cudaMemcpyHostToDevice));
  // 预填 NaN，使空 kernel 和漏写的列都无法通过校验。
  CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));
  auto launch = [&] {
    rmsnorm_v2_kernel<<<GRID, BLOCK>>>(d_in, d_weight, d_out, N, C, EPS);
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

    // 只计 kernel 时间，排除预热、数据传输和校验。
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
  CUDA_CHECK(cudaFree(d_weight));
  CUDA_CHECK(cudaFree(d_out));

  if (debug) {
    for (int i = 0; i < N * C; ++i)
      std::printf("[%d,%d] x=%7.3f w=%5.2f CPU=% .7f GPU=% .7f\n", i / C, i % C,
                  in[i], weight[i % C], ref[i], out[i]);
  }
  if (!verify(ref.data(), out.data(), N, C))
    return EXIT_FAILURE;
  if (!debug)
    std::printf("N=%d C=%d Grid=%d Block=%d eps=%.1e CPU_ref=%.3f us "
                "Warmup=%d Repeat=%d GPU_avg=%.3f us\n",
                N, C, GRID, BLOCK, EPS, cpu_us, WARMUP, REPEAT,
                total_ms * 1000.0 / REPEAT);
  return EXIT_SUCCESS;
}
