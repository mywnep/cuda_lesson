#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

constexpr int WARP_SIZE = 32;

__host__ __device__ constexpr int warp_count(int threads) {
  return (threads + WARP_SIZE - 1) / WARP_SIZE;
}

// lanes 是本 warp 实际启动的线程数，最后一个 warp 可能不足 32 个线程。
// 所有参与者都调用 Shuffle，只在来源 lane 有效时使用返回值。
__device__ float warp_sum(float x, int lane, int lanes) {
  const unsigned mask = 0xffffffffu >> (WARP_SIZE - lanes);
  for (int stride = WARP_SIZE / 2; stride > 0; stride >>= 1) {
    float other = __shfl_down_sync(mask, x, stride);
    if (lane + stride < lanes)
      x += other;
  }
  return x; // 只有 lane 0 持有完整的和
}

__global__ void smem_reduce_kernel(const float *in, float *out, int n) {
  extern __shared__ float warp_sums[];
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  const int wid = tid / WARP_SIZE;
  const int lane = tid % WARP_SIZE;
  const int lanes = min(WARP_SIZE, int(blockDim.x) - wid * WARP_SIZE);

  // 第一级。输入越界的线程也参与 Shuffle，贡献 0。
  float x = idx < n ? in[idx] : 0.0f;
  x = warp_sum(x, lane, lanes);
  if (lane == 0)
    warp_sums[wid] = x;

  // warp 0 读其他 warp 的部分和前，整个 block 必须在这里同步。
  __syncthreads();

  // 第二级。每个 block 最多有 32 个 warp，一个 warp 就能合并所有部分和。
  if (wid == 0) {
    float partial = lane < warp_count(blockDim.x) ? warp_sums[lane] : 0.0f;
    float total = warp_sum(partial, lane, lanes);
    if (lane == 0)
      out[blockIdx.x] = total;
  }
}

void check_cuda(cudaError_t status, const char *call, int line) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, line, call,
            cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) check_cuda((call), #call, __LINE__)

int main(int argc, char **argv) {
  const bool debug = argc == 2 && std::strcmp(argv[1], "--debug") == 0;
  if (argc > 1 && !debug) {
    fprintf(stderr, "Usage: %s [--debug]\n", argv[0]);
    return EXIT_FAILURE;
  }
  constexpr int BLOCK = 256;
  constexpr int SHARED_BYTES = warp_count(BLOCK) * sizeof(float);
  const int N = debug ? BLOCK + 1 : (1 << 20) + 1;
  const int GRID = (N + BLOCK - 1) / BLOCK;
  std::vector<float> h_in(N, 1.0f), h_partial(GRID);
  if (debug) {
    // 使用不同的输入，避免漏加一个元素又重复加另一个时恰好抵消。
    for (int i = 0; i < N; ++i)
      h_in[i] = float(i + 1);
  }

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, GRID * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float),
                        cudaMemcpyHostToDevice));
  auto launch = [&] {
    smem_reduce_kernel<<<GRID, BLOCK, SHARED_BYTES>>>(d_in, d_out, N);
  };

  if (debug) {
    fprintf(stderr, "1. Launching %d blocks, %d threads, %d shared bytes/block\n",
            GRID, BLOCK, SHARED_BYTES);
    launch();
    CUDA_CHECK(cudaGetLastError());
    fprintf(stderr, "2. Launch accepted, waiting for GPU\n");
    CUDA_CHECK(cudaDeviceSynchronize());
    fprintf(stderr, "3. Kernel completed\n");
  } else {
    constexpr int WARMUP = 50, REPEAT = 200;
    for (int i = 0; i < WARMUP; ++i)
      launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t st, ed;
    CUDA_CHECK(cudaEventCreate(&st));
    CUDA_CHECK(cudaEventCreate(&ed));
    CUDA_CHECK(cudaEventRecord(st));
    for (int i = 0; i < REPEAT; ++i)
      launch();
    CUDA_CHECK(cudaEventRecord(ed));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(ed));
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, st, ed));
    printf("N=%d, Grid=%d, Block=%d, Warmup=%d, Repeat=%d, avg_time=%.3f us\n",
           N, GRID, BLOCK, WARMUP, REPEAT, total_ms * 1000.0 / REPEAT);
    CUDA_CHECK(cudaEventDestroy(st));
    CUDA_CHECK(cudaEventDestroy(ed));
  }

  CUDA_CHECK(cudaMemcpy(h_partial.data(), d_out, GRID * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  double gpu_sum = 0.0, cpu_sum = 0.0;
  for (int b = 0; b < GRID; ++b) {
    double expected = 0.0;
    for (int i = b * BLOCK; i < (b + 1) * BLOCK && i < N; ++i)
      expected += h_in[i];
    if (debug || h_partial[b] != expected)
      printf("block %d: expected=%.1f, actual=%.1f\n", b, expected, h_partial[b]);
    if (h_partial[b] != expected)
      return EXIT_FAILURE;
    cpu_sum += expected;
    gpu_sum += h_partial[b];
  }
  printf("CPU_ref=%.1f, GPU_sum=%.1f, diff=%.1e\n", cpu_sum, gpu_sum,
         std::fabs(gpu_sum - cpu_sum));
  return 0;
}
