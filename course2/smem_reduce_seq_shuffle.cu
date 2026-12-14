#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>

__global__ void smem_reduce_kernel(const float *in, float *out, int n) {
  // 声明动态共享内存并计算线程索引
  extern __shared__ float sdata[];
  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + tid;
  // 加载全局显存至共享内存，越界补 0 并同步
  sdata[tid] = (idx < n) ? in[idx] : 0.0f;
  __syncthreads();

  // 步长折半让参与加法的线程集中在前几个 warp。
  // 不做加法的 warp 仍要判断条件，并参与每轮的 block 同步。
  for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
    if (tid < stride)
      sdata[tid] += sdata[tid + stride];
    __syncthreads();
  }

  // 在单个 warp 内部，使用 shuffle
  // 一个有意思的细节：这里使用 shuffle 后，其余不进行加法的 warp 会直接被 nvcc
  // 优化为 exit
  if (tid < 32) {
    float x = sdata[tid];

    for (int s = 16; s > 0; s >>= 1) {
      x += __shfl_down_sync(0xffffffff, x, s);
    }

    if (tid == 0) {
      out[blockIdx.x] = x;
    }
  }
}

int main() {
  const int N = (1 << 20) + 1, BLOCK = 256, GRID = (N + BLOCK - 1) / BLOCK;
  std::vector<float> h_in(N, 1.0f), h_partial(GRID);
  // 分配设备显存并拷贝输入数据
  float *d_in, *d_out;
  cudaMalloc(&d_in, N * sizeof(float));
  cudaMalloc(&d_out, GRID * sizeof(float));
  cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice);

  constexpr int WARMUP = 50, REPEAT = 200;
  // 先预热，等所有预热任务完成后再计时
  for (int i = 0; i < WARMUP; ++i) {
    smem_reduce_kernel<<<GRID, BLOCK, BLOCK * sizeof(float)>>>(d_in, d_out, N);
  }
  cudaDeviceSynchronize();

  // 用一对事件计量整批核函数的耗时，换算成单次平均微秒数
  cudaEvent_t st, ed;
  cudaEventCreate(&st);
  cudaEventCreate(&ed);
  cudaEventRecord(st);
  for (int i = 0; i < REPEAT; ++i) {
    smem_reduce_kernel<<<GRID, BLOCK, BLOCK * sizeof(float)>>>(d_in, d_out, N);
  }
  cudaEventRecord(ed);
  cudaEventSynchronize(ed);
  float total_ms = 0.0f;
  cudaEventElapsedTime(&total_ms, st, ed);
  const double avg_us = total_ms * 1000.0 / REPEAT;

  // 拷回各 Block 局部和并在 CPU 端汇总校验
  cudaMemcpy(h_partial.data(), d_out, GRID * sizeof(float),
             cudaMemcpyDeviceToHost);
  double gpu_sum = 0.0;
  for (float v : h_partial)
    gpu_sum += v;
  printf("N=%d, Grid=%d, Block=%d, Warmup=%d, Repeat=%d\n", N, GRID, BLOCK,
         WARMUP, REPEAT);
  printf("CPU_ref=%.1f, GPU_sum=%.1f, diff=%.1e, avg_time=%.3f us\n", (double)N,
         gpu_sum, fabs(gpu_sum - (double)N), avg_us);
  cudaEventDestroy(st);
  cudaEventDestroy(ed);
  cudaFree(d_in);
  cudaFree(d_out);
  return 0;
}
