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

  // 步长倍增时，前几轮参与加法的线程分散在各个 warp 中。
  // 2 * s 是 2 的幂，用位掩码判断 tid 是否为 2 * s 的倍数。
  for (int s = 1; s < blockDim.x; s <<= 1) {
    if ((tid & (2 * s - 1)) == 0) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }

  // 0 号线程写回本 Block 局部和
  if (tid == 0)
    out[blockIdx.x] = sdata[0];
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
