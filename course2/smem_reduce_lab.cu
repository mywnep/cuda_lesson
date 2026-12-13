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

  // 共享内存内按步长折半归约
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      sdata[tid] += sdata[tid + stride];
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

  // 启动核函数（传入动态共享内存字节数）并计时
  cudaEvent_t st, ed;
  cudaEventCreate(&st);
  cudaEventCreate(&ed);
  cudaEventRecord(st);
  smem_reduce_kernel<<<GRID, BLOCK, BLOCK * sizeof(float)>>>(d_in, d_out, N);
  cudaEventRecord(ed);
  cudaEventSynchronize(ed);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, st, ed);

  // 拷回各 Block 局部和并在 CPU 端汇总校验
  cudaMemcpy(h_partial.data(), d_out, GRID * sizeof(float),
             cudaMemcpyDeviceToHost);
  double gpu_sum = 0.0;
  for (float v : h_partial)
    gpu_sum += v;
  printf("N=%d, Grid=%d, Block=%d\n", N, GRID, BLOCK);
  printf("CPU_ref=%.1f, GPU_sum=%.1f, diff=%.1e, time=%.3f ms\n", (double)N,
         gpu_sum, fabs(gpu_sum - (double)N), ms);
  cudaEventDestroy(st);
  cudaEventDestroy(ed);
  cudaFree(d_in);
  cudaFree(d_out);
  return 0;
}