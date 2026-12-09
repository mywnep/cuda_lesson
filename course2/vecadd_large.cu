#include <cstddef>
#include <cstdio>
#include <cstdlib>

// 每个 BLOCK 包含的 THREAD 数
#define BLOCK_SIZE 256

// 朴素实现
__global__ void vecAdd(int *A, int *B, int *C, int N) {
  int idx = threadIdx.x + blockIdx.x * blockDim.x;
  // 防止 thread 越界
  if (idx < N) {
    C[idx] = A[idx] + B[idx];
  }
}

int main() {
  int N = 10000;
  size_t size = N * sizeof(int);

  //   为 A, B, C 三个数组在 host 分配内存
  int *A = (int *)malloc(size);
  int *B = (int *)malloc(size);
  int *C = (int *)malloc(size);

  for (int i = 0; i < N; i++) {
    A[i] = i;
    B[i] = i * 2;
  }

  int *d_A, *d_B, *d_C;

  cudaMalloc((void **)&d_A, size);
  cudaMalloc((void **)&d_B, size);
  cudaMalloc((void **)&d_C, size);

  cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

  //   别忘了计算需要的 block 数目，实际上应该做 grid stride
  int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

  vecAdd<<<numBlocks, BLOCK_SIZE>>>(d_A, d_B, d_C, N);

  cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);

  for (int i = 0; i < N; i++) {
    if (C[i] != A[i] + B[i]) {
      printf("Error at idx %d: %d expected, got %d\n", i, A[i] + B[i], C[i]);
      break;
    }
  }
  printf("Vec Add completed.\n");

  //   别忘了释放内存
  free(A);
  free(B);
  free(C);
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  return 0;
}