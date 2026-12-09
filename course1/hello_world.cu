#include <cuda_runtime.h>

#include <iostream>
__global__ void hello_world(void) {
  printf("block idx:%d thread idx: %d\n", blockIdx.x, threadIdx.x);
  if (threadIdx.x == 0) {
    printf("GPU: Hello world!\n");
  }
}

int main(int argc, char **argv) {
  printf("CPU: Hello world!\n");
  hello_world<<<1, 10>>>();
  // check error when kernel starts
  cudaError_t e_start = cudaGetLastError();
  if (e_start != cudaSuccess) {
    std::cerr << "CUDA error just after kernel staring: "
              << cudaGetErrorString(e_start) << std::endl;
  }
  cudaError_t e_sync = cudaDeviceSynchronize();
  if (e_sync != cudaSuccess) {
    std::cerr << "CUDA error before finishing device tasks: "
              << cudaGetErrorString(cudaGetLastError()) << std::endl;
    return 1;
  } else {
    std::cout << "GPU: Hello world finished!" << std::endl;
  }
  std::cout << "CPU: Hello world finished!" << std::endl;
  return 0;
}
