# nvcc 的 -O3 与取模优化

## 自测（点击题目展开答案）

<details>
<summary>1. 删掉 <code>nvcc -O3</code> 中的 <code>-O3</code>，GPU 上的 kernel 就会关闭优化吗？</summary>

**不会。** `nvcc -O3` 指定主机代码的优化等级。正常编译且未使用 `-G` 时，设备代码默认开启优化，负责把 PTX 编译成 GPU 机器码的 `ptxas` 默认使用优化等级 3。

</details>

<details>
<summary>2. 递增归约中，当步长为 8 时，判断线程是否参与加法需要检查线程号的低几位？</summary>

**低 4 位。** 判断条件是 `tid % (2 * s) == 0`。当 `s = 8` 时，除数为 16，所以条件等价于 `(tid & 15) == 0`。如果掩码写成 7，线程 8 也会错误地参与。

</details>

<details>
<summary>3. 主机端用 <code>constexpr int BLOCK = 256</code> 启动 kernel，设备端能直接把 <code>blockDim.x</code> 当成编译期常量 256 吗？</summary>

**通常不能。** 同一个 kernel 可以用不同的 block 大小启动，`blockDim.x` 取自本次启动配置。要让编译器针对 256 生成专门的循环，可以把 256 作为模板参数传给 kernel，并在循环条件里使用该模板参数。

</details>

## 先分清哪一段代码在优化

一份 `.cu` 文件可以同时包含 CPU 上执行的主机代码和 GPU 上执行的设备代码。分析 kernel 时，要看设备端的编译结果。

| 选项 | 作用 |
| --- | --- |
| `nvcc -O3` | 设置主机代码的优化等级 |
| `nvcc -Xptxas=-O3` | 把 `-O3` 传给 PTX 汇编器 `ptxas`，其默认等级就是 3 |
| `nvcc -G` | 生成设备端调试信息，未另行指定 `-dopt` 时关闭设备端优化 |
| `nvcc -lineinfo` | 保留设备指令对应的源码行号，适合在优化开启时做性能分析 |

本机使用 CUDA 13.5，目标架构为 RTX 4070 的 `sm_89`。在下面的实验中，默认编译和显式指定 `-O3 -Xptxas=-O3` 得到的设备指令一致。选项的定义见 [NVIDIA 的 nvcc 文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)。

## 为什么同一个取模判断有时能优化，有时不能

在[步长递增归约](smem_reduce_lab.md)里，`tid` 非负。对正的 2 的幂 `d = 2^k`，除以 `d` 的余数就是二进制的低 `k` 位。比如 `tid % 8 == 0` 等价于 `(tid & 7) == 0`，因为 7 的二进制是 `0b111`。

难点在于编译器能否识别出 **每轮的除数都是 2 的幂**。观察下面的循环。

```cpp
for (int s = 1; s < blockDim.x; s <<= 1) {
  if (tid % (2 * s) == 0)
    sdata[tid] += sdata[tid + s];
  __syncthreads();
}
```

人可以从初值 1 和每轮左移一位看出 `s` 始终是 2 的幂。这次编译保留了循环，也保留了整数取余指令 `rem.s32`。只把上界换成常量 256，编译器就自动展开了 8 轮，每轮的判断变成了常量掩码测试。

| 轮次 | 展开后可见的条件 | 等价的位运算 |
| --- | --- | --- |
| 1 | `tid % 2 == 0` | `(tid & 1) == 0` |
| 2 | `tid % 4 == 0` | `(tid & 3) == 0` |
| 3 | `tid % 8 == 0` | `(tid & 7) == 0` |
| 8 | `tid % 256 == 0` | `(tid & 255) == 0` |

这里先发生了**循环展开**，编译器再把各轮的 `s` 代入表达式，完成**常量传播**，最后把取余换成按位与，完成**强度削减**。

## 改一个条件，检查一次编译结果

PTX 是 CUDA 的虚拟指令集，SASS 是针对具体 GPU 架构生成的机器指令。下面是本次实验中与判断条件相关的 PTX。

| 写法 | 观察到的 PTX |
| --- | --- |
| 直接判断 `tid % 8 == 0` | `and.b32`，掩码为 7 |
| 上界为 `blockDim.x`，每轮 `s <<= 1` | `rem.s32` |
| 只把上述 `s` 改成 `unsigned` | `rem.u32` |
| 上界仍为 `blockDim.x`，按轮次计算 `unsigned s = 1u << i` | `and.b32` |
| 上界为 256，允许编译器自行展开 | 8 条 `and.b32`，掩码依次为 1、3、7、15、31、63、127、255 |
| 上界为 256，循环前加 `#pragma unroll 1` 禁止展开 | `rem.s32` |

最后两行只改变了是否允许展开。固定上界的版本一旦禁止展开，取余又出现了。另一方面，显式写出 `1u << i` 的版本即使保留动态上界，也成功转换成了按位与。这说明编译器还有其他识别 2 的幂的途径。

再看 SASS，动态取模版本出现了 `MUFU.RCP` 和一系列乘加、修正指令。固定上界并完全展开后，写 `%` 和手写 `&` 的两个版本生成了相同的机器指令。这些结果与具体编译器和源码有关。

## 动手验证

在临时目录里将下面的代码保存为 `reduce_mod.cu`。这里只编译设备代码，无需 `main()` 或实际启动 GPU。

```cpp
#include <cuda_runtime.h>

#ifndef REDUCE_BOUND
#define REDUCE_BOUND blockDim.x
#endif

extern "C" __global__ void reduce_mod(const float *in, float *out, int n) {
  extern __shared__ float sdata[];
  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + tid;
  sdata[tid] = idx < n ? in[idx] : 0.0f;
  __syncthreads();

  for (int s = 1; s < REDUCE_BOUND; s <<= 1) {
    if (tid % (2 * s) == 0)
      sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0)
    out[blockIdx.x] = sdata[0];
}
```

先让循环读取 `blockDim.x`，再用 `-DREDUCE_BOUND=256` 把上界固定为 256。

```bash
nvcc -O3 -arch=sm_89 -ptx reduce_mod.cu -o dynamic.ptx
nvcc -O3 -arch=sm_89 -DREDUCE_BOUND=256 -ptx reduce_mod.cu -o fixed.ptx
grep -nE 'rem\.[su]32|and\.b32' dynamic.ptx fixed.ptx
```

要看最终机器指令，可以生成两个 cubin 文件，比较循环中 `MUFU.RCP` 和 `LOP3.LUT` 附近的指令。单独看到一条逻辑指令不足以证明取模已被消除。

```bash
nvcc -O3 -arch=sm_89 -cubin reduce_mod.cu -o dynamic.cubin
nvcc -O3 -arch=sm_89 -DREDUCE_BOUND=256 -cubin reduce_mod.cu -o fixed.cubin
cuobjdump --dump-sass dynamic.cubin > dynamic.sass
cuobjdump --dump-sass fixed.cubin > fixed.sass
grep -nE 'MUFU\.RCP|LOP3\.LUT' dynamic.sass fixed.sass
```

实际写 kernel 时，如果希望固定 block 大小，可以用模板参数 `BLOCK_SIZE` 作为循环上界，让启动配置也使用同一个值。如果保留动态上界，又确定除数始终是 2 的幂，可以直接写 `(tid & (2 * s - 1)) == 0`。最后用 CUDA Event 测耗时，确认指令变化对整个 kernel 的影响。
