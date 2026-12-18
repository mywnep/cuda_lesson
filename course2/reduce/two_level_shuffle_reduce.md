# 两级 Warp Reduce 的挂起与错误结果排查

## 自测（点击题目展开答案）

<details>
<summary>1. 步长为 16，只有低 16 个 lane 需要加法。让它们单独调用全掩码 Shuffle 可以吗？</summary>

**不可以。** lane 0 要取 lane 16 的值。lane 16 自己不需要做加法，却必须提供数据。把条件放到 Shuffle 之后，控制是否使用返回值。只把掩码缩成 `0x0000ffff` 也无法提供高 16 个 lane 的数据。

</details>

<details>
<summary>2. 线程 96 写下一个部分和，线程 3 负责读取。写完调用 <code>__syncwarp()</code> 够吗？</summary>

**不够。** 线程 96 属于 warp 3，线程 3 属于 warp 0。要让整个 block 在写入之后、读取之前执行 `__syncthreads()`。写入之前同步也无法保证后面的写入先于读取。

</details>

<details>
<summary>3. 一个 block 启动 100 个线程，最后一个 block 只有 1 个有效输入。要分配多少共享内存？最后一个 warp 用什么掩码？</summary>

**16 字节，最后一个 warp 用 `0x0000000f`。** 100 个线程组成 4 个 warp，最后一个 warp 启动了线程 96～99。越界的输入补 0，这些线程仍然参与计算。掩码依据实际参与调用的线程生成。

</details>

## 第一步　把“没输出”定位到一次调用

原程序在完成 50 次预热、200 次正式运行和结果拷贝后才打印。两个步长循环都在右移，步长有限次后必然归零。先把一次运行拆成可以观察的阶段。

在 `course2` 目录编译[修正版](two_level_shuffle_reduce.cu)。`-lineinfo` 保留源码行号，`--debug` 是这份程序的参数，只启动一次 kernel。

```bash
nvcc -O3 -lineinfo -arch=sm_89 -std=c++17 two_level_shuffle_reduce.cu -o two_level_shuffle_reduce
timeout -k 2s 10s ./two_level_shuffle_reduce --debug
```

| 最后看到的输出 | 接下来查什么 |
| --- | --- |
| `1. Launching` | 检查启动配置与 `cudaGetLastError()` 的返回值 |
| `2. Launch accepted` | 主机已提交任务，正在等待 GPU。查看 `cudaDeviceSynchronize()` 的错误或超时，检查集体操作的参与条件 |
| `3. Kernel completed` | 核函数已经返回。若结果不对，逐 block 比较部分和，检查索引、尾部处理和读写竞争 |

默认 `BLOCK = 256`。调试输入是 1～257，预期两个部分和分别为 32,896 和 257。限制主机进程的运行时间无法保证解决 GPU 挂起。排查可疑 Shuffle 时，先用下面的投票替代它。

## 第二步　数清谁调用，谁提供数据

原版第一级在 `if` 内调用 Shuffle。先给表达式加括号，单独看条件。

```cpp
if (((tid + stride) >> 5) == wid)
  t += __shfl_down_sync(0xffffffffu, t, stride);
```

对于一维 block，`wid = tid / 32`，`lane = tid % 32`。上面的条件等价于 `lane + stride < 32`。Shuffle 只能在本 warp 里取值。这里真正要检查的是调用者集合。

<details>
<summary>怎样在执行可疑 Shuffle 之前，知道哪些线程会进入分支？</summary>

用 `__ballot_sync` 给条件投票。下面的诊断片段用于一个 256 线程的 block，放在分支外，替换原来两级归约的代码。不要把投票也放进待检查的分支里。

```cpp
for (int stride = 16; stride > 0; stride >>= 1) {
  bool enter = ((tid + stride) >> 5) == wid;
  unsigned callers = __ballot_sync(0xffffffffu, enter);
  if (tid == 0)
    printf("stride=%d callers=%08x\n", stride, callers);
}
unsigned second = __ballot_sync(0xffffffffu, tid < 8);
if (tid == 0)
  printf("second=%08x\n", second);
```

实测 warp 0 第一轮为 `0000ffff`，第二级为 `000000ff`。第一级高 16 个 lane 跳过了调用，随后还会继续运行。掩码却要求它们到场，这违反了 [Shuffle 参与规则](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#warp-shuffle-functions)，行为未定义，可能挂起。第二级也不要依赖未进分支的线程恰好已退出。

修正版让所有参与线程调用 Shuffle，只有 `lane + stride < lanes` 的线程才累加返回值。对不满 32 个线程的最后一个 warp，只有低 `lanes` 位为 1。读取未参与 lane 得到的值不可用。

</details>

## 第三步　沿着共享内存查生产者与消费者

原代码先执行 `__syncwarp()`，再由每个 warp 的 lane 0 写入 `sdata[wid]`。warp 0 随后直接读取其他 warp 的结果。

<details>
<summary>如果程序现在能结束了，怎样证明读到的每个部分和都已写完？</summary>

逐个地址检查写者、读者，以及两次访问之间的同步。以 `sdata[3]` 为例，线程 96 写、线程 3 读，必须跨 warp 协调。

| 依赖关系 | 这份程序需要的操作 |
| --- | --- |
| 通过 Shuffle 交换寄存器值 | 按参与规则调用 `__shfl_down_sync`，无需另外插入 `__syncwarp()` |
| 同一 warp 的线程通过共享内存交换值 | 在写与读之间用 `__syncwarp(mask)`，包含所有相关线程 |
| 不同 warp 通过共享内存交换值 | 写完后由整个 block 执行 `__syncthreads()`，再让 warp 0 读取 |

在只修正两处 Shuffle、保留原同步方式的单 block 对照中，`racecheck` 报告 28 个字节级冲突，与 7 个其他 warp 各写一个 4 字节的 `float` 一致。修正版将 block 屏障放在写入后、`if (wid == 0)` 前，检查通过。

</details>

## 第四步　检查边界和工具报告

每个 warp 只写一个部分和，因此动态共享内存大小为 `((BLOCK + 31) / 32) * sizeof(float)`。一维 block 最多 1,024 个线程，最多产生 32 个部分和。warp 0 足够处理它们。用 `lane < warp_count(blockDim.x)` 控制读取，其他 lane 补零。

在 RTX 4070 上运行以下检查。先排除非法访存，再查共享内存竞争与同步。每次只检查一次调试启动，便于定位第一处报错。

```bash
compute-sanitizer --tool memcheck --error-exitcode 42 ./two_level_shuffle_reduce --debug
compute-sanitizer --tool racecheck --error-exitcode 42 ./two_level_shuffle_reduce --debug
compute-sanitizer --tool synccheck --error-exitcode 42 ./two_level_shuffle_reduce --debug
```

三项检查在修正版上均通过。[Compute Sanitizer 的检查范围](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#synccheck-tool)有限，尤其不能凭 `synccheck` 零报告断定所有 Shuffle 掩码都正确。

另做边界测试时，依次取 `BLOCK = 1…1024`，每次令 `N = 2 * BLOCK + 1`，输入为 `float((13 * i + i / 11) % 71 - 28)`，逐块与 CPU 比较。3,072 个部分和全部一致。这里的小整数和能用 `float` 精确表示，换成一般浮点输入时应考虑舍入误差。
