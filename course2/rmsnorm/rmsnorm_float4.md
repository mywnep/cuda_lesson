# RMSNorm 的向量化访存：为什么同样的改动在两种规模下收益不同？

## 自测（点击题目展开答案）

<details>
<summary>1. 一个完整的 warp 总共读 128 个 float。每次访问都连续且起点按 32 B 对齐。用 float 和 float4 各需要多少条加载指令、多少个 sector？</summary>

**标量需要 4 条，向量需要 1 条，两者都请求 16 个 sector。** 一个 sector 是 32 B。标量每条 warp 指令读 `32 × 4 = 128 B`，涉及 4 个 sector。向量每条读 `32 × 16 = 512 B`，涉及 16 个 sector。这里假设编译器生成了对应宽度的加载指令。

</details>

<details>
<summary>2. 每个 block 有 128 个线程。程序在 C = 515 时通过，C = 516 时从第 512 列开始出错。你会先检查哪个线程的哪次迭代？</summary>

**先查线程 0 的第二次向量迭代。** 第一轮处理 `128 × 4 = 512` 列。515 列时，余下 3 列走标量尾部。516 列时，余下 4 列刚好组成一个新的 `float4`。这时线程号仍为 0，向量下标已经变成 128。

</details>

<details>
<summary>3. 一次启动只有 32 个 block，GPU 有 46 个 SM。计算和显存吞吐率都很低，减少每个线程的指令还有用吗？</summary>

**可能很有用。** 一个 block 的线程都在同一个 SM 上执行。即使把 32 个 block 分散到 32 个 SM，空闲的 SM 也无法接手这些 block 的剩余循环。缩短每个 block 的执行时间，仍有机会让整个 kernel 更早结束。

</details>

## 先算一行的工作量

输入和输出都是按行连续的 `N × C` FP32 矩阵，所有行共用一份 `weight[C]`。对第 $r$ 行先算一个缩放系数，再按列乘权重。

$$
a_r = \frac{1}{\sqrt{\frac{1}{C}\sum_{j=0}^{C-1}x_{r,j}^2+\epsilon}},
\qquad y_{r,j}=x_{r,j}\,a_r\,w_j
$$

例如忽略 $\epsilon$，权重全为 1，输入 `[3, 4, 0, 0]` 的均方根是 2.5，输出就是 `[1.2, 1.6, 0, 0]`。CUDA 的 `rsqrtf` 直接返回平方根的倒数，所以最后要乘这个系数。

[V1 标量实现](rmsnorm_v1_scalar.cu#L58)沿用 [Softmax 的按行分工](../softmax/softmax_v1_v2_v3_cache.md)。每行一个 block，128 个线程。这里仅有一次全行归约。

1. 第一遍读 `x`，线程 `t` 累加第 `t, t+128, t+256, …` 列的平方。
2. `block_sum` 让线程 0 得到整行平方和，`block_broadcast` 将它交给所有线程。每个线程算一次 `rsqrtf(sum / C + eps)`。
3. 第二遍再读 `x`，读对应列的 `weight`，写一次 `out`。

固定 `C = 4096`，每线程每遍处理 32 列。每个元素逻辑上读 3 个 float、写 1 个，共 **16 B**。每行 64 KiB，32 行共 2 MiB。主要计算是一次平方、一次累加、两次乘法，忽略每行的归约和系数计算开销，按逻辑字节估算约为 `4 / 16 = 0.25 FLOP/B`。是否受显存带宽限制，还得看哪些请求真正到达 DRAM。

<details>
<summary>既然只有线程 0 拿到完整平方和，能否让它算好系数再广播？少算 127 次 rsqrtf 能省多少时间？</summary>

**可以先算再广播，单靠计算次数无法预测收益。** 先广播时，四个 warp 各自执行系数计算。先算时，只有 warp 0 的一个 lane 提供有效结果，其他 warp 要等这个结果写进共享内存。两种做法各有一次广播屏障，从平方和到输出的依赖路径上都要等一次平方根倒数。本次 V1 和 V2 都先广播，未单独测量两种顺序。

同步要看参与范围。`row >= N` 对整个 block 一致，多启动的 block 可以整体退出。`tid >= C` 却可能只对部分线程成立。没有分到列的线程保留 `partial = 0`，仍要进入归约和广播。参见[两级 Warp Reduce](../reduce/two_level_shuffle_reduce.md)。

</details>

## 从 V1 推导下一版

先看 V1 的一次加载。warp 0 的 32 个线程读取连续 32 列，恰好用满 4 个 sector。相邻线程已经连续访存，但这个 warp 为了读完整行中自己负责的部分，每遍仍需执行 32 次加载。

<details>
<summary>合并访存已经很好了。如果每个线程一次拿四个相邻的数，哪些开销会变，哪些量应该保持不变？</summary>

**预测全局读写指令减少，访问的 sector 总数基本不变。** 合并访存关心同一条 warp 指令中哪些地址可以一起服务。向量化关心一条指令能让每个线程拿到多少数据。

保持每行的 block 大小、两遍输入、一次归约和一次广播不变。[V2](rmsnorm_v2_float4.cu#L69) 把输入、权重和输出都按 `float4` 分组。一个 block 每轮推进 512 列。从 `k = 0` 开始，线程 `tid` 在第 `k` 轮负责的向量下标是 `i = tid + k * blockDim.x`，对应标量列 `4*i` 到 `4*i+3`。

| 线程 | 第一轮的列 | 第二轮的列 |
|---|---:|---:|
| 0 | 0～3 | 512～515 |
| 1 | 4～7 | 516～519 |
| 127 | 508～511 | 1020～1023 |

行偏移仍以 float 计，先做 `in + row*C` 再转成 `const float4*`。转换后下标加 1 就会前进 16 B，循环步长仍写 `blockDim.x`。权重从 `weight` 的开头分组，每一行都从第 0 组开始。

每个线程两遍读输入、读一次权重、写一次输出，理想指令数从 `4 × 32 = 128` 降到 `4 × 8 = 32`。下面是 `N = 32` 时对**整次启动**的 ncu 实测，按动态执行的 warp 指令计数。

| 计数 | V1 | V2 |
|---|---:|---:|
| 全局加载指令 | 12,288 | 3,072 |
| 全局存储指令 | 4,096 | 1,024 |
| L1/TEX 收到的全局读 sector | 49,152 | 49,152 |
| L1/TEX 收到的全局写 sector | 16,384 | 16,384 |
| 全部 warp 指令 | 138,784 | 44,960 |

可以反算一遍。这次启动有 `32 × 4 = 128` 个 warp，V2 每个 warp 执行 24 次全局加载，正好是 3,072 条。两版均请求 `65,536 × 32 B = 2 MiB`。全局访存指令少了 75%，传给 L1/TEX 的逻辑数据量没变。

</details>

## 行宽变了，先检查地址，再处理尾部

现在令 `C = 4099`。一行有 1024 个完整的 `float4`，还剩 3 个 float。即使第 0 行从 16 B 边界开始，第 1 行也会向后偏移 `4099 × 4 = 16,396 B`。

<details>
<summary>第 0 行和第 1 行能共用同一条向量路径吗？检查地址的 if 会导致 warp 分化吗？</summary>

**第 0 行可以向量化，第 1 行应走标量回退。** 行首地址模 16 的余数依次为 `0, 12, 8, 4, 0, …`。用 `reinterpret_cast<uintptr_t>(in + offset) % 16 == 0` 把行首指针转成整数，再检查余数。指针转换本身不会改变地址，也无法修复未对齐的地址。

本程序的三个数组分别由 `cudaMalloc` 分配，基址均满足对齐要求。输入、输出使用相同的行偏移，权重始终从基址开始，所以源码只检查输入行首就够了。若接口允许传入任意切片，需要分别检查 `in + offset`、`out + offset` 和 `weight`。

每个线程都算自己的 `aligned`，同一 block 的行首地址相同，所以都选同一路径。对齐行的向量循环只处理 `i < C / 4` 的完整组。两个阶段都用下面的方式分配尾部。

```cpp
int col = C / 4 * 4 + tid;
if (col < C) {
    // 第一遍将 in[offset + col] 的平方加到 partial。
    // 第二遍读 weight[col] 并写 out[offset + col]。
}
```

线程 0～2 各处理一列。若每个线程都从 `C / 4 * 4` 开始遍历尾部，平方和就会重复累加。也不能先读一个越界的 `float4` 再把多出的分量清零。

</details>

## 调试实录：第一个错误出现在第 512 列

最初的 V2 在 `--debug` 的 3 × 5 样例中通过，默认规模却报 `FAIL row=0 col=512`。缩小到一行后，`C = 512、513、515` 都通过，`C = 516` 失败。对失败样例运行 `memcheck`，报告为 0 errors。

<details>
<summary>如果只能打印两行信息，该选哪个线程，打印哪些变量？为什么 memcheck 没有报警？</summary>

**只看第 0 行的线程 0，对比当前向量下标和实际读到的权重。** 要重现这个错误，可以在临时副本中将写回循环的 `w4[i]` 换回 `w4[tid]`，设 `WARMUP = 0, REPEAT = 1`，用 `1 516` 启动，在读取权重之后打印。

```cpp
if (row == 0 && tid == 0)
    printf("tid=%d i=%d col=%d w.x=%.7f expected=%.7f\n",
           tid, i, 4 * i, w.x, weight[4 * i]);
```

```text
tid=0 i=0   col=0   w.x=0.8745401 expected=0.8745401
tid=0 i=128 col=512 w.x=0.8745401 expected=1.4361548
```

第一轮 `i == tid`，所以 `w4[tid]` 碰巧正确。第二轮线程 0 已经读取 `in4[128]`，权重却仍是 `w4[0]`。这个地址合法，`memcheck` 无法知道算法需要哪一列。[修正后的写回循环](rmsnorm_v2_float4.cu#L96)用同一个 `i` 访问 `in4[i]`、`w4[i]` 和 `out4[i]`。

可迁移的调试方法是把首个错误下标与 **warp 宽度、block 大小、每线程处理量** 对照。找到可能的边界后，构造刚好不到、刚好达到、刚好跨过它的输入。这里跨入下一个完整向量需要 516 列，单测 513 列仍然只覆盖标量尾部。

</details>

## 为什么换个行数，加速就变了？

固定 4096 列，每个 block 128 个线程。先看两次独立测量得到的 CUDA Event 耗时和 ncu `SpeedOfLight` 指标。吞吐率表示相对峰值的百分比，缓存吞吐率和缓存命中率是两个不同的量。

| 指标 | 32 行 V1 | 32 行 V2 | 8192 行 V1 | 8192 行 V2 |
|---|---:|---:|---:|---:|
| Kernel 耗时 (μs) | 9.610 | 3.741 | 595.968 | 591.564 |
| Waves Per SM | 0.06 | 0.06 | 14.84 | 14.84 |
| Compute (SM) Throughput | 2.85% | 2.33% | 12.07% | 3.88% |
| Memory Throughput | 6.50% | 16.18% | 92.33% | 93.52% |
| L1/TEX Cache Throughput | 4.80% | 12.74% | 16.35% | 14.64% |
| L2 Cache Throughput | 6.50% | 16.18% | 26.84% | 28.84% |
| DRAM Throughput | 0.01% | 0.02% | 92.33% | 93.52% |

<details>
<summary>32 行时两版的吞吐率都很低，为什么 V2 还能快 2.57 倍？</summary>

**先看一个 block 多久能做完，再看全卡每秒能处理多少数据。** 32 行只启动 32 个 block，总共 128 个 warp。即使把它们均匀分散，46 个 SM 中也至少有 14 个分不到这个 kernel 的任务。每个 block 只有 4 个 warp，某个 warp 等数据时，同一 SM 上可供调度的其他 warp 很少。

一波（wave）按当前 kernel 在全卡能同时驻留的最大 block 数计算。本例每个 SM 最多驻留 12 个这样的 block，所以一波是 `46 × 12 = 552` 个。用 `32 / 552 ≈ 0.06` 和 `8192 / 552 ≈ 14.84` 就能读懂表里的 Waves Per SM。这是 grid 大小与驻留容量的比值，不能当作实测 occupancy。

输入、输出各 512 KiB，权重 16 KiB，合计约 1.02 MiB。反复使用同一组缓冲区，远小于 36 MiB 的 L2 容量。报告里的 Memory Throughput 在两版都由 L2 的 sector 吞吐率决定。另一次计数采样中，两版在该次启动期间的 DRAM 读写计数均为 0 B。这不代表首次加载也能省掉。

即使数据命中缓存，加载、地址计算、循环判断仍要执行。V2 每遍从 32 轮缩到 8 轮，动态指令也显著减少。结果符合单个 block 执行时间缩短的假设。仅凭这些指标，无法把加速精确分摊到指令减少、依赖变化和延迟隐藏上。

</details>

<details>
<summary>V2 还把循环改成了从 tid 起步。只改这个写法，能解释多少收益？</summary>

**单改标量循环也有收益，但只解释了其中一部分。** 另做一组 32 行对照。在 V2 的临时副本里，把 `aligned` 固定为 `false`，让编译器只保留两处标量回退。它们都从 `i = tid` 起步，每轮加 `blockDim.x`，循环条件 `i < C` 已经包含了 V1 循环体内的列边界判断。

| 同一轮补测 | 耗时 (μs) | 较上一步耗时变化 |
|---|---:|---:|
| V1 标量 | 9.698 | — |
| 强制走 V2 的标量回退 | 8.924 | 减少 8.0% |
| V2 正常走向量路径 | 3.848 | 减少 56.9% |

三版轮换顺序，各测 6 组，编译参数、预热和每组计时方法同主实验，全部通过校验。这里单独取各自的中位数，不与主实验跨批次相减。最后一步还同时改变了归约前的局部求和顺序、循环次数和访存宽度。

</details>

<details>
<summary>8192 行时 Compute Throughput 从 12.07% 降到 3.88%，为何耗时只少了 0.74%？</summary>

**先展开指标，再判断哪项资源接近上限。** 按 [NVIDIA 的吞吐率定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#metrics-structure)，这类汇总指标取各子项相对持续峰值百分比的最大值。V1 的 Compute 最高项是加载存储单元的指令吞吐率（LSU，12.07%）。V2 的 LSU 降到 3.75%，最高项变成指令发射活跃度（Issue Active，3.88%）。不能把这两个汇总值当作浮点运算量。

这时有足够多的 block 持续供给任务。当一个 warp 等待数据时，调度器可以发射其他就绪 warp 的指令，隐藏一部分延迟。继续增加并行度仍受显存吞吐上限约束。两版的 Memory 最高项都来自 DRAM 活跃周期，达到 92% 以上。

再用另一次采集的字节数核对。这里的全局加载和存储指令按 warp 计数，DRAM 读写按本次启动期间的硬件计数器统计。

| 8192 行 | 全局加载指令 | 全局存储指令 | DRAM 读 (MiB) | DRAM 写 (MiB) |
|---|---:|---:|---:|---:|
| V1 | 3,145,728 | 1,048,576 | 128.84 | 126.13 |
| V2 | 786,432 | 262,144 | 128.73 | 126.07 |

两版访问显存的字节数几乎一样，DRAM 已经很忙。这个组合强烈支持显存吞吐受限的判断。93.52% 在这里来自 `DRAM: Cycles Active`，不能直接当作实测 GB/s 除以显卡标称带宽。

</details>

## 复现实验

RTX 4070，NVCC 13.5，Nsight Compute 2026.4.1。输入 FP32，`eps = 1e-5`，随机种子 42，权重在 `[0.5, 1.5]`，输入在 `[-5, 5]`。主实验每版每个规模交错测 5 组，每组预热 50 次，用 CUDA Event 仅计 200 次 kernel 的平均时间，取组间中位数。20 组均通过 [CPU 双精度逐元素校验](rmsnorm_v2_float4.cu#L118)，最大绝对误差为 5.888 × 10⁻⁷。

<details>
<summary>如何在无图形界面的机器上复现计时、检查 SASS 和采集报告？</summary>

从仓库根目录执行。先在 ncu 外计时。小样例检查全零行、极小输入和尾部，`5 4099` 同时覆盖向量路径、尾部和未对齐行。

```bash
mkdir -p build
nvcc -O3 -arch=sm_89 -lineinfo course2/rmsnorm/rmsnorm_v1_scalar.cu -o build/rmsnorm_v1_scalar
nvcc -O3 -arch=sm_89 -lineinfo course2/rmsnorm/rmsnorm_v2_float4.cu -o build/rmsnorm_v2_float4
./build/rmsnorm_v2_float4 --debug
./build/rmsnorm_v2_float4 1 516
./build/rmsnorm_v2_float4 5 4099
for n in 32 8192; do
  for v in v1_scalar v2_float4 v2_float4 v1_scalar v1_scalar v2_float4 v2_float4 v1_scalar v1_scalar v2_float4; do
    echo "$v"
    "./build/rmsnorm_$v" "$n" 4096
  done
done
```

检查机器码时，V1 看到的是 `LDG.E` 和 `STG.E`。V2 向量路径出现了 `LDG.E.128` 和 `STG.E.128`，即每个线程一次读写 128 bit。尾部与回退路径仍有标量指令。静态反汇编只能确认有哪些指令，实际执行次数要看动态计数。

```bash
cuobjdump -sass build/rmsnorm_v2_float4 | grep -E ' (LDG|STG)\.'
```

两组 ncu 命令分别采一次，跳过 50 次预热，保留缓存，不锁频。短 kernel 的百分比会波动。采样期间程序打印的 `GPU_avg` 受 profiler 干扰，耗时比较使用上面独立计时的结果。

```bash
metrics=smsp__inst_executed.sum,smsp__inst_executed_op_global_ld.sum,smsp__inst_executed_op_global_st.sum
metrics=$metrics,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
metrics=$metrics,dram__bytes_read.sum,dram__bytes_write.sum
for n in 32 8192; do
  for v in v1_scalar v2_float4; do
    ncu --section SpeedOfLight --print-details all --replay-mode application --app-replay-mode strict \
        --cache-control none --clock-control none -s 50 -c 1 "./build/rmsnorm_$v" "$n" 4096
    ncu --metrics "$metrics" --print-units base --replay-mode application --app-replay-mode strict \
        --cache-control none --clock-control none -s 50 -c 1 "./build/rmsnorm_$v" "$n" 4096
  done
done
```

</details>

## 实验小结

为跨版本比较，按每个输入元素读一次、每个输出元素写一次、整张权重表读一次，定义有效带宽为 `(2NC + C) × 4 / t`，其中 `t` 以秒计。下表用十进制 GB/s。这个口径衡量处理同一份任务的速度，实际 DRAM 流量另看硬件计数器。

| N | 版本与改动 | 耗时 (μs) | 有效带宽 (GB/s) | 较同规模 V1 |
|---:|---|---:|---:|---:|
| 32 | V1 标量，两遍读输入 | 9.610 | 110.8 | — |
| 32 | V2 每线程一次读写 4 个 float | 3.741 | 284.7 | 耗时减少 61.07%，加速 2.57 倍 |
| 8192 | V1 标量，两遍读输入 | 595.968 | 450.4 | — |
| 8192 | V2 每线程一次读写 4 个 float | 591.564 | 453.8 | 耗时减少 0.74% |

**迁移到其他算子**　先数一条 warp 指令涉及多少个 sector，再数完成同一任务要发射多少条指令，最后核对有多少字节真的到了 DRAM。改变输入规模后重新定位瓶颈。同一个优化可以在两种规模下都减少 75% 的访存指令，却只在其中一种规模下明显加速。

<details>
<summary>下一步：换成矩阵转置，如果一个 warp 读取连续的 32 个 float，却要把它们写到相隔 4096 个 float 的位置，会发生什么？</summary>

假设对齐且用标量指令，读只需 4 个 sector，写会触及 32 个不同的 sector。可以先考虑让一个 block 把小块数据读进共享内存，交换负责写回的线程，让写地址也连续。下一步再检查共享内存读写时，同一个 warp 的线程落在哪些 bank。

</details>
