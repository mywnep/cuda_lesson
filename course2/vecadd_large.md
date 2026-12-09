# 朴素 vecadd 实现的一些笔记

## `__global__` vs. `__device__`

`__device__`表示 GPU 线程内部调用的普通函数；文档中对 `__global__` 的描述则是："The `__global__` execution space specifier declares a function as being a kernel." 其属性包括 "Executed on the device" 和 "Callable from the host" 即可由 host 调用运行在 device 上的 函数。（实际上也可以由 device 调用）

## cudaMalloc 为什么需要多次转换指针？

与常规的 `malloc` 不同，`cudaMalloc` 的返回值留给了 `cudaError_t`，所以不能直接拿到返回的指针，而是需要传入一个指针的指针来写入返回的指针地址
