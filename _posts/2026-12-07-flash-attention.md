---
layout: post
title: "FlashAttention：为什么少搬数据就能加速注意力"
lang: zh-CN
---

## 1. 标准 Attention 的开销在哪里？

上一篇[大模型推理量化]({% post_url 2026-12-06-llm-quantization %})讨论了权重和 KV cache 在显存里占多少字节。注意力前向还有一笔临时开销。对 32,768 个 token 做 self-attention，如果把分数矩阵完整存成 BF16，**单头、单层的一张中间矩阵就占 2 GiB**。而在传统的分步实现里，这张矩阵写到显存以后，还要读回来做 softmax。 [FlashAttention 原论文 §2.2](https://arxiv.org/pdf/2205.14135#page=4)

### 从 Q、K、V 到输出

先看单个 attention head。序列长度为 `N`，每个 head 的维度为 `d`。每个 token 对应一行 query、key 和 value，`Q`、`K`、`V` 都是 `N × d`。标准的缩放点积注意力可以写成三步。 [Attention Is All You Need §3.2.1](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1)

```text
S = QKᵀ / √d + M     [N × N]
P = softmax_rows(S)   [N × N]
O = PV                [N × d]
```

`S[i, j]` 是第 `i` 个 query 对第 `j` 个 key 的分数。`M` 是注意力掩码，在 causal attention 中会把未来位置的分数设为负无穷。Softmax 按行归一化，得到每个 query 对各个位置的权重 `P[i, j]`。最后，用这一行权重对各个 value 求加权和，得到第 `i` 个 token 长度为 `d` 的输出向量。 [Attention Is All You Need §3.2.1](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1)

算力主要用在两次矩阵乘法上。对于完整的稠密矩阵，算 `QKᵀ` 要做约 `2N²d` 次浮点运算，算 `PV` 也约为 `2N²d`，这里把一次乘加算作两次运算。因果掩码允许实现跳过严格上三角的无效计算，但有效的 query–key 对数仍为 `N(N + 1) / 2`。因此在固定 `d` 时，上下文长度翻倍，有效配对数接近原来的四倍。 [FlashAttention 原论文 §2.2–3.1](https://arxiv.org/pdf/2205.14135#page=4)

### 中间矩阵有多大，要搬几次？

以前向阶段的分步实现为例，先把分数矩阵 `S` 写到 HBM，再读出 `S` 做 softmax 并写回概率矩阵 `P`，最后读出 `P` 和 `V` 做矩阵乘法。假设序列长度为 32,768、head dim 为 128，下表按 BF16 计算各张量的实际数据大小。 [FlashAttention 原论文，Algorithm 0](https://arxiv.org/pdf/2205.14135#page=4)

| 张量 | 单头形状 | BF16 大小 |
| --- | --- | ---: |
| Q、K、V 或 O，各自 | 32,768 × 128 | 8 MiB |
| 分数矩阵 S | 32,768 × 32,768 | 2 GiB |
| 概率矩阵 P | 32,768 × 32,768 | 2 GiB |

在这个简化模型中，假设两张中间矩阵都以完整形状写入 HBM，并各自从 HBM 读回一次，那么仅 `S` 和 `P` 就产生约 **8 GiB 的累计读写**。表里 2 GiB 衡量的是一张矩阵的大小，8 GiB 衡量的是前向过程中搬过的总数据量。这个估算针对完整矩阵和指定的读写路径。实际流量取决于 kernel 是否融合、掩码如何实现，以及中间数据能否命中缓存。 [FlashAttention 原论文 §3.2](https://arxiv.org/pdf/2205.14135#page=6)

### 为什么 FLOPs 少，运行也可能更慢？

矩阵乘法可以把一块输入载入片上存储，再反复使用它做许多乘加。独立的 softmax 则要遍历整张分数矩阵，沿行求最大值、做指数运算并归一化，算完后还得写出同样大小的概率矩阵。当大量时间花在搬运这些数据时，仅统计 FLOPs 很难预测延迟。 [FlashAttention 原论文 §2.2](https://arxiv.org/pdf/2205.14135#page=4)

FlashAttention 原论文的图 2 给出了一组实测。在 A100 上对 GPT-2 Medium 的 attention 做前向加反向测试，FlashAttention 的计算量从 **66.6 增到 75.2 GFLOPs**，HBM 读写却从 **40.3 降到 4.4 GB**，运行时间也从 **41.7 降到 7.3 ms**。额外的计算来自反向时重算局部结果。这组数字对应论文里序列长度 1,024、batch size 64 的特定实验。 [FlashAttention 原论文，图 2](https://arxiv.org/pdf/2205.14135#page=6)

下一节要解决的问题就出现在 softmax 这里。一个 query 的归一化分母依赖所有可见的 key。如果 GPU 一次只读一小块 K 和 V，它该维护哪些状态，才能在读完最后一块时得到同一个输出？

## 2. Online Softmax 怎样分块算出同一个结果？

### 每一块都做 softmax，为什么不能直接相加？

固定一个 query，记它对第 `j` 个可见 key 的分数为 `s[j]`，对应的 value 向量为 `v[j]`。这里的分数已经过点积缩放。注意力输出可以写成一个分子和一个分母。分子是用指数权重累加的 value 向量，分母是所有指数权重之和。为了避免直接计算大分数的指数，稳定的做法是先从每个分数里减去该行最大值 `m`。分子和分母都乘了同一个因子 `exp(−m)`，所以比值保持相同。 [Online Softmax 论文 §2–3](https://arxiv.org/pdf/1805.02867#page=2)

```text
m = max_j s[j]
ℓ = Σ_j exp(s[j] − m)
u = Σ_j exp(s[j] − m) × v[j]
o = u / ℓ
```

如果两块各自做 softmax，两块的概率都会各自加到 1。假设一块的分数普遍比另一块高很多，逐块归一化之后，这个差异就被抹掉了。要恢复跨块的相对权重，每个块还得保留自己的**最大分数和归一化分母**。FlashAttention 同时累积未归一化的加权 value，最后只需要生成注意力输出。 [FlashAttention 原论文 §3.1](https://arxiv.org/pdf/2205.14135#page=5)

### 三个状态怎样合并？

处理过一部分 key 后，每个 query 维护三个状态。最大分数 `m` 和归一化分母 `ℓ` 是标量，未归一化的加权和 `u` 与一个 value 向量同维。读到下一块时，先用该块自己的最大分数计算局部状态 `(m_B, ℓ_B, u_B)`，再把两份状态换算到共同的最大值。 [Online Softmax 论文 §3.1](https://arxiv.org/pdf/1805.02867#page=4) · [FlashAttention 原论文 §3.1](https://arxiv.org/pdf/2205.14135#page=5)

```text
m_new = max(m, m_B)
a     = exp(m   − m_new)
b     = exp(m_B − m_new)
ℓ_new = a × ℓ + b × ℓ_B
u_new = a × u + b × u_B
```

为什么旧的分母和加权和要乘同一个 `a`？对任意旧分数，`exp(s[j] − m) × exp(m − m_new)` 正好等于 `exp(s[j] − m_new)`。旧状态里每一项都需要同样的换算，新块按自己的最大值做同样的处理。如果新块没有刷新行最大值，旧状态的乘数就是 1。处理完所有块后，`u / ℓ` 就是用整行最大值一次性计算的结果。分块只改变计算顺序，因此有限精度下可能有舍入差异。对因果掩码，完全不可见的块可以直接跳过，部分可见的块只把合法位置计入这三个状态。 [FlashAttention 原论文，Algorithm 1 与 Appendix C](https://arxiv.org/pdf/2205.14135#page=5)

### 手算一遍最大值更新

假设一个 query 能看到四个 key。为了方便手算，把 value 简化成标量，并选一组指数恰好是整数的分数。块 A 有两个位置，分数为 `[0, ln 2]`、value 为 `[1, 3]`。块 B 的分数为 `[ln 4, ln 8]`、value 为 `[5, 7]`。两块用各自的最大分数计算局部状态。

| 块 | 最大分数 `m` | 减去最大分数后的指数权重 | 分母 `ℓ` | 加权和 `u` |
| --- | --- | --- | ---: | ---: |
| A | `ln 2` | `[1/2, 1]` | `3/2` | `7/2` |
| B | `ln 8` | `[1/2, 1]` | `3/2` | `19/2` |

读到块 B 时，整行的当前最大值从 `ln 2` 升到 `ln 8`。块 A 的权重需要乘 `exp(ln 2 − ln 8) = 1/4`，块 B 本来就以新最大值为基准。块 A 的分母和加权和都要乘 `1/4`。

```text
ℓ_new = (1/4) × (3/2) + 3/2  = 15/8
u_new = (1/4) × (7/2) + 19/2 = 83/8
o     = (83/8) / (15/8)       = 83/15 ≈ 5.5333
```

一次性计算也能得到相同的结果。原始指数权重为 `[1, 2, 4, 8]`，权重总和是 15，加权 value 的和是 `1 × 1 + 2 × 3 + 4 × 5 + 8 × 7 = 83`。这个例子里，两块独立归一化后的权重分布完全相同，但块 B 的总权重是块 A 的四倍。合并公式保留的正是这部分信息。

实际的 FlashAttention 会为一块 query 的每一行维护这组状态，算完一块 K/V 就可以丢掉局部的分数和概率。相同的合并公式也允许多个 KV 分片独立计算局部状态，最后再做一次归约。这就是后面 Flash-Decoding 沿 KV 序列切分时可以复用的计算。 [FlashAttention 原论文 §3.1](https://arxiv.org/pdf/2205.14135#page=5) · [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/)

## 3. FlashAttention 怎样把公式变成高效 GPU kernel？

### 从 HBM 搬一块，在片上把它用完

GPU 的全局内存可以容纳整条长序列。每个 SM 上的共享内存和寄存器容量更小，适合暂存正在参与计算的数据。FlashAttention 沿序列维度切分 `Q`、`K` 和 `V`，把当前块的矩阵乘法、softmax 更新与加权求和放进同一个 kernel。一个分数块生成后就能直接进入下一步，完整的 `S` 和 `P` 无需在全局内存中物化。GPU 的 L2 缓存也会影响实际 HBM 流量。 [NVIDIA CUDA 内存层级](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) · [FlashAttention 原论文 §3.1](https://arxiv.org/pdf/2205.14135#page=5)

以固定一个 `Q` 块、依次扫描 `K/V` 块的前向实现为例。线程块协作加载输入块，矩阵乘法产生局部分数。应用掩码后，kernel 用这些分数更新每行的最大值和分母，再把局部指数权重乘上当前的 `V` 块，更新寄存器中的输出累加量。处理完该 query 块需要看的所有 key 后，再做最终归一化并写回输出。 [FlashAttention-2 原论文，Algorithm 1](https://arxiv.org/pdf/2307.08691#page=6)

```text
全局内存中的 Q 块、当前 K/V 块
    ↓ 加载到片上，线程块共享和复用输入
Q 块 × K 块ᵀ → 局部分数 → 掩码与 Online Softmax
    ↓ 局部指数权重 × 当前 V 块
更新每行状态 m、ℓ、u → 继续读下一块 K/V
    ↓ 读完所有可见块后，计算 u / ℓ
将当前 Q 块的输出写回全局内存
```

上面画的是 FA2 论文使用的循环顺序。FA1 原论文的 Algorithm 1 先固定一个 `K/V` 块，再遍历 `Q` 块，并在全局内存保存各行的部分输出和归一化状态。两种安排都能分块完成精确注意力，也都避免写出完整的分数矩阵。循环顺序决定了是当前 `K/V` 块还是当前 `Q` 块更容易复用，以及部分状态何时需要写回。 [FA1 Algorithm 1](https://arxiv.org/pdf/2205.14135#page=5) · [FA2 §3.2](https://arxiv.org/pdf/2307.08691#page=7)

### 计算量、临时显存和 HBM 流量要分开算

沿用第一节的 32K、单头、`d = 128` 算例。假设一次计算覆盖 64 个 query 和 128 个 key，该分数块只有 `64 × 128 = 8,192` 个元素。如果用 FP32 表示这些分数，总共是 **32 KiB**。这个数字只描述该分数块的数据量，输入块、输出累加量和线程间交换还会占用其他片上资源。实现也可以把分数分散在多个线程的寄存器里。 [FlashAttention-2 工作划分](https://arxiv.org/pdf/2307.08691#page=8)

| 开销 | 使用分块与融合后的变化 |
| --- | --- |
| **计算量** | 稠密注意力依然计算每个可见的 query–key 配对。完整稠密前向的主要矩阵乘法约为 `4N²d` FLOPs，因果掩码能跳过全不可见的块。 |
| **临时显存** | 当前分数块用完即可复用其片上空间。整段序列只需为输入、输出及必要的行统计量保留空间，单头额外保存的行统计量随序列长度线性增长。 |
| **HBM 流量** | 省掉完整 `S` 和 `P` 的写出与读回。输入块仍可能因片上空间有限而被重复加载，具体次数受块大小、循环顺序和缓存命中影响。 |

FA1 的 I/O 分析把这第三笔账写成了公式。在论文的两级存储模型中，片上可容纳的标量数量记为 `M`。当 `d ≤ M ≤ Nd` 时，原论文算法的 HBM 访问量是 `Θ(N²d²/M)`，分步实现是 `Θ(Nd + N²)`。因此在同一张卡上固定 `M` 和 `d`，长序列带来的 HBM 访问增长仍可能是二次的。节省来自片上复用以及省掉中间矩阵的读写。 [FlashAttention 原论文 §3.2，Theorem 2](https://arxiv.org/pdf/2205.14135#page=6)

块越大，一次加载的输入就有机会参与更多计算，但也会占用更多共享内存和寄存器。如果一个线程块占用的资源太多，同一个 SM 能同时驻留的线程块就会减少。实际 kernel 要在数据复用、片上空间与 GPU 并行度之间找平衡。这也是后续版本继续改进工作划分的原因。 [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) · [FlashAttention-2 §3.2–3.3](https://arxiv.org/pdf/2307.08691#page=7)

### 训练反向时，用重算换掉中间矩阵的存储

反向传播需要用到注意力概率。前向可以给每个 query 保存一项归一化统计量 `LSE = m + ln ℓ`，其中 `m` 和 `ℓ` 来自上一节。反向处理某一块时，从 `Q` 和 `K` 重算该块分数，按原来的规则处理掩码，再用 `P[i, j] = exp(S[i, j] − LSE[i])` 恢复局部概率。得到的概率块可以立即参与梯度计算。 [FlashAttention-2 Algorithm 2](https://arxiv.org/pdf/2307.08691#page=7)

这样会增加反向阶段的计算量，也省去了在前向和反向之间保存及读取整张概率矩阵的成本。第一节引用的 A100 实测同时包含前向和反向，正好展示了这笔取舍。 [FlashAttention 原论文，图 2](https://arxiv.org/pdf/2205.14135#page=6)

## 4. FlashAttention-1 到 4 每一代在优化什么？

前面跟踪了一个分数块从生成到被消耗的过程。沿着这条路径看四代 FlashAttention，可以看到瓶颈逐步转移。完整中间矩阵的读写省下来以后，线程之间怎么分工、搬运和计算能否重叠，以及 softmax 能否跟上 Tensor Core，都会影响速度。

### FA1 把分数块留在片上

初版 FlashAttention 的主要改动是把分块、Online Softmax 和矩阵乘法放在一起。一块分数算出来后，kernel 立即用它更新行统计量与输出，避免把完整的分数和概率矩阵写入 HBM。训练反向按块重算局部概率，把原本跨前向、反向保存的数据换成了重算。第二节的分块合并公式给出了这种重排的数学依据。 [FlashAttention 原论文 §3](https://arxiv.org/pdf/2205.14135#page=5)

### FA2 让更多线程块独立工作

省掉完整矩阵的读写后，GPU 仍可能没有足够多的独立工作。FA2 让不同线程块负责不同的 query 行块，每块遍历自己需要的 K/V。这样即使 batch 和 head 数较小，一条长序列也能拆出多个可并行的任务。输出中不同 query 行彼此独立，所以这些线程块可以各自完成自己的行。 [FlashAttention-2 原论文 §3.2](https://arxiv.org/pdf/2307.08691#page=8)

线程块内部也有一次类似的调整。FA1 前向把 K/V 的一块再分给不同 warp，多个 warp 各自为同一组 query 计算部分结果，之后通过共享内存交换并归约。FA2 前向让各 warp 负责不同 query 行，同一行的累加可以在所属 warp 内完成。它也让输出在循环中保持未归一化，只在最后除以分母，减少循环内的逐元素运算。论文在 A100 的 attention 算子基准中报告，FA2 大约是初版 FA 的 **2 倍**。 [FlashAttention-2 原论文 §3–4](https://arxiv.org/pdf/2307.08691#page=6)

### FA3 在 Hopper 上重叠搬运、矩阵乘和 softmax

FA3 利用 Hopper 的 TMA（Tensor Memory Accelerator）异步搬运输入块，并用异步 WGMMA 指令执行矩阵乘加。生产者 warp group 负责把后续 K/V 块送进共享内存，消费者 warp group 处理就绪的块。进一步交错不同分块的计算，可以让一块做 softmax 时，Tensor Core 同时推进另一块的矩阵乘法。单个块内部的依赖仍然存在，重叠来自流水线中同时处理不同的块。 [FlashAttention-3 原论文 §3.1–3.2](https://arxiv.org/html/2407.08608#S3)

FA3 还单独实现了 FP8 前向路径。它采用块级缩放，并研究在量化前用同一个正交变换旋转 Q 和 K。旋转在实数运算中保留 Q 与 K 的点积，同时把原本集中在少数维度上的大值分散开，有助于减小低精度量化误差。在 H100 的 FP16 前向算子测试中，论文报告 FA3 约为 FA2 的 **1.5–2.0 倍**。FP8 路径有自己的吞吐和数值误差结果。 [FlashAttention-3 原论文 §3.3、§4](https://arxiv.org/html/2407.08608#S4)

### FA4 在 Blackwell 上缓解 softmax 和片上带宽瓶颈

Blackwell 的矩阵乘法吞吐提升很大，而共享内存带宽和指数运算单元的提升幅度不同。FA4 重新安排异步矩阵乘法与 softmax 的流水线，并把部分指数计算交给通用的浮点乘加单元，通过多项式近似计算 `2^x`。剩余部分仍由专用指数指令处理，两类单元可以并行工作。 [FlashAttention-4 原论文 §3.1](https://arxiv.org/html/2603.05451#S3.SS1)

FA4 的条件重缩放也可以用第二节的例子解释。此前每次遇到更大的分数，都用新最大值换算旧的分母和加权和。FA4 在最大值只涨了一点时，可以暂时沿用旧基准，同时按旧基准累计分母和加权和。变化超过阈值，再把两项一起换算。基准的作用是控制指数的数值范围，因此可以用有限的余量换取更少的累加向量缩放。训练反向还利用 Blackwell 的 Tensor Memory 和双线程块协作的 2-CTA 矩阵乘加，减少共享内存流量和全局原子累加。 [FlashAttention-4 原论文 §3.1.4、§3.2.3](https://arxiv.org/html/2603.05451#S3)

FA4 论文的 B200 前向基准中，BF16 最高达到 **1,613 TFLOPs/s**。论文报告在测试配置下，相比 **cuDNN 9.13** 最高约为 **1.3 倍**，相比所测 Triton 实现最高约为 **2.7 倍**。这些倍数对应各自的 attention kernel 基线。在线服务的收益需要在相同硬件和请求负载下比较端到端延迟与吞吐。 [FlashAttention-4 原论文 §5](https://arxiv.org/html/2603.05451#S5)

FA2 到 FA4 的前向优化都可以从一个问题理解。给一个线程块分到一组 query 后，怎样让它持续计算？但在普通自回归 decode 中，每条请求通常只有一个新 query，沿 query 维度能拆出的任务很少。接下来要看的 Flash-Decoding，会沿较长的 KV 序列切分工作。 [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/)

## 5. 为什么推理还需要 Flash-Decoding？

### Decode 的 query 很短，KV 可以很长

Prefill 要处理整段 prompt，通常有许多 query 行可以分给不同线程块。普通自回归 decode 每条请求每一步通常只新增一个 query 位置，却要与缓存中所有可见的 key 算分数，再对对应的 value 求加权和。对单个 query head，如果可见的 KV 序列长为 `N`、head dim 为 `d`，分数只有一行，注意力这一步的主要计算量随 `Nd` 增长。历史 K/V 可以直接从缓存读取，读取量仍随可见上下文变长而增加。 [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/)

以 32,768 个可见位置、head dim 128 和 BF16 缓存为例，单层、单个 KV head 的 K 和 V 加起来是 `32,768 × 128 × 2 × 2` 字节，也就是 **16 MiB**。小 batch 时，沿 batch、head 和 query 维度分出来的任务可能仍然很少。于是少数线程块要各自扫描很长一段 KV，GPU 上还有别的 SM 可以同时做这部分工作。这就是 Flash-Decoding 要解决的并行度问题。 [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/)

### Split-KV 怎样拆开同一个 query 的工作？

第 3 节里，一个线程块负责一个 Q 块，依次扫过多个 K/V tile。Flash-Decoding 在这个循环之外再引入一级并行，把同一个 query 要看的 KV 序列切成几个分片，交给不同线程块同时处理。例如，32K 个位置可以逻辑上切成 8 段，每段 4K。每个分片内部仍可按第 2 节的 Online Softmax 逐块计算。分片描述的是工作范围，KV 数据可以留在原来的缓存中。 [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/)

原始实现用两个 kernel。第一个并行计算每个分片的局部注意力输出 `o_i` 和归一化统计量 `LSE_i = m_i + ln ℓ_i`。第二个读回局部结果，用 `LSE_i` 恢复每个分片在整行里该占的权重。令 `M` 为所有分片里最大的 `LSE_i`，合并可以写成下面两步。 [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/) · [FlashInfer 论文 §2.2](https://arxiv.org/html/2501.01005#S2.SS2)

```text
M   = max_i LSE_i
w_i = exp(LSE_i − M)
o   = (Σ_i w_i × o_i) / (Σ_i w_i)
```

沿用第 2 节的数值。块 A 的原始指数权重为 `[1, 2]`，局部输出是 `7/3`，而块 B 的权重为 `[4, 8]`，局部输出是 `19/3`。两块的原始指数权重之和分别是 3 和 12，所以 `LSE_A = ln 3`、`LSE_B = ln 12`。合并时两块的归一化权重分别是 `1/5` 和 `4/5`，最终得到 `(1/5) × (7/3) + (4/5) × (19/3) = 83/15`。局部输出已经各自除过分母，`LSE` 保留了合并时所需的分母信息。

### 切得越多，什么时候反而更慢？

Split-KV 增加的是可并行的工作份数。对于这个全注意力问题，各个分片合起来仍要处理全部可见的 KV。每增加一个分片，还要写出一份局部输出和统计量，再由归约 kernel 读回。上下文短，或者 batch 已经提供足够多的任务时，这些额外读写和归约开销就可能超过并行收益。不同请求的 KV 长度也可能差很多，推理引擎可以根据长度安排任务，让长请求的分片和其他请求一起分担 GPU 上的工作。 [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/) · [FlashInfer 论文 §3.3](https://arxiv.org/html/2501.01005#S3.SS3)

原始文章在 A100 上做过一组 FP16 注意力微基准。batch size 为 1、KV 长度为 65,536 时，FlashAttention v2.0.9 的算子耗时约 **2,301 μs**，Flash-Decoding 约 **64 μs**。同一测试把 KV 长度增至 131,072 后，Flash-Decoding 的耗时升到约 **107 μs**。前一组体现了仅沿 query 分工时的利用率问题，后一组说明并行度提高后，继续增加要读取的 KV 仍会反映到耗时上。这些是特定算子和基线版本的结果。 [Flash-Decoding 原始微基准](https://pytorch.org/blog/flash-decoding/#component-level-micro-benchmarks)

### 和 PagedAttention、FlashInfer 怎么配合？

| 概念 | 在这条推理路径中解决的问题 |
| --- | --- |
| **PagedAttention** | 用块表把逻辑上的 token 位置映射到物理 KV 块，支持按需分配和共享缓存。 [PagedAttention 论文](https://arxiv.org/abs/2309.06180) |
| **Flash-Decoding / Split-KV** | 把一个 query 的注意力工作按 KV 长度切分，并把局部输出归约成完整结果。 [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/) |
| **FlashInfer** | 提供面向推理的 attention kernel 和调度实现，其中有支持分页 KV 与 Split-KV 的 decode 路径。 [FlashInfer 论文](https://arxiv.org/abs/2501.01005) · [FlashInfer API 文档](https://docs.flashinfer.ai/api/attention.html) |

一条请求的历史 KV 可以由块表管理，同时由 Split-KV kernel 并行读取。**页表决定去哪里读，分片决定每个线程块读哪一段。** 如果再启用 KV cache 量化，每个分片需要搬运的字节数也会变化。框架实际选用的路径取决于缓存布局、数据类型、模型形状和硬件，这些正是下一节测后端性能时要记录的条件。 [FlashInfer API 文档](https://docs.flashinfer.ai/api/attention.html)

## 6. 在 vLLM / SGLang 里怎么选、怎么测？

### 先确认推理引擎实际执行哪条路径

对推理框架来说，「能运行 FlashAttention」要具体到模型和配置。先核对 **GPU 架构、注意力类型（如 MHA、GQA 或 MLA）、head dimension、KV cache 的精度与分页布局**。这些条件会决定哪些 kernel 可用。框架的自动选择可以作为基线，对照时再显式指定通过兼容性检查的候选后端。测量前记录框架、CUDA 和 kernel 库的版本，结合启动日志或 GPU trace 确认真正运行的路径。 [vLLM 后端支持表](https://docs.vllm.ai/en/stable/design/attention_backends/) · [SGLang 后端支持表](https://docs.sglang.io/docs/advanced_features/attention_backend)

- **vLLM** 可以通过 `--attention-backend FLASH_ATTN` 指定后端，再用 `--attention-config.flash_attn_version=3` 指定兼容环境下的 FA3。自动选择时，vLLM 按优先级检查兼容性，采用第一个符合条件的后端。兼容表也区分了标准注意力和 MLA 的执行路径。 [vLLM 后端配置与选择](https://docs.vllm.ai/en/stable/design/attention_backends/)
- **SGLang** 可以用 `--attention-backend fa3` 指定后端。它还提供实验性的按阶段选择，可以用 `--prefill-attention-backend` 或 `--decode-attention-backend` 单独覆盖一个阶段。另一个阶段可以沿用全局设置，因此可以只改 prefill 或 decode 来定位收益。 [SGLang Attention Backend](https://docs.sglang.io/docs/advanced_features/attention_backend)

例如，在 H100 上用 Llama 3.1 8B Instruct 的 BF16 权重和 BF16 KV cache，可以先确认 FA3 与 FlashInfer 都支持当前页大小和形状，再在同一个框架里比较。后续如果把 KV cache 改成 FP8，需要重新确认后端和实际执行精度。有些路径先反量化 K/V，有些路径会让低精度数据直接参与注意力计算。若切换后端时还必须调整 KV 格式或分页大小，这组结果就对应整套配置的变化，比较时应把这些参数一并记录。 [KV cache 量化与长上下文]({% post_url 2026-12-06-llm-quantization %}#5-kv-cache-量化与长上下文) · [SGLang 后端配置示例](https://docs.sglang.io/docs/advanced_features/attention_backend) · [vLLM FP8 KV Cache](https://docs.vllm.ai/en/v0.31.0/features/quantization/quantized_kvcache/)

### 用三组负载分别看 prefill、decode 和服务吞吐

第一轮固定同一模型、GPU 数量、并行方式、KV 格式、缓存策略和调度参数。先预热再重复测试，在两个后端上使用相同的输入与生成预算。微基准固定张量形状，用 GPU 计时或短时 trace 看实际的 attention kernel。服务压测保留真实调度，读出用户能看到的延迟与吞吐。 [SGLang Benchmark and Profiling](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling) · [vLLM 压测 CLI](https://docs.vllm.ai/en/latest/cli/bench/serve/)

| 负载 | 怎么设计 | 优先看什么 |
| --- | --- | --- |
| **长 prompt 的 prefill** | 低并发，设置几档输入长度，输出只生成 1 个 token。隔离 prefill 时避免命中已有前缀。 | Prefill attention kernel 耗时和 TTFT（首 token 延迟）。 |
| **长 KV、小并发的 decode** | 在微基准中先准备好 KV，令每条请求只提供一个 query 位置。服务压测用长输入、固定长度输出，先从并发 1 开始。 | Decode kernel 及分片归约耗时、TPOT（首 token 之后平均每输出 token 耗时），以及 ITL（相邻输出 token 的间隔）。 |
| **有排队的在线服务** | 用代表性请求回放长度分布和到达速率，逐步增加负载。有多轮前缀复用时，记录命中率。 | P95/P99 TTFT 与 TPOT、成功请求数/秒、输出 token 数/秒，以及满足延迟目标的请求数/秒。 |

下面的合成测试用来观察 **8K 输入、并发 1** 的生成表现。假设 vLLM 服务已启动，服务别名为 `bench-model`，并且模型上下文能容纳输入与输出。两个后端分别启动在同一个端口上，依次跑相同命令。

```bash
vllm bench serve --model bench-model --port 8000 \
  --dataset-name random --random-input-len 8192 --random-output-len 128 \
  --ignore-eos --max-concurrency 1 --num-prompts 64 --num-warmups 8 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99
```

`--ignore-eos` 让两组在这个合成测试里使用相同的输出预算。做在线回放时，可以保留真实停止条件，并逐档设置请求到达速率。压测工具的最大并发会影响它实际发出的请求速率，记录结果时也要带上实际到达率、完成率和错误数。 [vLLM 压测 CLI](https://docs.vllm.ai/en/latest/cli/bench/serve/)

### 算子加速能兑现多少，要看它在整步里占多久

假设一次 decode step 耗时 20 ms，其中 attention 占 4 ms。把这部分加速一倍，其余步骤维持原来的耗时，整步就从 20 ms 降到 18 ms，约为 **1.11 倍加速**。如果轻负载下的 TPOT 几乎相同，高并发下的达标吞吐却提高了，就可以再看新的后端是否减少了调度阻塞或释放了缓存空间。GPU trace 适合定位哪一段变了，服务压测适合检验这段变化对用户有多大影响。 [SGLang Profiling](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling) · [DistServe 的延迟与 goodput 定义](https://arxiv.org/abs/2401.09670)

一份可复用的结果至少应写明**实际后端、模型与硬件、输入和输出长度、并发或到达率、KV 格式**，再给出 kernel 耗时和用户侧指标。性能测试之外，可以对同一批代表性输入做输出质量检查，特别是同时改变 KV 精度时。这样读者就能看出某次加速发生在长 prompt 的首 token、长 KV 的逐 token 生成，还是高并发时的排队阶段。 [vLLM 后端支持表](https://docs.vllm.ai/en/stable/design/attention_backends/) · [vLLM 压测 CLI](https://docs.vllm.ai/en/latest/cli/bench/serve/)
