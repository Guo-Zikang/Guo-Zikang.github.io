---
layout: post
title: "大模型并行训练：DP、TP、PP 分别拆了什么？"
lang: zh-CN
---

## 1. 一步训练到底占了多少显存？

一个 7B 模型用 BF16 存权重，权重本体大约是 **14 GB**。用同一个模型做全参数训练，在一种常见的混合精度 Adam 配置下，参数、梯度和优化器相关张量合计就要 **112 GB**。即使把输入缩短、每次只喂一条样本，这笔按参数数量计算的开销也基本不变。要弄清楚为什么，先跟着一个训练 step 看这些张量什么时候出现、什么时候能腾出空间。 [ZeRO 论文 §4](https://arxiv.org/pdf/1910.02054#page=8)

### 前向、反向、更新各占什么？

先看单卡上的一个普通训练 step。假设优化器已经初始化，这一步只处理一个 microbatch，并在更新后把梯度设为 `None`。

| 阶段 | 主要显存开销 |
| --- | --- |
| **前向** | 权重和优化器状态已经在显存里。随着计算推进，逐层留下反向传播需要的激活。 |
| **反向** | 从最后一层开始计算梯度。反向用过的激活逐步释放，新算出的参数梯度则逐步累积。 |
| **参数更新** | Adam 用梯度更新一阶、二阶矩估计和权重。此时大部分前向激活已释放，但梯度还在，优化器实现也可能分配临时张量。 |
| **更新之后** | 清掉梯度后，权重和优化器状态留给下一步使用。 |

**峰值显存取决于哪些张量在同一时刻存活。** 序列长时，前向末尾或反向开始可能最高。反向过程中，尚未释放的激活也可能和一部分梯度同时占用显存。某些 Adam 实现会在更新时分配较大的临时张量，峰值也可能出现在 `optimizer.step()`。如果做梯度累积，后续 microbatch 的前向还会与此前已经积累的梯度重叠。 [PyTorch 显存时间线示例](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html) · [PyTorch Adam 实现选项](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)

### 7B 模型的 112 GB 是怎么算出来的？

假设有 70 亿个可训练参数，训练时保留 BF16 计算权重和 BF16 梯度，Adam 使用独立的 FP32 主权重和两份 FP32 矩估计。这沿用了 ZeRO 论文的 16 字节记账方式，论文中的低精度张量用的是 FP16，这里换成同样每个元素占 2 字节的 BF16。 [ZeRO 论文 §4.1](https://arxiv.org/pdf/1910.02054#page=8) · [Mixed Precision Training](https://arxiv.org/abs/1710.03740)

| 张量 | 每参数字节数 | 7B 模型 |
| --- | ---: | ---: |
| BF16 计算权重 | 2 | 14 GB |
| BF16 参数梯度 | 2 | 14 GB |
| FP32 主权重 | 4 | 28 GB |
| FP32 Adam 一阶和二阶矩估计 | 8 | 56 GB |
| **合计** | **16** | **112 GB（约 104.3 GiB）** |

主权重用于保留高精度的更新结果。权重每次只动一点，直接舍入回低精度可能丢掉很小的更新。Adam 的两份状态分别跟踪梯度和梯度平方的指数移动平均，因此每个参数要额外记两个数。这一配置在梯度清除后，留下的三项合计也有 **98 GB**。实际框架可能保留 FP32 梯度，或用一份 FP32 参数配合算子级 autocast。做预算时要按实际存在的权重副本、梯度和优化器状态分别计数。 [Mixed Precision Training §3.1](https://arxiv.org/pdf/1710.03740#page=3) · [PyTorch Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)

### 为什么同一个模型，序列一变长就可能 OOM？

参数量固定，**激活的大小会随每次前向处理的 token 数变化**。例如一个形状为 `[microbatch, sequence, hidden]` 的 BF16 张量，当三个维度分别是 1、8,192 和 4,096 时，单个张量就占 **64 MiB**。假设 32 层各保留一份这种张量，同时存活便是 **2 GiB**。这只是用一种张量说明量级。实际一层可能要保留多个中间结果，形状也各不相同。 [Reducing Activation Recomputation §2–3](https://arxiv.org/abs/2205.05198)

[FlashAttention]({% post_url 2026-12-07-flash-attention %})处理的是 Attention 内部的开销。它在前向保存输出和归一化统计，反向时按块重算所需的 Attention 中间值，从而省下完整的序列长度平方大小的分数和概率矩阵。**Activation checkpointing** 可以在更大的范围做类似的取舍，比如只保存一段 Transformer block 的输入，反向时重新执行这段前向，取回所需的激活。减小 microbatch 也能直接减少单次前向的激活，再通过梯度累积维持每次更新处理的样本数。 [FlashAttention §3.1](https://arxiv.org/pdf/2205.14135#page=5) · [PyTorch Activation Checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)

实测时，可以在暖机并走完至少一次参数更新后，重置峰值统计，再测一个完整的训练 step。PyTorch 的 `max_memory_allocated()` 记录张量分配的峰值，`max_memory_reserved()` 还反映缓存分配器向 CUDA 保留的空间。做多卡实验时，也要留意 NCCL 等库在 PyTorch 分配器之外申请的显存。先找出峰值发生在哪个阶段，再决定该缩减激活、改变优化器配置，还是把模型状态分到多张卡。 [PyTorch CUDA 显存分析](https://docs.pytorch.org/docs/2.15/torch_cuda_memory.html) · [PyTorch 显存时间线示例](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html)

现在手里多了一张 GPU。如果先给两张卡各放一份完整模型，再让它们各算一半样本，每张卡能省下哪些开销？下一节从数据并行的梯度同步讲起。

## 2. 数据并行 DP：模型复制到每张卡，梯度怎么合起来？

假设一次参数更新要用 4 条样本。用一张卡时，4 条都由它处理。用两卡同步数据并行时，两张卡各有一份相同的模型，分别处理 2 条样本。前向和反向都在各卡本地运行。算出梯度之后，两卡交换结果，让每个副本都拿到这 4 条样本共同决定的更新方向。PyTorch 的 `DistributedDataParallel`（DDP）负责梯度同步，样本怎么分由数据加载端决定，例如用 `DistributedSampler` 给每个进程分配数据。 [PyTorch DDP 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)

### 为什么平均两张卡的梯度就能更新模型？

先假设每条样本权重相同，两个副本从相同参数出发。为了方便计算，只看一个权重。假设 4 条样本对这个权重的梯度分别是 1、3、5、7。每张卡用自己那两条样本的平均 loss 做反向。

```text
GPU 0 的局部梯度 = (1 + 3) / 2 = 2
GPU 1 的局部梯度 = (5 + 7) / 2 = 6

两卡梯度的平均值 = (2 + 6) / 2 = 4
四条样本的平均值 = (1 + 3 + 5 + 7) / 4 = 4
```

这是因为**求和与求导可以交换**。对于能够拆成独立样本损失的目标，只要归一化方式一致，把全量数据放在一张卡上求平均梯度，与分到两张卡再合并梯度，在数学上等价。浮点归约的运算顺序可能带来细微数值差异。 [PyTorch DDP 梯度同步](https://docs.pytorch.org/docs/2.15/notes/ddp.html#internal-design)

**All-Reduce** 会把组内各 rank（进程）上对应位置的张量归约，并把结果交给每个 rank。DDP 默认的效果是对各 rank 的梯度取平均，写回每个副本的 `param.grad`。反向结束后，每个进程各自调用 `optimizer.step()`。只要初始参数、优化器状态和更新配置一致，各副本就能用相同的梯度更新自己的权重。 [PyTorch DDP 内部设计](https://docs.pytorch.org/docs/2.15/notes/ddp.html#internal-design)

### 梯度什么时候同步？

反向传播通常先算出靠近输出端的梯度，然后才轮到靠近输入端的梯度。DDP 把多个参数的梯度放进同一个 **bucket**。当一个 bucket 的梯度都就绪，DDP 就可以异步发起归约，同时 GPU 继续算其他梯度。这样，一部分通信时间可以被反向计算覆盖。等到所有 bucket 归约完成，训练才能用同步后的梯度更新参数。 [PyTorch DDP 内部设计](https://docs.pytorch.org/docs/2.15/notes/ddp.html#internal-design)

Bucket 太小，容易把通信切成很多次短操作，每次都要付启动开销。Bucket 太大，又可能等很久才凑齐梯度，把更多通信留到反向计算结束以后。实际扩卡时，可以在 profiler 里看每轮反向结束后还有多少通信没做完。各 rank 也要在同一个 bucket 上会合，某张卡计算慢或数据准备得晚，都可能让同组的卡一起等。 [PyTorch DDP bucket 参数](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)

### 加卡之后，global batch 会变多大？

**Microbatch** 是每个副本一次前向处理的样本数。**梯度累积**是在一次参数更新前做多次前向和反向。每个 microbatch 样本数相同且每个 rank 累积轮数相同时，有下面的关系。

```text
global batch = 每卡 microbatch 的样本数 × 梯度累积轮数 × DP size

单卡：2 条 × 4 轮 × 1 卡 = 8 条样本/更新
双卡：2 条 × 2 轮 × 2 卡 = 8 条样本/更新
```

双卡把同一次更新的样本分给了更多 GPU，每张卡只需累积两轮。如果双卡仍各累积四轮，global batch 会增到 16 条样本，训练本身的更新条件也变了。对等大小、分别取均值的 microbatch，可以把每轮 loss 除以累积轮数。PyTorch DDP 的 `no_sync()` 可以包住前几轮的**前向和反向**，让这些梯度先留在本地，最后一轮再同步累积结果，减少重复通信。 [PyTorch DDP `no_sync()`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync)

### LLM 的每卡样本数一样，梯度就能直接平均吗？

对语言模型，loss 常常按**参与监督的有效 token** 取平均。即使每张卡都有两条样本，序列长度、padding 或 loss mask 不同，有效 token 数也可能不同。比如 GPU 0 有 100 个有效 token，局部平均梯度为 2。GPU 1 有 300 个有效 token，局部平均梯度为 6。直接平均两卡得到 4，但按全局 400 个有效 token 平均应当是 **`(100 × 2 + 300 × 6) / 400 = 5`**。梯度累积时，分母也应覆盖这次更新里的所有 microbatch。 [Hugging Face 梯度累积说明](https://huggingface.co/blog/gradient_accumulation)

自己实现时，可以先累计各 rank 的有效 token loss 总和，再按所有 rank 的有效 token 总数归一化。若默认 DDP 已对梯度除过 DP size，就要把这一层平均计入缩放。例如各 rank 用 loss 总和做反向，同步结束后把梯度乘以 `DP size / 全局有效 token 数`，就得到全局 token 平均梯度。使用现成 Trainer 时，先核对它是否已经完成这一步。 [PyTorch DDP 归约语义](https://docs.pytorch.org/docs/2.15/notes/ddp.html#internal-design) · [Hugging Face token 级 loss 归一化](https://huggingface.co/blog/gradient_accumulation)

回到上一节的显存账。固定 global batch 时，增加 DP 可以减轻每个副本的样本计算。如果同时减小每卡 microbatch，还能省下一部分激活。普通 DDP 下，每个副本仍要保留完整参数、梯度和本地优化器状态。上一节的 7B 模型如果仅训练状态就装不进单卡，普通 DDP 加卡也解决不了这个问题。下一节看 ZeRO 和 FSDP 怎样把这些状态分到各卡。 [ZeRO 论文 §4–5](https://arxiv.org/pdf/1910.02054#page=8)

## 3. ZeRO 与 FSDP：每张卡一定要保存完整权重吗？

普通 DDP 同步完梯度后，每张卡都能独立更新整份模型。这意味着多个副本会用同样的梯度、同样的 Adam 状态，重复做同一次更新。如果让每张卡只负责更新自己持有的那部分参数，就能把这份重复状态省下来。**ZeRO（Zero Redundancy Optimizer）**把这个思路依次用到优化器状态、梯度和参数，三步省下的显存各不相同。 [ZeRO 论文 §5](https://arxiv.org/pdf/1910.02054#page=10)

### ZeRO 的三个阶段分别拆了什么？

沿用第 1 节的 7B 模型。BF16 计算权重和梯度各占 14 GB，FP32 主权重和两份 FP32 Adam 矩估计共占 84 GB。下面按 8 卡均匀分片计算，每个阶段都保留前一阶段的分片。表里只计参数、梯度和优化器相关张量，临时取齐的权重、激活和通信缓冲区需要另外预算。 [ZeRO 论文 §4.1、§5](https://arxiv.org/pdf/1910.02054#page=8)

| 方案 | 切分的张量 | 每卡模型状态估算 |
| --- | --- | ---: |
| 普通 DDP | 各卡保留完整状态 | 112 GB |
| ZeRO-1 | 优化器状态，含本例的 FP32 主权重 | 28 + 84 ÷ 8 = **38.5 GB** |
| ZeRO-2 | 优化器状态、梯度 | 14 + 98 ÷ 8 = **26.25 GB** |
| ZeRO-3 | 优化器状态、梯度、计算权重 | 112 ÷ 8 = **14 GB** |

**ZeRO-1** 让每张卡只用本地优化器状态更新自己负责的参数分片，更新后再让各卡拿到完整的新计算权重。**ZeRO-2** 进一步让归约后的梯度只留在负责更新它的卡上，反向过程中仍会产生需要参与归约的局部梯度。**ZeRO-3** 连用于前向和反向的计算权重也分片，执行到某个模块时才取齐所需权重。表里的 14 GB 恰好和单份 BF16 权重一样大，这是本例 8 卡、每参数 16 字节推出来的巧合。 [ZeRO 论文 §5](https://arxiv.org/pdf/1910.02054#page=10) · [DeepSpeed ZeRO 文档](https://www.deepspeed.ai/tutorials/zero/)

### FSDP2 计算一个 Transformer block 时发生了什么？

以 PyTorch **FSDP2** 的 `fully_shard` 为例。假设两张卡各处理自己的 microbatch，某个 block 的参数分成 A、B 两片。GPU 0 平时保存 A，GPU 1 保存 B。这个 block 采用 `reshard_after_forward=True`，于是一次前向和反向的路径如下。 [PyTorch FSDP2 API](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)

1. **前向前做 All-Gather。** 两张卡交换权重分片，每张卡暂时拿到完整的 A 和 B，然后各自计算自己的输入。
2. **前向结束后释放取齐的权重。** 两张卡恢复只持有本地参数分片，并按当前激活保存策略保留反向所需的信息。
3. **反向前再次 All-Gather。** 两张卡重新取齐 A 和 B，各自根据自己的 microbatch 计算这个 block 的梯度。
4. **梯度就绪后做 Reduce-Scatter。** 两张卡对应的梯度分片参与归约。GPU 0 最终只拿到 A 的聚合梯度，GPU 1 只拿到 B 的聚合梯度。反向完成后，优化器用这些梯度更新各自的参数分片。

可以把 Reduce-Scatter 和上一节的 All-Reduce 放在一起看。假设两张卡的局部梯度按 A、B 排列，分别是 `[2, 4]` 和 `[6, 8]`。用两卡平均的口径，All-Reduce 会让两张卡都得到 `[4, 6]`。Reduce-Scatter 则让 GPU 0 得到 A 对应的 `4`，GPU 1 得到 B 对应的 `6`。两片合起来仍是同一份全局梯度。 [PyTorch FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

ZeRO-3 和 FSDP2 都采用了按需取齐参数的思路。上面的 **14 GB** 使用的是 ZeRO 论文的字节口径。FSDP2 可以长期保存 FP32 参数分片，只在前向和反向期间取出 BF16 计算权重，梯度归约精度也可以单独设置。估算实际配置时，应按持久分片和临时计算副本各自的 dtype 重新算。 [PyTorch FSDP2 混合精度](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html#enabling-mixed-precision)

### 显存省了，为什么每步有时反而更慢？

先看每次取齐的**参数组有多大**。如果只在整个模型外层调用一次 `fully_shard`，前向开始前可能一次取齐整份模型。按 Transformer block 从内到外应用 `fully_shard`，则可以逐组取齐、逐组释放，剩余参数由最外层管理。组太小会增加小通信的启动开销，组太大会让更多完整权重同时留在显存里。 [PyTorch FSDP2 通信分组说明](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)

再看**通信能藏住多少**。执行当前 block 时提前取下一组权重，可以减少 GPU 等待数据的时间，但两组权重可能同时占显存。如果显存足够，也可以将部分模块设为 `reshard_after_forward=False`，把取齐的权重留到反向，省掉一次 All-Gather。两种调法都要同时看峰值显存和每步耗时，尤其关注 profiler 里有多少 All-Gather 暴露在计算之外。 [PyTorch FSDP2 预取教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html#forward-backward-with-prefetching) · [PyTorch FSDP2 重分片选项](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)

FSDP2 让一张卡只长期存一片权重，算到这个 block 时仍会临时拿到完整权重。如果单层权重和激活已经太大，或者希望几张卡共同完成这次矩阵乘法，就可以沿层内的张量维度切计算。这就是下一节的 **张量并行（TP）**。 [Megatron-LM 论文](https://arxiv.org/abs/1909.08053)

## 4. 张量并行 TP：怎样把同一层的矩阵乘法拆到多张卡？

假设 Transformer 的一个线性层要做 `Y = XW`。用 FSDP2 时，同组 GPU 分别处理自己的样本，计算前各自取齐这个模块的权重。用这里讨论的张量并行时，**TP 组内的 GPU 共同处理同一批 token，每张卡只用自己的权重分片做一部分矩阵乘法**。怎样切权重，决定了各卡算出的结果是拼接起来，还是相加。 [Megatron-LM §3、图 3](https://arxiv.org/pdf/1909.08053#page=4)

### 从一个两卡矩阵乘法看列切和行切

把 batch 和序列位置合在一起，记为 `T` 个 token。令 `X` 的形状为 `[T, d_in]`，`W` 为 `[d_in, d_out]`，先省略 bias。下文的行和列以 `Y = XW` 里的 `W` 为准。PyTorch 的 `nn.Linear.weight` 按 `[d_out, d_in]` 存储，所以看实际代码时直接认输入、输出维度更清楚。 [PyTorch Linear](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html) · [PyTorch TP API](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html)

```text
按列切（切输出特征）
W = [W₀ | W₁]
GPU 0 算 Y₀ = XW₀，GPU 1 算 Y₁ = XW₁
完整输出 Y = [Y₀ | Y₁]

按行切（切输入特征）
W 的上半部分是 W₀，下半部分是 W₁，X 对应切成 [X₀ | X₁]
GPU 0 算 P₀ = X₀W₀，GPU 1 算 P₁ = X₁W₁
完整输出 Y = P₀ + P₁
```

比如输入是 `[2, 3]`，权重第一行是 `[1, 2]`，第二行是 `[3, 4]`。按列切，两张卡算出 `11` 和 `16`，可以拼成 `[11, 16]`。按行切，它们分别算出 `[2, 4]` 和 `[9, 12]`，逐元素相加也得到 `[11, 16]`。列切时每张卡拿到了**一部分完整的输出特征**，下游能直接吃分片时就可以留在本地。行切时每张卡拿到的是**所有输出特征的部分和**，如果两卡都需要完整结果，就用 All-Reduce 求和。 [Megatron-LM §3](https://arxiv.org/pdf/1909.08053#page=4)

### MLP 为什么先列切，再行切？

以 `H = GELU(XW_up)`、`Y = HW_down` 为例。第一层升维，按输出特征把 `W_up` 分给两张卡。GPU 0 算自己的 `H₀`，GPU 1 算自己的 `H₁`。GELU 逐元素作用，每张卡可以对自己已经算完整的输出特征直接做激活。第二层降维，沿输入特征切 `W_down`，正好让对应分片接住 `H₀` 和 `H₁`。这样中间的宽激活可以一直分片，等回到模型的隐藏维度后才合并结果。Llama 风格的 SwiGLU 也能用这个思路，把 gate 和 up 投影的对应分片放在同一张卡，再在本地做逐元素乘法。 [Megatron-LM 图 3a](https://arxiv.org/pdf/1909.08053#page=4) · [PyTorch TP API](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html)

```text
GPU 0: X → 升维分片 → GELU → H₀ → 降维分片 → P₀ ─┐
                                                   ├─ All-Reduce 求和 → Y
GPU 1: X → 升维分片 → GELU → H₁ → 降维分片 → P₁ ─┘
```

反向沿同一条路走回去。两卡各自用完整的输出梯度和本地保存的激活，计算本地降维权重的梯度，再通过 GELU 计算本地升维权重的梯度。到了 MLP 的输入 `X`，每张卡算出的是自己那条分支对 `dX` 的贡献，需要再做一次 All-Reduce。**这里归约求和**，因为两张卡在为同一批 token 的同一个中间张量贡献梯度。上一节 DDP 默认取平均，是因为各副本各自处理不同样本。在这个输入和输出都复制、未启用 Sequence Parallelism 的经典布局里，整个 MLP 前向和反向各需要一次 All-Reduce。 [Megatron-LM §3、图 3a](https://arxiv.org/pdf/1909.08053#page=4)

### Attention 可以沿 head 拆吗？

可以。以标准多头注意力为例，Q、K、V 投影按输出维度切，让每张卡生成分给自己的完整 heads。在只有 TP 的情况下，每张卡仍处理这些 heads 的全部序列位置，可以在本地完成注意力计算，包括调用 [FlashAttention]({% post_url 2026-12-07-flash-attention %})。随后，把输出投影的输入维度按相同的 head 分法切开，各卡算出投影结果的部分和，再归约得到完整输出。GQA 有多个 query heads 共享 K/V，分片时还要让每个 query head 能拿到对应的 K/V。可用的 TP 度数和具体布局要一起看模型的 head 数、KV 组数和框架实现。 [Megatron-LM 图 3b](https://arxiv.org/pdf/1909.08053#page=4) · [Megatron Bridge 的 GQA 配置](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/attention-optimizations.html)

### 为什么 TP 开得越大，训练未必越快？

TP 能分摊层内大矩阵的权重和乘法，但分片越多，每张卡上的矩阵乘法也越小，GPU 可能更难跑满。通信还发生在**每个 microbatch、多个 Transformer block 的前向和反向**。例如，2,048 个 token、隐藏维度 4,096 的 BF16 张量，仅一次归约所处理的逻辑张量就有 **16 MiB**。实际每张卡在链路上发多少字节，取决于归约算法和拓扑。经典布局还会在一些边界复制完整激活，所以每卡峰值显存也要按实际布局算。 [Megatron 并行训练分析 §2.3、§3](https://arxiv.org/pdf/2104.04473#page=4) · [Sequence Parallelism 论文](https://arxiv.org/abs/2205.05198)

这就是为什么常把 TP 组放在有高速互联的同一节点内，先看把大层拆到几张 GPU 上能否满足显存和速度要求。如果还要往更多机器上扩展，可以考虑把不同层交给不同 GPU 组，让跨组传输集中在阶段边界。下一节就看流水线并行怎么安排这些阶段。 [Megatron 并行组合分析](https://arxiv.org/abs/2104.04473)

## 5. 流水线并行 PP：怎样把模型按层切开，同时让 GPU 少空转？

假设一个 decoder-only Transformer 有 32 层。用四张 GPU 做流水线并行，可以把第 1–8、9–16、17–24、25–32 层分给四个 **stage**，输入 embedding 放在第一段，输出投影和 loss 放在最后一段。每段保存自己负责的权重和相应的优化器状态。前向时，stage 把输出激活传给下一段。反向时，下一段把对这份激活的梯度传回去，上游才能算自己的参数梯度。实际部署中，一个 stage 也可以由一组 GPU 共同运行，例如在段内使用 TP。 [GPipe §2](https://arxiv.org/pdf/1811.06965#page=3) · [Megatron 并行训练论文，图 2](https://arxiv.org/pdf/2104.04473#page=3)

如果一次把整个 batch 喂给第一段，其他段要等数据传到自己才开工。**把一次更新要处理的数据切成多个 microbatch**，就能让第二段处理上一份输入的同时，第一段继续处理下一份输入。下面讨论的是同步训练。一次更新内，所有 microbatch 都使用同一版模型参数，等所有反向完成、梯度累积完毕再做更新。 [GPipe §2.2](https://arxiv.org/pdf/1811.06965#page=3)

### GPipe 先做完前向，1F1B 尽早做反向

用四个 stage、四个 microbatch 画两条时间线。每格代表同样长的一段时间，`F2` 表示第 2 个 microbatch 的前向，`B2` 表示它的反向，`·` 表示空闲。这里假设各段前向和反向各耗一格，忽略传输时间和优化器更新。 [Megatron 流水线调度，图 3–4](https://arxiv.org/pdf/2104.04473#page=3)

```text
GPipe    01 02 03 04 05 06 07 08 09 10 11 12 13 14
Stage 0  F1 F2 F3 F4 ·  ·  ·  ·  ·  ·  B1 B2 B3 B4
Stage 1  ·  F1 F2 F3 F4 ·  ·  ·  ·  B1 B2 B3 B4 ·
Stage 2  ·  ·  F1 F2 F3 F4 ·  ·  B1 B2 B3 B4 ·  ·
Stage 3  ·  ·  ·  F1 F2 F3 F4 B1 B2 B3 B4 ·  ·  ·

1F1B     01 02 03 04 05 06 07 08 09 10 11 12 13 14
Stage 0  F1 F2 F3 F4 ·  ·  ·  B1 ·  B2 ·  B3 ·  B4
Stage 1  ·  F1 F2 F3 ·  ·  B1 F4 B2 ·  B3 ·  B4 ·
Stage 2  ·  ·  F1 F2 ·  B1 F3 B2 F4 B3 ·  B4 ·  ·
Stage 3  ·  ·  ·  F1 B1 F2 B2 F3 B3 F4 B4 ·  ·  ·
```

**GPipe** 先把一批 microbatch 的前向都跑完，再跑反向。看最后一段，`F1` 在第 4 格完成，此后还要等三份前向，直到第 8 格才执行 `B1`。**1F1B（One Forward, One Backward）** 先把流水线填起来，中间尽量交替安排前向和反向，末尾再做完剩余的反向。最后一段做完 `F1` 就能做 `B1`，这一份激活可以更早释放。 [Megatron §2.2.1](https://arxiv.org/pdf/2104.04473#page=4)

两张时间线都用了 14 格。经典非交错 1F1B 改善的是**同时等待反向的 microbatch 数量**。在上述调度模型里，GPipe 每段可同时留着整批 microbatch 的反向所需数据，1F1B 的上限由流水线深度决定，越靠后的 stage 往往留得越少。比如把 microbatch 数从 4 加到 16，四段流水线的首段在 GPipe 中可能要为 16 份前向留状态，1F1B 中最多为 4 份留状态。实际占多少字节还取决于每份激活的大小和是否重算。 [GPipe §2.3](https://arxiv.org/pdf/1811.06965#page=4) · [Megatron §2.2.1](https://arxiv.org/pdf/2104.04473#page=4)

### 气泡有多大，怎么把它摊薄？

设有 `p` 个均衡的 stage，一次更新处理 `m` 个 microbatch。每个 stage 做一份前向和反向分别耗时 `t_f`、`t_b`。忽略通信、更新和阶段耗时不均，GPipe 和经典非交错 1F1B 的空转时间可以这样算。 [GPipe §2.3](https://arxiv.org/pdf/1811.06965#page=4) · [Megatron §2.2.1](https://arxiv.org/pdf/2104.04473#page=4)

```text
每段实际计算时间 = m × (t_f + t_b)
每段气泡时间     = (p − 1) × (t_f + t_b)
气泡占总时间比例 = (p − 1) / (m + p − 1)
```

上图每段计算 8 格、空闲 6 格，气泡约占 **43%**。四个 stage 保持不变，把 `m` 提到 8 和 16，比例分别降到约 **27%** 和 **16%**。看论文或 profiler 时要留意分母。Megatron 论文也用气泡时间除以理想计算时间，因此会写成 `(p − 1) / m`。在固定 global batch 和 DP 度数时，要增大 `m` 就得缩小每份 microbatch。这样可能让单次矩阵乘法跑不满 GPU，也可能增加 P2P 的消息次数。这两个效果都要放回每步耗时里看。 [Megatron §2.2、§3](https://arxiv.org/pdf/2104.04473#page=4)

### Interleaved 1F1B 为什么能缩短气泡？

把同一个 32 层模型切成 **8 个各含 4 层的逻辑段**，按模型深度编号 0–7。GPU 0 放段 0 和 4，GPU 1 放段 1 和 5，依此类推。一个 microbatch 的前向先走 `GPU 0 → 1 → 2 → 3`，再回到 GPU 0，继续走完第二轮。这种安排让每张卡可以在两个较短的本地模型分块之间交错安排工作。 [Megatron §2.2.2、图 4](https://arxiv.org/pdf/2104.04473#page=4)

在分块均衡、忽略通信的模型里，每卡两个分块可以把填充和排空带来的**气泡时间**减半。代价是同一个 microbatch 要跨更多分块边界，点对点传输也更频繁。跨节点链路带宽不足时，新增的传输可能吃掉节省的时间。PyTorch 的 `torch.distributed.pipelining` 提供了 `ScheduleGPipe`、`Schedule1F1B` 和 `ScheduleInterleaved1F1B`，可以用同一组模型切分与负载比较调度，再单独测试交错所需的多分块布局。 [Megatron §2.2.2、§5.3.2](https://arxiv.org/pdf/2104.04473#page=4) · [PyTorch Pipeline Parallelism](https://docs.pytorch.org/docs/2.15/distributed.pipelining.html)

实际划分时，**每张卡负责同样多层只是起点**。最后一段可能因为输出投影和 loss 更慢，MoE 或不同类型的层也会让各段计算量不均。如果某一段先跑满，其他段即使在稳态也会等它。压测时可以把各段的前向、反向、P2P 等待和峰值显存放在同一张表里。如果最慢的是最后一段，可以试着把它的一些 Transformer 层往前挪，再看整条流水线的步时。接下来，序列太长或专家太多时，还可以从 token 和专家这两个维度继续分工。 [GPipe §2.2–2.3](https://arxiv.org/pdf/1811.06965#page=3) · [Megatron 并行策略指南](https://docs.nvidia.com/megatron/parallelism-guide)

## 6. 长上下文和 MoE 还要拆哪些维度？

模型已经用 TP 拆了矩阵、用 PP 拆了层，训练时仍可能碰到两种不同的问题。序列一变长，每张卡光是为反向保留激活就快用完显存。换成 MoE 之后，每个 token 只跑少数专家，但整个模型的专家权重都要有地方放，还得把 token 送到对应的 GPU。这一节沿用 Megatron 的术语，分别看 **Sequence Parallelism（SP）**、**Context Parallelism（CP）** 和 **Expert Parallelism（EP）**。 [Megatron 并行策略指南](https://docs.nvidia.com/megatron/nightly/parallelism-guide)

### SP：把 TP 组里重复保存的激活沿 token 切开

回到第 4 节的两卡 MLP。经典 TP 在降维投影之后用 All-Reduce 求和，两张卡各得到一份形状为 `[tokens, hidden]` 的完整输出。接下来的常规 LayerNorm 是对**每个 token 的隐藏维度**做归一化。只要一张卡有某个 token 的全部 hidden 特征，就能对它做 LayerNorm。Dropout 和残差相加也可以在各自的 token 片段上完成。 [Reducing Activation Recomputation §4.2](https://arxiv.org/pdf/2205.05198#page=6)

于是，在降维投影之后，可以用 **Reduce-Scatter 沿 token 维度求和并分片**。GPU 0 留前半段 token，GPU 1 留后半段。等下一个按输出特征切分的 TP 投影需要全部 token 时，再用 **All-Gather** 取齐激活。这样，SP 把经典 TP 在这些边界的 All-Reduce 改成分开放置的 Reduce-Scatter 和 All-Gather，中间的逐 token 操作能一直保留分片布局。以 8,192 个 token、hidden size 4,096 的 BF16 激活为例，一份完整张量是 **64 MiB**，切成两份后每卡保存 **32 MiB**。这个数字只对应一份处于序列分片布局的张量，取齐期间仍需要完整激活的空间。 [Reducing Activation Recomputation §4.2、图 5–6](https://arxiv.org/pdf/2205.05198#page=6)

### CP：让同一条长序列由多张卡共同处理

把 8,192 token 序列分给两个 CP rank，每个 rank 负责 4,096 个 token 的前向与反向。常规线性层、LayerNorm 和 MLP 都可以在本地 token 上执行。自注意力的依赖会跨越分片。比如朴素地把前半段放在 GPU 0、后半段放在 GPU 1，GPU 1 上的 query 除了访问自己这半段中可见的位置，还要访问 GPU 0 的前半段 K/V。每个 rank 保留本地的 Q，通过全局交换或分块传递取得所需的 K/V。 [Megatron Context Parallel Overview](https://docs.nvidia.com/megatron/nightly/parallelism-guide/context-parallel)

环形实现可以边传 K/V 块边做 Attention。每个 rank 拿自己的 Q 和当前可见的 K/V 块算一部分，再用 [FlashAttention 篇]({% post_url 2026-12-07-flash-attention %})讲过的 online softmax 统计量合并结果。这里的 K/V 是**当前训练层产生的激活**。反向时，远端 query 对同一份 K/V 算出的梯度贡献也要归约回所属的 rank。CP 让每卡处理更少的 token，但在精确的全局 Attention 下，所有可见的 query–key 配对依旧要算。 [Ring Attention 论文](https://arxiv.org/abs/2310.01889) · [Megatron Context Parallel Overview](https://docs.nvidia.com/megatron/nightly/parallelism-guide/context-parallel)

因果掩码还带来一个负载问题。等长的前半段比后半段能看到的历史少，朴素的连续切法会让后半段的 rank 做更多 Attention 计算。一种均衡思路是先切成四个等长块，再让一张卡负责第 1、4 块，另一张卡负责第 2、3 块，让靠前和靠后的 query 混在同一个 rank 上。在理想的全因果 Attention 中，这样分配的可见 query–key 对数相同。那 SP 和 CP 能一起开吗？可以。以 TP=2、CP=2 为例，两个 TP 组各处理半条序列。组内做 TP，也可以用 SP 减少重复激活。到了 Attention，两个 TP 组里负责相同 head 分片的 rank 彼此交换 K/V。 [Megatron CP 图 1](https://docs.nvidia.com/megatron/nightly/parallelism-guide/context-parallel)

### EP：把专家分给不同 GPU，再按路由搬 token

在稀疏 MoE 层里，一个 token 通常只被 Router 分配给少数几个专家 MLP。假设一层有 4 个专家，GPU 0 存专家 0、1，GPU 1 存专家 2、3。GPU 0 上有个 token 的 top-2 专家是 1 和 3，那么一份激活交给本地专家 1，另一份发往 GPU 1 的专家 3。远端结果发回之后，再按 Router 给的权重合并到这个 token 的位置。 [Switch Transformers 论文](https://arxiv.org/abs/2101.03961) · [Megatron MoE Token Dispatching](https://docs.nvidia.com/megatron/nightly/moe#token-dispatching)

一个 batch 里，每张卡都可能给其他卡发送不同数量的 token。典型实现先按目标专家整理 token 激活，通过 **All-to-All** 分发，在各 GPU 上执行本地专家，再交换专家输出并恢复 token 顺序。反向也要沿这条路传梯度。如果 100 次 token→专家分配里，有 80 次落在 GPU 0、20 次落在 GPU 1，平均每卡 50 次就掩盖了热点。GPU 1 即使提前算完，后续仍可能在等 GPU 0 的结果。看性能时，除了总 tokens/s，还应看每个专家和每张卡收到的 token 数，以及分发、专家计算、结果回传各占多久。Router 的负载均衡辅助损失可以缓解专家过热，传输后端则影响这些 token 怎样跨卡或跨节点移动。 [Switch Transformers 论文](https://arxiv.org/abs/2101.03961) · [Megatron MoE 负载均衡与通信](https://docs.nvidia.com/megatron/nightly/moe)

SP 改变 TP 组内的激活布局，CP 让多个组分担长序列，EP 则按专家分配权重与计算。它们可以组合在同一批 GPU 上。比如 Megatron 的 **MoE Parallel Folding** 允许 Attention 层和 MoE 层在同一个 PP stage 内使用不同的 rank 分组。下一节回到一个没有 MoE 的 16 卡例子，先把 DP、TP、PP 的分组和通信路径画清楚。 [MoE Parallel Folding 论文](https://arxiv.org/abs/2504.14960)

## 7. 16 张 GPU 怎么分组，怎么知道拆得对不对？

假设有两台机器，每台 8 张 GPU，用同一个 32 层稠密 Transformer 做全参数训练。先试 `DP=2、TP=4、PP=2`。每个数据并行副本要占 8 张卡，两台机器各放一个。副本内部的两段流水线各用 4 张 GPU，每四张卡共同完成该段的层内计算。这里“一个副本”指一整条能完成前向和反向的模型流水线。 [Megatron 并行训练论文，图 2](https://arxiv.org/pdf/2104.04473#page=3)

### 先从 rank 编号画出通信组

假设每 GPU 对应一个进程，节点 A 的全局 rank 是 0–7，节点 B 是 8–15。选择 **TP 变化最快，其次 PP，最后 DP** 的顺序，各坐标从 0 开始，则 `rank = tp + 4 × pp + 8 × dp`。此时两条流水线的布局如下。 [Megatron rank 分组源码](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py) · [PyTorch torchrun 的 rank 定义](https://docs.pytorch.org/docs/2.15/elastic/run.html#definitions)

```text
节点 A / DP 副本 0   [ 0  1  2  3 ]  ⇄  [ 4  5  6  7 ]
节点 B / DP 副本 1   [ 8  9 10 11 ]  ⇄  [12 13 14 15 ]
                     PP stage 0        PP stage 1
                     Transformer 1–16  Transformer 17–32
```

| 组 | 成员 | 这组 GPU 在交换什么 |
| --- | --- | --- |
| **TP** | (0,1,2,3)、(4,5,6,7)、(8,9,10,11)、(12,13,14,15) | 同一 stage 内的权重分片共同算一层，归约部分结果，通常每个 microbatch 都会发生。 |
| **PP** | (0,4)、(1,5)、(2,6)、(3,7)、(8,12)、(9,13)、(10,14)、(11,15) | 同一副本内相邻 stage 的对应 TP rank 传前向激活、回传反向梯度。 |
| **DP** | (0,8)、(1,9)、(2,10)、(3,11)、(4,12)、(5,13)、(6,14)、(7,15) | 两个副本同步同一模型分片的梯度，开启分布式优化器时也可能交换参数分片。 |

例如 rank 0 在本层会跟 1、2、3 协作，到 stage 边界跟 4 交接，更新前再和 8 同步对应分片。这个布局让 TP 和 PP 都留在节点内，DP 跨节点。相同的并行度也可以有不同落位。当顺序是 **TP → DP → PP** 时，rank 0 的 TP 组相同，DP 对端变成 4，PP 对端变成 8。此时 DP 在节点内，PP 跨节点。哪种布局更快，要看各自传输的张量大小、频率和可重叠程度。 [Megatron 初始化源码](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/initialize.py) · [Megatron 跨节点通信分析 §4.1](https://arxiv.org/pdf/2104.04473#page=7)

### 配置文件里哪几项决定了这张图？

在 Megatron 的稠密模型训练配置里，先设 `--tensor-model-parallel-size 4` 和 `--pipeline-model-parallel-size 2`。在这里没有其他并行维度、总进程数为 16，DP 度数就是 `16 ÷ (4 × 2) = 2`。再设 `--micro-batch-size 2` 和 `--global-batch-size 128`，每个副本每次更新就处理 `128 ÷ (2 × 2) = 32` 个 microbatch。TP 和 PP 组都在协作处理这些数据，每个样本在 global batch 里只计一次。 [Megatron 并行配置示例](https://docs.nvidia.com/megatron/nightly/parallelism-guide#combining-strategies)

上图要求显式选择 **TP → PP → DP** 的排列。在 Megatron Core 的初始化接口里可以指定 `order="tp-cp-ep-pp-dp"`，在本例中 CP、EP 均为 1。Megatron-LM 的训练入口通过 `use_tp_pp_dp_mapping` 配置选择这一顺序。启动后要用真实分组验证落位。让各 rank 记录 hostname、`LOCAL_RANK` 和 TP/PP/DP 组成员，可以用 PyTorch 的 `get_process_group_ranks()` 读取进程组的全局 rank。这样能确认频繁通信的 rank 确实落在预期的机器上。 [Megatron 初始化源码](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/initialize.py) · [PyTorch 进程组 API](https://docs.pytorch.org/docs/2.15/distributed.html#torch.distributed.get_process_group_ranks)

只用数据并行时，PyTorch DDP 可以直接同步副本梯度。显存主要被优化器状态或权重副本占满时，FSDP2 可以沿 DP 组做分片。在组合并行里，这个组应由位于相同 TP 分片和 PP stage 的副本组成，例如上图的 `(0,8)`。对于 MoE，专家层和 Attention 层还可能采用不同的分组方式，可以按实际初始化出的组来读布局。 [PyTorch DDP 的组配置](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html) · [PyTorch FSDP2 的 mesh 参数](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html) · [MoE Parallel Folding](https://arxiv.org/abs/2504.14960)

### 怎么用公平的压测选布局？

先用同样 16 张卡做两组对照。第一组保持 `TP=4、PP=2、DP=2`，只切换 rank 映射，测 DP 跨节点和 PP 跨节点各要付多少代价。第二组保持每台机器各放一个副本，比较 `TP=4、PP=2` 和 `TP=2、PP=4`。后者减少每个 TP 组的规模，同时增加流水线深度。保持模型、输入和 padding、精度、global batch、优化器与激活重算策略一致，先固定 microbatch 对比，再给各布局单独调 microbatch。用相同初始 checkpoint 和输入做一次更新，对齐 loss 与梯度范数，并在合理数值容差内检查更新结果。 [Megatron 并行配置对比 §5.4](https://arxiv.org/pdf/2104.04473#page=9) · [Megatron Bridge 性能调优指南](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html)

等暖机和优化器初始化完成后，跑多步稳定测量，再单独抓几步 profiler trace。吞吐可以用窗口内实际参与 loss 的有效 token 数除以整个训练作业的墙钟时间。计数按唯一数据算，避免把 TP 或 PP 上的同一批 token 重复加进去。显存和步时要看最慢或最高的 rank，单看 rank 0 的日志容易漏掉瓶颈。 [Megatron Bridge 性能汇总](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary.html) · [PyTorch profiler](https://docs.pytorch.org/docs/2.15/profiler.html)

| 记录什么 | 怎样用它判断 |
| --- | --- |
| 每步耗时、有效 tokens/s | 在固定训练工作量下比较。步时更短，才说明同一份训练数据处理得更快。 |
| 各 rank 峰值显存 | 找最紧张的 stage，确认激活、分片取齐或通信缓冲区有没有把它推到上限。 |
| TP/DP 通信的关键路径 | 看计算是否真的在通信期间推进，以及最后还有多少通信拖住下一步。 |
| PP 的空转与 P2P 等待 | 看空转主要发生在填充和排空、最慢 stage 周围，还是跨节点交接时。 |

如果还要比较 8 卡到 16 卡的扩展，固定 global batch 测的是**强扩展**。例如从 8 卡的 100K tokens/s 到 16 卡的 170K tokens/s，这个假设例子的扩展效率是 `170 ÷ (2 × 100) = 85%`。如果加卡时也增大 global batch，应把每卡负载和每次更新处理的 token 量写出来，单独报告那组扩展结果。 [Megatron 并行扩展实验 §5](https://arxiv.org/pdf/2104.04473#page=7)

回到开头的 112 GB 显存账。先找到最占显存的张量，再决定从样本、模型状态、层内矩阵、层数还是序列上分工。16 张卡怎么摆，最终由两项结果决定：最紧张的 rank 能留出多少显存，以及同一份训练工作还需要等多少没有被计算覆盖的通信。
