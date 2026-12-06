---
layout: post
title: "大模型推理量化：从 INT4 权重到 FP4 KV Cache"
lang: zh-CN
---

## 1. 为什么推理需要量化

一个 8B 模型的 BF16 权重大约占 16 GB。把每个权重压到 4 bit，理论上只需要 4 GB。省下来的显存能让模型装进更小的 GPU，也能给长上下文和并发请求留出更多空间。但同一个模型在同一张卡上生成一个 token 会不会更快，还要看这一步的时间花在了哪里。

[投机解码]({% post_url 2026-12-04-speculative-decoding %})试图让目标模型一次前向提交更多 token。量化则改变一次前向里数据怎么存、怎么搬、怎么算。理解量化的收益，要分别看**显存容量、显存带宽和计算吞吐**。

### 先算容量：显存里除了权重，还有什么？

权重的理论体积可以直接用参数量乘以每个参数的字节数。这里用十进制 GB，按 80 亿个参数全部采用同一精度估算。

| 权重精度 | 每个参数的字节数 | 8B 权重理论体积 |
| --- | ---: | ---: |
| BF16 | 2 | 16 GB |
| 8 bit | 1 | 8 GB |
| 4 bit | 0.5 | 4 GB |

真实部署还要为量化比例因子（scale）、保留高精度的权重、临时缓冲区和 KV cache 留空间。权重通常由同一模型副本上的请求共享，KV cache 则随活跃请求持有的 token 数增长。因此，权重压缩带来的空间也可以交给请求调度器，用于保留更多上下文或容纳更多请求。即使每条请求的生成速度差别不大，整个服务的吞吐仍有可能提高。 [vLLM 量化格式](https://docs.vllm.ai/en/latest/features/quantization/formats/) · [PagedAttention 论文](https://arxiv.org/abs/2309.06180)

KV cache 有多大，可以用一个简化的全注意力模型算一遍。假设有 32 层、每层 8 个 KV head、每个 head 128 维，并用 BF16 保存。每个 token 在每层都要保存 K 和 V，合计占用 128 KiB。

```text
2（K 和 V） × 32 层 × 8 个 KV head × 128 维 × 2 字节
= 131,072 字节 = 128 KiB
```

这样，一条持有 32,768 个 token 的请求，KV cache 就约占 **4 GiB**。改用 8 bit 存储后，数据本体约占 **2 GiB**，此外还要计入 scale 等额外开销。这是按单条请求、未共享前缀、保留完整历史计算的估算。滑动窗口注意力或其他 KV 压缩结构会改变这笔账。 [NVIDIA 推理优化指南](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) · [vLLM FP8 KV Cache 文档](https://docs.vllm.ai/en/v0.31.0/features/quantization/quantized_kvcache/)

### 再看速度：prefill 和 decode 在等什么？

在 **prefill** 阶段，prompt 已经给定。同一块权重可以用于许多 token 的计算，矩阵乘法对权重的复用率较高，GPU 更容易接近算力上限。如果权重和激活都能用低精度表示，并且硬件与 kernel 能高效执行相应的矩阵乘法，量化就有机会缩短计算时间。对于很长的 prompt，也要单独考虑注意力的成本。 [NVIDIA 长上下文推理分析](https://developer.nvidia.com/blog/?p=120729) · [vLLM 量化 Kernel 支持表](https://docs.vllm.ai/en/latest/features/quantization/kernels/)

在 **decode** 阶段，普通自回归解码每轮只为每条请求推进一个 token。小 batch 时，同一轮读入的权重只能服务少量 token，稠密模型经常需要等待从高带宽显存（HBM）搬运权重。举个理想化的例子，如果每轮要从 HBM 读取 16 GB 权重，且持续读取带宽为 2 TB/s，单算这笔传输就需要约 **8 ms**。若压缩后的 4 GB 权重能直接以低精度从 HBM 读入，理想传输时间约为 **2 ms**。实际每 token 的延迟还受反量化、注意力、kernel 调度和有效带宽影响。这组数字只用来估算减少权重搬运能带来多大的收益。 [NVIDIA 长上下文推理分析](https://developer.nvidia.com/blog/?p=120729) · [vLLM 量化方案](https://docs.vllm.ai/en/latest/features/quantization/formats/)

batch 变大后，同一轮加载的权重可以服务多条请求，权重读取的成本被摊薄。与此同时，每条长请求都需要自己的历史 K 和 V。在全注意力解码中，每个新 token 都要对历史位置做注意力，KV cache 的读取量会随有效上下文增长。此时，即使权重已经很小，decode 也可能受 **KV 读取带宽**限制。MagicDec 在不同 batch size 和序列长度下观察到了这种瓶颈转移。 [MagicDec 论文 §3.2](https://arxiv.org/html/2408.11049#S3.SS2)

### 量化哪个张量，取决于瓶颈在哪

| 量化对象 | 主要收益 | 决定收益的条件 |
| --- | --- | --- |
| **权重** | 降低模型常驻显存，减少每轮从 HBM 读取的权重字节数。 | 适合权重占用大或小 batch decode 受权重带宽限制的场景。以 W4A16 为例，权重用 4 bit 存储，激活仍是 16 bit，运行时可以在 kernel 内解包或反量化。 |
| **权重和激活** | 在支持的硬件上使用低精度矩阵乘法，提高相应算子的计算吞吐。 | 取决于实际选用的 kernel，以及量化和反量化的额外开销。 |
| **KV cache** | 在同一显存预算下保留更多历史 token，也可能降低注意力读取 KV 的带宽开销。 | 收益取决于上下文长度、并发量和注意力 backend。 |

部署时可以先问三个问题。模型和上下文能不能装下？一轮 decode 的时间主要花在读取权重、读取 KV，还是计算上？量化后任务质量能否接受？这三个问题对应不同的收益和代价，也决定了该从权重、激活还是 KV cache 开始。 [vLLM 量化方案](https://docs.vllm.ai/en/latest/features/quantization/formats/) · [vLLM 量化 Kernel 支持表](https://docs.vllm.ai/en/latest/features/quantization/kernels/) · [vLLM FP8 KV Cache 文档](https://docs.vllm.ai/en/v0.31.0/features/quantization/quantized_kvcache/)

## 2. 量化到底做了什么

量化用有限个可表示的值去近似原来的数。以均匀整数量化为例，可以把这些可表示的值想成数轴上一排等距刻度。每个原始值被映射到最近的刻度，存储时只记这个刻度的整数编码。解包或计算时，再用编码和量化参数重建近似值。

### 浮点数怎样表示：FP32、FP16 和 BF16

二进制浮点数把位分给**符号、指数和小数部分**。对于规格化数，符号位决定正负，存储指数减去偏置（bias）得到真实指数，而有效数字开头的二进制 `1` 是隐含的。用 `F` 表示存储的小数位按二进制解释得到的非负整数，`t` 表示小数位数，规格化数的值可以这样算。 [NVIDIA CUDA 浮点数文档](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)

```text
数值 = (−1)^符号位 × (1 + F / 2^t) × 2^(存储指数 − bias)
```

| 格式 | 符号位 | 指数位 | 小数位 | 指数偏置 | 1 到下一个可表示数的间隔 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FP32**（IEEE binary32） | 1 | 8 | 23 | 127 | 2⁻²³ |
| **FP16**（IEEE binary16） | 1 | 5 | 10 | 15 | 2⁻¹⁰ |
| **BF16**（bfloat16） | 1 | 8 | 7 | 127 | 2⁻⁷ |

拿 `1.5` 来看，它写成二进制是 `1.1₂ × 2⁰`。符号位是 `0`，真实指数是 `0`，因此存储指数正好等于各自的偏置。小数位从 `1` 开始，剩余位置补 `0`。下面按「符号位 | 存储指数 | 小数位」分隔。 [NVIDIA CUDA 浮点数文档](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)

```text
FP32: 0 | 01111111 | 10000000000000000000000
FP16: 0 | 01111    | 1000000000
BF16: 0 | 01111111 | 1000000
```

FP16 和 BF16 都占两个字节。**FP16 在 1 附近的刻度间隔只有 BF16 的八分之一，BF16 则保留了与 FP32 相同的规格化指数范围。** 这两种 16-bit 格式因此有不同的取舍。FP16 在同一量级可以保留更多细节，BF16 能覆盖更宽的数值范围。FP32 和 FP16 对应 IEEE 754 的标准交换格式，BF16 采用相似的位布局。上面的公式针对规格化数，零、次正规数、无穷和 NaN 由特殊的指数编码表示。 [IEEE 754 编码参数](https://rtrb.org/FileTransfer/IEEE%20754-2019.pdf#page=24) · [Google Cloud BF16 说明](https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus)

浮点数的刻度间距会随指数变化。接下来先看均匀整数量化，其中同一组内的刻度间距由一个 scale 固定。

### Scale、zero point 和反量化

设原始值为 `x`，量化后的整数为 `q`。常见的仿射整数量化可以写成下面两步。

```text
量化：   q = clip(round(x / s) + z, q_min, q_max)
反量化： x_hat = s × (q - z)
```

- **Scale `s`** 是相邻刻度在原数值空间里的间隔。间隔越小，落在可表示范围内的值就能近似得越细。
- **Zero point `z`** 是实数 0 对应的整数编码。有符号整数的对称量化通常取 `z = 0`。遇到明显偏向一侧的数据，可以用非对称量化把有限的刻度分配给更合适的区间。例如，无符号 4 bit 的编码为 0 到 15，取 `s = 0.25`、`z = 4` 后，整数 4 对应实数 0，整个区间覆盖 −1 到 2.75。
- **舍入（rounding）**把除以 scale 后的数映射到最近的整数。**截断（clipping）**把超出编码范围的结果压到端点。反量化得到的是刻度值，落在同一个刻度上的原始值无法再区分。 [ONNX QuantizeLinear 规范](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) · [Jacob 等，CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Jacob_Quantization_and_Training_CVPR_2018_paper.pdf)

用一个对称 4 bit 的例子走一遍。为了保持正负两侧对称，这里只使用 −7 到 7 的整数编码，取 `s = 0.125`。此时能表示的区间是 −0.875 到 0.875。

| 原始值 | 除以 scale 后舍入 | 截断后的编码 | 反量化后的值 |
| ---: | ---: | ---: | ---: |
| −0.36 | −3 | −3 | −0.375 |
| 0.24 | 2 | 2 | 0.25 |
| 0.81 | 6 | 6 | 0.75 |
| 1.30 | 10 | 7 | 0.875 |

范围内采用最近舍入时，绝对误差最多是半格，也就是 `s / 2`。越界的 1.30 则被压到 0.875，误差达到 0.425。固定 bit 数时，扩大覆盖范围需要把格子拉宽，缩小刻度间隔则更容易截断极端值。选择 scale 就是在这两种误差之间做取舍。

### 一个离群值为什么能影响整组数？

假设一组数是 `[-0.36, 0.24, 0.81, 7.0]`，仍使用 −7 到 7 的对称编码。如果按最大绝对值定 scale，就要取 `7 / 7 = 1`。这样 7.0 可以精确表示，但 −0.36 和 0.24 都会变成 0，0.81 会变成 1。大多数值很小，却要与一个大值共享为它拉宽的刻度。

一种做法是在校准时允许截掉部分极端值，把更多刻度留给常见值。另一种做法是把张量分开，让范围不同的部分用各自的 scale。如果 7.0 所在的部分可以单独使用 scale，其余小值就能用更细的刻度。对于 LLM，离群值还可能在相同的激活通道中持续出现。此时，即使每个 token 都单独计算 scale，该 token 中的大通道仍可能影响其余通道。下一节介绍的 SmoothQuant 就是针对这个问题。 [SmoothQuant 论文 §3](https://proceedings.mlr.press/v202/xiao23c.html)

### 谁共享一个 scale？

设线性层权重矩阵形状为 `[输出通道, 输入通道]`，输入激活形状为 `[token 数, 隐藏维度]`。量化粒度决定在这两个矩阵里，哪些元素要共用刻度。

| 粒度 | 一组量化参数覆盖什么 |
| --- | --- |
| **Per-tensor** | 整个张量共用一组量化参数。存储和实现简单，单个离群值可能影响全局。 |
| **Per-channel** | 每个通道用一组。在线性层权重量化中，常见做法是每个输出通道一组。 |
| **Per-group** | 把一个通道再沿输入维度切成小组，例如每 128 个权重共用一组。各组可以适应不同的局部范围。 |
| **Per-token** | 每个 token 的激活向量用一组。可以在推理时按当前 token 的实际范围计算 scale。 |

组越小，刻度就越能适应局部数值，但要存储和读取更多 scale。只算权重和 scale，4-bit 权重每 128 个值共用一个 16-bit scale，平均是 **4.125 bit/参数**。如果组大小改成 32，平均就变成 **4.5 bit/参数**。实际还可能有 zero point、对齐和未量化层的开销。粒度能否高效执行，也取决于 kernel 能否把缩放融合进矩阵乘法。 [ONNX 量化粒度](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) · [vLLM 量化格式与存储成本](https://docs.vllm.ai/en/latest/features/quantization/formats/)

### 怎么读 W4A16、W8A8 和 FP8 KV？

**W** 指权重，**A** 指参与相关算子的激活，字母后的数字表示位宽。**W4A16** 通常用 4 bit 存权重，线性层的输入激活保持 BF16 或 FP16。**W8A8** 表示权重和激活都用 8 bit，具体可以是 INT8 或 FP8。**FP8 KV** 指用 FP8 存储注意力的 K 和 V 缓存，权重和其他激活可以用不同精度。计算和累加使用什么精度，还要看实际 kernel。 [vLLM LLM Compressor 方案指南](https://docs.vllm.ai/projects/llm-compressor/en/stable/steps/choosing-scheme/) · [vLLM FP8 KV Cache 文档](https://docs.vllm.ai/en/v0.31.0/features/quantization/quantized_kvcache/)

上面的等距刻度是整数量化的例子。FP8、FP4 有指数和尾数，数值间隔会随量级变化，也可以搭配共享 scale 调整覆盖范围。因此读量化配置时，除了看位宽，还要看**数据类型、共享 scale 的粒度，以及哪些张量采用该方案**。这些差异也解释了为什么同样标称是 4 bit 的模型，部署时可能有不同的显存占用和推理表现。 [vLLM 量化格式](https://docs.vllm.ai/en/latest/features/quantization/formats/)

## 3. 三种经典方法各解决什么问题

上一节讲的是怎么把一个数映射到低精度刻度。为了量化整层，还得回答一个问题：**应该让每个权重尽量接近原值，还是让这一层算出来的结果尽量接近原结果？**

设线性层的权重为 `W`，校准样本在这一层的输入为 `X`，其中每列是一个 token 的输入向量。原始输出为 `W X`。如果只量化权重，输出误差就是 `(Ŵ − W) X`，其中 `Ŵ` 是量化后用于计算的近似权重。同样大小的权重误差，乘上不同的输入会产生不同的影响。GPTQ、AWQ 和 SmoothQuant 都利用了这个事实，但干预的位置不同。 [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978) · [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html)

### GPTQ：量化一部分权重，再让剩下的权重补偿误差

最直接的做法是把每个权重独立舍入到最近的刻度，也叫 **Round-to-Nearest（RTN）**。GPTQ 关心的是量化前后**层输出的平方误差** `‖W X − Ŵ X‖²`。为了知道怎样调整权重会影响输出，它先用校准输入估计这个误差对权重的二阶信息。对单个输出通道，该二次目标的 Hessian 是 `2 X Xᵀ`，其中包含输入通道的幅度和相关性。 [GPTQ 论文 §3](https://arxiv.org/abs/2210.17323)

GPTQ 逐列固定权重的量化结果，用这些二阶信息计算补偿量，调整还没量化的权重。举个简化的例子。某个输出通道有两个权重 `[0.49, 0.49]`，而校准样本在这两个输入维度上总是一起取 1。原输出是 0.98。如果刻度间隔为 1，独立舍入会把两个权重都变成 0。若固定第一个权重为 0 后，先把它损失的 0.49 补到第二个权重上，再把第二个权重从 0.98 舍入到 1，层输出就变成 1。权重本身偏离了原值，但对这些校准输入，输出误差从 0.98 降到了 0.02。真实模型的输入关系更复杂，GPTQ 用校准统计决定把误差补到哪里。 [GPTQ 论文 §3](https://arxiv.org/abs/2210.17323)

补偿发生在离线量化阶段。部署时加载的是已经量化好的权重。典型用法是 3 或 4 bit 权重配高精度激活，运行速度取决于推理框架能用什么 kernel 读取和计算这些权重。 [GPTQ 论文](https://arxiv.org/abs/2210.17323) · [vLLM 量化 Kernel 支持表](https://docs.vllm.ai/en/latest/features/quantization/kernels/)

### AWQ：用激活找出值得保护的权重通道

AWQ 同样面向低比特权重。它先看校准数据里的激活幅度。如果某个输入通道在样本里通常很大，同样大小的权重舍入误差就容易被放大。AWQ 用每个输入通道的平均绝对激活作为信号，搜索合适的通道缩放比例。 [AWQ 论文 §3](https://arxiv.org/html/2306.00978#S3)

具体做法是把某个权重列乘以正数 `s`，再把对应的输入激活除以 `s`。量化之前，两边的缩放会在乘法中抵消，层输出保持等价。随后对放大过的权重做低比特量化。若一个通道的缩放使它在原数值空间获得更细的有效刻度，该通道的权重误差就能减小。但放大也可能拉大共享量化组的范围，影响其他通道，所以 AWQ 要在校准样本上比较不同缩放方案下的层输出误差。论文的低比特方案用缩放保护重要通道，仍可使用统一的权重位宽。 [AWQ 论文 §3](https://arxiv.org/html/2306.00978#S3)

和 GPTQ 相比，AWQ 的主要动作发生在**舍入之前**。它先调整各通道进入量化器时的范围。GPTQ 则在逐步舍入的过程中，用未量化权重补偿已经产生的误差。两者都可以用于常见的 W4A16 部署。 [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978) · [vLLM 量化方案](https://docs.vllm.ai/en/latest/features/quantization/formats/)

### SmoothQuant：把一部分量化难度从激活移到权重

如果目标是让权重和激活都用 INT8，光改善权重量化还不够。上一节提到，LLM 的某些激活通道可能持续出现大值。让这些通道与其他通道共享一个 scale 时，普通激活就容易落到少数几个刻度上。 [SmoothQuant 论文 §3](https://proceedings.mlr.press/v202/xiao23c.html)

SmoothQuant 用的也是成对缩放。用对角矩阵 `D` 保存每个输入通道的缩放比例，原始线性层在实数运算中有下面的等价形式。

```text
W X = (W D) (D⁻¹ X)
```

增大某个通道的缩放系数，会压低该通道的激活，也会放大对应的权重。SmoothQuant 用校准得到的激活范围和权重范围选比例，再通过参数 `α` 控制把多少量化难度移到权重侧。移得太少，激活还是难量化。移得太多，权重又可能出现较大的量化误差。缩放完成后，对权重和激活都做 INT8 量化，让支持 W8A8 的 kernel 能执行低精度矩阵乘法。 [SmoothQuant 论文 §4](https://proceedings.mlr.press/v202/xiao23c.html)

AWQ 和 SmoothQuant 用了相似的数学变换，但选比例的目的不同。AWQ 主要保护重要通道的**低比特权重**，激活可以保持高精度。SmoothQuant 则要让**权重和激活都适合量化到 INT8**。把这个区别记住，就不会因为两者都看激活、都做通道缩放而混淆它们。

### 校准、PTQ 和 QAT

这三种方法都属于**训练后量化（PTQ）**。校准时用一批样本跑前向，收集输入统计，用于估计 GPTQ 的层输出误差、搜索 AWQ 的通道缩放，或者估计 SmoothQuant 的激活范围。选择与实际任务相关的校准样本，可以让这些统计更接近部署时遇到的输入。**量化感知训练（QAT）**则在训练或微调时把量化的影响纳入前向过程，让模型通过梯度更新适应量化误差。 [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978) · [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html) · [QAT，Jacob 等](https://arxiv.org/abs/1712.05877)

| 方法 | 典型配置 | 主要保住什么 | 怎样做到 |
| --- | --- | --- | --- |
| **GPTQ** | W3A16 / W4A16 | 校准输入上的层输出 | 量化一列后，用剩余权重补偿输出误差 |
| **AWQ** | W4A16 | 对层输出影响较大的权重通道 | 用激活幅度指导通道缩放，再量化权重 |
| **SmoothQuant** | INT8 W8A8 | 低精度权重与激活共同计算时的层输出 | 用等价缩放平衡两侧的数值范围 |

## 4. 现代低精度格式与硬件

看到一个 checkpoint 标着「4 bit」，还需要知道这 4 bit 怎么解释、多少个值共用一个 scale，以及 GPU 最后用什么精度做矩阵乘法。**GPTQ 和 AWQ 描述怎样量化，INT4、FP8、MXFP4 和 NVFP4 描述数值怎样表示，kernel 则决定这些数进入 GPU 后怎样参与计算。** 这三件事一起决定显存、精度和速度。 [vLLM 量化格式](https://docs.vllm.ai/en/latest/features/quantization/formats/) · [vLLM Kernel 支持表](https://docs.vllm.ai/en/latest/features/quantization/kernels/)

### INT4 和 FP8 怎样分配有限的刻度？

第二节的 INT4 例子用了一个共享 scale。整数编码每增加 1，反量化后的值就增加一个固定的步长。这个步长由 scale 决定，在同一个组内保持不变。

FP8 延续了第二节里指数位与小数位之间的取舍。总共只有 8 bit 时，E4M3 多留一位给小数部分，E5M2 多留一位给指数。

| FP8 编码 | 指数位 | 尾数位 | 最大有限值（缩放前） | 特点 |
| --- | ---: | ---: | ---: | --- |
| **E4M3** | 4 | 3 | 448 | 同一量级的刻度更密，常用于推理中的权重和激活。 |
| **E5M2** | 5 | 2 | 57,344 | 能覆盖更大的数值范围，同一量级的刻度更疏。 |

表里的范围对应 FP8 论文定义的编码。推理时还可以给张量或分块配 scale，把数据映射到更合适的范围。这里的 **W8A8** 只给出了权重和激活的位宽，具体采用 INT8 还是 FP8、scale 多久更新一次，要看实际方案。 [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) · [NVIDIA FP8 缩放文档](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.16/user-guide/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html) · [vLLM 量化格式](https://docs.vllm.ai/en/latest/features/quantization/formats/)

### MXFP4 和 NVFP4 共用 E2M1，但缩放方式不同

E2M1 的 4 bit 包含 1 位符号、2 位指数和 1 位尾数。它能直接表示的非负数只有 `0、0.5、1、1.5、2、3、4、6`。MXFP4 和 NVFP4 都按块共享 scale，把这组刻度映射到每个块自己的数值范围。格式的区别主要体现在块有多大、scale 自身有多精细。 [OCP MX 格式规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/) · [NVIDIA NVFP4 技术说明](https://developer.nvidia.com/blog/?p=102000)

| 格式 | 每个值的编码 | 块大小 | scale | 每元素存储成本 |
| --- | --- | ---: | --- | ---: |
| **MXFP4** | E2M1 | 32 | 每块一个 8-bit E8M0 scale，取值为 2 的幂 | 4 + 8 / 32 = **4.25 bit** |
| **NVFP4** | E2M1 | 16 | 每块一个 8-bit E4M3 scale，再乘一个全张量 FP32 scale | 4 + 8 / 16 = **4.5 bit**，另计全张量 scale |

举个简化例子。一个块的最大绝对值是 18，而 E2M1 的最大有限值是 6。如果希望覆盖这个最大值，使用 2 的幂作为 scale 时，最小可选值是 4，能覆盖到 24。如果 scale 可以取 3，则恰好覆盖到 18。对于这个块里的另一个数 3.1，scale 为 4 时，最近的刻度对应原数值 4。scale 为 3 时，对应的值是 3。这只是用一个块展示 **scale 的取值范围本身也会影响误差**，实际的缩放算法还要考虑整个块的误差。 [OCP MX 格式规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/) · [NVIDIA NVFP4 技术说明](https://developer.nvidia.com/blog/?p=102000)

NVFP4 的块更小，离群值通常只会影响更少的元素，块 scale 也可以选得更细。代价是需要为同样数量的元素保存更多 scale。表中的数字只算值和块 scale，还没计入张量对齐、未量化层和运行时内存。 [vLLM 量化格式与存储成本](https://docs.vllm.ai/en/latest/features/quantization/formats/)

### 硬件执行时，FP4 有两条常见路径

- **低精度存储，高精度乘法。** 例如一个 W4A16 kernel 可以从 HBM 读取打包后的 4-bit 权重，在 kernel 内解包并乘上 scale，再用 BF16 或 FP16 的计算路径。这样主要省的是模型显存和权重读取带宽，尤其可能帮助小 batch 的 decode。
- **原生低精度矩阵乘法。** 例如在支持相应格式的 Blackwell GPU 上，匹配的 NVFP4 kernel 可以让权重和激活都进入低精度矩阵乘法，再以较高精度累加。这里既能减少数据搬运，也有机会提高矩阵乘法吞吐。端到端收益仍取决于激活量化、数据布局和其他算子的耗时。 [NVIDIA NVFP4 技术说明](https://developer.nvidia.com/blog/?p=102000) · [vLLM Kernel 支持表](https://docs.vllm.ai/en/latest/features/quantization/kernels/)

因此，判断 GPU 能否高效跑某个量化模型，要看**具体方案和实际选中的 kernel**。以 vLLM 为例，权重和激活格式、GPU 架构、矩阵形状和 scale 布局都会影响选择。即便 checkpoint 请求低精度激活，在缺少适用 kernel 时，也可能走 16-bit 激活的路径。实际部署可以检查启动日志里的 kernel，并分别测 prefill 和 decode。 [vLLM Kernel 选择与回退](https://docs.vllm.ai/en/latest/features/quantization/kernels/)

### gpt-oss-120b 为什么能装进单张 80 GB GPU？

gpt-oss-120b 有约 **116.8B 总参数**，每个 token 激活约 **5.1B**。MoE 路由让每个 token 只计算所选专家，但常规单卡部署仍需要存下所有专家的权重。模型把占参数量九成以上的 MoE 权重存成 **MXFP4**，而其他部分有各自的精度。模型卡列出的 checkpoint 大小约为 **60.8 GiB**，并报告该模型可以装进单张 **80 GB GPU**。checkpoint 体积和服务显存预算是两笔账，后者还要留出 KV cache 和工作缓冲区。 [gpt-oss 模型卡](https://deploymentsafety.openai.com/gpt-oss/paperbench)

这个案例里，MoE 路由决定每个 token 要计算哪些专家，MXFP4 决定专家权重的存储成本，推理后端则决定选中的专家如何计算。vLLM 为 gpt-oss 接入了专门的 MXFP4 MoE kernel。模型权重装下后，**KV cache 仍会随上下文和并发增加而增长**，这也是下一节单独讨论 KV cache 量化的原因。 [vLLM 的 gpt-oss 实现](https://vllm.ai/blog/2025-08-05-gpt-oss)

## 5. KV cache 量化与长上下文

权重量化省下的是模型副本常驻的显存。**KV cache 量化省下的是每条请求在运行中积累的显存。** Prefill 把 prompt 对应的 K 和 V 写进缓存，decode 每生成一个 token 又会追加新的 K 和 V。在全注意力下，后续 token 还会反复读取这些缓存。上下文越长、同时运行的请求越多，KV cache 的容量和读取带宽就越重要。 [PagedAttention](https://arxiv.org/abs/2309.06180) · [MagicDec §3.2](https://arxiv.org/html/2408.11049#S3.SS2)

### 同一块显存能装下多少上下文？

沿用第一节的例子，一条 32,768 token 的请求需要 **4 GiB** 的 BF16 KV 数据，FP8 则约需 **2 GiB**。假设扣除模型权重和工作缓冲区之后，专门留给 KV 的预算是 16 GiB，同时所有请求长度相同、没有共享前缀。只算 KV 数据本体，这个预算可以容纳约 **4 条 BF16 请求或 8 条 FP8 请求**。实际服务还要算 scale、缓存块对齐等开销。缓存容量增加后，可以用于接纳更多请求，也可以用于保留更长的上下文，但可用长度仍受模型和服务配置限制。 [vLLM FP8 KV Cache](https://docs.vllm.ai/en/v0.31.0/features/quantization/quantized_kvcache/) · [PagedAttention](https://arxiv.org/abs/2309.06180)

这个例子按固定长请求算容量。对有缓存复用的多轮 Agent 流量，还要看有多少历史前缀同时驻留、哪些请求共享前缀，以及缓存满了以后要重算多少前缀。降低每个 token 的字节数，可以让同一个缓存池保留更多可复用的状态。最终收益可能体现在更少的缓存淘汰或更高的并发，而单条请求的 token 间延迟变化不大。 [PagedAttention](https://arxiv.org/abs/2309.06180) · [SGLang KV Cache 量化文档](https://docs.sglang.io/docs/advanced_features/quantized_kv_cache)

### 缓存变小以后，注意力会更快吗？

要区分**缓存用什么格式存**和**注意力用什么精度算**。一种路径是从 HBM 读取低精度 K、V，在计算前反量化。另一种路径是由兼容的注意力 kernel 直接用低精度操作数参与部分计算。vLLM 文档举了 FlashAttention 3 的例子，在匹配的 FP8 路径中，Q 也会被量化，注意力算子可以使用 FP8 运算。SGLang 的文档则展示了 prefill 通过临时工作区反量化，而 decode 使用原生 NVFP4 kernel 的配置。两者说明了同一种缓存格式在不同阶段可以走不同的计算路径。 [vLLM FP8 KV Cache](https://docs.vllm.ai/en/v0.31.0/features/quantization/quantized_kvcache/) · [SGLang KV Cache 量化文档](https://docs.sglang.io/docs/advanced_features/quantized_kv_cache)

对短上下文，decode 可能仍主要在读权重，压缩 KV 省下的读取时间比较有限。对长上下文，历史 KV 可能占据更多的 HBM 流量，压缩后的读取收益也更容易超过反量化成本。即使 KV 字节数减半，权重读取、缓存写入、scale 处理和其他算子仍然要付出成本。要知道延迟到底改善了多少，需要在指定上下文长度和并发下比较实际的每输出 token 耗时。 [MagicDec §3.2](https://arxiv.org/html/2408.11049#S3.SS2) · [vLLM FP8 KV Cache](https://docs.vllm.ai/en/v0.31.0/features/quantization/quantized_kvcache/)

### 为什么 K 和 V 可以用不同的精度？

K 参与 Q 和 K 的点积，决定历史位置的注意力分数。如果两个位置的分数本来很接近，K 的量化误差就可能改变它们的顺序，并通过 softmax 改变权重。V 则是按这些权重加权求和的内容。V 的误差会改变传给下一层的信息，即使注意力权重没有变。由于两种误差进入注意力的方式不同，K 和 V 的 scale 粒度、位宽都可以分别选。 [KIVI 论文 §3](https://arxiv.org/html/2402.02750#S3)

KIVI 是一个具体例子。论文观察到，在评测的模型中，K 的大值容易集中在少数通道，因此按通道处理 K，而 V 按 token 处理。它还保留一小段高精度残余缓存，等新 token 攒够一组后再量化。这也说明，方案名里的「2 bit」通常描述低精度数据部分，缓存的实际体积还包括量化参数和残余缓存。 [KIVI 论文](https://arxiv.org/abs/2402.02750)

### DeepSeek-V4.1-Flash：同时减少缓存条目和每条的字节数

DeepSeek-V4.1-Flash 把两种优化叠在一起。**CSA2 让部分注意力层复用已有的全局 KV**，减少需要单独存储的缓存。主 KV 则使用 FP4，减少每个元素占用的字节。技术报告采用的是 **E2M1 值加每 16 个通道一个 E4M3 scale**，沿用了 NVFP4 的块缩放思路，省掉了全张量 scale。模型在后训练阶段用 QAT 适应这条主 KV 路径，读取时在注意力计算前做反量化，同时为更敏感的滑动窗口 KV 保留 FP8。 [DeepSeek-V4.1-Flash 技术报告 §2.3–2.4.4](https://arxiv.org/html/2609.19969#S2.SS4.SSS4)

报告给了两个不同口径的数字。常驻 HBM 的**全局 KV**是 **890 字节/token**，约为 DeepSeek-V4-Flash 同口径的 **1/4**。通过滑动窗口有界重放（SWA Bounded Replay），滑窗状态可在需要时从末尾一小段 token 重建，SSD 或主机内存里的**持久 KV**约降至原来的 **1/8**。前者综合了架构复用和数据精度，后者还包含了持久缓存策略的变化。这两个数字对应不同的存储位置和组成。 [DeepSeek-V4.1-Flash 技术报告 §3.2 与 §6](https://arxiv.org/html/2609.19969#S3.SS2)

### TurboQuant：把 KV 压到 3–4 bit，还要看什么？

TurboQuant 把问题看成在线向量量化。先对向量做随机旋转，让能量更均匀地分布到各坐标，再逐坐标映射到低比特码本。原论文还研究了用 1-bit QJL 对残差做校正，以减少**内积估计的系统性偏差**。论文在其 KV cache 实验中报告，3.5 bit/通道时质量与基线相近，进一步压到 2.5 bit/通道时出现了小幅退化。这是特定实验设置下的结果。 [TurboQuant 论文](https://arxiv.org/abs/2504.19874)

推理框架里的同名方案也有自己的实现取舍。vLLM 的 TurboQuant 路径提供多种 K/V 位宽组合，例如 **FP8 K + 4-bit V**。其中低比特 K 路径用 Hadamard 旋转和标量量化，V 则用均匀量化，代码文档说明实现中省去了论文的 QJL 步骤。因此，选择配置时可以同时检查**实际缓存容量、典型上下文长度下的 TPOT，以及长文检索或多轮任务的准确率**。省下多少显存、读得有多快、还能记得多少上下文信息，是三项要分别测量的结果。 [vLLM TurboQuant 实现](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/quantization/turboquant/)

## 6. 怎么判断量化在自己的负载上值不值

同一个 4-bit checkpoint，可能让单卡生成变快，也可能主要多腾出一块显存给 KV cache。后一种情况下，单条请求的速度变化不大，服务却能在同一台机器上接更多请求。所以在跑 benchmark 之前，先选定你真正想改善的指标。个人本地推理可能关心模型能不能装下、等第一个字要多久。在线服务通常更关心在延迟和质量达标时，一张卡能处理多少请求。 [DistServe](https://arxiv.org/abs/2401.09670) · [MLPerf Inference Datacenter](https://mlcommons.org/benchmarks/inference-datacenter/)

### 先做单变量对照，再测实际部署能跑到哪里

用同一基础模型的 BF16 版本做基线。硬件支持时，可以先跑下面四组，分别看权重、激活和 KV cache 的变化带来什么。

| 配置 | 权重与激活 | KV cache | 主要想回答的问题 |
| --- | --- | --- | --- |
| **BF16 基线** | BF16 | BF16 | 原模型的显存、速度和质量是什么水平？ |
| **W4A16** | 4-bit 权重，16-bit 激活 | BF16 | 压缩权重后，小并发 decode 是否更快？ |
| **FP8 W8A8** | FP8 权重与激活 | BF16 | 实际低精度矩阵乘法能否改善 prefill 或大 batch 吞吐？ |
| **FP8 KV** | BF16 | FP8 | 长上下文或高并发时，额外的缓存容量是否有用？ |

这里每个候选和基线对照，隔离的是一种**部署方案**。W4A16 与 FP8 W8A8 还涉及不同 checkpoint、量化配方和 kernel，直接比较它们无法把差异归因于位宽。如果首次对照里同时改了权重和 KV cache，也很难判断是哪项在起作用。可以先独立测，再把收益明确的配置组合起来测。 [vLLM 量化方案](https://docs.vllm.ai/en/latest/features/quantization/formats/) · [vLLM Kernel 选择](https://docs.vllm.ai/en/latest/features/quantization/kernels/)

第一轮固定 GPU 型号和数量、框架版本、并行方式、调度参数、tokenizer 和聊天模板。前缀缓存、投机解码、采样和停止条件也用相同设置，并记录实际选中的 kernel。第二轮可以让每种方案在**同一硬件预算和服务目标**下各自调优，例如让量化版本用省下的显存接更多并发。第一轮回答在相同配置下发生了什么，第二轮回答线上能兑现多少收益。如果 BF16 在目标设备上装不下，直接记录容量差异。任何延迟倍数都要来自两边都能运行的配置。 [vLLM Kernel 选择](https://docs.vllm.ai/en/latest/features/quantization/kernels/) · [SGLang Benchmarking](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling)

### 把输入长度、输出长度和流量拆开测

只跑一组平均长度，很容易把瓶颈掩盖掉。可以先用少量可控负载定位变化，再回放有代表性的真实请求。

| 负载 | 优先看什么 |
| --- | --- |
| **短输入、较长输出、并发 1** | 看 TPOT，观察权重压缩是否改善单用户 decode。 |
| **长输入、短输出、低并发** | 看 TTFT，观察 prefill 路径是否受益。 |
| **长上下文、较高并发** | 看 KV 池能容纳的 token 数、排队和 TPOT，观察收益来自容量还是解码提速。 |
| **多轮流量、重复前缀** | 分别测冷缓存和有代表性的热缓存，记录前缀命中率和尾延迟。 |

合成测试可以固定输入和输出长度，避免某个量化版本因为更早生成 EOS、少生成了很多 token 而显得更快。真实流量测试保留正常的 EOS 和工具调用行为，并单独报告输出长度分布。再把请求速率从低负载拉到排队开始上升的区域，观察瓶颈在哪个点出现。目标到达速率与压测工具的最大并发是两个参数。如果客户端限制了并发，实际发出的请求速率可能比设置值低。每个配置先预热，再在相同条件下重复测试。 [vLLM 压测参数](https://docs.vllm.ai/en/latest/cli/bench/serve/) · [SGLang Benchmarking](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling)

### 记录用户体验、资源消耗和任务质量

- **延迟**。TTFT 是从发请求到收到首 token 的时间，包含排队等开销。TPOT 是首 token 之后的平均每输出 token 耗时。再看一眼相邻 token 的间隔（ITL）、端到端延迟以及 P50、P95、P99，就能发现平均值掩盖的卡顿和长尾。
- **吞吐与显存**。同时记录成功请求数/秒、输出 token 数/秒、峰值显存、KV 池容量和使用率。像 vLLM 这样的引擎可以预分配 KV 池，整卡占用看起来相近时，实际可用的 KV token 数仍可能不同。也要记录超时、错误和抢占，否则低完成率可能让延迟数据看起来更好。
- **任务质量**。用同一批未参与校准的样本对比，按业务结果打分。代码生成看测试通过率，长文问答看能否找回分布在不同位置的证据，工具调用同时看 schema 是否合规、工具是否选对、参数是否正确。困惑度或通用跑分可以帮忙筛选配置，最后仍要检查部署真正依赖的任务。 [vLLM 生产指标](https://docs.vllm.ai/en/latest/usage/metrics/) · [MLPerf 负载与质量目标](https://mlcommons.org/benchmarks/inference-datacenter/)

### 用达标吞吐做最后决定

假设你希望每条请求的 TTFT 不超过 800 ms，TPOT 不超过 50 ms。可以把**同时满足两条延迟目标的成功请求数/秒**记为请求 goodput。举个纯示例。BF16 每秒完成 10 条请求，其中 95% 达标，goodput 是 **9.5 req/s**。某个 4-bit 版本每秒完成 12 条，但只有 75% 达标，goodput 是 **9.0 req/s**。单看吞吐会选 4-bit，按这组服务目标衡量则会选 BF16。实际比较时，还要先确认两个方案都达到了任务质量底线。 [DistServe](https://arxiv.org/abs/2401.09670) · [vLLM goodput 参数](https://docs.vllm.ai/en/latest/cli/bench/serve/#-goodput)

vLLM 提供了 `--goodput` 参数，可以直接用毫秒指定这些阈值。下面假设服务已启动，并给 BF16 和量化实例使用相同的服务别名。这个命令示例用固定长度的随机数据测性能，真实请求和质量评估另跑。

```bash
vllm bench serve --model bench-model --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 256 \
  --ignore-eos --num-prompts 500 --num-warmups 20 --request-rate 8 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --goodput ttft:800 tpot:50
```

换到量化实例的端口后，用同样的命令重测，再分别在几个请求速率下记录结果。最终可以把结论写得具体一些，例如「单用户 TPOT 基本相同，但在长上下文流量下，FP8 KV 能以同样的延迟目标承载更多并发」。这样的结论说明了收益来自哪里，也说明了什么条件下可以复用这个结果。 [vLLM 压测 CLI](https://docs.vllm.ai/en/latest/cli/bench/serve/)
