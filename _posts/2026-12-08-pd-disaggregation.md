---
layout: post
title: "PD 分离（Prefill–Decode Disaggregation）：什么时候值得跨 GPU 传输 KV Cache？"
lang: zh-CN
---

## 1. 为什么长 Prompt 会让其他用户的输出卡顿？

假设你正在用聊天机器人，回复本来每隔几十毫秒就更新一次，突然停了一下，接着又恢复原来的速度。同一时刻，另一位用户发来一份 8,192 token 的文档让模型总结。如果两个请求由同一个推理实例处理，这份长文档的 Prefill 就可能拉长你正在等待的那一步 Decode。 [DistServe §2.3、图 2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=5)

### 同一套模型，两种不同的工作

上一篇 [FlashAttention]({% post_url 2026-12-07-flash-attention %})讨论了 GPU 怎样执行一次 Attention。在线服务还要决定，每次前向里放哪些请求、让每个请求处理多少 token。这个决定之所以重要，是因为同一个模型在 Prefill 和 Decode 阶段的工作形态不同。 [Splitwise §II](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf#page=2)

- **Prefill（处理输入）**：假设前缀缓存没有命中，模型要处理整段 Prompt，写入各层的 KV cache，并得到用于预测首个输出 token 的 logits。输入 token 都已知，可以在一次前向中并行处理多个位置。长 Prompt 会提供大量矩阵乘法工作，通常更吃算力。
- **Decode（继续生成）**：在普通自回归解码中，每次前向为每条活跃请求处理一个新增位置，并利用此前保存的 KV cache。请求之间可以组成 batch，同一请求的下一步仍要等这一步的结果。小 batch 时，读取权重往往占了较大比例。上下文变长后，读取历史 KV 也可能成为主要开销。实际瓶颈随模型、batch 大小和上下文长度变化。 [Splitwise §II–III](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf#page=2)

### 长 Prefill 怎样拉长一次迭代？

同一个实例做连续批处理时，可以在每轮迭代重新决定哪些请求进入 batch。只做 Decode 的一轮可能很短。如果调度器把完整的长 Prefill 和正在生成的 Decode 塞进同一轮，这一轮会有更多工作，已有请求也要等这一轮结束才能拿到新 token。如果调度器让长 Prefill 单独占一轮，已有请求则要等到下一轮才能继续生成。Sarathi-Serve 的图 7 对照了不同调度策略，DistServe 的图 2 则实测了混入 Prefill 后一轮的执行时间怎样变化。 [Sarathi-Serve 图 7](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=7) · [DistServe 图 2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=5)

拿请求 A 举例。下面的时间仅用于说明机制。A 在 0 ms 发出第一个 token，请求 B 在 40 ms 时被调度进来做长 Prefill。

```text
时间（ms）       0      20      40                       180     200
请求 A          A₁ ──── A₂ ──── A₃ ───────────────────── A₄ ──── A₅
GPU 迭代         │ 纯 Decode │ 纯 Decode │ A 的 Decode + B 的长 Prefill │ 纯 Decode │
```

A 的前三个输出照常到达，第三个和第四个之间却隔了 **140 ms**。A 的上下文只多了一个 token，这次明显的延迟变化来自同一轮里加入了 B 的工作。即使 Attention kernel 已经很快，调度层怎么分配这一轮的工作仍会影响流式输出的节奏。 [DistServe §2.3](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=4)

### 首字快，为什么中间还是会停？

**TTFT（Time to First Token）**是从发出请求到收到首个输出 token 的时间。它包含排队、Prefill 等开销。长请求 B 如果迟迟没被调度，B 的 TTFT 就会变大。**ITL（Inter-Token Latency）**是相邻输出 token 的间隔。在上面的例子里，A 已经拿到首 token，之后仍出现一次 140 ms 的 ITL。统计较多请求时，P99 ITL 可以反映这类长间隔积累到什么程度。 [DistServe §2.1](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=3) · [vLLM 延迟指标](https://docs.vllm.ai/en/stable/cli/bench/serve/#-percentile-metrics)

还常见一个指标叫 **TPOT（Time Per Output Token）**，通常取单个请求在首 token 之后的平均间隔。假设上图就是从首 token 开始的一条完整输出，四个间隔是 20、20、140、20 ms，TPOT 为 **50 ms**。平均值能反映整体生成速度，单次 140 ms 的停顿要从 ITL 分布里看。 [DistServe §2.1](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=3)

### 把 Prefill 切成小块能缓解多少？

**Chunked Prefill** 把长 Prompt 的计算分摊到多轮迭代中。以 vLLM V1 为例，启用该功能时，调度器优先安排 Decode，再用这一轮剩余的 token 预算处理 Prefill。较小的预算可以限制一轮里混入的 Prefill 工作量，让正在生成的请求少等一些。对长请求本身来说，若每轮只能处理更小一段 Prompt，首 token 也可能来得更晚。 [Sarathi-Serve §3](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=7) · [vLLM Chunked Prefill 调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill)

如果服务对流式输出的尾延迟有严格要求，还可以把 Prefill 和 Decode 放到两个独立的 GPU 池。这样 B 的 Prefill 就不会进入 A 的 Decode 迭代。下一节会沿着 B 的请求继续走，看看它在哪一端算出首 token，又怎样把后续生成需要的 KV cache 交给另一端。 [DistServe §3.1](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=5)

## 2. 拆成两个 GPU 池后，一个请求怎么走？

回到上一节的 8,192 token 长请求 B。现在，已经在流式输出的请求 A 留在 Decode 池，B 的 Prompt 由 Prefill 池处理。两个池各自运行模型，每个实例持有一份完整的模型权重，权重可以分片到该实例的多张 GPU 上。对 B 来说，两个阶段仍然有先后依赖。Decode 池要延续 Prefill 在这次请求上算出的状态。 [DistServe §2.3–3](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=5)

```text
客户端 ──请求 B──▶ Router
                    ├──提交 Prompt──────▶ P worker
                    └──安排接手─────────▶ D worker

P worker ────────────传输 KV cache─────▶ D worker
D worker ────────────流式输出──────────▶ 服务入口 ──▶ 客户端
```

这张图画的是请求和数据的去向。Router 可以在 Prefill 完成前安排 Decode 端接手，也可以等 Prefill 返回后再选 Decode worker，具体取决于框架的调度方式。 [Dynamo 请求编排与后端差异](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving#router-orchestration) · [SGLang Decode 分配策略](https://docs.sglang.io/docs/advanced_features/pd_disaggregation#decode-allocation-policy)

### 从 Prompt 到首 token，再到第二个 token

1. **Router 选择 Prefill worker。** 它可以按负载选实例，也可以考虑已有的前缀缓存。这里假设 B 没有前缀命中，Prefill worker 要处理整个 Prompt，为每层 Attention 写入对应的 K 和 V。Prompt 最后一个位置的 logits 给出首个输出 token 的分布，采样后得到 `y1`。DistServe 和 SGLang 都把这一步采样放在 Prefill 端。 [Dynamo Router 编排](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving#router-orchestration) · [DistServe §3.1](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=5) · [SGLang PD 分离文档](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)
2. **两端交接该请求的状态。** 单凭 `y1`，Decode worker 无法恢复 Prompt 每一层的 K 和 V。两端要协调源端和目标端的 KV cache 块，并传输 Decode 端继续生成所需的数据。以 Dynamo 的 vLLM 后端为例，转交给 Decode 请求的元数据包含 KV 块 ID 和远端 worker 的连接信息。真正的 KV 张量可由 NIXL 在 worker 间直接传输，无需经由 Router 转发。 [Dynamo KV 传输与元数据](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving#efficient-kv-transfer)
3. **Decode worker 继续生成。** 在上述由 Prefill 采样 `y1` 的路径中，接手时的 KV cache 覆盖的是 Prompt。Decode worker 在 KV 就绪后，把 `y1` 作为新增输入，读取 Prompt 的 KV，写入 `y1` 对应的 KV，再从新的 logits 得到 `y2`。此后 B 可以加入 Decode 池里其他请求的 batch，持续生成直到结束。 [Splitwise §II.B、图 1](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf#page=2)

**首 token 算出来的时间和客户端看到它的时间是两个时间点。** 如果服务入口能先转发 Prefill 端的首 token，传输或排队引起的等待就可能出现在首 token 和第二个 token 之间。若客户端只消费 Decode 端的响应，交接中的等待也可能体现在 TTFT 里。比如 vLLM 的分离式 Generate API 路径只把 Decode 实例的响应发给客户端。排查延迟时，可以分别记录首 token 算出、KV 就绪和客户端收到首 token 的时间。 [vLLM Generate API 输出路径](https://docs.vllm.ai/en/stable/features/disagg_prefill/#generate-api-output-modes)

### 为什么 2P1D 也可能排队？

**2P1D** 表示两个 Prefill 实例和一个 Decode 实例。一个实例可以使用多张 GPU，所以这个比例说的是实例数量。拆开后，Prefill 池可以按输入长度、前缀命中率和首 token 延迟来配资源，Decode 池可以按并发序列数、生成速度和 KV cache 容量来配资源。两侧也可以单独选择张量并行度。 [DistServe §3](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=5) · [Dynamo xPyD](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving#runtime-reconfigurable-xpyd)

假设在同一种负载下，两台 P 每秒合计能做完 10 个 Prefill，而一台 D 稳态每秒只能完成 7 个请求。如果请求持续以每秒 9 个的速度到达，Prefill 池还有余量，整条链路却每秒积压约 2 个请求。排队可能发生在 Decode 准入前，也可能由反压把等待推回上游。输出越长，每条请求在 D 端占用 KV cache 和生成槽位的时间通常越长，原本合适的 P:D 配比也可能随之改变。 [Dynamo 性能与容量分析](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving#performance-characteristics)

对请求 B 来说，接下来还有一笔开销要算。它的 8,192 个输入 token 会留下多少 KV 数据？这些数据走 GPU 间链路时，换来的调度隔离值不值这段传输时间？

## 3. KV cache 要传多少，链路会不会成为新瓶颈？

### 8,192 个 token 要传多少数据？

沿用[量化篇]({% post_url 2026-12-06-llm-quantization %})的例子。模型有 32 层，每层有 8 个 KV heads，每个 head 128 维，用 BF16 存储。假设所有层都保留完整历史，Decode 端没有可复用的前缀，交接时就要搬运 Prompt 每个位置在各层的 K 和 V。这里按 **KV heads** 计数。GQA 的多个 query heads 可以共享一组 K 和 V。 [GQA 论文 §2](https://aclanthology.org/2023.emnlp-main.298/)

```text
每 token 的 KV = 2（K 和 V）× 32 层 × 8 heads × 128 维 × 2 字节
                = 128 KiB

请求 B 的 KV   = 8,192 × 128 KiB = 1 GiB
纯传输时间     = 1 GiB ÷ 40 GiB/s = 25 ms
```

这里的 **1 GiB** 是逻辑数据量，按整个请求在各张 GPU 上的 KV 合计，每个分片算一次。实际传输量取决于缓存块如何对齐、分片是否复制、两侧能否复用同样的 KV 块，以及传输时采用的精度。如果两端支持直接传输 8-bit KV，同样形状的数据本体约为 **512 MiB**，另有可能随格式传输的 scale 等数据。滑动窗口和 MLA 等架构也会改变估算。 [vLLM NixlConnector 兼容性表](https://docs.vllm.ai/en/stable/features/nixl_connector_compatibility/) · [vLLM 量化 KV cache 文档](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)

### 单条请求传得快，高峰期也能传得动吗？

先看拓扑。同节点的 GPU 如果通过 NVLink 互联，传输后端也支持对应路径，KV 可以走节点内高速链路。跨节点通常要经由网卡，GPUDirect RDMA 可以让支持它的网卡直接读写 GPU 显存。若实际走的是主机内存中转或 TCP 回退，带宽和延迟会变。DistServe 的一个实测案例把 P、D 对应的流水线阶段放在同一节点，尽量用节点内 NVLink 搬 KV。在论文的实验设置中，超过 95% 的请求传输延迟低于 30 ms。这个数字与当时的任务和部署位置有关。 [Dynamo 通信指南](https://docs.nvidia.com/dynamo/v1.0.2/kubernetes-deployment/deployment-guide/disagg-communication) · [DistServe §6.3、图 10](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=12)

再看并发。假设多个 worker 共用同一条瓶颈链路，留给 KV 的**合计有效带宽**是 40 GiB/s。每条请求都要传 1 GiB 时，这条路径最多能持续承载约 **40 个请求/秒**。如果 Prefill 池每秒产出 60 份这样的 KV，链路每秒就多积压约 20 GiB 的待传数据，直到准入限流或反压降低输入速率。即使平均流量低于带宽上限，长请求集中完成的瞬间也可能让传输排队。做容量估算时，要按**共享同一瓶颈的请求速率 × 每条请求的传输字节数**算，压测再看高分位交接时间。

两侧的张量并行配置也会影响有效带宽。比如 Prefill 侧用 TP=4，把 KV heads 分在四个 rank，Decode 侧用 TP=1，在一个 rank 上接收。数据量估算仍可从 1 GiB 起步，传输端却要把各处分片放到正确的目标位置。SGLang 针对这类配置支持用 GPU staging buffer 聚合细小的 KV 切片，批量传输后再写入 Decode 的缓存页。这个过程也解释了为什么同样的 KV 字节数，换一种布局就可能跑出不同的传输时间。 [SGLang 异构 TP 和 staging buffer](https://docs.sglang.io/docs/advanced_features/pd_disaggregation#heterogeneous-tp-with-gpu-staging-buffer)

### 传了 25 ms，用户也一定多等 25 ms 吗？

看有多少传输时间落在**请求的关键路径**上。Splitwise 会把已经算好的层的 KV 发往 Decode，同时 Prefill GPU 继续算后续层。假设 25 ms 的传输里有 20 ms 和该请求的 Prefill 重叠，Prefill 结束时就还要等约 5 ms 的传输。这个示例只算重叠后的剩余时间，实际还可能有握手、目标缓存分配、重排和 Decode 排队。异步传输也能让 GPU 同时处理**其他请求**，但本请求开始 Decode 的前提仍是所需 KV 已经就绪。 [Splitwise §IV.C](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf#page=7) · [Dynamo KV 传输](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving#efficient-kv-transfer)

观察时可以分开记录**实际传了多少、传了多久、请求等了多久才进入 Decode**。例如 vLLM 的 NIXL 指标提供传输字节数和传输时长的直方图。要解释一次流式停顿，还可以按请求对齐 Prefill 完成、Decode 侧 KV 就绪和首轮 Decode 的时间。这样可以区分数据还在路上，还是数据已经到了、请求仍在排队。 [vLLM NIXL 指标](https://docs.vllm.ai/en/stable/usage/metrics/#nixl-kv-connector-metrics)

### 前缀命中能省计算，也能省传输吗？

要看命中在哪一侧。**Prefill 端命中**可以少算已有前缀，但 Decode 端如果缺这些块，仍得从别处拿到它们。**Decode 端命中**则可能直接减少这次交接的字节数。比如 B 的前 4,096 个 token 已经在目标 Decode worker 上，按缓存块对齐并且连接器支持跳过命中块时，只需再传约 **512 MiB**。KV-aware routing 因此需要同时考虑缓存和负载。命中更多的 worker 能省下计算或传输，但它的队列如果更长，请求仍可能更晚拿到结果。 [vLLM NixlConnector 实现文档](https://docs.vllm.ai/en/latest/api/vllm/distributed/kv_transfer/kv_connector/v1/nixl/) · [Dynamo KV-aware routing](https://docs.dynamo.nvidia.com/dynamo/v1.2.0/user-guides/kv-cache-aware-routing)

长 Prompt 既可能让共置部署的 Decode 更容易卡顿，也会让分离部署要搬的 KV 变多。有多少收益，要看传输并发、部署拓扑和缓存命中共同决定的交接等待。下一节看 Splitwise、DistServe 和 Mooncake 怎样处理这些取舍。

## 4. Splitwise、DistServe 和 Mooncake 各解决了什么？

继续看请求 B。它带来 8,192 个输入 token，后面可能还有好几轮追问。**Splitwise** 关心处理这份 Prompt 和继续生成分别需要什么硬件，**DistServe** 关心怎样配卡才能让首 token 和生成速度都达标，**Mooncake** 则把问题延伸到了后续请求，看看这次计算出来的 KV 怎样留在集群里复用。

### Splitwise（ISCA 2024）怎样给两个阶段选硬件？

Splitwise 在 A100 和 H100 上分别测量 Prompt 处理和逐 token 生成，考察算力、内存带宽和功耗。长 Prompt 中许多位置可以一起计算，更容易用上新 GPU 的算力。逐 token 生成在论文测量的负载下更容易受内存带宽限制，提高峰值算力的收益相对有限。分池后，作者可以给 Prefill 用 H100，让 Decode 用 A100，也可以两边都用 H100，只给 Decode 池设更低的功率上限。相同的任务，在这几种配法下对成本和供电的要求不同。 [Splitwise §III、§IV.D](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf#page=7)

这笔账还要计入 KV 交接。Splitwise 同时选定处理 Prompt 和生成 token 的机器。对于较小的 Prompt，可以等 Prefill 完成再整批传，较大的 Prompt 则可以逐层传，让前面层的 KV 传输和后面层的计算重叠。作者在实机上测量传输开销，再结合生产请求轨迹模拟集群配置。在一组模拟中，给 Decode 端 H100 限功耗后，相较 H100 共置基线，在成本和吞吐相同的条件下，所需的集群功率预算低了 **25%**。具体收益取决于工作负载和互联。 [Splitwise §IV.C](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf#page=7) · [Splitwise §VI.C 图 19a](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf#page=10)

### DistServe（OSDI 2024）怎样把延迟目标变成配卡问题？

DistServe 用 **SLO（服务级别目标）** 定义一条请求怎样才算达标。它要同时满足 TTFT 上限和 TPOT 上限。假设两个配置分别能接 100 和 120 请求/秒，但同时满足两项延迟要求的比例分别是 92% 和 85%。如果规定至少 90% 的请求都要达标，第一个配置在这个负载点满足要求，第二个配置虽然处理得更多，却得降低负载才能重新比较。论文用 **per-GPU goodput** 衡量的是，在满足指定达标比例的前提下，每张 GPU 能承载的最大请求到达率。 [DistServe §1、§2.1](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=3)

算法先用性能数据估算不同 P/D 并行配置的处理能力，再选择各池的资源分配和实例数。放置也参与决策。如果跨节点带宽偏低，可以让 P 和 D 上对应的流水线阶段落在同一节点，让这部分 KV 走节点内链路。论文的 32 张 A100 实验覆盖聊天、代码补全和摘要。在用 ShareGPT 测试三种 OPT 模型时，按至少 90% 的请求满足两项延迟目标来计，DistServe 每张 GPU 能承载的请求到达率是当时 **vLLM 共置基线的 2.0–4.6 倍**。 [DistServe §4](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=7) · [DistServe §6.2、图 8](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=11)

### Mooncake（FAST 2025）怎样用缓存减少重算？

如果用户带着原来的长文档继续追问，只要新请求和此前请求共享的 token 前缀还在缓存里，已经算好的 K 和 V 就有机会复用。Mooncake 为 Kimi 把节点的主机内存、SSD 和网络资源组织成分布式 **Mooncake Store**。全局调度器 **Conductor** 会根据可复用的前缀、预计 Prefill 时间和排队情况选择实例。比如命中最长前缀的机器已经排了很多请求，较空闲的机器可以拉取这些 KV，再计算后缀。常用的缓存块还可以留多个副本，减少大量请求同时向同一个节点取数据。 [Mooncake §3–4、图 2](https://www.usenix.org/system/files/fast25-qin.pdf#page=5)

过载时还要决定哪些请求值得先做 Prefill。假如 B 算完之后 Decode 池已经没有容量，前面花掉的算力可能等不到一次有效回复。仅按 Decode 当前负载做准入，也可能在 Prefill 耗时较长时误判，因为还有一批已经接收的请求正在 P 端计算。Mooncake 的后续期刊论文详细讨论了**基于预测的提前拒绝**，用 B 预计完成 Prefill 时的 Decode 负载做准入判断。 [Mooncake 期刊论文 §4.3](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf#page=15)

FAST 论文报告，Kimi 的 Mooncake 部署相较此前基于 vLLM 的系统，在 A800 和 H800 集群上分别多处理了 **115% 和 107% 的请求**。这是作者报告的生产对比，反映的是整套系统改动的结果。它和上面两篇论文里的功率预算、达标请求率分别回答不同的问题。 [Mooncake FAST 2025 论文 §5](https://www.usenix.org/system/files/fast25-qin.pdf#page=9)

下一节转到 vLLM 和 SGLang，沿着请求路径看 Router、P/D 实例与 KV 传输后端各负责哪一段。

## 5. 在 vLLM 和 SGLang 里，PD 分离怎么落地？

先在一台 Linux 机器上用两张 NVIDIA GPU 跑 **1P1D**。P 和 D 各占一张卡，使用同一模型和兼容的 KV 格式，客户端只访问统一入口。两套示例都用 **NIXL** 搬运 KV，便于看清框架的分工。以本文引用的版本为准准备运行环境，并按各自文档安装与 CUDA 环境匹配的 NIXL。下面每套的三个长驻进程分别在三个终端启动。 [vLLM v0.33.0 NixlConnector 指南](https://docs.vllm.ai/en/v0.33.0/features/nixl_connector_usage/) · [SGLang v1.0.0 PD 分离指南](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/pd_disaggregation.mdx)

### vLLM 通过 Proxy 编排，由 Connector 搬运 KV

以 **vLLM v0.33.0** 为例。Prefill 实例通过 `--kv-transfer-config` 声明自己是 `kv_producer`，Decode 实例声明为 `kv_consumer`。两者的 HTTP 端口分别是 8100 和 8200，NIXL 则通过独立的 side channel 交换握手信息。同一台机器上，为这两个实例分别指定 5600 和 5601。第三个终端从同一版本的 vLLM 源码目录启动测试代理。 [vLLM 单机示例](https://docs.vllm.ai/en/v0.33.0/features/nixl_connector_usage/#basic-usage-on-the-same-host) · [v0.33.0 代理源码](https://github.com/vllm-project/vllm/blob/v0.33.0/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py)

```bash
# 终端 1 · Prefill
CUDA_VISIBLE_DEVICES=0 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
  vllm serve Qwen/Qwen3-0.6B --port 8100 --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'

# 终端 2 · Decode
CUDA_VISIBLE_DEVICES=1 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
  vllm serve Qwen/Qwen3-0.6B --port 8200 --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'

# 终端 3 · 等两个实例就绪后启动测试代理
python tests/v1/kv_connector/nixl_integration/toy_proxy_server.py --port 8192 \
  --prefiller-hosts 127.0.0.1 --prefiller-ports 8100 \
  --decoder-hosts 127.0.0.1 --decoder-ports 8200
```

代理先向 P 发一个生成上限为 1 token 的内部请求，再把 P 返回的 `kv_transfer_params` 附到原请求上发给 D。D 用这些参数找到并读取远端的 KV 块，代理将 D 的响应流转回客户端。HTTP 负责传请求和交接信息，KV 张量走 Connector 的传输路径。这里选用 `kv_load_failure_policy=fail`，这样远端 KV 加载失败时，测试请求会明确失败。vLLM 也有 `MooncakeConnector`，切换时要按它自己的文档配置。分离功能仍标为实验性，示例代理用于验证接线，实际服务可由 Dynamo 等编排层接管路由。 [vLLM 工作流](https://vllm-project.github.io/2026/09/29/disaggregated-serving-guide.html) · [vLLM 加载失败策略](https://docs.vllm.ai/en/v0.33.0/features/nixl_connector_usage/#kv-load-failure-policy) · [vLLM Connector 列表](https://docs.vllm.ai/en/v0.33.0/features/disagg_prefill/) · [Dynamo 部署指南](https://docs.nvidia.com/dynamo/v1.3.0/user-guides/disaggregated-serving)

### SGLang 由 worker 声明角色，Router 读取并配对

以下对应 **SGLang v1.0.0 和 sgl-router 0.1.0**。两个 worker 用 `--disaggregation-mode` 声明角色，用 `--disaggregation-transfer-backend` 选传输后端。Router 通过 `--worker-urls` 连接两端，读取 worker 声明的角色和 Prefill 的 bootstrap 端口。这里沿用官方的 Llama 示例，每张 GPU 都需要有足够显存运行该模型，并提前准备权重访问权限。0.5 系列的旧版 SGLang Model Gateway 使用另一套启动参数。 [SGLang v1.0.0 发行说明](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) · [SGLang 单机 NIXL 示例](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/pd_disaggregation.mdx)

```bash
# 终端 1 · Prefill，默认从 GPU 0 开始
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode prefill --disaggregation-transfer-backend nixl \
  --port 30000

# 终端 2 · Decode，使用 GPU 1
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode decode --disaggregation-transfer-backend nixl \
  --base-gpu-id 1 --port 30001

# 终端 3 · Router
sgl-router --model-id meta-llama/Llama-3.1-8B-Instruct --no-tokenizer \
  --worker-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
  --host 127.0.0.1 --port 8000
```

从另一个终端访问 `http://127.0.0.1:8000/readiness`，HTTP 200 表示两类 worker 已登记。请求进入后，Router 选定 P 和 D，bootstrap 信息让两端可以为同一个请求协调 KV 交接。两端也可以选用 Mooncake 传输后端。例如 NVIDIA 跨节点 RDMA 部署要按机器的网卡配置 `--disaggregation-ib-device`。这个参数控制的是数据走哪张网卡，Router 的 worker URL 则指定请求发给哪一个实例。 [SGLang Router 和 Mooncake 部署示例](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/pd_disaggregation.mdx) · [Dynamo 后端交接元数据](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving#backend-specific-transfer-metadata)

### HTTP 能返回以后，怎么确认 KV 真的走了预期的路径？

先从统一入口发一个多 token 的流式请求。下面以 vLLM 为例，测 SGLang 时换成端口 8000 和对应的 Llama 模型名。

```bash
curl --fail-with-body -NsS http://127.0.0.1:8192/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role":"user","content":"Explain why prefill and decode can run on different GPUs."}],
    "max_tokens": 128,
    "temperature": 0,
    "stream": true
  }'
```

能收到完整的流式响应后，再发一条未命中前缀、长度超过多个 KV 块的 Prompt，结合 P/D 日志确认它走了预期的两个实例。vLLM 的 worker `/metrics` 提供 NIXL 传输字节数、时长和失败次数，可以用来确认这条新请求确实触发了传输。跨节点后还要验证两条路径。Router 要能访问 P/D 的 HTTP 服务，worker 之间也要能握手并使用预期的传输网卡。以 vLLM 的 NIXL 为例，跨机器需要配置对端可达的 `VLLM_NIXL_SIDE_CHANNEL_HOST`。使用 UCX 时，看 UCX 选择的设备和实际传输情况，尤其要核对计划使用 RDMA 的部署有没有走到 TCP。 [vLLM NIXL 环境变量](https://docs.vllm.ai/en/v0.33.0/features/nixl_connector_usage/#environment-variables) · [vLLM NIXL 指标](https://docs.vllm.ai/en/v0.33.0/usage/metrics/#nixl-kv-connector-metrics) · [Dynamo 通信诊断](https://docs.nvidia.com/dynamo/v1.0.2/kubernetes-deployment/deployment-guide/disagg-communication)

起步时让两边用相同的 TP 大小和 KV 精度，方便核对数据路径。之后再按负载分别调 P/D 配比，或尝试不同 TP 和低精度 KV。是否支持这些组合，要一起看模型架构、KV 布局和 Connector 版本。1P1D 跑通后，就可以用相同 GPU 预算的共置部署做对照，测尾延迟和达标吞吐。 [vLLM NixlConnector 兼容性表](https://docs.vllm.ai/en/v0.33.0/features/nixl_connector_compatibility/) · [SGLang 异构 TP 配置](https://docs.sglang.io/docs/advanced_features/pd_disaggregation#heterogeneous-tp-with-gpu-staging-buffer)

## 6. 什么负载值得拆，怎么做公平的压测？

### 先确认长 Prefill 确实在拖慢 Decode

最值得试 PD 分离的是一种具体情形。线上混着短聊天、长文档或 Agent 请求，GPU 上经常同时有新 Prompt 要处理和旧请求在流式输出。调过 Chunked Prefill 之后，每逢长 Prompt 进入，正在生成的请求依旧频繁超出 ITL 目标。如果把 Prefill 放到另一组 GPU，并且 KV 能及时交接，就有机会缓解这类卡顿。低并发时，两阶段很少争用，独立 GPU 池容易闲置，还多了一次 KV 交接。如果 Decode 已经受 KV 容量限制，从同一个 GPU 预算里再划卡给 Prefill，反而可能装不下原有的并发。 [Sarathi-Serve §3](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=7) · [Dynamo 容量分析](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving#capacity-effects-of-disaggregation)

### 给共置和分离同样的 GPU 预算

以 **4 张相同 GPU、单卡能装下模型并留出 KV 空间**为例。共置基线可以跑 4 个各占一张卡的实例，都开启 Chunked Prefill，并扫描几档每轮 token 预算。PD 分离在同样的 4 张卡上试 **1P3D、2P2D、3P1D**。两边都允许调参。第一轮固定同一框架版本、模型权重、KV 精度、输出设置和 GPU 拓扑，并通过各自服务入口发送同一批请求。调优后再用独立的一段流量复测，记录最终配置。跨节点时，还应注明节点分布和 KV 所用的链路。 [vLLM Chunked Prefill 调优](https://docs.vllm.ai/en/v0.33.0/configuration/optimization/#chunked-prefill) · [DistServe §4](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=7)

压测可以用下面三组负载逐步定位问题。暖机要覆盖两套部署，正式测量前把缓存状态设成同样的起点。测热前缀时，用同一序列预热并记录两侧实际命中量，路由策略带来的命中差异本身也是结果。 [vLLM 压测参数](https://docs.vllm.ai/en/v0.33.0/cli/bench/serve/) · [Mooncake §4–5](https://www.usenix.org/system/files/fast25-qin.pdf#page=8)

| 负载 | 怎么测 | 主要看什么 |
| --- | --- | --- |
| 短输入，低并发 | 用短 Prompt 和固定输出长度，先跑低到达率 | Prefill 干扰很小时，拆分引入多少交接延迟 |
| 短长混合，逐级加压 | 让短聊天与 8K Prompt 并发，随后改变输出长度和突发程度 | 长 Prefill 是否拉高短请求的 P99 ITL，哪个池或哪条链路先排队 |
| 多轮和共享前缀 | 重放按会话排序的流量，分别测冷缓存和预热缓存 | 实际少算了多少 Prefill，跨池搬了多少 KV，热点是否集中 |

### 固定到达率，看曲线怎样变化

线上服务的输入请求有自己的到达时间。可以先用开放环压测，以低、中、高几档请求速率逐级加压。有真实 trace 时，可以重放原始的到达间隔和会话顺序。每个负载点记录实际发送速率、完成速率和错误率，确保客户端没有成为瓶颈。对照时尽量复用请求序列和到达时间，并重复运行到有足够样本估计尾延迟。如果同时设置很紧的客户端并发上限，服务变慢后压测器也会少发请求，实际到达率就可能低于设定值。 [DistServe §6.1](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=10) · [vLLM 到达率与并发参数](https://docs.vllm.ai/en/v0.33.0/cli/bench/serve/#-request-rate)

下面是 **vLLM v0.33.0** 的一个合成负载点。通过第 5 节的分离入口发固定长度的请求，测共置时换成共置部署的入口。4 请求/秒、800 ms TTFT 和 40 ms TPOT 都是示例值。短长混合和共享前缀要另做对应的负载。

```bash
vllm bench serve --backend openai --endpoint /v1/completions \
  --base-url http://127.0.0.1:8192 --model Qwen/Qwen3-0.6B \
  --dataset-name random --random-input-len 8192 --random-output-len 128 \
  --random-range-ratio 0 --ignore-eos --seed 42 \
  --request-rate 4 --num-prompts 512 --num-warmups 16 \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 50,95,99 \
  --goodput ttft:800 tpot:40 --save-result --save-detailed
```

### 同时看达标吞吐、尾延迟和排队

每个负载点至少记录 **P50/P99 TTFT、P99 ITL、请求和输出 token 的总吞吐、错误率**，再算 **goodput**。这里的 goodput 是每秒成功完成且同时满足 TTFT、TPOT 阈值的请求数。比如同样收到 60 请求/秒，共置有 54 个达标，PD 分离有 57 个达标，goodput 分别是 54 和 57 请求/秒，达标比例分别为 90% 和 95%。拒绝、超时和失败的请求也计入达标比例的分母。接着沿到达率曲线找出各配置在满足指定达标比例时能稳定承载的最高请求速率，再按 GPU 数归一化。这与第 4 节 DistServe 的比较口径对应。 [DistServe §1、§6.2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=11) · [vLLM goodput 参数](https://docs.vllm.ai/en/v0.33.0/cli/bench/serve/#-goodput)

如果产品在意流式输出突然停住，就单独看短请求的 P99 ITL，以及首、次 token 之间的延迟。TPOT 是请求内的平均值，容易冲淡偶发的长停顿。vLLM 的 `--goodput` 支持 TTFT、TPOT 等请求级阈值。如果还要把流式停顿纳入达标条件，可以事先约定每条请求允许的最大 token 间隔，再用详细记录重新计算。对异常点，把客户端时间线与 Prefill 排队、KV 传输、Decode 准入和显存占用对齐，判断是干扰少了，还是等待挪到了首 token 或首、次 token 之间。 [vLLM 压测指标](https://docs.vllm.ai/en/v0.33.0/cli/bench/serve/#-percentile-metrics) · [DistServe §6.3 延迟分解](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=12)

回到开头的两个用户。拆分之后，A 的流式回复如果更平稳，B 仍能及时拿到首 token，而且同样的 GPU 预算下有更多请求同时达标，这笔 KV 传输就值得付。若 A 的卡顿减轻、B 却频繁卡在 KV 交接或 Decode 排队上，先从链路和 P:D 配比找原因，再用同一组流量复测。
