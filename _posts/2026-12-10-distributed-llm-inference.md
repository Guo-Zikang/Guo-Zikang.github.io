---
layout: post
title: "大模型分布式推理：同样 16 张 GPU，应该切模型还是加副本？"
lang: zh-CN
---

## 1. 模型放得下，为什么还要多张 GPU？

假设一个 8B 模型装进了一张 GPU。你在空闲时发一条短消息，回复很快就开始输出。到了高峰期，同一个模型有时要排很久才吐出第一个 token，有时首 token 来得很快，后面却断断续续。这涉及三个不同的问题。GPU 能同时容纳多少请求的状态？已经在跑的请求要花多久？新请求要排多久？多给一张卡，可以让两张卡合跑一个模型，也可以各放一份模型，分别接请求。两种方案改变的是请求路径上的不同环节。 [vLLM 并行与扩展指南](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) · [DistServe §2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=3)

### 权重放得下，十条长请求的状态放得下吗？

[并行训练篇]({% post_url 2026-12-09-llm-training-parallelism %})从权重、梯度、优化器状态和激活算显存。在线自回归推理省掉了反向和参数更新，但每条活跃请求都要保存供后续 Decode 使用的 **KV cache**。权重由该实例上的请求共用，KV cache 则随同时缓存的 token 数增长。前缀复用可以让部分请求共享已有的 KV 块。 [PagedAttention 论文](https://arxiv.org/abs/2309.06180)

按一个简化的稠密模型估算。8B 参数用 BF16 存权重，约占 **16 GB（14.9 GiB）**。假设有 32 层全注意力、每层 8 个 KV heads、head dimension 为 128，K 和 V 也用 BF16，则可以按下面的乘法算出每个已缓存 token 的 KV 开销。

```text
2（K 和 V）× 32 层 × 8 个 KV heads × 128 × 2 字节 = 128 KiB
```

每条请求缓存 8,192 个 token，就需要 **1 GiB**。如果有十条这样的请求同时活跃，且彼此不共享前缀，仅权重和 KV 就要约 **24.9 GiB**，已经超过一张 24 GiB 卡的容量，还没计入运行时显存和临时缓冲区。引擎可以限制同时在跑的请求数，把其他请求留在队列里。若单条目标长度能放下，增加副本也可以分摊这些请求。若一个实例连权重和一条目标长度请求的状态都放不下，就要让实例跨卡分担显存，或者降低权重、KV 的精度等。部署时可以从 vLLM 日志读取实际可用的 KV token 容量。 [vLLM KV cache 容量说明](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) · [量化篇]({% post_url 2026-12-06-llm-quantization %})

### 一条请求已经开始跑了，还要等什么？

先看一种常见的 Prefill 和 Decode 共置部署。请求到达后，网关选定一个推理实例，引擎把请求放进等待队列。轮到它时，Prefill 处理尚未缓存的输入、构建 KV cache，并得到采样首 token 所需的 logits。随后，普通自回归 Decode 反复用上一步生成的 token 和已有的 KV cache 算下一步，服务端把结果陆续流式返回。

```text
发请求 → 网关选实例 → 排队 → Prefill → 发出首 token
                                      ↓
                             Decode → 发出后续 token
```

- **TTFT（Time to First Token）**是客户端发出请求到收到首个流式输出的时间。排队、输入处理和网络都会算进去。对比空闲时和高峰时的 TTFT，再结合服务端排队时间，可以判断首 token 主要慢在哪一段。
- **ITL（Inter-Token Latency）**看相邻输出的间隔，能抓住流式输出里的停顿。客户端一般按收到的流式块打点，如果一次返回多个 token，测到的就是块间隔。
- **TPOT（Time Per Output Token）**按请求计算，取首 token 之后的生成耗时除以后续输出 token 数。它反映平均生成速度，单次长停顿还要看 ITL 分布。 [vLLM Benchmark CLI 的指标定义](https://docs.vllm.ai/en/stable/benchmarking/cli/#understanding-the-latency-metrics)

如果只有一个请求时就慢，可以让多张卡共同做它的前向，测量分摊计算和权重读取节省的时间，能否覆盖卡间通信。普通自回归生成仍有逐步依赖，多张卡可以合作完成当前一步，下一步依然要等当前输出。加一个独立副本能给新请求另一个去处，已经在跑的这条请求仍由原实例处理。 [DistServe §2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=3) · [vLLM 数据并行部署](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)

### 低负载时够快，为什么高峰期还会排队？

假设请求 A 还要生成 100 个 token，请求 B 再生成一个就结束，请求 C 刚到。如果引擎按整批请求调度，C 要等这批里最慢的 A 跑完。Orca 提出的**迭代级调度**把决定粒度缩短到一轮模型执行。B 结束后就可以离开 batch，下一轮只要还有 token 预算和 KV 空间，调度器就能纳入 C 的 Prefill，同时推进 A 的 Decode。这是连续批处理（continuous batching）的核心。 [Orca 论文 §4.1](https://www.usenix.org/conference/osdi22/presentation/yu)

批处理能提高总吞吐，但一轮的耗时也可能变长。假设只跑 Decode，1 条请求每轮耗时 20 ms，4 条合批后每轮耗时 32 ms，每条每轮各产出 1 个 token。总输出从 **50 token/s** 提升到 **125 token/s**，单个用户等下一个 token 的时间却从 20 ms 增加到 32 ms。这个例子里的数字用于说明吞吐和延迟怎么算。实际在线上，长 Prefill 还可能进一步拉长某一轮，具体机制见 [PD 分离篇]({% post_url 2026-12-08-pd-disaggregation %})。 [Sarathi-Serve 论文](https://www.usenix.org/conference/osdi24/presentation/agrawal)

当持续到达的请求超过单实例在延迟目标下能消化的速率，队列就会积起来。对能独立运行的稠密模型副本，把新请求分给其他实例可以增加服务容量。下一节看多张 GPU 怎样合作跑同一个实例，以及 TP 和 PP 分别会在哪一步等待通信。 [vLLM 数据并行部署](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/) · [DistServe 的达标吞吐分析](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

## 2. TP 和 PP 怎样让多张卡跑完同一个 token？

假设请求刚生成了 token `xₜ`。普通 Decode 的下一步用它作为输入，从 embedding 跑到最后一层，一边读取各层已有的 KV cache，一边为当前位置追加 K 和 V，最后用 logits 采样出 `xₜ₊₁`。TP（张量并行）让多张 GPU 一起算**同一层**，PP（流水线并行）让不同 GPU 组依次算**不同层**。两种方式都能分摊权重显存，区别在于中间结果要在哪里等、等多少次。矩阵具体怎么切，可以接着看[并行训练篇]({% post_url 2026-12-09-llm-training-parallelism %})的第 4 节。 [Megatron-LM §3](https://arxiv.org/pdf/1909.08053#page=4) · [DistServe §3](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=5)

### TP 把同一层分给多张卡，为什么还是要等？

以经典 Megatron 布局为例。Attention 的各卡先算各自负责的 heads，并读取对应的历史 KV。做输出投影时，各卡算出的是同一个隐藏向量的部分和，用一次 **All-Reduce** 把结果加起来，让组内每张卡都拿到合并结果。MLP 也类似，先在各卡上独立做升维和激活，再合并降维投影的部分和。这种布局下，一个稠密 Transformer block 的前向就有两个归约点。实际引擎可能用融合通信，或者采用不同的张量布局。 [Megatron-LM §3、图 3](https://arxiv.org/pdf/1909.08053#page=4)

设隐藏维度为 8,192，激活为 BF16。这一轮若只为一条请求处理一个新位置，一次归约的逻辑输入就是 `1 × 8,192 × 2 = 16 KiB`。对 64 个 block 的模型，上述布局每轮有 **128 个层内归约点**。16 KiB 是单个归约张量的大小，链路实际流量还取决于归约算法和拓扑。小批 Decode 时，即使每次消息很小，跨卡通信的启动和等待成本也会沿层叠加。增大 TP 可以分摊权重读取和矩阵乘法，但也会让每卡的矩阵变小。到底能省多少时间，要看省下的计算和访存能否抵过这些开销。 [DistServe §3.2、图 5](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=7) · [Sarathi-Serve 图 13](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=13)

### PP 把不同层分给两组卡，能同时生成同一条请求的两个 token 吗？

把这 64 层分成两个 stage。第 0 段跑 embedding 和前 32 层，把边界处的中间激活发给第 1 段。第 1 段继续跑后 32 层，用输出头算 logits 并采样。每段在本地保存自己负责层的 KV cache，下一轮继续读取。普通 PP 前向跨段主要传的是这一轮的激活。两段每轮都参与计算，从 Prefill 到 Decode 沿用同一条按层切分的路径。 [vLLM 的 PP 收发实现](https://docs.vllm.ai/en/v0.18.1/api/vllm/v1/worker/gpu_worker/)

同一请求必须等最后一段得到新 token，第一段才能用它开始下一轮。能重叠的是**不同请求或微批**的工作。例如，下面让 A 和 B 交替进入两个等速 stage。每格代表一个阶段的计算时间，暂时忽略通信和采样的额外耗时。

```text
时间片       1      2      3      4      5
Stage 0     A₁     B₁     A₂     B₂      ·
Stage 1      ·     A₁     B₁     A₂     B₂
```

A 的第 1 步结束后，第 2 步才能进入 Stage 0。时间片 2 里两组卡都在工作，是因为一组在做 A，另一组在做 B。流量低时，很难填满这些空档。流量高时，长短不一的 Prefill 和大小变化的 Decode 微批也会让不同 stage 等待。OSDI 2026 的一项研究在 SGLang 上通过动态调整 Prefill 分块和重新安排 Decode 工作来缩短这些空档，说明 PP 的收益与调度紧密相关。 [Revisiting Pipeline Parallelism for LLM Serving](https://www.usenix.org/conference/osdi26/presentation/hwang)

### 两台 8 卡机器，哪些通信要过网卡？

假设用全部 16 张卡组成**一个实例**，并且模型和引擎支持以下两种布局。

| 布局 | 每台机器负责什么 | 跨节点通信在哪里 |
| --- | --- | --- |
| `TP=16，PP=1` | 两台机器都参与每一层，每张卡持有该层的一部分权重 | 16 卡 TP 组跨两台机器，层内归约需要用到机间链路。 |
| `TP=8，PP=2` | 机器 A 跑前 32 层，机器 B 跑后 32 层。每段内部用 8 卡 TP | 层内归约留在机内。跨节点的大张量传输集中在段间激活，另有采样结果和调度信息需要送回相关进程。 |

在 `TP=8，PP=2` 下，如果段间要传一个 8,192 维的 BF16 隐藏向量，每个位置仍是 **16 KiB 的逻辑数据**。单条请求的一步 Decode 只处理一个新位置，而一个 1,024 token 的 Prefill 分块对应 **16 MiB**。实际流量取决于框架传了哪些张量，以及它怎样在 TP ranks 之间分片和收发。对跨节点部署来说，通信次数和每次数据量要分开看。短消息反复跨节点更容易受延迟影响，大块激活则更考验带宽。 [vLLM 多节点部署与 GPUDirect RDMA](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) · [Sarathi-Serve 跨节点评测，图 13](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=13)

如果机器内互联快、机间链路慢，又必须用两台机器才能容纳一个实例，`TP=8，PP=2` 是值得先测的布局。低并发时看跨段等待和每步 Decode 的延迟，高并发时还要看较慢的 stage 能不能跟上。若机间有低延迟高速互联，也可以实测 `TP=16`，看更细的层内分片能否抵过跨节点归约成本。如果一台机器已经能容纳目标上下文和 KV 预算，第二台还可以单独启动一个副本。下一节就看这两个副本怎样分请求。 [vLLM 并行与扩展指南](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) · [DistServe §3](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=7)

## 3. 多开几个副本为什么能抗并发，路由为什么还要看缓存？

还是两台 8 卡机器。假设一个稠密模型用 4 张卡就能装下权重，并留出目标上下文所需的 KV 空间。我们可以每台机器开两个 `TP=4` 的实例，一共 **四个副本**。网关为每条新请求选一个副本，那个副本负责它从 Prefill 到最后一个 token 的全过程。每个副本独立排队、做连续批处理，保管自己的 KV cache。一个副本忙着处理长 Prompt 时，其他副本仍可以继续推进各自的 Decode。这就是稠密模型在线服务里常见的数据并行。 [vLLM 数据并行部署](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)

四个副本能同时做四组工作，收益主要体现在高峰期少排队、单位时间完成更多请求。代价是显存里要放四份完整模型，每份分别切在自己的四张卡上。实际扩容也会改变每个副本能凑出的 batch 大小。流量稀疏时，每个副本可能只能形成小 batch。流量分配不均时，队列可能集中在一两个副本上。因此，压测要看在同一延迟目标下，每秒有多少请求达标。 [DistServe §3.2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=7) · [Orca 论文](https://www.usenix.org/conference/osdi22/presentation/yu)

### 为什么同一条请求发给 A 和 B，工作量会不同？

假设很多用户都在问同一份手册，输入的前 8,192 个 token 都是相同的系统指令和手册内容，最后才拼接各自的问题。如果副本 A 保留了这段前缀的 KV，A 可以复用它，只对未命中的后缀做 Prefill。后缀和后续输出仍会通过 Attention 读取这段前缀的 KV。如果副本 B 没有缓存，就要把手册从头算一遍。在只使用本地缓存的部署里，同样的模型权重可以产生同样的 KV，但 A 和 B 持有的缓存块取决于它们之前处理过的请求。 [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) · [SGLang 的 RadixAttention](https://arxiv.org/abs/2312.07104)

命中看的是 **从输入开头连续匹配的 token 前缀**。例如，把每个用户不同的 ID 拼在手册前面，即使手册正文完全相同，标准前缀缓存也很难复用它。因为同一个位置的 KV 取决于此前的上下文，vLLM 会把块内 token 和父块哈希一起纳入缓存键，只把完整块用于前缀复用。公共 Prompt 在聊天模板里放在哪里，也会影响路由能省下多少 Prefill。 [vLLM 前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)

### 有缓存但要排队，值得等吗？

用一组示意数字估算，先只比较排队和产生首 token 所需的模型计算，假设其他开销相同。

| 副本 | 预计排队 | 预计 Prefill 至首 token | 两项合计 |
| --- | --- | --- | --- |
| A，命中 8,192 token | 45 ms | 15 ms | **60 ms** |
| B，未命中 | 5 ms | 100 ms | **105 ms** |

这里 A 虽然多排 40 ms，却少做了 85 ms 的计算，所以估计能更早输出首 token。如果 A 的排队时间涨到 100 ms，它的合计时间就变成 **115 ms**，此时 B 更合适。这个比较解释了三种常见路由策略的差异。 [Preble 的分布式 Prompt 调度](https://arxiv.org/abs/2407.00023) · [NVIDIA Dynamo 的 KV 感知路由](https://docs.nvidia.com/dynamo/dev/knowledge-base/concepts/system-architecture/kv-aware-routing)

- **轮询（round-robin）**按顺序发给各副本，简单，但同样数目的请求可能有很不同的输入长度和 Decode 工作量。
- **负载感知**优先选较空闲的副本。队列里还有多少未处理的 token，往往比有多少条请求更能反映 Prefill 的积压。
- **缓存感知**在负载之外估计前缀命中能省多少工作。如果总把共享前缀的请求发给同一个副本，它就会变成热点。高峰时让其他副本重算一次热点前缀，也能让后续同类请求在更多副本上命中。 [Preble §4](https://arxiv.org/abs/2407.00023) · [SGLang Router 的策略设计](https://github.com/sgl-project/sglang/blob/main/sgl-router/ARCHITECTURE.md#14-example-cache-aware-and-session-aware-routing)

实际路由器一般用可观测的状态近似上面的时间。比如，SGLang 的 `sgl-router` 在缓存感知的平衡模式下，可以用「已排队的未缓存 token + 这条请求还要做 Prefill 的 token」比较副本，也会检查排队数或 KV 使用率等准入条件。Dynamo 可以从 worker 发布的 KV 块新增、释放事件维护索引，并把在途 Prefill 和 Decode 的负载计入选择。KV 可能在路由决策和实际执行之间被回收，因此估计命中要用引擎实际复用的 token 数来验证。 [SGLang Router 架构文档](https://github.com/sgl-project/sglang/blob/main/sgl-router/ARCHITECTURE.md) · [Dynamo KV 路由文档](https://docs.nvidia.com/dynamo/dev/knowledge-base/concepts/system-architecture/kv-aware-routing)

测路由时，可以固定副本数和同一批请求，分别比较无共享前缀、热点前缀和流量突发的情况。按副本看等待队列和缓存命中 token 数，再对照客户端的 **p95 TTFT、p95 ITL 和达标吞吐**。如果命中率升高，但某个副本排队时间和全局 p95 TTFT 也升高，热点带来的等待可能吃掉了缓存收益。下一节把视角拉回单个副本，看长上下文的 KV 怎样在副本内部跨卡存放。 [vLLM 前缀缓存指标](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) · [vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)

## 4. 长上下文下，为什么 TP 加倍，KV 容量可能没翻倍？

假设一个 GQA 模型有 32 个 query heads，但只有 4 个 KV heads。从 `TP=4` 加到 `TP=8`，每张卡负责的 query heads 从 8 个减到 4 个。如果仍按完整 KV head 分片，每张卡却依然要存 1 个 KV head 的整段历史。原因是 GQA 让一组 query heads 共享一份 K 和 V。原来同一组的 8 个 query heads 在一张卡上，现在分到了两张卡上，两张卡就各存一份同样的历史 KV，才能在本地算各自的 Attention。 [GQA 论文](https://aclanthology.org/2023.emnlp-main.298/) · [vLLM 的 GQA 分片说明](https://vllm.ai/blog/2026-08-07-decode-context-parallelism#54-gqa-backend)

### 4 个 KV heads 分给 8 张卡，重复的是哪部分？

拿第 0 个 KV head 举例。在 `TP=4` 时，一张卡负责它对应的全部 query heads，存这个 head 的所有 token 位置。在 `TP=8` 时，两张卡各算这组 query heads 的一半，普通 TP 会让它们**各存一遍同一个 KV head 的所有位置**。其他三个 KV heads 也会各复制一次。这样 TP 组里一共有 8 份按 head 存的历史，其中只有 4 份不同。 [vLLM Context Parallel 部署指南](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/)

沿用第 1 节的记账方式，这里改用 4 个 KV heads、32 层全注意力、head dimension 128 和 BF16 KV。一条请求如果已经缓存 32,768 个 token，包含 4 个 heads 的逻辑 KV 共 **2 GiB**。忽略块对齐和运行时缓冲区，三种布局的账如下。 [vLLM DCP 技术说明](https://vllm.ai/blog/2026-08-07-decode-context-parallelism)

| 布局 | 同一个 KV head 的历史怎样放 | 这条请求每卡占用 | 全组实际存储 |
| --- | --- | ---: | ---: |
| `TP=4` | 一张卡存整段 | 512 MiB | 2 GiB |
| `TP=8` | 两张卡各存一遍整段 | 512 MiB | 4 GiB |
| `TP=8，DCP=2` | 两张卡各存一半位置 | 256 MiB | 2 GiB |

如果每卡都固定给 KV 留 8 GiB，这个例子里前两种布局都只能同时容纳 **16 条**同样长度的请求，第三种理论上能容纳 **32 条**。这里固定的是每卡 KV 预算。实际部署加大 TP 后，权重分片变小也可能腾出更多空间给 KV，所以 `TP=4` 到 `TP=8` 仍有可能增加容量。实际增幅取决于每卡剩下多少 KV 空间，以及每条请求在该卡上占多少字节。 [vLLM 显存配置](https://docs.vllm.ai/en/stable/cli/serve/#--kv-cache-memory-bytes) · [vLLM KV 容量日志](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)

### DCP 沿序列切开，怎么把 Attention 算完整？

vLLM 的 **Decode Context Parallelism（DCP）** 在这个例子里复用现有的 8 张 TP 卡。持有同一个 KV head 的两张卡改为保存不同的 token 位置。以按 token 交错存储为例，一张放位置 `0、2、4…`，另一张放 `1、3、5…`。两卡合起来覆盖完整历史，生成新 token 时也照同一个规则分配位置。实际也可以按连续的一小组位置交错分配。 [vLLM DCP 参数与交错布局](https://docs.vllm.ai/en/stable/cli/serve/#--decode-context-parallel-size-dcp)

现在每张卡手里只有一部分历史，但当前 query 仍要看全部可见位置。以常见的 `ag_rs` 通信路径为例，组内先交换 query 分片，让每张卡能用相关的 query heads 计算自己保存的 KV。各卡返回**局部 Attention 输出和 softmax 的归一化信息（LSE）**，再用全局归一化权重合并结果。两个局部输出各自在不同的 token 集合上做了归一化，直接平均会给它们相同权重。LSE 则告诉合并步骤，每组位置在全局 softmax 里应该分到多大的权重。最后，每张卡拿回后续计算需要的输出分片。这个步骤和 [FlashAttention 篇的 Split-KV]({% post_url 2026-12-07-flash-attention %})用的是同一个归并原理，这里把局部计算分到了不同 GPU 上。 [vLLM DCP 的计算与通信步骤](https://vllm.ai/blog/2026-08-07-decode-context-parallelism) · [Flash-Decoding 技术说明](https://pytorch.org/blog/flash-decoding/)

### 省下的 KV 显存，什么时候能换来吞吐？

如果长上下文让 KV 空间先耗尽，DCP 可以让更多请求留在活跃 batch 里。每张卡也只需要读取本地保存的那部分历史 KV。代价是 Decode 的 Attention 层里多了跨卡通信。短上下文、低并发时，节省的访存可能抵不过这笔开销。实测时可以固定模型、GPU 数量、TP 和 KV 精度，只对比 `DCP=1` 与 `DCP=2`，先看引擎日志里的 KV token 容量，再看短、长上下文各自的 p95 ITL 和达标吞吐。vLLM 的部署指南用有 4 个 KV heads 的 Qwen3-235B-A22B 举例，`TP=8，DCP=2` 可以消除普通 TP 产生的两份重复缓存。具体可用的配置还要核对模型和 Attention 后端。 [vLLM Context Parallel 部署指南](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/) · [vLLM DCP 压测](https://vllm.ai/blog/2026-08-07-decode-context-parallelism)

DCP 解决的是**同一个 Decode 实例内部**怎样在多卡上分摊同一条请求的历史 KV。[PD 分离]({% post_url 2026-12-08-pd-disaggregation %})解决的是由哪个实例做 Prefill、哪个实例接手 Decode，以及实例之间怎样交接 KV。两者可以组合，前提是 KV connector 支持两端的分片布局。到这里我们拆过层内张量、模型层、请求和序列位置。下一节看 MoE 的另一个切分维度，模型里的专家怎样分到不同 GPU。 [vLLM NixlConnector 兼容性说明](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/)

## 5. MoE 推理里，为什么 Attention 可以做 DP，专家层却做 EP？

一个 MoE Transformer block 通常先做 Attention，再把各个 token 送进由多个专家组成的 FFN。两处计算需要的数据不同。**Attention 要读这条请求自己的历史 KV，专家 FFN 只需要当前 token 的隐藏向量。** 所以 Attention 可以把不同请求分给不同 DP 组，组内保留该请求的 KV。到了专家层，模型的 gate 为每个 token 选出少数专家，推理引擎就把隐藏向量发给持有相应专家权重的 GPU。这样能让各个 Attention 组共同使用一套分布式专家，避免每组都复制整套专家权重。 [DeepSeek-V3 技术报告 §2.1、§3.4](https://arxiv.org/html/2412.19437v2) · [vLLM EP 部署指南](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)

### 同一组 8 张 GPU，为什么有两种分组？

以 vLLM 文档的 `TP=2、DP=4` 为例，开启 EP 后，同一组 GPU 在 Attention 和专家层有两种用法。

| 计算环节 | 使用哪些 GPU | 数据和权重怎么放 |
| --- | --- | --- |
| Attention | A `[0, 1]`、B `[2, 3]`、C `[4, 5]`、D `[6, 7]` | 四组各接不同请求，每组有一份 Attention 权重，组内两卡做 TP。请求的 KV 由所在组按其 Attention 布局持有。 |
| 专家 FFN | 一个覆盖 `[0–7]` 的 EP 组 | 专家权重分布在八张卡上，四组的 token 都可以发给相应专家。 |

这里的 `DP=4` 在 Attention 上表示四份请求批次，专家层要跨这四组交换 token，所以它和第 3 节四个独立稠密副本的执行方式不同。可以在组内用 TP 分摊 Attention 的权重和计算，也可以在模型允许时用 `TP=1`，让每张卡处理自己的请求。对于上一节说的 MLA，若纯 TP 会复制同一请求的 latent KV，把不同请求分给不同 Attention 组就能避免这种组间重复。要付出的显存开销是复制 Attention 权重。 [vLLM 启用 EP 后的各层行为](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#layer-behavior-with-ep-enabled) · [SGLang 的 DP Attention 部署](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/#attention-layers)

### 一个选中两个专家的 token 怎么走？

假设 A 组做完当前 token 的 Attention，gate 选中了 GPU 3 上的专家 E3 和 GPU 6 上的专家 E6，权重分别是 0.7 和 0.3。沿着这个 token 看一遍 `dispatch → 专家计算 → combine`。

1. **Dispatch。** 按目标专家把隐藏向量发到 GPU 3 和 GPU 6。一个批次里的许多 token 各有自己的目的地，引擎通常把这些变长交换组织成 all-to-all。历史 KV 留在 A 组。
2. **专家计算。** 两张卡各自用本地专家权重处理收到的 token。同一个专家可以把多个 token 一起算，多个本地专家的矩阵乘法也可以用 grouped GEMM 批量组织。
3. **Combine。** 把专家结果汇回 token 在 A 组对应的位置，按路由权重合成 `0.7 × E3(x) + 0.3 × E6(x)`。接下来这个 token 继续走本组的后续层。加权可以在回传前做，也可以在合并时做，取决于实现。 [DeepSeek-V3 的 MoE 架构](https://arxiv.org/html/2412.19437v2#S2.SS1.SSS2) · [DeepEP 通信库](https://github.com/deepseek-ai/DeepEP)

举个通信量的例子。隐藏维度取 7,168，发送激活和返回结果都用 BF16，两个专家均位于需要跨卡访问的位置，且各自返回一份完整向量。每个向量是 **14 KiB**，一次专家层对这个 token 的逻辑通信是发出两份、收回两份，共 **56 KiB**。这是简化的有效载荷估算。实际流量还会随本地命中、激活量化、同目标合并和后端传输布局变化。小批 Decode 即使总字节数很小，每个 MoE 层也要付出 Dispatch 和 Combine 的通信启动与等待成本。 [DeepEP 的 Dispatch 和 Combine](https://github.com/deepseek-ai/DeepEP) · [SGLang 大规模 EP 实测](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)

### 为什么平均每卡只收 50 份，整步还是会慢？

假设一次 MoE 前向在 8 张卡上共分派了 400 份专家输入。七张卡各收到 40 份，最后一张卡收到 120 份。平均值是 50，最忙的卡却收到平均值的 **2.4 倍**。这一层什么时候能完成，要看慢的 rank 何时交回结果。这个倍数衡量的是负载偏斜，耗时还会受这一轮实际激活了多少个专家、每个专家的 batch 大小、通信和 kernel 效率影响。小批时，有的 GPU 可能只算到很少的 token，另一些还要加载多个专家的权重。 [vLLM Expert Parallel Load Balancer](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#expert-parallel-load-balancer-eplb) · [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB)

工程里有两类对应的优化。**DeepEP** 优化 Dispatch 和 Combine 的数据交换，SGLang 还可以把一个微批的通信与另一个微批的计算重叠。**EPLB** 根据专家激活统计调整物理放置，必要时给热门专家放多个副本，把 token 分给同一个逻辑专家的不同副本。这样保留了模型 gate 的选择，同时能分摊热点，代价是多占专家权重显存。DeepSeek-V3 报告的 Decode 部署把 Attention 做成 `TP=4、DP=80`，专家层做成 `EP=320`，并用线上统计定期更新冗余专家。这个例子展示了为什么要分别规划 Attention 和专家组，也说明组做大以后，需要一起解决通信和负载偏斜。 [SGLang Expert Parallelism](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/expert_parallelism.mdx) · [DeepSeek-V3 部署报告 §3.4.2](https://arxiv.org/html/2412.19437v2#S3.SS4.SSS2)

判断 EP 是否划算，可以把低并发 Decode 和高并发混合流量分开测。除了 p95 ITL 和达标吞吐，还要看每层的 Dispatch、专家计算和 Combine 耗时，以及最忙 rank 与平均 rank 的负载差。如果平均吞吐不错、流式输出仍常停顿，这些指标能区分是 all-to-all 在等链路，还是部分专家拖慢了整步。 [vLLM EP 部署与负载均衡指南](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) · [vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)

## 6. 两台 8 卡机器，在 vLLM 和 SGLang 里怎么配？

用同一个稠密模型 **Qwen2.5-72B-Instruct** 对比。假设 A、B 各有 8 张 H100 80 GB，节点内有 NVLink，节点间用独立的集群网络。两边加载同一份模型快照，权重和 KV 用 BF16，上下文上限设为 32,768 token，包括输入和生成。以下参数以 vLLM **v0.35.0** 和 SGLang **v1.0.0** 的接口为参照。 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct) · [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)

### 先算哪几种布局装得下

72.7B 参数用 BF16 大约是 **135.4 GiB** 权重。模型有 80 层、8 个 KV heads，head dimension 为 `8192 ÷ 64 = 128`。按 BF16 全注意力估算，每个 token 跨全模型的 KV 是 `2 × 80 × 8 × 128 × 2 = 320 KiB`，缓存满 32,768 个位置就是 **10 GiB**。只先算权重和 KV，可以得到下表。 [Qwen 模型配置](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/config.json)

| 16 卡布局 | 权重估算，每卡 | 一条满上下文请求的 KV，每卡 | 流量怎么走 |
| --- | ---: | ---: | --- |
| 4 个 `TP=4` 副本，每机两个 | 33.9 GiB | 2.50 GiB | 网关从四个实例中选一个，TP 通信留在机内。 |
| 2 个 `TP=8` 副本，每机一个 | 16.9 GiB | 1.25 GiB | 网关从两个实例中选一个，每个实例有自己的队列和 KV 池。 |
| 1 个 `TP=8、PP=2` 实例，每机一个 stage | 约 8.5 GiB | 约 0.625 GiB | 每条请求经过两台机器，层内归约留在机内，stage 边界跨机传激活。 |

这些数字按分片均衡估算。实际还要留出临时张量、CUDA Graph 和通信缓冲区，PP 两段的 embedding、输出头也可能让峰值显存不同。先用**每个实例的目标并发 × 每条请求的 KV**做容量筛选，再看启动后的实际 KV 池。跨机 PP 的每个 stage 都要为同一批请求保留本段的 KV，容量要看可容纳 token 最少的 stage。独立副本的容量可以分担不同请求，但一条请求会受所选副本的容量限制。 [vLLM 的 KV 容量日志](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) · [SGLang 调度器](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py)

### 两套框架怎么启动四个或两个独立副本？

先在每台机器上起一个 `TP=4` 副本。下面两条命令对应不同框架，每次只选一个框架运行。模型目录是两边相同的本地快照，服务端统一用 `qwen72b` 作为 API 模型名。

```bash
# vLLM
CUDA_VISIBLE_DEVICES=0,1,2,3 vllm serve /models/Qwen2.5-72B-Instruct \
  --served-model-name qwen72b --dtype bfloat16 --max-model-len 32768 \
  --tensor-parallel-size 4 --host 0.0.0.0 --port 8000

# SGLang
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m sglang.launch_server \
  --model-path /models/Qwen2.5-72B-Instruct --served-model-name qwen72b \
  --dtype bfloat16 --context-length 32768 --tp-size 4 \
  --host 0.0.0.0 --port 8000 --enable-metrics
```

每台机器再用 `CUDA_VISIBLE_DEVICES=4,5,6,7` 和端口 `8001` 启第二个进程，网关将两台机器的四个地址作为后端。要改成两个 `TP=8` 副本，每台只启动一次，GPU 列表改成 `0,1,2,3,4,5,6,7`，TP 改成 8，网关只保留两台的 `8000`。这两种布局都不需要跨机建立模型进程组。可以先用网关轮询验证所有副本，再比较第 3 节的负载感知或缓存感知路由。 [vLLM 外部负载均衡](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/#external-load-balancing) · [SGLang Router](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/ARCHITECTURE.md)

### 同一个模型要跨两台，怎么配 TP=8、PP=2？

假设 A 的集群网 IP 是 `10.0.0.11`，B 能访问它。下面各框架的命令都在 A、B 各运行一次。示例把 `NODE_RANK` 写成 0，在 B 上改成 1。两台各向进程暴露本机的 8 张卡，启动前释放前面独立副本占用的 GPU 和端口。

vLLM 用原生多进程启动。A 用 `--master-addr` 指定的地址协调分布式启动，同时提供 HTTP API。B 加 `--headless`，只加入同一个推理实例。 [vLLM 多机多进程示例](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/#running-vllm-with-multiprocessing)

```bash
NODE_RANK=0  # A 为 0，B 为 1
worker_flags=()
if [ "$NODE_RANK" -eq 1 ]; then worker_flags+=(--headless); fi

vllm serve /models/Qwen2.5-72B-Instruct \
  --served-model-name qwen72b --dtype bfloat16 --max-model-len 32768 \
  --tensor-parallel-size 8 --pipeline-parallel-size 2 \
  --nnodes 2 --node-rank "$NODE_RANK" --master-addr 10.0.0.11 \
  --host 0.0.0.0 --port 8000 "${worker_flags[@]}"
```

SGLang 用 `--dist-init-addr` 给两边同一个初始化地址和端口，节点编号仍用 0 和 1。这里 `20000` 用于分布式初始化，客户端请求发给 A 的 `8000`。 [SGLang v1.0.0 并行参数](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/parallel.py) · [Qwen2 的 PP 实现](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/qwen2.py)

```bash
NODE_RANK=0  # A 为 0，B 为 1

python -m sglang.launch_server \
  --model-path /models/Qwen2.5-72B-Instruct --served-model-name qwen72b \
  --dtype bfloat16 --context-length 32768 --tp-size 8 --pp-size 2 \
  --nnodes 2 --node-rank "$NODE_RANK" --dist-init-addr 10.0.0.11:20000 \
  --host 0.0.0.0 --port 8000 --enable-metrics
```

### 怎么确认 16 张卡真的按预期工作？

1. **先看 rank 和设备。** 核对两边的可见 GPU 和启动日志。目标是 A 上 `PP rank=0`、B 上 `PP rank=1`，每边 TP ranks 都是 0–7。如果卡在初始化，先核对两个节点的 rank、可达的集群网地址、可见 GPU 数和软件版本。怀疑通信走错网卡时，可以临时用 `NCCL_DEBUG=INFO` 或按官方文档开 TRACE，核对机间实际用的是哪种传输。 [vLLM 多机通信检查](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/#optimizing-network-communication-for-tensor-parallelism)
2. **再看 KV 池。** vLLM 看启动日志里的 `GPU KV cache size`，SGLang 看 `max_total_num_tokens`、`context_len` 和 `max_running_requests`。前两个容量指标反映 KV 池预算，`context_len` 和 `max_running_requests` 分别反映长度与调度上限。再用接近目标上下文长度的多条请求确认，实际并发是否先撞上显存或调度限制。记录各实例或 stage 的值。 [vLLM KV 容量说明](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) · [SGLang 调度器日志](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py)
3. **最后走一次真实的生成请求。** 对独立副本先逐个请求，再经网关。对跨机 PP 则从 A 发请求，配合两台机器的日志或 GPU trace 核对 Prefill、Decode 都经过两个 stage。

```bash
curl -fsSN http://10.0.0.11:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen72b","messages":[{"role":"user","content":"用两句话解释张量并行。"}],"max_tokens":32,"temperature":0,"stream":true}'
```

三种布局都通过以上检查后，再用固定输入长度、输出长度和到达率的流量比较。从空闲时的一条请求，到高峰期一批请求，首 token 延迟和排队时间的变化会告诉我们哪种布局更适合这个服务。

## 7. 怎么压测才能知道 16 张卡用得值不值？

还是上一节的三个候选布局。四个 `TP=4` 副本可能在短请求高峰时分流更好，一个 `TP=8、PP=2` 实例可能给长上下文留出更多 KV 空间，两个 `TP=8` 副本则可能缩短单条请求的计算时间。这些都需要拿同一批请求检验。对交互服务，我会先定下**每秒能完成多少条达标请求，以及全部请求里至少要有多少比例达标**，再看输出 token/s 和各阶段的开销。 [DistServe 的 SLO 达标率与评测](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=11)

### 先让三种布局做同一份工作

在每个引擎内部对比三种布局。固定 16 张卡、模型快照、权重和 KV 精度、上下文上限、tokenizer 和聊天模板，并从同一个客户端入口发送流式请求。记录引擎版本、采样参数、请求超时、重试、前缀缓存和调度设置。第一轮用相同的路由策略和缓存状态，尽量看清布局本身的影响。之后可以给每种布局相同的调优机会，在另一份请求记录上复测最终配置。引擎之间也可以比较，关键是复用相同的请求内容、发送时刻和客户端计时定义。 [vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/) · [SGLang 在线压测文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/developer_guide/bench_serving.mdx)

| 负载 | 示例输入与输出预算 | 主要观察 |
| --- | --- | --- |
| 短请求高并发 | 输入约 512 token，输出最多 256 token，不设置长共享前缀 | 多副本能否缓解排队，高峰期还能维持多快的流式输出。 |
| 长请求低并发起步 | 输入约 24K token，输出最多 128 token，先测单请求，再逐渐加流量 | 长 Prefill 的 TTFT、可同时保留的长请求数，以及 KV 紧张时有没有发生抢占或重算。 |
| 共享前缀与突发 | 一部分请求共享约 8K token 的前缀，混入短请求和无共享前缀的长请求 | 冷缓存和稳定命中后各测一次，比较热点副本队列、命中 token 数和短请求的尾延迟。 |

压测里的输出长度通常只是生成上限，模型可能提前遇到 EOS。应核对引擎实际处理的输入长度和生成长度分布。需要把计算量固定时，可以在所选接口支持的情况下统一忽略 EOS，作为一组单独的合成测试。引擎预热和前缀预热也分开做。每个布局都先用独立样本预热模型和 kernel，再按计划清理或预填缓存，避免后测的布局接手上一次压测留下的热前缀。 [vLLM 随机数据与 EOS 参数](https://docs.vllm.ai/en/stable/cli/bench/serve/) · [vLLM 缓存预热说明](https://docs.vllm.ai/en/stable/benchmarking/cli/)

### 按预定到达率发请求，找到开始排队的点

先跑单请求，再从低到高扫到达率。例如从 `1、2、4、8 req/s` 起步，找到达标率开始下降的位置后，在附近补测。常态流量用固定种子的到达过程或回放同一份时间戳记录，上一条请求即使变慢，下一条仍按预定时刻到达。突发场景另外回放，观察流量回落后队列要多久才能清空。每个档位重复测，并让采样覆盖足够长的稳定区间。记录计划到达率、实际发出率和客户端排队。如果压测端受并发上限、CPU 或连接数限制，服务端可能根本没收到设定的流量。 [vLLM 到达率和并发参数](https://docs.vllm.ai/en/stable/cli/bench/serve/) · [SGLang 到达率说明](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/developer_guide/bench_serving.mdx#rate-concurrency-and-streaming)

下面用 vLLM 的客户端跑短请求矩阵中的一个档位。把 `BENCH_URL` 指向本轮的服务入口，副本布局时指向负责分流的网关。其他档位复用数据种子并改变 `--request-rate`。SGLang 也有原生的 `sglang.benchmark.serving`，支持到达率、逐请求明细和 goodput。直接比较两套引擎时，可以用同一个支持该接口的客户端和同一份请求记录。 [vLLM 压测命令参考](https://docs.vllm.ai/en/stable/cli/bench/serve/) · [SGLang 在线压测文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/developer_guide/bench_serving.mdx)

```bash
BENCH_URL=http://10.0.0.11:8000
vllm bench serve --backend openai-chat --base-url "$BENCH_URL" \
  --endpoint /v1/chat/completions --model /models/Qwen2.5-72B-Instruct \
  --served-model-name qwen72b --dataset-name random \
  --random-input-len 512 --random-output-len 256 --random-range-ratio 0 \
  --num-prompts 1000 --request-rate 8 --seed 42 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --goodput ttft:1000 tpot:50 --save-result --save-detailed
```

### 用达标吞吐排出名次，再看慢在哪里

以上命令的示例门槛是 **TTFT ≤ 1,000 ms、TPOT ≤ 50 ms**。一条请求要成功完成并同时达到两个门槛才计入 goodput。**达标吞吐**是达标数除以测量时长，**达标率**是达标数除以这轮发送的请求数。超时、拒绝和失败都计入分母。三种布局使用一致的超时和统计窗口规则，明确是否把发完请求后的等待时间计入测量时长。TPOT 是单条请求首 token 之后的平均输出间隔，还要单看 p95、p99 ITL 才能发现流式输出偶发的停顿。 [DistServe §6.1–6.2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=11) · [vLLM 延迟指标定义](https://docs.vllm.ai/en/stable/benchmarking/cli/#understanding-the-latency-metrics)

假设两种布局的测量时长都为 100 秒，各发送 2,000 条请求。下面的数字只演示怎么读结果。

| 布局 | 成功完成 | 同时满足两项 SLO | 完成吞吐 | 达标吞吐 | 达标率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1,950 | 1,760 | 19.5 req/s | 17.6 req/s | 88% |
| B | 1,920 | 1,900 | 19.2 req/s | 19.0 req/s | 95% |

如果服务要求至少 95% 达标，B 在这个档位能交付 **19.0 req/s**，A 虽然完成吞吐更高，却要往下找能达到 95% 的到达率。把所有档位画成「到达率 → 达标率」和「到达率 → 达标吞吐」两条曲线，报告满足目标达标率的最高**已测**到达率，以及该点的 goodput。同样是 16 张卡，goodput 除以 16 就能比较每张卡每秒贡献多少达标请求。 [DistServe 的达标率曲线](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=11)

最后用服务端数据解释曲线拐点。**TTFT 上升、一个副本的队列拉长、其他副本空闲**，先检查路由。**KV 使用率接近上限且抢占或重算增加**，看每个实例的有效 KV 容量。**PP 布局下队列不深、ITL 却升高**，用两个节点的 GPU trace 对齐计算与通信，找出较慢的 stage 或暴露在前向路径上的跨节点传输。用各副本、各 stage 的数据看这些现象，集群平均利用率会把它们摊平。选定布局后，用业务流量再回放一次，至少记录每类负载的达标率、达标吞吐和 p95 ITL。 [vLLM 生产指标](https://docs.vllm.ai/en/latest/usage/metrics/) · [SGLang 生产指标](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/references/production_metrics.mdx)
