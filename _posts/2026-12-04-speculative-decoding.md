---
layout: post
title: "投机解码（Speculative Decoding）"
lang: zh-CN
---

**投机解码**的基本思路是先用低成本的方法猜出接下来的几个 token，再让目标模型用一次前向验证这些候选。如果猜得准，目标模型跑一轮就能提交多个 token。

这里说的**一次前向**，是把本轮输入的 token 从 embedding 送过整个 Transformer，算出预测下一个 token 的 logits，同时建立或更新 KV cache。已经缓存的历史 token 可以直接复用其 key 和 value。

## 采用投机解码的原因

主流生成式 LLM 采用因果语言模型（Causal LM）架构。因果掩码让每个位置只能看到自身和前面的 token。这个约束在推理的两个阶段有不同的影响。

- **Prefill**。整个 prompt 已知，模型可以在一次前向中并行计算各位置的表示，建立 KV cache。
- **Decode**。下一个 token 依赖已生成的前缀。普通自回归解码要先决定当前 token，才能把它作为输入，继续生成下一个 token。

对大模型而言，小 batch 下的 decode 常常受**内存带宽**限制（memory-bound）。以稠密模型为例，每轮前向都要从高带宽显存（HBM）读取模型权重，但每条请求只推进一个 token。GPU 的算力有余量，生成速度却受制于权重搬运。

投机解码把这部分算力用来批量验证候选。在同一次目标模型前向中，多个候选位置共享权重读取，能提高**算术强度**，也就是每搬运一个字节完成的浮点运算次数。如果一轮能接受多个 token，达到同样输出长度所需的目标模型前向次数也会减少。 [Leviathan 等，ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)

1. **猜测（draft）**。用小模型或其他低成本方法给出连续的 *k* 个候选 token。小模型本身也可能逐 token 生成，代价取决于草稿方法。
2. **验证（verify）**。目标模型拿到整段候选后，可以像处理已知 prompt 一样并行计算各位置的 logits。每个位置仍遵守因果掩码。验证规则决定可以提交多长的候选前缀。

## 验证环节

以经典的投机采样为例。对同一个已接受前缀，记草稿模型的采样分布为 *q*，目标模型的采样分布为 *p*。草稿模型从 *q* 采出候选 *x*，以如下概率接受它。

<div>
  <math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
    <mi>α</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo>
    <mi>min</mi><mo>(</mo><mn>1</mn><mo>,</mo>
    <mfrac>
      <mrow><mi>p</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow>
      <mrow><mi>q</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow>
    </mfrac><mo>)</mo>
  </math>
</div>

如果 *q*(*x*) ≤ *p*(*x*)，草稿模型给它的概率没有超过目标模型，因此一律接受。如果 *q*(*x*) > *p*(*x*)，就只接受其中 *p*(*x*) / *q*(*x*) 的比例。这样，候选 *x* 通过接受分支进入输出的概率就是 min(*p*(*x*), *q*(*x*))。

一旦遇到第一个拒绝，就舍弃该位置及其后的草稿，并在该位置从归一化的**残差分布** *r* 中补采一个 token。这里用 *y* 表示词表中的任意 token。

<div>
  <math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
    <mi>r</mi><mo>(</mo><mi>y</mi><mo>)</mo><mo>=</mo>
    <mfrac>
      <mrow><mi>max</mi><mo>(</mo><mi>p</mi><mo>(</mo><mi>y</mi><mo>)</mo><mo>−</mo><mi>q</mi><mo>(</mo><mi>y</mi><mo>)</mo><mo>,</mo><mn>0</mn><mo>)</mo></mrow>
      <mrow><munder><mo>∑</mo><mi>z</mi></munder><mi>max</mi><mo>(</mo><mi>p</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>−</mo><mi>q</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>,</mo><mn>0</mn><mo>)</mo></mrow>
    </mfrac>
  </math>
</div>

拒绝发生的总概率恰好等于上式的分母。所以对于任意 *y*，拒绝分支补回的概率是 max(*p*(*y*) − *q*(*y*), 0)。加上接受分支的概率，结果正好是 *p*(*y*)。如果整段草稿都通过验证，还可以用目标模型在草稿末尾算出的分布多采一个 token。这套规则保证最终输出分布与直接用目标模型采样一致。 [投机采样算法与证明](https://proceedings.mlr.press/v202/leviathan23a.html)

## 如何生成猜测

### 启发式猜测

**n-gram / prompt lookup** 可以拿当前生成序列的末尾若干 token 去匹配 prompt 或已有上下文，并把历史匹配位置之后的片段当作候选。在抽取式问答、文档总结和复制代码片段等任务中，输出常复用原文，这种方法几乎没有额外的模型计算。它的收益取决于任务中有多少可复用的片段。 [Transformers Prompt Lookup Decoding](https://huggingface.co/docs/transformers/assisted_decoding)

### 小模型起草

可以用 Qwen3-0.6B 为 Qwen3-8B 起草。相比查找已有文本，小模型可以提出上下文里没出现过的续写。代价是要额外加载草稿模型、维护它的 KV cache，并在目标模型拒绝候选时让两个模型的缓存回到一致的前缀。是否更快取决于草稿成本和实际接受长度。

### Medusa：用多个解码头预测未来位置

Medusa 在原模型顶部附加多个解码头。各预测头从同一个隐藏状态出发，并行预测不同未来位置的 token，再把备选组合成候选树交给目标模型验证。 [Medusa 论文](https://arxiv.org/abs/2401.10774)

### EAGLE 系列：从特征预测到多步起草

**EAGLE-1 用目标模型的隐藏状态起草。** 目标模型已经为处理过的前缀算出了语言模型输出头（LM head）之前的隐藏状态。EAGLE 复用这些状态，让一个轻量草稿网络预测下一个位置的隐藏状态，再用目标模型的 LM head 得到候选 token 的分布。但同一个分布可以采样出不同的 token，而选中的 token 会影响下一个位置的隐藏状态。所以草稿网络还要看到**已经采样出来的 token**。例如，目标模型读完「我想喝」后，如果已经采样出「咖啡」，草稿网络就把「咖啡」的 embedding 也作为输入，再预测后续内容。原论文在 LLaMA2-Chat 70B 上报告了 **2.7–3.5 倍**的延迟加速。 [EAGLE 原论文](https://arxiv.org/html/2401.15077#S3.SS1)

**EAGLE-2 根据上下文动态构建候选树。** 初版 EAGLE 用的是预设形状的候选树。EAGLE-2 发现，即使在同一深度，候选被接受的概率也会随上下文变化。它用草稿模型给出的 token 概率近似估计各节点的条件接受概率，并把从根到当前节点的分数连乘。这样，某个候选即使自身分数很高，只要它依赖的前缀不太可能通过，整条路径的优先级也会降低。EAGLE-2 先按路径分数选择要扩展的分支，再对整棵树重新排序，选出交给目标模型验证的节点。 [EAGLE-2 原论文 §3–4](https://arxiv.org/html/2406.16858#S3)

**EAGLE-3 直接优化 token 预测，并在训练时模拟多步起草。** 初版 EAGLE 同时训练草稿网络去拟合目标模型的隐藏状态和预测 token。EAGLE-3 去掉隐藏状态拟合这个训练目标，改用目标模型低层、中层和高层的特征作为输入，直接优化 token 预测。继续往后猜时，目标模型还没处理那些候选位置，草稿网络就把自己上一步产生的内部向量作为下一步的输入。EAGLE-3 在训练时模拟这一过程，让草稿网络适应多步起草时实际会收到的输入。论文把这个做法称为 **training-time test**。推理时，EAGLE-3 仍可沿用 EAGLE-2 的动态候选树。 [EAGLE-3 原论文 §2.2–3.2](https://arxiv.org/html/2503.01840#S3)

## 投机解码的代价

每轮草稿都要付出计算成本，验证较长的草稿也比普通的单步 decode 更贵。独立小模型还会占用额外显存。接受的前缀太短时，这些开销就可能超过省下的目标模型前向时间。

在服务系统里，另一种提高算力利用率的办法是把不同请求合进同一批，摊薄权重读取成本。请求足够多时，还可以调度到不同设备或模型副本上。投机解码尤其适合已经明显受带宽限制、又难以通过扩大 batch 充分利用算力的场景。vLLM 文档将中低 QPS、带宽受限负载列为降低 token 间延迟的典型场景。 [vLLM 文档](https://docs.vllm.ai/en/v0.20.2/features/spec_decode.html)

1. **端侧或低并发推理**。只有一张卡、同时处理的请求很少，或目标模型已经占据大部分显存时，batch 很难做大。此时，低开销的草稿方法有机会利用剩余算力。同时还要算清草稿权重、额外 KV 和验证缓冲区能否装进显存。
2. **长上下文推理**。对于保留完整历史的注意力，KV cache 大小随上下文长度和 batch size 增长。即使有多张卡和大量并发请求，decode 也可能转而受 KV 读取带宽限制。如果 KV cache 被卸载到主机内存，还要计入设备间的传输成本。MagicDec 为这类场景采用固定预算的稀疏草稿 KV cache，降低起草开销。 [MagicDec 论文](https://arxiv.org/html/2408.11049)

**上下文要多长才值得投机？** MagicDec 在图 3 的理论分析中使用了 batch size 256、接受率 0.8 和草稿 KV 预算 512。使用分组查询注意力（GQA）的 LLaMA-3.1-8B 比采用普通多头注意力的 LLaMA-2-7B-32K 更晚达到论文定义的临界长度，因为 GQA 减少了每个 token 的 KV 读取量。论文还报告，在其 8 张 A100 的实验设置下，序列长度超过约 4,000 token 后可以观察到加速，且收益随 batch size 增大。临界长度取决于模型、硬件和草稿策略。 [MagicDec 图 3 与实验](https://arxiv.org/html/2408.11049)

## 投机解码在推理框架中的实践

把投机解码接入服务框架时，有两个直接影响性能的问题：草稿生成要花多久，以及目标模型每轮应该验证多少 token。下面五种方法分别从模型结构、并行起草和验证调度入手。

### 原生 MTP：用模型自带的模块起草

DeepSeek-V3 在预训练时加入了多 token 预测（Multi-Token Prediction，MTP）目标。部署时可以复用模型自带的 MTP 模块生成候选，省去另外加载一个独立的小语言模型。MTP-1 每轮只猜一个 token。如果猜中，目标模型还能用本轮算出的分布推进一个 token。 [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)

vLLM 和 SGLang 都支持原生 MTP。SGLang 对 DeepSeek-V3 的测试显示，在 H200、TP=8 的设置下，相比普通解码，开启 MTP 后 batch size 1 的解码速度最高达到 **1.8 倍**，batch size 32 时达到 **1.5 倍**。 [SGLang 部署文档](https://sgl-project.github.io/basic_usage/deepseek_v3.html) · [vLLM 投机解码文档](https://docs.vllm.ai/en/latest/features/speculative_decoding/index.html)

### EAGLE-3 / 3.1：SGLang 与 vLLM 实测

EAGLE-3 已接入 SGLang 和 vLLM。EAGLE-3 论文用单张 H100、Llama 3.1 8B Instruct 和 MT-Bench 测试 SGLang。在 batch size 为 1 时，关闭投机、使用 EAGLE-2、使用 EAGLE-3 的吞吐分别约为 **158、244 和 373 tokens/s**。另一组实验用固定的三 token 候选链，在 batch size 为 64 时，EAGLE-3 的吞吐为无投机基线的 **1.38 倍**。这组结果说明，在该设置下，即使使用固定长度的候选链，较大的 batch 也能从 EAGLE-3 获益。 [EAGLE-3 论文 §4.3，表 3–4](https://arxiv.org/html/2503.01840#S4.SS3)

EAGLE 3.1 进一步调整了特征归一化和跨步反馈，让草稿在长上下文、不同聊天模板和系统提示下保持更稳定的接受长度。在 vLLM 公布的基准中，用 GB200、TP=4 和 Kimi-K2.6-NVFP4 跑 SPEED-Bench 代码任务，相比关闭投机，并发 1 和 16 时的单用户输出吞吐分别达到 **2.03 倍**和 **1.66 倍**。 [vLLM EAGLE 3.1 技术介绍与基准](https://vllm.ai/blog/2026-05-26-eagle-3-1)

### DFlash：一次前向生成整块草稿

目标模型已经可以并行验证时，逐 token 起草本身也可能成为瓶颈。DFlash 用轻量的块扩散草稿模型，以目标模型的隐藏状态为条件，在**一次草稿前向**里并行预测一整块 token，再交给目标模型验证。 [DFlash 论文](https://arxiv.org/abs/2602.06036)

vLLM 和 SGLang 都有公开实现。在 SGLang、Modal 和 Z Lab 公布的 Qwen3.5-397B-A17B 基准中，HumanEval 代码任务在并发 1 时，DFlash 的吞吐超过无投机基线的 **4.3 倍**，约为原生 MTP 的 **1.5 倍**。这组数据对应低并发代码生成。 [SGLang / Modal 基准](https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/) · [vLLM 实现](https://vllm-project.github.io/2026/07/28/speculators-parallel-drafting.html)

### DSpark：根据置信度决定验证多少

DSpark 先并行算出草稿块各位置的 logits，再用一个轻量的 Markov head 让靠后的位置考虑前面已选的 token。它还训练了置信度头来估计每个位置的接受概率。调度器结合候选前缀通过验证的概率和硬件实测的吞吐曲线，为同一个 batch 里的不同请求分配不同的验证长度。 [DSpark 论文](https://arxiv.org/html/2607.05147) · [SGLang 变长验证实现](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/)

DeepSeek 公开了真实用户流量下的对照数据。在总体吞吐相当时，相对于原线上方案 MTP-1，DSpark 让 V4-Flash 的单用户生成速度提高 **60%–85%**，V4-Pro 提高 **57%–78%**。这组对照体现了验证调度的作用：高并发下，验证长度过长会消耗本可以服务其他请求的算力。 [DSpark 论文 §5.4](https://arxiv.org/html/2607.05147#S5.SS4)

### Suffix Decoding：用历史输出生成草稿

Suffix Decoding 延续了 prompt lookup 的思路。它在当前或历史记录中寻找与已生成末尾匹配的 token 序列，再用这些匹配后经常出现的片段起草。它无需额外模型权重，在代码编辑、结构化输出和同一 prompt 的多次 rollout 等重复度较高的任务上尤其有用。 [Snowflake 工程报告](https://www.snowflake.com/en/blog/engineering/suffixdecoding-arctic-inference-vllm/)

vLLM v0.34.0 把这套查找搬到了 GPU。在官方使用 Qwen2.5-7B 的服务压测中，并发 64 时，固定长度验证的吞吐只有无投机基线的 **0.65 倍**。开启自适应验证后，吞吐达到同一基线的 **1.22 倍**。即使生成草稿的成本很低，验证预算仍足以决定投机解码最终是加速还是减速。 [vLLM GPU 实现与服务压测](https://vllm-project.github.io/2026/11/30/suffix-decoding-mrv2.html#performance)

## 更细致的研究

1. **怎样生成更好的候选？** 除了 Medusa、EAGLE 和 prompt lookup，还可以从外部文本或参考资料中检索可能的续写，再交给目标模型验证。 [REST](https://arxiv.org/abs/2311.08252)
2. **怎样组织和验证候选？** 可以把共享前缀的候选组织成树，或研究如何复用前几轮的候选，以及怎样给候选池分配验证预算。 [Sequoia](https://arxiv.org/abs/2402.12374)
3. **什么时候猜，猜多少？** 可以根据草稿质量和当前负载，动态选择起草策略、猜测长度，或者暂时关掉投机。BanditSpec 在线选择投机配置，TETRIS 则关注如何在一个 batch 中分配草稿 token 的验证预算。 [BanditSpec](https://arxiv.org/abs/2505.15141) · [TETRIS](https://aclanthology.org/2025.acl-long.1598/)
4. **怎样接入真实系统？** UAG / UAG-TLI 处理草稿模型与目标模型的 tokenizer 或词表不同的问题。SpecPrefill 把相近的思路用于筛选 prompt 中的重要 token，缩短首 token 延迟。SwiftSpec 则研究异步解耦草稿与验证，让两端可以并行扩展。 [UAG-TLI](https://arxiv.org/abs/2502.05202) · [SpecPrefill](https://arxiv.org/abs/2502.02789) · [SwiftSpec](https://arxiv.org/abs/2506.11309)
