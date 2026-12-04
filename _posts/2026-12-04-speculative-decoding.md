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

### 在目标模型上附加预测结构

- **Medusa** 在原模型顶部附加多个解码头，并行预测不同未来位置的 token，并把备选组合成候选树交给目标模型验证。各预测头像是从同一个隐藏状态出发，对不同距离的未来位置分别做预测。 [Medusa 论文](https://arxiv.org/abs/2401.10774)
- **EAGLE** 在语言模型头之前的特征空间做自回归预测，再用目标模型的语言模型头把特征映射成 token 分布。同一段历史特征可能对应不同的采样结果，而这些 token 会导向不同的后续特征。EAGLE 因此额外输入前移一步的已采样 token 序列，让草稿网络知道前一步实际选了什么。原论文在 LLaMA2-Chat 70B 上报告了 **2.7–3.5 倍**的延迟加速。 [EAGLE 论文](https://arxiv.org/abs/2401.15077)

## 投机解码的代价

每轮草稿都要付出计算成本，验证较长的草稿也比普通的单步 decode 更贵。独立小模型还会占用额外显存。接受的前缀太短时，这些开销就可能超过省下的目标模型前向时间。

在服务系统里，另一种提高算力利用率的办法是把不同请求合进同一批，摊薄权重读取成本。请求足够多时，还可以调度到不同设备或模型副本上。投机解码尤其适合已经明显受带宽限制、又难以通过扩大 batch 充分利用算力的场景。vLLM 文档将中低 QPS、带宽受限负载列为降低 token 间延迟的典型场景。 [vLLM 文档](https://docs.vllm.ai/en/v0.20.2/features/spec_decode.html)

1. **端侧或低并发推理**。只有一张卡、同时处理的请求很少，或目标模型已经占据大部分显存时，batch 很难做大。此时，低开销的草稿方法有机会利用剩余算力。同时还要算清草稿权重、额外 KV 和验证缓冲区能否装进显存。
2. **长上下文推理**。对于保留完整历史的注意力，KV cache 大小随上下文长度和 batch size 增长。即使有多张卡和大量并发请求，decode 也可能转而受 KV 读取带宽限制。如果 KV cache 被卸载到主机内存，还要计入设备间的传输成本。MagicDec 为这类场景采用固定预算的稀疏草稿 KV cache，降低起草开销。 [MagicDec 论文](https://arxiv.org/html/2408.11049)

**上下文要多长才值得投机？** MagicDec 在图 3 的理论分析中使用了 batch size 256、接受率 0.8 和草稿 KV 预算 512。使用分组查询注意力（GQA）的 LLaMA-3.1-8B 比采用普通多头注意力的 LLaMA-2-7B-32K 更晚达到论文定义的临界长度，因为 GQA 减少了每个 token 的 KV 读取量。论文还报告，在其 8 张 A100 的实验设置下，序列长度超过约 4,000 token 后可以观察到加速，且收益随 batch size 增大。临界长度取决于模型、硬件和草稿策略。 [MagicDec 图 3 与实验](https://arxiv.org/html/2408.11049)

## 更细致的研究

1. **怎样生成更好的候选？** 除了 Medusa、EAGLE 和 prompt lookup，还可以从外部文本或参考资料中检索可能的续写，再交给目标模型验证。 [REST](https://arxiv.org/abs/2311.08252)
2. **怎样组织和验证候选？** 可以把共享前缀的候选组织成树，或研究如何复用前几轮的候选，以及怎样给候选池分配验证预算。 [Sequoia](https://arxiv.org/abs/2402.12374)
3. **什么时候猜，猜多少？** 可以根据草稿质量和当前负载，动态选择起草策略、猜测长度，或者暂时关掉投机。BanditSpec 在线选择投机配置，TETRIS 则关注如何在一个 batch 中分配草稿 token 的验证预算。 [BanditSpec](https://arxiv.org/abs/2505.15141) · [TETRIS](https://aclanthology.org/2025.acl-long.1598/)
4. **怎样接入真实系统？** UAG / UAG-TLI 处理草稿模型与目标模型的 tokenizer 或词表不同的问题。SpecPrefill 把相近的思路用于筛选 prompt 中的重要 token，缩短首 token 延迟。SwiftSpec 则研究异步解耦草稿与验证，让两端可以并行扩展。 [UAG-TLI](https://arxiv.org/abs/2502.05202) · [SpecPrefill](https://arxiv.org/abs/2502.02789) · [SwiftSpec](https://arxiv.org/abs/2506.11309)
