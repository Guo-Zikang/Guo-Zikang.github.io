---
layout: post
title: "约束解码（Constrained Decoding）与结构化输出"
lang: zh-CN
---

在 prompt 里写「请返回合法 JSON」，模型通常能照做。但如果下一步是把结果交给程序解析，少一个引号就可能让整个流程中断。**约束解码（Constrained Decoding）**把格式要求放进生成过程。模型每生成一个 token，推理引擎就根据当前前缀屏蔽所有会破坏约束的候选。约束可以是候选集合、正则表达式、JSON Schema、语法规则，或者应用定义的状态规则。

## 约束怎样进入解码流程

普通解码中，模型在每一步给出整个词表的 logits。Greedy 选分数最高的 token，采样按概率选取，beam search 则保留若干条候选路径并比较它们的累计分数。约束解码给这些策略加了同一层限制。

1. 模型计算下一步的 logits。
2. 根据每条序列当前的约束状态，构造允许 token 的掩码。
3. 把非法 token 的 logit 设为 −∞。经过 softmax 后，它们的概率就是 0。对于 greedy，也可以直接在掩码后的 logits 上取最大值。
4. 从合法候选中选出 token，用它推进约束状态，然后继续生成。使用 beam search 时，每条候选路径要分别维护自己的状态。

一个 token 合法，当且仅当**把它接到当前前缀后，结果仍有可能补全为符合约束的输出**。例如，JSON 对象以 `{"count":` 开头，且 schema 要求 `count` 为整数。接下来可以生成数字或允许的空白，直接接 `}` 则无法补成合法对象。如果某个 token 同时包含数字和右花括号，引擎要检查整个片段。

这里有一个工程难点。语法通常在字符或字节层面描述，模型却按 token 生成。一个 token 可能包含多个字符，甚至跨过语法边界。引擎要拿实际 tokenizer 对应的字节序列，把整个候选 token 送入语法匹配器，再决定是否保留该 token 的 ID。简单规则可以用有限状态机或 trie，更复杂的上下文无关语法通常需要维护解析栈。以 XGrammar 为例，语法匹配器会根据当前状态填充下一步的 token bitmask。 [XGrammar 引擎集成文档](https://xgrammar.mlc.ai/docs/latest/using_xgrammar/engine_integration.html)

当引擎正确实现所支持的规则，且生成正常完成时，输出可以满足这些规则。遇到最大 token 数、流中断或外部停止条件，调用方仍要检测是否拿到了完整结果。对带结束 token 的生成，语法匹配器通常只在允许结束的状态放行结束 token。

## Sampling 参数详解

硬掩码决定「哪些 token 能选」，采样参数决定「怎样从这些 token 里选」。用于采样时，可以先应用合法性掩码，再在剩余候选上做 temperature 缩放和 top-k、top-p 筛选，最后归一化采样。这样，原来排名很高的非法 token 不会挤占采样名额。

| 参数 | 对分布的影响 |
| --- | --- |
| **Temperature** | 将 logits 除以正数 T，再计算 softmax。T 越低，分布越集中在高分 token 上。T 越高，分布越平缓。 |
| **Top-k** | 只保留分数最高的 k 个候选，再对留下的候选重新归一化。 |
| **Top-p** | 将候选按概率从高到低排序，保留累计概率达到 p 的最小前缀，再从该集合中采样。候选数量随分布而变化。 |

比如，位置上原本分数最高的是一个非法的闭合符号。即使 temperature 很低，硬掩码仍会将它移出候选集，把选择留给合法 token。 [Transformers 生成工具文档](https://huggingface.co/docs/transformers/v4.52.2/en/internal/generation_utils)

## 常见实现思路

- **硬约束（Hard Constraint）**。直接禁止非法 token，适合固定选项、JSON 格式和其他需要程序解析的输出。
- **软约束（Soft Constraint）**。给某些 token 的 logits 加惩罚或奖励，改变出现概率。被惩罚的 token 仍有机会被选中，适合表达偏好。
- **前缀回调（Prefix Function / Callback）**。把「当前有哪些合法 token」交给应用代码计算。例如 Transformers 的 `prefix_allowed_tokens_fn(batch_id, input_ids)` 会根据当前序列返回允许的下一步 token ID。它可以用 trie 限制固定候选，也可以实现业务状态规则。只返回允许列表时，它实现的就是硬约束。 [Transformers 前缀约束接口](https://huggingface.co/docs/transformers/v4.52.2/en/internal/generation_utils)

## 结构化输出与 AI 工具、Agent

假设要把 Claude Code 接入 Jupyter。用户可以在 notebook 里用魔法指令发起请求，前端只展示关键步骤、工具调用、费用和结果。后端的一轮交互可能很长，前端则需要一条清楚的时间线。可以考虑四种做法。

### 想法一：让模型写状态文件

在 prompt 里要求模型「每次调用工具后，向 `/tmp/agent_status.log` 追加一条 JSON 记录」，Jupyter 后端开一个线程读这个文件，再把记录转成前端事件。

这个方案容易搭起来，但每条日志都依赖模型记得执行额外的写文件动作。工具变多、上下文变长以后，漏记一次，前端时间线就少一条记录。

### 想法二：把后端输出全部送到前端

这一做法保留了运行细节，适合调试。对 notebook 用户，完整的工具输入、工具输出和中间消息会把真正需要看的进度和结果淹没。更实用的做法是由应用挑选有展示价值的事件。

### 想法三：在 prompt 里约定 display 块

让模型继续输出普通说明，需要渲染时再写一个 `display` 块。前端识别块的种类，再决定渲染成文本、图片或待办列表。比起让模型另外写文件，这个协议少了一条通信路径。

格式仍然取决于模型有没有遵守 prompt。多写一个符号、漏掉结束标记，前端就可能只能回退为纯文本。可以在解析失败后请模型修复，但这会增加 token 开销、延迟和错误处理逻辑。

### 想法四：只约束需要解析的部分

普通说明需要自由表达，`display` 块则有明确结构。可以让两者在同一个响应里交错。模型一旦生成约定的触发前缀，推理引擎就切换到对应块的语法。块结束后，模型可以继续输出普通文本。

vLLM 的 Structured Outputs 支持固定选项、正则、JSON Schema、上下文无关语法和 **Structural Tags**。如果整个响应都遵循同一套协议，可以用 EBNF 描述整体语法。JSON 文本的语法也可以用 EBNF 表达，JSON Schema 则可以直接声明字段、类型和必填项，具体可用关键字取决于后端。EBNF 同样能表达混合格式。对于「自由文本中嵌入几个有 schema 的块」，Structural Tags 可以直接分别定义每种块，然后用触发前缀切换。 [vLLM Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) · [XGrammar Structural Tags](https://xgrammar.mlc.ai/docs/latest/structural_tag/structural_tag.html)

## 用 vLLM 约束 display 块

这里定义 `text`、`image`、`tool_use`、`todo_list` 和 `html` 五种块，共用 `<block=` 作为触发前缀。客户端通过 `extra_body` 把 vLLM 扩展字段发送给支持 XGrammar 的 Chat Completions 服务。以下用 `format` 和 `triggered_tags` 表达这组规则。 [vLLM 请求格式](https://docs.vllm.ai/en/latest/features/structured_outputs/) · [ChatOpenAI extra_body](https://reference.langchain.com/python/langchain-openai/chat_models/base/BaseChatOpenAI/extra_body)

```python
import os

from langchain_openai import ChatOpenAI


def display_tag(kind: str, properties: dict) -> dict:
    return {
        "type": "tag",
        "begin": f"<block={kind}>",
        "content": {
            "type": "json_schema",
            "json_schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
        "end": "</block>",
    }


response_format = {
    "type": "structural_tag",
    "format": {
        "type": "triggered_tags",
        "triggers": ["<block="],
        "tags": [
            display_tag("text", {"text": {"type": "string"}}),
            display_tag("image", {"artifact_id": {"type": "string"}}),
            display_tag("tool_use", {"tool_call_id": {"type": "string"}}),
            display_tag("todo_list", {
                "items": {"type": "array", "items": {"type": "string"}},
            }),
            display_tag("html", {"html": {"type": "string"}}),
        ],
    },
}

model = ChatOpenAI(
    base_url=os.environ["VLLM_BASE_URL"],
    model=os.environ["VLLM_MODEL"],
    api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
    use_responses_api=False,
    temperature=0.15,
    top_p=0.9,
    extra_body={"response_format": response_format},
)

reply = model.invoke([
    ("system", "说明用普通文本。需要展示待办时，使用 "
     '<block=todo_list>{"items":["任务"]}</block>。'
     "只有收到后端提供的图像或工具调用 ID 时，才用对应块引用它。"),
    ("human", "把检查缺失值和绘制分布图这两项工作展示为待办列表。"),
])
print(reply.content)
```

这里的 prompt 仍然有作用。它解释什么时候该用块、各个字段代表什么。服务端约束负责块的边界和 JSON 结构。这个 `triggered_tags` 配置允许整条回复只有普通文本。若应用要求必须输出某个块，可以用固定 `tag` 或 `sequence` 把该块设为必需部分。 [XGrammar Structural Tag 用法](https://xgrammar.mlc.ai/docs/latest/structural_tag/structural_tag_api.html)

回到 Claude Code。如果接的是原生 Claude Code，工具调用、运行结果和会话费用应从 Claude Code 的程序化接口获取，例如 CLI 的 `--output-format stream-json` 或 Agent SDK，再由应用挑选需要展示的事件。上面这段 vLLM 配置适用于自己控制的生成服务，可以用来生成展示块，但它约束的是响应格式。即使 `tool_call_id` 是合法字符串，也需要和真实事件对上。Jupyter 若允许渲染 HTML，还应按前端规则清洗内容，流式渲染则应等完整块到达后再解析。 [Claude Code 程序化接口](https://code.claude.com/docs/en/headless)

## 约束解码的近期进展

### XGrammar-2：动态切换语法，复用编译结果

上面的例子固定了五种展示块。实际 Agent 服务里，不同请求可能带着不同的工具列表和参数 schema。假设两条请求只共享其中一个工具，整份语法不同，但这个工具的参数规则仍可复用。

XGrammar-2 用 **TagDispatch** 根据已生成的标记切换到对应的子语法，并通过**跨语法缓存**复用不同请求中相同的语法片段。论文报告，针对其语法编译基准，编译速度比先前的结构化生成引擎快 **6 倍以上**。在另一项 SGLang 上的 BFCL-v3 工具调用实验中，启用约束后的端到端延迟与无约束基线相差不超过 **6%**。前一个数字衡量语法编译，后一个衡量整个请求。 [XGrammar-2 论文 §4.2–4.3](https://arxiv.org/html/2601.04426#S4.SS2)

### Token 级协议边界：同一段文本可以来自不同的 token

自定义的 `<block=` 可以由文本匹配器识别，但有些模型的原生工具协议依赖专用 token ID。以 vLLM 文档里的 Qwen3 流式解析为例，普通 token 拼出的 `</think>` 在屏幕上看起来与专用结束 token 一样，解析器却可能继续把后续内容当成推理文本，导致工具调用没有进入 `tool_calls`。

这类边界可以用 XGrammar 的 token 级元素表示，例如 `{"type": "token", "token": "</think>"}`。引擎会用当前模型的 tokenizer 解析这个标记，要求模型生成协议预期的 token ID。工具调用能否被识别、工具参数是否符合 schema，分别取决于协议边界和参数约束。 [vLLM v0.34.0 结构化输出文档](https://docs.vllm.ai/en/v0.34.0/features/structured_outputs/) · [vLLM 工具调用文档](https://docs.vllm.ai/en/v0.32.0/features/tool_calling/)

### 约束解码与投机解码：为每个草稿位置生成掩码

上一篇[投机解码]({% post_url 2026-12-04-speculative-decoding %})介绍了如何用一次目标模型前向验证多个候选。开启结构化输出后，这些候选位置不能共用同一张掩码。比如一段草稿依次补上字段名、冒号和值，那么冒号限制了接下来可以生成什么，而值又决定了后面能否接逗号或右花括号。

因此，引擎要沿草稿前缀临时推进语法状态，为每个待验证位置准备对应的 token 掩码。验证结束后，再用实际提交的 token 更新请求的语法状态。如果草稿中途被拒绝，后续候选对应的状态也随之丢弃。XGrammar 的引擎集成文档给出了逐位置生成掩码的流程，vLLM 的结构化输出实现也包含草稿位置掩码和按已接受 token 推进语法的逻辑。 [XGrammar 引擎集成文档](https://xgrammar.mlc.ai/docs/latest/using_xgrammar/engine_integration.html) · [vLLM 实现](https://docs.vllm.ai/en/stable/api/vllm/v1/structured_output/index.html)

### DCCD：先做语义规划，再生成结构化结果

格式合法的输出仍可能答错。逐步屏蔽非法 token 并重新归一化，会改变完整输出之间的相对概率。如果模型在某一步本来只给合法候选分配了很少的概率，硬掩码就可能把生成推向一个语法上可行、语义上不合适的方向。

**Draft-Conditioned Constrained Decoding（DCCD）**把生成分成两步。先自由生成一份草稿，再以这份草稿为条件，用约束解码生成最终结果。论文在一个 1B 模型的 GSM8K 实验设置中，将严格结构化正确率从 **15.2% 提高到 39.0%**。额外一轮生成也会增加成本。这个实验给出了两个值得分别衡量的指标：输出能否通过 schema 校验，以及内容能否完成任务。 [DCCD 论文](https://arxiv.org/abs/2603.03305)
