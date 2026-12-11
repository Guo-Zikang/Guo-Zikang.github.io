---
layout: post
title: "vLLM V1 源码阅读（一）：一条请求怎样从 HTTP 走到第一个 token？"
lang: zh-CN
---

## 1. HTTP 请求进来后，模型实际收到了什么？

打开聊天界面输入「用一句话解释 KV cache」，客户端通常会把这句话装进带有角色的 `messages` 列表。vLLM 收到请求后，先在 API 侧把对话整理成模型训练时使用的格式，再把它编码成 token IDs。与此同时，生成上限、采样设置和请求 ID 各自保存在引擎请求的字段里。下面以 **vLLM `v0.35.0` 和 Qwen2.5-0.5B-Instruct** 为例，跟到请求交给 Engine Core 为止。 [vLLM 聊天请求处理源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/serving.py#L251-L390) · [Qwen tokenizer 配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json)

### 路由先把 JSON 交给聊天接口

假设向 `POST /v1/chat/completions` 发送下面的请求体。这里显式提供一条 system 消息，方便对照它最终出现的位置。

```json
{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "messages": [
    {"role": "system", "content": "请用中文回答。"},
    {"role": "user", "content": "用一句话解释 KV cache。"}
  ],
  "max_completion_tokens": 32,
  "temperature": 0,
  "stream": true,
  "n": 1
}
```

在 `chat_completion/api_router.py` 中，路由函数 `create_chat_completion()` 接收解析后的 `ChatCompletionRequest`，再调用 `OpenAIServingChat.create_chat_completion()`。后者检查消息列表，并在渲染前校验模型和引擎状态。如果聊天处理器返回的是流式生成器，路由就将它封装成 `text/event-stream` 响应。HTTP 层在这里负责接收请求和选择响应方式，模型 forward 发生在后续的引擎执行阶段。 [聊天路由](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/api_router.py#L39-L79) · [聊天请求校验与渲染](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/serving.py#L251-L310)

### `messages` 怎样变成模型认识的 token IDs？

`OpenAIServingChat.render_chat_request()` 把预处理交给 `OnlineRenderer.render_chat()`。对这条普通纯文本请求，可以分两步理解。**Chat template** 负责把结构化的角色和内容排列成一段 Prompt。**Tokenizer** 负责把这段内容编码成模型词表里的整数。使用 Qwen2.5 自带的模板、默认开启 `add_generation_prompt` 时，上面的消息会渲染成以下形式，最后的 `assistant` 行也带一个换行。 [OnlineRenderer 源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/renderers/online_renderer.py#L237) · [生成提示的默认值](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/protocol.py#L339-L345) · [Qwen 聊天模板](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json)

```text
<|im_start|>system
请用中文回答。<|im_end|>
<|im_start|>user
用一句话解释 KV cache。<|im_end|>
<|im_start|>assistant
```

最后一行是**输入的一部分**。模型接下来要预测的是这个 assistant 前缀之后的内容。Qwen 的 tokenizer 把 `<|im_start|>` 和 `<|im_end|>` 分别编码为 `151644` 和 `151645`。角色名、换行和正文也会经过编码，一起进入 `prompt_token_ids`。所以，要核对输入长度或判断两个请求共享了多少前缀，应看模板渲染后的 token 序列。即使最后一句用户消息一样，前面的 system 消息和聊天历史也会改变实际输入。 [Qwen 特殊 token 映射与模板](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json) · [vLLM 前缀缓存设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)

### 哪些字段进了 Prompt，哪些留给推理引擎？

渲染结束后，`_create_chat_completion()` 拿到 `EngineInput`，再根据 Prompt 长度、模型上下文上限和请求的生成上限确定有效的 `max_tokens`，通过 `to_sampling_params()` 构造 `SamplingParams`。接下来，它把输入、采样参数和请求 ID 一起传给 `engine_client.generate()`。 [请求处理与生成调用](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/serving.py#L307-L394) · [SamplingParams 转换](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/protocol.py#L760-L800)

| HTTP 字段 | 在这条请求里用来做什么 |
| --- | --- |
| `model` | 指定服务端要校验的模型名，本例对应已经加载的 Qwen checkpoint。 |
| `messages` | 经过模板和 tokenizer，得到模型要处理的 `prompt_token_ids`。 |
| `temperature`、`max_completion_tokens` | 进入生成参数，分别控制怎样从 logits 选 token，以及最多生成多少 token。 |
| `stream` | 让引擎按增量交回输出（`RequestOutputKind.DELTA`），API 再把它包装成 SSE。 |

在 V1 的这条路径上，`AsyncLLM.add_request()` 会把已渲染的 `EngineInput` 交给 `InputProcessor.process_inputs()`。后者校验输入并构造 `EngineCoreRequest`，其中就有 `prompt_token_ids`、`sampling_params` 和 `request_id` 等字段。到这里可以把输入和控制信息分开看。**输入 token IDs 会在后续前向中用于查 embedding，采样参数则在模型算出 logits 之后参与选 token 或决定何时停止。** 下一节继续跟这份请求，看它怎样跨过 API 进程和 Engine Core 的边界。 [AsyncLLM 请求处理](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/async_llm.py#L473-L525) · [EngineCoreRequest 构造](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/input_processor.py#L547-L564)

## 2. API 层怎样把请求交给 Engine Core？

上一节的 Qwen 请求已经有了输入 token IDs 和生成参数。现在 HTTP 连接还开着，第一段文字要等引擎执行后才能回来。vLLM V1 的在线服务把这两件事分给不同进程。**API 进程维护 HTTP 连接、准备输入和处理输出，Engine Core 进程持有调度器、管理 KV cache 并组织模型执行。** 两边通过 ZeroMQ 交换请求和结果。下面沿用单卡、`n=1` 的例子。 [V1 进程架构](https://docs.vllm.ai/en/stable/design/arch_overview/#v1-process-architecture)

### 为什么发送前要先在 API 进程登记？

聊天处理器拿到 `engine_client.generate()` 的异步生成器后，流式响应开始迭代它，`AsyncLLM.generate()` 才在里面调用 `add_request()`。准备好 `EngineCoreRequest` 后，`AsyncLLM` 创建一个 `RequestOutputCollector`，用来收集这条请求的输出。随后 `_add_request()` 先把请求状态和 collector 登记在本进程的 `OutputProcessor` 里，再调用 `await self.engine_core.add_request_async(request)`。 [AsyncLLM 的登记与提交](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/async_llm.py#L513-L569) · [异步生成器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/async_llm.py#L702-L773)

这个顺序有实际作用。发送是一个可以让出执行权的 `await`，接收输出的后台任务可能在等待期间运行。先登记，结果一回来就能用内部 `request_id` 找到对应的状态和 collector。源码里，如果 `OutputProcessor` 收到一个已无对应状态的结果，例如请求已经取消，它会跳过该结果。 [OutputProcessor 的请求登记](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/output_processor.py#L648-L671) · [按请求 ID 查找输出状态](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/output_processor.py#L707-L739)

### 哪一步真正跨了进程？

`AsyncMPClient.add_request_async()` 会为请求填入 `client_index`，将请求标记为 `ADD`，经编码后通过 ZeroMQ 发送。这个调用等待的是**消息发送**。Engine Core 一侧还要独立接收消息、把它解码为 `EngineCoreRequest`、预处理，再把它放进自己的 `input_queue`。Core 主循环取到 `ADD` 后调用 `add_request()`，最终把请求交给 `scheduler.add_request()`。所以，从 API 提交请求到可以开始模型计算，中间还有 Core 收件和调度两个环节。 [Core Client 发送路径](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core_client.py#L1218-L1274) · [Core 接收并入队](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L2135-L2172) · [ADD 分派](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L1870-L1882)

```text
HTTP 客户端            API 进程                          Engine Core 进程
    │  POST ─────────▶ AsyncLLM
    │                  登记 request_id 和 collector
    │                  Core Client ─── ZMQ ADD ────────▶ 接收、解码
    │                                                    input_queue
    │                                                    scheduler.add_request()
    │                  等待 collector                    等待调度与执行
    │                  后台任务 ◀───── ZMQ 输出 ───────── EngineCoreOutputs
    │                  按 request_id 投递给 collector
    │  SSE ◀────────── generate() 取出结果
```

图中 `input_queue` 在 Core 一侧，存的是从 API 发来的命令。collector 在 API 一侧，拿到的是某条请求的输出。还要区分 GPU worker 这个执行角色和进程边界。本例单卡默认使用 `UniProcExecutor`，执行器会在 Engine Core 所在进程内调用 driver worker，因此无需在图里再给单卡 worker 画一条跨进程链路。 [单卡默认执行器配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py#L1217-L1222) · [UniProcExecutor 的 worker 调用](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/executor/uniproc_executor.py#L82-L121)

### 多条 HTTP 请求共用引擎时，结果怎么各归各位？

API 进程的后台 `output_handler` 持续调用 `get_output_async()`，接收 Core 返回的一批结果。`OutputProcessor` 按每条结果的内部 `request_id` 找到对应状态，处理后把 `RequestOutput` 投递到那个请求的 collector。`generate()` 从自己的 collector 取出结果，如果暂时没有数据，就异步等待，让 API 进程可以继续处理其他请求。同一个 Core 可以在一轮里返回多个请求的结果，每条 HTTP 流仍只消费自己的输出。 [AsyncLLM 等待与接收输出](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/async_llm.py#L760-L875) · [OutputProcessor 投递结果](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/output_processor.py#L810-L825)

跟到这里，前端已经把请求交给调度器，并给返回结果留好了位置。下一节从 Core 主循环往下看，拆解一次引擎迭代怎样决定本轮的工作、调用模型，再把结果交回前端。

## 3. Engine Core 的一轮执行做了什么？

请求交到调度器之后，Engine Core 会反复推动模型执行。读 `v0.35.0` 的 `EngineCore.step()`，可以先抓住三个对象。**`SchedulerOutput` 是本轮的工作计划，`ModelRunnerOutput` 是执行结果，`EngineCoreOutputs` 是整理好、可以发回前端的输出。** 这一轮可以推进多条请求，也可以让同一条请求处理多个输入位置。 [EngineCore.step()](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L656-L684) · [SchedulerOutput 的定义](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/output.py#L226-L253)

### 调度器交给 GPU 的是什么？

Core 先检查调度器是否还有工作，再调用 `scheduler.schedule()`。调度器根据请求的进度、这一轮的 token 预算和可用的 KV 空间，决定每条请求本轮推进多少个位置。这个数量保存在 `num_scheduled_tokens` 中，所有请求加起来就是 `total_num_scheduled_tokens`。首次进入执行的请求带上初始化所需的信息。已经执行过的请求则利用 worker 保存的状态，计划里只需要带上本轮要更新的信息。 [Scheduler.schedule()](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L693-L802) · [新请求和已有请求的计划字段](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/output.py#L226-L241)

举个简化例子。请求 A 已经开始 Decode，请求 B 刚进来，Prompt 有 10 个 token，且前缀缓存没有命中。假设这轮给 A 安排 1 个位置、给 B 安排前 4 个位置，计划里的总数就是 **5**。A 可以生成一个新的输出 token。B 只处理了 Prompt 的开头，这一轮会写入对应的 KV，但还没有到预测首个输出 token 的位置。这解释了为什么看见 `total_num_scheduled_tokens=5`，客户端也许只收到一个新 token。 [调度器对 Prefill 分块的状态更新](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1794-L1813) · [Model Runner 执行路径](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1735)

### 为什么源码里有 execute_model 和 sample_tokens 两个调用？

Core 把 `SchedulerOutput` 传给 `model_executor.execute_model(..., non_block=True)`，拿到可以等待的执行结果。在 `step()` 这条路径上，Core 随后会等它完成。如果 `execute_model()` 返回 `None`，Core 再显式调用 `model_executor.sample_tokens()` 来取得这一轮的结果。这里的 `None` 表示还要进入单独的采样阶段。Core 在执行和采样之间也会向调度器取 grammar bitmask，只有这一轮安排了相应的结构化输出请求时才会有 mask。 [EngineCore 的执行和采样分支](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L665-L674) · [Grammar bitmask 构造](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2212-L2225)

### GPU 算完以后，谁更新请求状态？

Core 在处理模型结果前先检查执行期间收到的取消请求，再调用 `scheduler.update_from_output()`。调度器将采样结果和本轮计划对上号，接纳有效的新 token，检查停止条件，并在需要时生成带请求 ID 的 `EngineCoreOutput`。这里有一个容易读错的计数器。**`num_computed_tokens` 可以在调度时就前移**，同时记下 `num_in_flight_tokens`。因此在调试日志里看到计算进度增加，只能说明调度状态已经推进，GPU 是否完成还要看这一轮结果有没有回收。 [调度进度的提前更新](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1794-L1809) · [输出与停止判断](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2810-L2826)

调度器按 `client_index` 归集需要发回的结果，每条结果里仍带有自己的 `request_id`。外层的 `_process_engine_step()` 把这些结果放进 Core 的 `output_queue`，由输出通道送回 API 进程。上一节的 `OutputProcessor` 随后才按请求分发给各自的 HTTP 流。 [按前端客户端归集输出](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2499-L2519) · [Core 的输出队列](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L1769-L1779)

源码还保留了一条带批次队列的路径。Core 在 `max_concurrent_batches > 1` 时创建 `batch_queue`，并选择 `step_with_batch_queue()`。有空位且有工作可调度时，它可以先提交后续批次，之后再收取较早批次的结果。因此，带队列时一次主循环调用可能只提交工作，当次还没有输出可发。两条路径都遵循同一个顺序关系。**一份模型结果要和提交它的那份调度计划配对，调度器才能正确更新请求。** [批次队列初始化与路径选择](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L215-L258) · [step_with_batch_queue()](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L712)

回到请求 B。如果把 Prompt 缩短到一轮就能处理完，那么这一轮处理到 Prompt 末尾时就有了采样首 token 所需的 logits。下一节具体看它从哪个位置产生，以及为什么下一轮才把这个新 token 喂回模型。

## 4. 第一个 token 为什么在 Prefill 结束时就能产生？

把第 1 节模板化后的 Prompt 简写为 `p₁ p₂ p₃`。模型在处理 `p₃` 时，它的最后一层隐藏向量已经能利用从 `p₁` 到 `p₃` 的上下文。将这个向量投影到词表，就得到 **`p₃` 后面应该接哪个 token** 的分数。于是，Prefill 把 Prompt 的 KV 写好之后，同一轮就能利用已有的隐藏向量选出首个输出 token `y₁`。 [DistServe 的 Prefill 与 Decode 说明](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=3) · [vLLM Model Runner V2 的 logits 与采样路径](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1643-L1666)

### 为什么取 Prompt 最后一个位置的隐藏向量？

在 decoder-only 模型中，每个位置的隐藏向量只能使用当前位置及之前的 token。经过输出头，位置 `p₁` 给出的是看到 `p₁` 之后的下一 token 分布，位置 `p₂` 给出的是看到 `p₁ p₂` 之后的分布。Prompt 已经把这两个位置之后的内容给定了。生成要从整段 Prompt 之后继续，所以需要的是 `p₃` 那一行。 [DistServe §2.1](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=3)

在 `v0.35.0` 的 Model Runner V2 里，一批请求的本轮输入可以拼在同一个缓冲区里。`query_start_loc` 记录了各请求在缓冲区里的起止边界。以普通解码每条请求选一行的情况为例，`input_batch.py` 用 `query_end - 1` 找到**这条请求本轮输入的最后一行**。例如，假设两个请求分别贡献 3 个和 2 个位置，拼接后的边界是 `[0, 3, 5]`，从 0 开始编号时，选中的两行就是 `[2, 4]`。Runner 用 `logits_indices` 取出这些隐藏向量，再调用 `compute_sample_logits()` 和 sampler。这样，只为生成下一个 token 时，输出头可以只处理选中的行。单独请求 Prompt logprobs 时还有另一条计算路径。 [输入位置索引](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/input_batch.py#L401-L419) · [选取隐藏向量并采样](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1643-L1666) · [Prompt logprobs 路径](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L2187-L2203)

### 如果 Prefill 被切成几轮，哪一轮能输出？

假设第一轮只处理 `p₁ p₂`，下一轮才处理 `p₃`。第一轮已经能算出「看到 `p₁ p₂` 后下一个 token 是什么」的分数，但这条请求接下来要用的输入仍是 Prompt 已给定的 `p₃`。在 V2 的采样后处理中，`input_batch.py` 会比较本轮处理到的 `seq_len` 和 `prefill_len`。只要 `seq_len < prefill_len`，就把这条请求可交回的采样 token 数设为 **0**。处理到 `p₃` 后，这条请求才完成 Prefill，最后一个位置的 logits 才用于提交首个生成 token。 [非末尾 Prefill 分块的采样计数](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/input_batch.py#L478-L503)

### 为什么下一轮才把首个输出 token 喂回模型？

采样只选出了 `y₁` 的 token ID。刚结束的前向处理的是 Prompt 里的位置，因此到这一轮结束，KV cache 里只写到了 `p₃`。下一轮将 `y₁` 放进输入缓冲区，用它和此前的 KV 计算当前位置，同时写入 `y₁` 的 KV。这次输出头用 `y₁` 位置的隐藏向量预测 `y₂`。V2 在采样后将选出的 ID 保存到 `last_sampled_tokens`，下一轮准备 Decode 输入时再把它写入 `input_ids`。 [保存采样结果](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/input_batch.py#L554-L566) [将上一轮采样 token 写回输入](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/input_batch.py#L415-L425) · [Runner 准备下一轮输入](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1481-L1514)

```text
阶段              本轮送进模型      本轮新增的 KV      这一轮提交的输出
Prefill           p₁ p₂ p₃          p₁ p₂ p₃           y₁
第 1 轮 Decode    y₁                y₁                 y₂
第 2 轮 Decode    y₂                y₂                 y₃
```

表里每一行都有同一个规律。**本轮为已经送进模型的位置写 KV，并从最后一个有效位置预测下一个 token。** 到 Prefill 这一行结束时，GPU 已经选出了 `y₁`。下一节继续跟着这个 ID，看它怎样经过反分词和 SSE，变成客户端收到的第一个文本片段。

## 5. GPU 产出的 token ID 怎样变成用户看见的文字？

还是那条「用一句话解释 KV cache」的请求。GPU 选出首个 token 后，Engine Core 会把新 token IDs 连同请求 ID 放进输出，发回 API 进程。API 侧的 `OutputProcessor` 找到这条请求的状态，才开始把新 ID 转成文字。这里有三个值得分开的时刻：**引擎产出首个 token ID、客户端收到首个 SSE 事件、客户端收到首个可展示的文本片段。** [Engine Core 输出构造](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2499-L2519) · [OutputProcessor 的反分词路径](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/output_processor.py#L781-L825)

### 为什么要为每条请求保存反分词状态？

一次只拿到几个新 ID 时，直接把每个 ID 单独转成文本，会丢掉 token 边界上的上下文。例如，某些 tokenizer 会把一个 UTF-8 字符的字节分到多个 token 中，前一个 token 到了还不够拼出字符。vLLM 会给每条请求维护一个增量反分词器。支持快速路径时，`FastIncrementalDetokenizer` 用 Prompt 尾部初始化 `DecodeStream`，之后把新 ID 逐个喂给 `stream.step()`。如果当前还没有可以附加的文字，`decode_next()` 可以返回空串。其他 tokenizer 走 Python 的增量反分词路径。 [反分词器的选择](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/detokenizer.py#L86-L102) · [DecodeStream 的初始化和推进](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/detokenizer.py#L205-L258)

反分词器还可能暂存**已经解码**的文字。比如请求指定 `stop: ["###"]`，并要求从输出里去掉停止串。生成到 `答案##` 时，这两个 `#` 既可能是正文，也可能还差一个字符就会触发停止。源码会暂留最多「最长停止串的字符数减一」的尾部，本例是 2 个字符。如果下一个字符确实是 `#`，就匹配并截掉整个停止串。流式模式下，`get_next_output_text(finished, delta=True)` 根据上次发送到哪里，取出这次可以交给客户端的新增文本。 [停止串缓冲](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/detokenizer.py#L105-L128) · [停止判断与文本增量](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/detokenizer.py#L161-L202) · [CompletionOutput 的构造](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/output_processor.py#L477-L490)

### 客户端收到的第一个 SSE 事件里有什么？

对于前文的普通文本请求，聊天接口从异步生成器取到第一份 `RequestOutput` 时，会先发一条带 `role: "assistant"`、`content: ""` 的消息。随后它处理这份结果里的输出项，将可交付的文本放进 `choices[0].delta.content`。这两条消息可以来自同一份引擎结果。外层把每个响应对象序列化成 `data: <JSON>`，用空行分隔事件，最后发 `data: [DONE]`。客户端按 SSE 边界解析事件，再将每段 `delta.content` 追加到聊天气泡。一次网络读取可能拿到半个事件，也可能拿到多个事件。 [角色事件的生成](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/serving.py#L549-L612) · [生成内容与结束块](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/serving.py#L646-L787) · [SSE 序列化](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/serving.py#L461-L484)

服务启动后，可以用下面的请求观察原始流。`curl -N` 会关闭 curl 的输出缓冲。

```bash
curl -sS -N http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"system","content":"请用中文回答。"},{"role":"user","content":"用一句话解释 KV cache。"}],"max_completion_tokens":32,"temperature":0,"stream":true,"n":1}'
```

下面是省略公共字段的协议示意，文字切分仅用来说明客户端如何拼接。

```text
data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}

data: {"choices":[{"index":0,"delta":{"content":"KV cache"}}]}

data: {"choices":[{"index":0,"delta":{"content":" 保存已经算过的键和值。"}}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

### 测 TTFT 时，哪一个时刻算「首 token」？

在 `v0.35.0` 的 `openai-chat` 压测客户端里，计时从发起 HTTP 请求开始。客户端先拼好完整 SSE 事件，再用 `_choice_has_streamed_output()` 判断该事件有没有生成输出。它会跳过上面的角色元数据事件，但会把**不带 `role` 且 `content` 为空字符串**的 token 事件计入，以覆盖特殊 token 被跳过后文字为空的情况。因此，`vllm bench serve` 报出的 TTFT 和「首个非空正文到达」可能不同。如果要测用户多久能读到回复，可以单独记录第一个非空 `delta.content` 到达的时刻。 [聊天压测客户端的事件判定](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/lib/endpoint_request_func.py#L370-L385) · [TTFT 计时位置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/lib/endpoint_request_func.py#L417-L455)

至此，一条请求的路径就闭合了。输入侧用聊天模板和 tokenizer 把消息变成 token IDs，引擎在 Prefill 结束时采样出首个 ID，输出侧再沿着反分词和 SSE 把文字交还给客户端。下一篇让另一条请求在生成途中到达，顺着同一个 Engine Core 循环看 Continuous Batching 怎样重新组成下一轮 batch。
