---
layout: post
title: "vLLM V1 源码阅读（二）：Continuous Batching 怎样让请求随时进出 batch？"
lang: zh-CN
---

## 1. 固定 batch 为什么要等最慢的请求？

假设 GPU 正在给两个人生成回复。A 还要生成一段长回答，B 再输出两个 token 就结束。这时第三条请求 C 到了。等 B 结束后，A 还有好几轮才能跑完。**空出来的执行名额什么时候可以交给 C？** 答案取决于调度器多久能重新选择一次 batch 的成员。 [Orca §3](https://www.usenix.org/system/files/osdi22-yu.pdf#page=5)

### 按整批请求调度，B 结束以后会发生什么？

[上一篇]({% post_url 2026-12-11-vllm-http-to-first-token %})跟过一条自回归请求。普通 Decode 每轮用已有上下文生成下一个 token。这种依赖只存在于**同一条请求内部**。A 和 B 可以在一轮里一起算，但两条回答什么时候结束，各自由自己的停止条件决定。

这里的**固定 batch**指 Orca 对照的请求级调度。调度器把 A 和 B 交给引擎，引擎一直推进这一批，直到其中所有请求都结束，调度器才能组成下一批。B 提前结束后，它的位置即使可以被掩码或跳过，也无法接纳 C。即使服务支持把 B 的结果提前流回客户端，C 仍然要等整批执行结束。这笔额外等待来自**重新选人的时机**。 [Orca §3、图 2](https://www.usenix.org/system/files/osdi22-yu.pdf#page=5)

### 每一轮都可以重新选人，会少等多久？

用一个固定时长的例子算一下。A 和 B 都已完成 Prefill，还分别需要 6 轮和 2 轮 Decode。C 在第 1 轮执行中到达，并在第 2 轮调度前入队。假设最多同时推进两条请求，每轮都用 20 ms，KV 空间和 token 预算足够让 C 的短 Prompt 在一轮内处理完。

| 轮次 | 固定 batch | Continuous Batching |
| --- | --- | --- |
| 第 1 轮 | A、B | A、B |
| 第 2 轮 | A、B。B 在轮末结束 | A、B。B 在轮末结束 |
| 第 3 轮 | A 独自推进，C 继续等待 | A 继续 Decode，C 开始 Prefill |
| 第 4–6 轮 | A 继续推进，第 6 轮结束 | A 继续推进，C 按自己的进度继续或退出 |
| 第 7 轮 | C 最早在此时开始 Prefill | C 已在第 3 轮开始 |

C 在两种布局里分别于第 7 轮和第 3 轮开始。在这个算例里，固定 batch 让 C 额外等了 **4 轮，也就是 80 ms**。这是用来说明排队机制的数字。真实服务里，一轮的耗时还会随本轮处理的 token 数、上下文长度和 Prefill 与 Decode 的组合而变化。 [Orca §3、图 3](https://www.usenix.org/system/files/osdi22-yu.pdf#page=6) · [Sarathi-Serve 论文](https://www.usenix.org/conference/osdi24/presentation/agrawal)

### vLLM 在哪里获得重新组 batch 的机会？

Orca 把这套做法称为**迭代级调度**。调度器每次选一组请求，只委托执行引擎推进一次迭代。拿到结果后，它可以处理已完成的请求，再决定下一轮选谁。C 到达时先进入等待队列。到了下一次调度，它才有机会被接纳。上面的例子里，第 2 轮安排 A 和 B 时还没有空位，所以 C 要等 B 在第 2 轮结束。 [Orca §3 的迭代级调度](https://www.usenix.org/system/files/osdi22-yu.pdf#page=6)

对应到 vLLM `v0.35.0`，可以沿 `EngineCore.step()` 看这三个动作。先调用 `scheduler.schedule()` 生成本轮计划，再交给模型执行器，最后调用 `scheduler.update_from_output()` 更新请求状态。下一轮会重新调用调度器，此时 B 的完成结果已经可以影响新的计划。在这个意义上，Continuous Batching 的「随时进出」发生在**调度轮次之间**。已经提交的前向仍按当时的计划执行。 [EngineCore.step() 源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L656-L684) · [调度器移除已停止请求](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2534-L2541)

空出一个名额只是 C 能开跑的条件之一。下一节看 `Scheduler.schedule()` 怎样区分还在排队的请求、已经处于 `RUNNING` 的请求，以及真正进入本轮计划的请求。

## 2. 请求进了 `running`，就一定在这轮 batch 里吗？

假设此刻 vLLM 的 `self.running` 里有 A 和 B。要知道这轮 GPU 会算谁，还得看 `schedule()` 返回的 `SchedulerOutput.num_scheduled_tokens`。源码在生成计划前检查了这两个数量的关系。**本轮排进去的请求数可以小于 `len(self.running)`**。一个请求可以保留 `RUNNING` 状态，等后续轮次继续推进。 [vLLM v0.35.0 调度约束](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1590-L1619)

### 等待队列、运行列表和本轮计划分别记录什么？

| 在哪里看 | 它回答的问题 |
| --- | --- |
| 等待队列，例如 `self.waiting` | 这条请求已到达调度器，是否还在等待被接纳？ |
| 运行列表 `self.running` | 这条请求是否已被接纳，处于 `RUNNING` 状态？ |
| `SchedulerOutput.num_scheduled_tokens` | 这条请求在本轮要处理多少个 token 位置？ |

以前文的普通文本请求为例，C 第一次到达时，`Scheduler.add_request()` 通过 `_enqueue_waiting_request()` 把它放进等待队列。C 获准进入某一轮时，调度器才把它从队列取出，加入 `self.running`，写入 `num_scheduled_tokens[C]`，并将状态设为 `RUNNING`。对于已经在运行的 A 和 B，本轮是否给它们分配工作，还要重新检查。 [新请求入队](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2971-L3005) · [接纳请求并更新状态](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1518-L1544)

### 为什么 B 可以继续留在 `running`，却跳过这一轮？

`schedule()` 先扫描 `self.running`。拿一个刻意缩小的例子，假设 A 和 B 都可以继续 Decode，列表顺序是 A、B，且 A 的 KV 有足够空间。本轮只剩 **1 个 token 的调度预算**。A 拿到这一个位置后，`token_budget` 减到 0，循环就结束了。于是本轮计划是 `{"A": 1}`。B 依然在 `running`，这一轮没有给它安排输入位置，也没有触发抢占。到下一次调度，B 可以再次参与。 [运行请求扫描条件](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L765-L780) · [记录 token 数并扣减预算](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L951-L959)

这个区别在 GPU 侧也能看到。Model Runner V2 的 `gather_batch_req_state()` 直接从 `scheduler_output.num_scheduled_tokens` 取得本轮的请求 ID 和工作量，再查各自的执行状态。在上面的例子里，它只为 A 组装本轮 batch。**要确定本轮计算了谁，读调度计划比读 `running` 列表更直接。** [Runner 组装本轮请求](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1313-L1337)

### A 和 B 扫完之后，C 怎么才能加入？

在这条普通文本路径上，调度器接着尝试接纳等待请求。C 需要有空闲的活跃请求名额、有可用的本轮 token 预算，也需要 KV cache 能为它分配位置。A 和 B 用完预算时，C 继续排队。即使 B 已经结束、活跃请求名额也空出来了，C 仍可能因为 token 预算不足或 KV 分配失败而推迟。如果运行请求在本次扫描中触发了抢占，源码还会跳过本轮接纳等待请求的常规分支。 [等待请求的接纳条件](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1001-L1054) · [KV 位置分配](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1414-L1440)

现在可以用同一个视角看上一节的三条请求。B 结束后，C 获得了申请名额的机会。真正说明 C 在第 3 轮开始 Prefill 的证据，是这轮计划里出现了 C 的 ID 和分配给它的 token 数。下一节把这份计划逐轮写出来，看 A、B、C 各自在什么时候推进或退出。

## 3. 手推三轮，看看 C 什么时候接替 B

延续第一节的设定。A 和 B 都已经完成 Prefill，A 还要继续生成，B 再生成两个 token 就达到输出上限。C 的 Prompt 有 12 个 token，它在第 1 轮执行期间到达，赶在第 2 轮调度前进入等待队列。为了逐轮对账，假设使用逐轮回收结果的 `EngineCore.step()` 路径，最多接纳两个活跃请求，每轮有 16 个可安排的 token 位置，KV 空间足够，C 没有前缀命中，也没有其他 Prefill 限制。三轮中都使用普通自回归生成。 [EngineCore.step()](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L656-L684) · [等待请求的接纳条件](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1028-L1054)

### 把每轮的计划和结果摆在一起

用 `a₁`、`a₂`、`a₃` 表示从这三轮开始数起，A 新生成的三个 token。B 类似，C 从 `c₁` 开始。表中的轮末状态按 Core 已处理本轮结果、且已收到注明的入队消息来记。

| 轮次 | 本轮 `num_scheduled_tokens` | 总输入位置 | 本轮新生成的 token | 轮末状态 |
| --- | --- | ---: | --- | --- |
| 1 | `{"A": 1, "B": 1}` | 2 | A 生成 `a₁`，B 生成 `b₁` | A、B 在 `running`，C 已入队 |
| 2 | `{"A": 1, "B": 1}` | 2 | A 生成 `a₂`，B 生成 `b₂` 并结束 | A 在 `running`，C 仍在等待 |
| 3 | `{"A": 1, "C": 12}` | 13 | A 生成 `a₃`，C 生成首个 token `c₁` | A、C 在 `running` |

第 1 轮的 batch 已经提交，C 到达后只能参与后续的调度。到了第 2 轮，A 和 B 共用掉 2 个 token 的预算，还剩 14 个，但两个活跃请求名额都有人，所以 C 继续等。第 3 轮则是 A 用 1 个位置做 Decode，C 用 12 个位置做 Prefill。这里的 **13 是本轮处理的输入位置数**，这一轮新生成的 token 数是 **2**。C 从 Prompt 最后一个位置的 logits 选出 `c₁`，这和[上一篇的首 token 路径]({% post_url 2026-12-11-vllm-http-to-first-token %})一致。 [运行请求的 token 预算扣减](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L951-L959) · [SchedulerOutput 字段](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/output.py#L226-L241)

### 第 2 轮结束时，谁把 B 的名额腾出来？

第 2 轮的计划生成时，B 仍然需要一步 Decode。等 GPU 返回结果，`update_from_output()` 处理到 `b₂`，把它加入 B 的输出序列，然后检查停止条件。这个例子里，B 的输出数达到 `max_tokens`，`check_stop()` 将其标为 `FINISHED_LENGTH_CAPPED`。调度器在回收本轮结果时把 B 从 `running` 移除。此时 C 还在等待队列，真正拿到空出的名额是在下一次 `schedule()`。 [追加 token 和检查停止条件](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2810-L2826) · [生成长度上限检查](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/utils.py#L91-L110) · [移除停止的请求](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2534-L2544)

### 第 3 轮的计划里为什么还会看到 B 的 ID？

第 3 轮先给 A 安排下一步，再从等待队列取出 C。此时 A 是已有请求，对应 `scheduled_cached_reqs`；C 是首次执行，对应 `scheduled_new_reqs`。B 的 ID 还会出现在这轮的 `finished_req_ids` 中，用来通知 worker 清理它保存的请求状态。**本轮实际要计算的是 `num_scheduled_tokens` 里的 A 和 C**。这几份字段一起看，就能分清本轮谁继续、谁加入、谁退出。下一节再跟到 worker，看换了 batch 之后 A 为什么还能接着上一次的上下文生成。 [接纳 C 的代码路径](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1518-L1544) · [计划中携带的完成通知](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1671-L1685) · [Runner 清理已结束的请求](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1200-L1214)

## 4. batch 换了成员，A 为什么能接着生成？

第 2 轮是 A 和 B，第 3 轮换成 A 和 C。此时 A 只需要送入上一轮刚生成的 `a₂`，就能算出 `a₃`。它之前处理过的 Prompt 和输出位置对应的 KV 还在。原因是 **Runner 按请求 ID 找到跨轮保存的状态，再从这些状态中组装当轮的 batch**。下面沿 vLLM `v0.35.0` 的 Model Runner V2 看这个过程。 [Runner 收集本轮要用的请求状态](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1313-L1343) · [将上一轮的采样 token 写回输入](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/input_batch.py#L415-L425)

### B 离开、C 加入时，Runner 改了哪些状态？

`execute_model()` 在组装输入前，会顺序调用 `finish_requests()`、`add_requests()` 和 `update_requests()`。这三步在第 3 轮分别处理 B、C 和 A。 [Runner 前向前的状态更新顺序](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1746-L1758)

| 请求 | 计划中的字段 | Runner 怎么处理 |
| --- | --- | --- |
| B | `finished_req_ids` | 移除 B 的请求状态映射，把它的状态槽位归还给空闲列表。 |
| C | `scheduled_new_reqs` | 为 C 分配槽位，初始化 token 与进度，并将 C 的 KV 块 ID 写入该槽位对应的块表。 |
| A | `scheduled_cached_reqs` | 用 A 的请求 ID 找回已有槽位，更新计算进度。如果调度器分配了新 KV 块，就把新块 ID 追加到已有块表。 |

即使 C 恰好复用了 B 的**请求状态槽位**，它也会写入自己的块表。槽位是 Runner 存放请求状态的索引，物理 KV 块则由块表里的 ID 指定。比如 B 和 C 先后占用槽位 4，Runner 会删除 `B → 4`、建立 `C → 4`，并用 C 的块表覆盖这行。A 对应的映射和已有块表仍可继续使用。 [请求状态槽位的分配和回收](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/states.py#L83-L123) · [写入新请求的块表、更新已有请求](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1259-L1293)

### 这轮 batch 的行号怎么找到 A 的历史 KV？

`gather_batch_req_state()` 从本轮的 `num_scheduled_tokens` 取出并排序请求 ID，再通过 `req_id_to_index` 把每个 batch 行号映射到相应的请求状态槽位，得到 `idx_mapping`。举个示意例子，假设本轮顺序是 `[A, C]`，A 在槽位 7，C 在槽位 4，那么 `idx_mapping = [7, 4]`。A 在本轮排第几行，可以随 batch 变化。Runner 每轮都会根据 ID 重新建立映射。 [Runner 构造批内映射](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1319-L1343)

接下来，Runner 用这份映射把 A、C 各自的块表行收集到本轮 Attention 的输入里，并根据本轮 token 的位置生成 `slot_mapping`。**块表告诉 Attention 去哪些物理块读取历史 KV，`slot_mapping` 指定本轮新 KV 要写到哪里。** 两条请求可以共用一次前向，仍按各自的序列位置和块表访问上下文。第 3 轮的 13 个输入位置在同一个 batch 里，但 A 的一个 Decode 位置只使用 A 的历史，C 的 12 个 Prefill 位置只使用 C 自己的上下文。 [Runner 准备块表与写入位置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py#L1588-L1602) · [按映射收集块表行](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/block_table.py#L158-L208)

在这条没有抢占的路径上，A 复用的是**同一条请求**在上几轮已经算好的 KV。`scheduled_cached_reqs` 里的 `cached` 指 worker 已保存这条请求的执行状态，跨请求的 Prefix Cache 需要另外判断前缀是否命中。下一节回到调度侧，看看 A 已经有历史 KV、B 也腾出了名额时，为什么仍可能出现排队或卡顿。 [已有请求的增量计划字段](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/output.py#L226-L241) · [vLLM Prefix Caching 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)

## 5. 为什么动态补位后，用户还是可能等？

把 C 的 Prompt 从 12 个 token 换成 4,096 个。B 结束后，C 可以尝试加入下一轮。同时还要回答两个问题。**C 什么时候能开始算、什么时候能产出首 token？正在生成的 A 要多久才能收到下一个 token？** 前者涉及接纳和 Prefill，后者还取决于 A 所在的混合 batch 要跑多久。 [vLLM v0.35.0 等待请求的接纳逻辑](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1028-L1054) · [Sarathi-Serve 论文](https://www.usenix.org/conference/osdi24/presentation/agrawal)

### B 已经走了，为什么 C 还进不来？

空出一个活跃请求名额，只意味着请求数这一项允许接纳。调度器前面已经给运行中的请求安排了工作。它扫描等待队列时，还要检查这一轮有没有剩余 token 预算，并尝试为 C 分配需要的 KV 位置。在这个普通本地推理场景里，如果预算用完，或 `allocate_slots()` 返回 `None`，C 就只能继续等。比如 B 的状态槽位空出来了，A 等仍在运行的长请求却持有大量历史 KV，这时释放一个请求名额和腾出足够 KV 空间是两回事。 [等待队列的预算检查](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1028-L1054) · [KV 分配失败分支](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1414-L1440)

### C 进来了，为什么 A 的输出可能卡一下？

假设 C 的前缀缓存未命中，并且每轮给 A 安排 1 个 Decode 位置后，都还能给 C 安排 1,024 个 Prefill 位置。启用 Chunked Prefill 时，C 可以在 **4 轮**内处理完 Prompt，最后一轮才生成首个 token。A 在这四轮都能推进，但每轮还要算 C 的一段长输入。一轮混合前向如果比纯 Decode 更长，A 的两个流式输出之间就可能拉开间隔。把 Prefill 切得更细，有机会缩短 A 每次等候的时间，同时也可能增加 C 处理完整个 Prompt 所需的轮数。 [vLLM Chunked Prefill 调优](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill) · [Sarathi-Serve 对迭代耗时的分析](https://www.usenix.org/conference/osdi24/presentation/agrawal)

所以，同一轮的两个用户可以有完全不同的感受。C 已经开始算，但还在等首 token，体现在 **TTFT**。A 早就拿到了首 token，后来的一次停顿体现在 **ITL**。观察总输出 token/s 时，这两种等待都可能被平均掉。 [vLLM 压测客户端的延迟指标](https://docs.vllm.ai/en/stable/benchmarking/cli/#understanding-the-latency-metrics)

### KV 不够时，哪种退出会让旧请求再排一次？

前面的 B 是达到输出上限后正常完成。vLLM 还有另一条路径。扫描 `running` 时，如果给某个运行中的请求分配新 KV 失败，调度器在满足释放条件时可以挑一个运行请求做**抢占（preemption）**。在 `v0.35.0` 的 `_preempt_request()` 中，调度器释放被抢占请求持有的块，将状态设为 `PREEMPTED`、把 `num_computed_tokens` 归零，并把请求放回等待队列。已经生成的 token 仍属于这条请求。等它重新被接纳时，引擎可以查找仍能复用的前缀 KV，再重算缺失的部分，才能继续生成。**等待与重算都可能表现为流式输出的停顿。** [运行请求分配失败后的抢占分支](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L867-L887) · [抢占后的状态更新](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1745-L1789) · [接纳时查找已缓存前缀](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1080-L1103)

### 怎么看出用户在等哪一段？

做一个小对照，先让短请求稳定生成，再按相同的到达节奏混入长 Prompt。固定模型、GPU 和输出长度分布，分别观察短请求的 p95 ITL、长请求的 p95 TTFT，以及服务端的等待数、KV 使用率和抢占计数。**TTFT 升高、等待队列变长**时，先核对新请求何时得到第一个调度机会。**ITL 出现尖峰、同轮 Prefill token 也增加**时，检查是否有混合前向拖长了这一轮。**KV 使用率高位伴随抢占增加**时，再看请求有没有重新排队、有没有重算。这些信号需要结合时间线看，仅凭一个总量很难判断是哪一段在等。 [vLLM 生产指标](https://docs.vllm.ai/en/stable/usage/metrics/) · [vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)

Continuous Batching 让调度器每轮都能重新分配执行机会。具体能接纳多少工作，还要看 KV 块怎样管理、每一轮怎样分配 token 预算。下一篇先跟着一条逐渐变长的请求，看 PagedAttention 怎样为它按需存放 KV。
