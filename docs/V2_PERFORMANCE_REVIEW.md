# V2 全链路性能审查

**结论**　共享前缀把两个独立问题放大了。一是容量不足时反复试探相同的页，二是恢复队列非空时，剩余请求失去了提前提交的机会。前者已在共享恢复路径明显减少。扩大到主压力与独立回访，还发现 D 端跨请求的预取与提升竞争、P 端阻塞输入准备、D 端每步重建元数据，以及输出 IPC 的尾部等待。

**后续验证**　P 端输入打包、D 端输入复用和按输出上限收紧预留已分别完成对照，均保留原版默认值。详见[逐版性能、贪心差异与物理占页](V2_INPUT_AND_RESERVATION.md)。下文记录调整前的瓶颈和诊断过程，恢复期的提前提交策略保持不变。

## 范围与证据

审查对应 [acaecc5](https://github.com/Kuron1ko/tinyserve/commit/acaecc511e49566546203177b9ec74e684a94388) 的服务路径。版本 A 为纯 GPU 对照，B0、B、C、D 分别对应 V2.0、2.1、2.2、2.3。文中的 P 和 D 端指进程，版本 D 指 V2.3。模型为 Qwen2.5-1.5B，单机 1P1D，RTX 4080 SUPER，两卡为一对。固定合成历史回放，GPU 页大小 256 token、每页 7 MiB。P 用 eager，D 用 CUDA Graph、分段 Triton 和可关闭的重叠调度。详见[逐版结果](V2_OPTIMIZATION.md#重叠调度下的逐版复测)。

| 证据 | 范围 | 适用边界 |
| --- | --- | --- |
| 主压力 `olchain`、`retryChain` | 各 25 轮，各 1,425 条请求，30 个根会话/秒，5 个种子 | 新旧构建有多处差异，只作复现和定位。主组未触发抢占 |
| `olstage01` 和 `olreturn23` | 暂存复查 570 条，独立回访 850 条 | 前者比较 B0/B，后者比较 C/D |
| `relockBase01`、`relockFast01` | 同一对请求共享 27 页，52 页 D 池，每个构建 10 轮 | 特意让扩页失败。只支持这一类机制判断 |
| 新采集的 CUDA 与 HTTP | 主压力 B 种子 2、共享 C 种子 0、独立回访 D 种子 4，各采两轮 | 两种插桩分开跑，共 288/288 请求、23,310 token 通过事件审计。每种场景每种插桩只有一个样本轮次 |
| 预取保护 `auditBudget01` | 当前 C、同卡同种子，交替开关，只改 `prefetch_guard` | 见第 3 节，不能外推到所有版本 |

结果分为实际计时、事件计数和按代码推算的工作量。GPU 拷贝与计算可重叠，CPU API 时间包含排队，图内执行也可能与其他流重叠。各项百分比、不同阶段的 P99 和不同采集轮次的用时均不可直接相加。没有把候选改动的预计收益算进实测提升。

## 1. CPU 与 GPU 的同步

**高优先级 · P 每批在主线程上等待输入拷贝。** [输入构造](../serve.py#L1291)的 eager 分支分别拷贝 token、位置、槽位、两组序列边界和页表。最终行不连续时，[输出选择](../serve.py#L1475)还用 Python 列表索引 CUDA 张量。主压力 25 轮有 3,187 个 P 批次，其中 1,832 批无最终行，已跳过中间词表投影和采样，但下一批首次阻塞拷贝仍可能等前批计算。

下表统计新采集的 P 计算线程。每批六项按连续 H2D 分组，用页表大小复核末项。单位为 ms，均为整轮累计。

| 场景 | P 批次 | 计算流 H2D 次数 / GPU 实际时长 | 首项后的 CPU 流同步 | 后五项同步合计 | 额外行索引后的同步 | P 线程全部流同步次数 / 用时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 主压力 | 123 | 795 / 0.844 | 861.27 | 3.64 | 253.54 | 852 / 1,118.63 |
| 共享 | 13 | 80 / 0.132 | 154.72 | 0.44 | 12.84 | 82 / 168.01 |
| 回访 | 205 | 1,311 / 1.775 | 916.92 | 6.95 | 449.29 | 1,392 / 1,373.48 |

DMA 很短，主要等待集中在首次提交与取行。只删后五次同步所能直接消除的等待很小。建议将六项和行号放进有界锁页缓冲区，提前在同一 CUDA 流上传，或在 GPU 上由序列边界生成行号。上传完成前禁止覆写 host 槽，首 token 仍依赖真正完成的采样。验收看批次间 GPU 空档、P 首次提交时间、TTFT，另对齐部分终止行和有效 KV。

**已排除的误判。** [D 端执行](../pd/decode.py#L119)先向锁页主存异步回传，再由[重叠调度器](../pd/overlap.py#L78)在完成事件就绪后对 CPU 张量做 `.tolist()`。三次采集的 D 主线程共 2,280 + 919 + 2,516 个图批次，没有观察到逐步显式流同步。各轮末尾各一次，均小于 0.04 ms。随机采样回退、冷启动、重置、退出不在此结论内。`wait_event`、`wait_stream` 是 GPU 依赖，不能当作主机阻塞直接删除。

## 2. 调度热路径的重复计算

| 优先级与代码 | 证据 | 可保持策略的改进与验证 |
| --- | --- | --- |
| 高 · [D 批次准备](../serve.py#L1291) | `olchain` 中 56,280/58,858 批与上一步有相同的请求及顺序。回访 22,869/24,361，修复后共享 9,150/9,190。当前仍逐行调用 NumPy、分配并填满页表 | 单 token 用整数索引求 slot。按请求标识、行号和页表代次维护常驻行，扩页增量更新。重排、恢复、取消、代次变化时全量回退。**成员相同不保证页表相同**。记录构造 CPU 时间、页表改写行数和 ITL |
| 中 · [逐 token 计长](../pd/v2_workers.py#L509)和[基类](../pd/worker.py#L382) | [output_ids](../serve.py#L149) 每次取切片。每 token 追加前两次、追加后一次。按主组长度推算共 347,175 个列表，复制 25,083,975 个 Python 引用 | 用当前长度减 prompt 长度判断。分别核对首 token、EOS、长度上限、统计及恢复，不改真正需要列表的地方 |
| 中 · [Radix 发布](../pd/v2_cache.py#L846) | 哈希增量生成，但异步完成回调仍从根遍历。按 `prefill_step` 整页边界估计，主组新增 9,682 页时会重访 69,694 个旧前缀页。属于路径推算 | 只在整段规范映射仍被同一租约固定时续用父节点。并发重复写入、取消、裁剪、重锁或代次变化一律全扫。保留 LRU 刷新与发布顺序 |
| 低 · [抢占状态收集](../pd/v2_workers.py#L535)与[打分](../pd/v2_preemption.py#L250) | 共享诊断每次有 79 个逻辑页引用、52 个物理页。10 次选择内部计时共 2.30 ms，保存共 91.41 ms。选择计时未包含外层状态构造 | 每个物理页构建一次状态并统计持有者，保留共享页最后引用和保护对象约束。先补外层计时，暂缓重写算法 |

## 3. 无效的资源申请、释放与预取

**试探锁定。** [D 端准入](../pd/v2_workers.py#L231)在确认前可能锁定前缀又全部释放。主压力两个构建中，这种撤销从 3,040 次降至 1,689 次，相关页次从 87,597 降至 25,979。后一组有 711 次撤销区间还观察到关联的 L2 提升完成，不能视为都可跳过。只复用能证明仍然成立的拒绝。零命中后要允许新发布或压力变化使前缀重新可用。

**恢复重锁。** 共享诊断 B、C 两版合计的失败重锁从 871 次降至 20 次，释放页次从 23,517 降至 540，20 对请求的抢占对象和输出一致。剩余重试包括首次探测和准入状态变化。日志不能还原所有代次变化，不为这 20 次放松校验。

**预取与暂存提升互相争页。** [admit](../pd/v2_workers.py#L745)按恢复、暂存提升、新请求的顺序执行。队首未拿够页时，存活者仍能正常解码，每次[提交后](../pd/overlap.py#L76)又可能给后面的等待请求预取。[预算保护](../pd/v2_workers.py#L769)关闭时只扣保底，未扣队首提升缺口。于是同一批预取页可以先被带回，再因队首要扩容而马上被驱逐。

- `olchain` 中 D 预取 4,761 页次，4,545 次在确认命中前被驱逐。`retryChain` 中为 4,474/4,638，约 **96.5%**。按同一物理页和缓存键匹配，从预取完成追踪到正式查找、恢复、驱逐或观察结束。未确认不代表期间从未短暂引用。
- 后一组有 4,082 次未确认驱逐对应的预取完成时，已有 CPU 暂存请求在等提升。其中 3,785 次驻留不足 10 ms，中位驻留约 2.02 ms。P 同组是 361/1,175。独立回访组也能观察到，D 为 2,596/2,806，P 为 4,049/6,196。
- C 版种子 2 的极端窗口内，队首 `dd6324…-5` 需要 34 页。从 `e0d3c6…-7` 进入等待到队首获页约 1,225 ms。26 个键共发生 1,030 页次预取，约 7.04 GiB，全部在正式命中前被驱逐，1,023 次因为容量，7 次因为水位。窗口内还生成了 356 个 token，不能将 1,225 ms 都归给预取。

### 单独启用预取预算保护

未修改服务，沿用已授权的开关。在 GPU 0/1 的 C 版、当前构建、重叠调度和拒绝复用开启的条件下，按 0–4 号种子交替先后，每次只改变 `prefetch_guard`。每对回放的冻结请求和计划一致，570/570 条完成，46,290 个 token 和 570 次授权通过事件审计；没有触发抢占。所以这里只测到了**暂存提升与预取竞争**。不能据此判断恢复队列的保护效果。

| 5 轮合计 | 关闭 | 开启 | 解释 |
| --- | ---: | ---: | --- |
| D 预取页次 | 959 | 85 | 5 对均减少 |
| D 未确认命中即驱逐 | 929 | 74 | **−92.03%**，5 对均减少 |
| D 已确认预取页次 | 30 | 11 | 也损失了部分有效预取 |
| D 历史提升总页次 | 2,473 | 1,599 | **−35.34%**，少搬约 5.97 GiB。两组按需提升合计均为 1,514 页次 |
| D 总确认前缀页次 | 2,542 | 2,480 | 开启后略降 |
| 暂存请求数 | 116 | 123 | 时序和落点有变化 |

| 指标 | 关闭时跨轮中位数 | 开启时跨轮中位数 | 逐种子相对变化中位数 | 改善的种子数 |
| --- | ---: | ---: | ---: | ---: |
| 吞吐 token/s | 208.41 | 209.30 | +0.25% | 3/5 |
| TTFT 均值 ms | 698.22 | 680.13 | −2.59% | 4/5 |
| TTFT P99 ms | 2,618.02 | 2,595.06 | −3.89% | 4/5 |
| ITL 均值 ms | 8.23 | 8.19 | −0.08% | 3/5 |
| ITL P99 ms | 16.54 | 16.79 | +3.42% | 2/5 |
| TPOT 均值 ms | 8.50 | 8.46 | −0.61% | 3/5 |
| TPOT P99 ms | 10.29 | 9.91 | −3.93% | 3/5 |

先求每个种子的变化率再取中位数，和两列绝对值直接计算不同。开关关闭时种子 2 也只复现了 125 次未确认驱逐，未复现上面的极端窗口。**保护能稳定减少无效搬运，尚无稳定的端到端提速证据。** ITL P99 最差一对上升 14.35%，维持可关闭的实验选项。

**原始排查记录。** 285 对请求中贪心输出完全相同的有 283 对。种子 0 和 1 均为同一条 `dd6324…-2`，126 个位置中只有前 3 个不同，首 token 在 82 和 220 之间切换，开关方向相反。10 轮的当前请求均为 8,018 输入 token、P 命中 27 页、两个单行批次分别计算 1,024 和 82 token。前两轮对话的输出一致，但最初生成所复用 KV 的批次形状或行偏移有差异。结合该请求的历史数据共 70 次，63 次首 token 为 220、7 次为 82，关闭保护时也出现过 82。按三轮的拼批签名分 36 组，组内没发现不同输出，但许多组只有一个样本。应固定前序拼批，比较有效位置的 KV 内容、首 token 的前两名 logits 和差值，排查数值敏感性与缓存一致性。当时的日志无法区分这两个原因。随后在单卡交换历史第 14 批的形状，成功复现了两种首 token，详见[固定拼批回放](V2_INPUT_AND_RESERVATION.md#贪心输出差异的核查)。

## 4. 显存分配和数据复制

- **物理池和逻辑页数不一致。** [模型初始化](../serve.py#L1183)先给两端各分配 1,024 个可用页，另有空页。之后才在[缓存层](../pd/v2_cache.py#L106)把逻辑上限设为 P 192、D 96。主压力、暂存和回访共 45 轮都使用这一配置。相对逻辑池，P 多保留 5,824 MiB、D 多保留 6,496 MiB，合计 **12.03 GiB**。这些是实验期间未参与分配的容量，未发现逐轮泄漏证据。可在启动前取整套计划的最大额度，并留空页和至少一条最大长度请求的空间。若有无限额轮次仍按原显存预算预留，热重置超界应拒绝。验收看峰值和跨轮稳定性，不预设会提高吞吐。
- **GPU 暂存中间张量。** [stage_in](../pd/v2_workers.py#L385)按 chunk 建立 GPU wire，逐页拷入后再 scatter。[promote](../pd/v2_workers.py#L478)在控制线程循环提交整个请求。主组 368 次提升、4,470 个 chunk，提交时间 P50/P99 为 3.59/7.87 ms，回访为 3.16/8.59 ms。先在独立导入流复用一、两页缓冲，设备访问结束后才能复用，取消时等原事件。应测提交时间、实际 DMA 和占用页到 commit 各阶段。V2.1 最慢请求通常还在等空页，仅加快复制覆盖不了这个阶段。
- **主机张量。** [抢占快照](../pd/v2_workers.py#L566)经 [claim_host](../pd/v2_cache.py#L412)占额度后自行申请页，预热池在需要时还会缩小。共享修复组涉及 120 页、840 MiB 的逻辑写回量。可尝试让快照和暂存共用带所有权的借还接口。保存、恢复、最后一个共享引用和取消都结束后再归还。D 的每批输入和输出也有新的 pinned tensor 请求。PyTorch 会缓存，张量申请次数不等于底层物理分配次数。

## 5. 可重叠的工作、交接和输出

**跨卡传输。** [TensorChannel](../pd/transport.py#L55)已经在独立 FIFO 线程执行，但同一线程按 chunk 先等打包、阻塞发送、再等发送完成，D 端接收也等一次。主组 12,315 块对应 36,945 次显式流同步。新三组采集的 D 端接收线程有 470/26/711 次流同步，累计 221/13/253 ms。若出现队列积压，可用两个有界槽、NCCL Work 和 CUDA 事件跟踪完成，导入流等待收包事件。保持 FIFO、超时清理和最后一次读写前的源页与载荷租约。独立线程等待不等价于模型被卡住。

**恢复期间的提前提交。** [D 主循环](../pd/v2_workers.py#L855)和[重叠提交](../pd/overlap.py#L24)都会阻止有恢复者时继续前瞻。共享修复后，快照完成到开始恢复期间的 877 批均无前瞻，区间外有 8,253/8,313 批前瞻。相同上下文区间、单行 batch 的客户端 ITL 中位数，等待期幸存请求为 8.41 ms，恢复后的另一个请求为 7.11 ms。两段的请求和时刻不同，不能推导出直接收益。C 版的停顿中位数为 768 ms，快照与回迁各约 9 和 8 ms，快照完成至另一请求完成约 738 ms。未到 5 秒保护门槛，10 轮都从 host 恢复，没有 P 重算。

直接去掉 `retracted` 检查可能造成持续在途，导致恢复饥饿。若以后调整策略，应先证明下一步不会终止、不会扩页、没有待释放资源，并保持逐步检查恢复机会。本次没有放宽该限制。交接前主动暂停前瞻的独立对照虽然改善 ITL P99，但恶化 TTFT P99，已[停止采用](V2_OPTIMIZATION.md#交接前暂缓提前提交的对照)。

**请求入口与输出。** 回放用预先生成的 token，不能评估聊天模板和原始文本分词。全局[位置目录](../pd/v2_global.py#L8)在 1P1D 中只作位置提示，不能当可用页租约。[读取线程](../pd/runtime.py#L112)先解包和写 trace，再处理目录更新、派发 token。[HTTP 层](../pd_server.py#L144)逐个检查断连、增量反分词、序列化并交给 SSE。下面是独立 HTTP 插桩的服务内时间，止于生成器 yield 之前，不含网络和客户端读取。每行逐 token 统计，各阶段 P99 对应的样本可以不同。

| 场景 | token 数 | D 发出到读取线程 P99 | 当前消息解包与 trace P99 | 反分词与组包 P99 | D 发出到 SSE 就绪 P50 / P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 主压力 | 4,629 | 5.09 ms | 0.40 ms | 0.13 ms | 1.61 / 6.70 ms |
| 共享 | 1,304 | 1.33 ms | 0.38 ms | 0.11 ms | 1.08 / 1.99 ms |
| 回访 | 5,722 | 8.44 ms | 0.42 ms | 0.14 ms | 1.98 / 9.61 ms |

不能直接用绝对投递时延推算 ITL。将连续两个 token 的投递耗时相减，才得到该段对间隔的影响。按客户端每轮最慢的 1% 间隔向上取整，主压力 46 段均值 22.23 ms，其中 D 发出间隔均值 19.90 ms，投递差均值 +2.35 ms。回访 57 段对应 22.90、20.69、+2.18 ms。首到次 token 各有 33 和 37 段。应先看 D 交接，同时评估按已完成批次一次传回有序输出帧，保留各行原始时间、取消和错误语义，不等下一批。当前消息的写盘时间很短，仍需区分前面消息的排队、进程间传输与线程调度。

## 6. 成熟框架的可迁移做法

对照固定版本的官方源码，vLLM v0.13.0 和 SGLang v0.5.9。这里只比较实现机制，未用相同模型和负载与这些框架跑分。

| 本项目的具体差距 | 参考实现与下一步 |
| --- | --- |
| [P 分页注意力](../paged_attention.py#L181)固定用 16×64。新采集主压力、共享和回访的 P 计算流中，该 kernel 分别占 **36.78%、38.74%、32.95%**，对应 2,078/5,650、262/676、3,077/9,338 ms | [SGLang Triton extend](https://github.com/sgl-project/sglang/blob/bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2/python/sglang/srt/layers/attention/triton_ops/extend_attention.py#L58-L99)会根据硬件和 head 维度选块。对本机先按查询长度和前缀长度扫 32×64、64×64、64×128，保留短请求的小块路径。同步检查掩码、共享前缀边界和数值误差 |
| [Qwen2 投影](../serve.py#L873)分别执行 Q/K/V 和 gate/up。28 层从每层 5 次线性调用合并到 2 次，理论上每个 forward 少 84 次调用 | 参考 [vLLM Qwen2](https://github.com/vllm-project/vllm/blob/72506c98349d6bcd32b4e33eec7b5513453c1502/vllm/model_executor/models/qwen2.py#L80-L201)和 [SGLang Qwen2](https://github.com/sgl-project/sglang/blob/bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2/python/sglang/srt/models/qwen2.py#L68-L179)合并权重，核验 QKV bias、GQA 切分及模型加载峰值。调用数不等于 kernel 节省数 |
| 现有 [D 图输入](../serve.py#L1153)已合并为一次异步上传，但每批仍重建全部行。捕获时按 16K 上限切 32 个分区，即使实际上下文更短 | 参考 [vLLM 常驻 InputBatch](https://github.com/vllm-project/vllm/blob/72506c98349d6bcd32b4e33eec7b5513453c1502/vllm/v1/worker/gpu_model_runner.py#L696-L742)追加块映射，仍可上传活跃行。另按实际最长上下文测试图分桶，评估图数量和占用，掩码分区不能按完整分区估算开销 |
| [缓存事件](../pd/event_batch.py#L6)已经合包，token 和 decode_step 仍逐行发送。主压力计 115,725 和 114,300 条 | [SGLang 输出处理](https://github.com/sgl-project/sglang/blob/bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2/python/sglang/srt/managers/scheduler_output_processor_mixin.py#L1031-L1065)用批量 token 结果。先量每批唤醒次数、读取队列延迟和最慢 ITL，避免只减少日志数量 |
| 历史写入和跨卡交接仍需逐页追踪生命周期，重复提交与完成查询容易相互阻塞 | [SGLang 未完成请求缓存](https://github.com/sgl-project/sglang/blob/bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2/python/sglang/srt/mem_cache/radix_cache.py#L451-L507)处理重复前缀与映射更新。[vLLM NIXL](https://github.com/vllm-project/vllm/blob/72506c98349d6bcd32b4e33eec7b5513453c1502/vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py#L1707-L1744)分离提交与完成轮询。可借用所有权和完成机制，继续使用 NCCL。禁止重定向仍有在途访问的页 |
| 运行请求下一阶段增长的容量风险 | [SGLang 独立 D 端](https://github.com/sgl-project/sglang/blob/bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2/python/sglang/srt/disaggregation/decode.py#L574-L621)估计运行、传输、恢复及单请求完成余量。本项目已有恢复优先和扩页保底。引入更强的增长预留会改变准入，需单独评估吞吐与拒绝率 |

早期未开重叠的 B0 节点级采集另显示，RMSNorm、RoPE 和 KV 写入相关 kernel 合计约 2,774/17,230 ms，占当时 D 模型 kernel 时间的 16.1%。当前三份采集是 graph 级，不能沿用旧比例估计融合收益。先在当前版本做节点级复核，再决定是否投入融合。

## 复核步骤

使用[实验规程](V2_PROTOCOL.md)准备模型、冻结数据、阈值及基础计划。所有实验均从项目根目录启动。先生成各场景计划，预取对照使用正常服务。诊断插桩只在独立临时副本中使用。下例要求 Linux、Git、Nsight Systems 和 4 张卡。也可分时用同一对卡，须同时调整设备和结果标签。

```bash
set -euo pipefail
export PYTHONPATH=. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/v2_plans.py --optimization
python scripts/v2_revisit.py
python scripts/v2_growth.py
mkdir -p artifacts/opt
root="$(mktemp -d "$PWD/artifacts/opt/path-XXXXXX")"
export root
echo "$root"
python scripts/v2_series.py --config artifacts/plans/auditBudget01.json \
  --root "$root/budget" --devices 0,1
python scripts/audit_v2_runs.py "$root/budget"
python scripts/compare_v2_trials.py "$root/budget" --suite 'budget{seed}off' \
  --after-suite 'budget{seed}on' --allow-setting prefetch_guard \
  --output "$root/budget-pairs.json"
python scripts/analyze_v2_prefetch.py "$root/budget" --versions C \
  --output "$root/budget-prefetch.json"
python - <<'PY'
import json, os
from pathlib import Path
for tag, base, variant, seed in [
    ("main", "olchain01", "B", 2), ("shared", "relock01", "C", 0),
    ("revisit", "olreturn23", "D", 4)]:
    config = json.loads(Path(f"artifacts/plans/{base}.json").read_text())
    config["suites"] = config["suites"][:1]
    config["suites"][0].update(variants=[variant], seeds=[seed])
    for group, port in [("cuda", 19423), ("http", 19401)]:
        config["url"] = f"http://127.0.0.1:{port}"
        Path(os.environ["root"], f"{tag}-{group}.json").write_text(json.dumps(config))
PY
```

下面两个子目录使用当前提交的已跟踪代码。只链接模型、冻结数据和计划。共享前缀计划可能引用 `artifacts/opt/diag`，需要保留生成的 roots 文件。使用已激活的虚拟环境，输出保存在外部的 `$root` 下。

```bash
for mode in cuda http; do
    work="$root/src-$mode"
    mkdir "$work"
    git archive HEAD -- '*.py' pd scripts | tar -x -C "$work"
    ln -s "$PWD/models" "$work/models"
    mkdir -p "$work/artifacts/opt"
    for d in frozen lab plans opt/diag; do
        ln -s "$PWD/artifacts/$d" "$work/artifacts/$d"
    done
    (
      cd "$work"
      if [ "$mode" = cuda ]; then
          patch -p1 < scripts/v2_overlap.patch
      else
          patch -p1 < scripts/v2_http_timing.patch
      fi
      for tag in main shared revisit; do
          out="$root/$tag-$mode"
          if [ "$mode" = cuda ]; then
              nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
                --cuda-graph-trace=graph --capture-range=cudaProfilerApi \
                --capture-range-end=stop --export=sqlite -o "$out" \
                python scripts/v2_series.py --config "$out.json" --root "$out" --devices 2,3
              python scripts/analyze_v2_path.py --sqlite "$out.sqlite" > "$out-stats.json"
          else
              TS_ROWS="$out-rows.json" python scripts/v2_series.py \
                --config "$out.json" --root "$out" --devices 0,1
              events=("$out"/*/*/*/attempt_001/events.jsonl)
              test "${#events[@]}" -eq 1
              python scripts/analyze_v2_path.py --http "$out-rows.json" "${events[0]}" > "$out-stats.json"
          fi
          python scripts/audit_v2_runs.py "$out"
      done
    )
done
```

[诊断工具](../scripts/analyze_v2_path.py)读取单轮数据库，按 P 的进程和 attention 所在流选出 GPU 活动，再以进程和 correlation ID 关联提交线程。流同步汇总含等待前序工作的时间。表中首项、后五项与索引的细分需在时间线上按 H2D 调用组核对。实测 CUDA 副本仅在 D 重置和退出处启停采集，以上已有补丁还带时钟标记。HTTP 插桩逐 token 与相同回放目录的 `events.jsonl` 校验，并使用旁边的 `results.jsonl` 对齐最慢间隔。采集含 trace 写入和诊断开销，不作为无插桩性能成绩。
