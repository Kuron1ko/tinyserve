# 长短输入混合负载下的 PD 调度实验记录

本文件按轮次记录目的、实现、对照、复现方法和实测结果。默认部署为同机两卡 1P1D，客户端直连 P。在同一架构内比较调度可以控制 KV 交接路径、decode 批处理和路由带来的差异。

**当前决策（2026-12-02）**　双 4090 上，短输出 XSum 的 1P1D 使用跨层整页 KV 搬运和 D 的纯 decode CUDA Graph。以总体 TTFT 和长输入尾延迟为主时，选择 `fifo`；短输入交互优先时，选择已有长短轮转 `mixed`（服务默认值，评测名 `current`）。30 req/s 主负载下，长短轮转将短输入 TTFT P99 从 354 降至 255 ms，长输入从 355 升至 694 ms。这种取舍在 120 篇独立文章上也出现。带校准模型的调度保留为消融选项。第 4 轮记录了双副本、交接正确性、图重放、绕过代理和新文章检查，文末给出复现命令。

## 负载与度量

- 模型为 Qwen2.5-1.5B。XSum 固定回放 300 条，输出到参考摘要的 token 长度，忽略 EOS。输入不超过 512 token 归短组。240 条短输入平均 378 token，60 条长输入平均 2,559 token。长组占输入 token 的 62.9%。这是一份人为分层的摘要负载。
- 对同一 seed 使用同样的样本、次序、输出长度和计划到达时刻。seed 改变泊松到达间隔。每次重启 P、D 并用独立 prompt 预热，以清空上次的请求缓存。基准结果保留客户端实际发出请求的偏差与失败情况。
- 记录成功数、按输入长度分组的 TTFT P99、总体 TTFT P99 和成功请求所有相邻输出 token 间隔的 P99 ITL。每个 seed 单独算分位数，再报告各 seed 指标的中位数。每个 seed 只有 60 个长请求，长组 P99 对最慢的一两条敏感。
- 单独的诊断轮记录入队、每次 forward 和 KV 交接时间。比较排队和执行时使用诊断轮，正式端到端数字来自关闭诊断的轮次。

## 已有发现

30 req/s 时，同时把 P 的每轮 token 预算和单个长请求每轮上限从 1024 放宽到 1536，短输入 TTFT P99 从 371 增至 687 ms，长输入从 880 降到 779 ms。这个对照同时改变了两项参数，不能单独解释其中一项的贡献。[预算实验](../artifacts/experiments/triton_xsum/pd_budget1536_r30_4dz46zgv/comparison.json)

在固定 1024 预算的独立实验中，把 P 的发送完成队列容量从 2 改为 16，短、长输入 TTFT P99 分别从 352 降到 292 ms、从 786 降到 762 ms。本轮各策略统一用容量 16。[KV 交接实验](../artifacts/experiments/triton_xsum/pd_senddone_r30_bo2cqic3/comparison.json)

## 第 1 轮 · 固定 PD 架构，改变 prefill 调度

问题是长请求与短请求同时可运行时，怎样减少短请求等首 token 的时间，同时让长请求稳定推进。采用同一份代码、模型和 KV 传输参数比较三种策略。检验新策略时同时看分组延迟方向、逐 seed 的一致性和 ITL，再决定是否值得替换现有策略。

固定双 RTX 4090、GPU 0 做 P、GPU 1 做 D、NCCL、Triton、KV 页 256 token、传输分块 512 token、每步预算 1024 token、单长请求计算上限 1024 token、长队列最多活跃 4 个、max-num-seqs 32、准入时预留 KV。首先在 30 req/s 测量。

| 策略 | 每一步如何选择 prefill |
|---|---|
| `fifo` | 按 P 准入次序服务。队首本步尚有剩余时保留队首，直到其最后一段已选入本步，后续请求才能拼入。分配失败时保留原次序。 |
| `mixed`（评测名 `current`） | 短队 FCFS，活跃长队轮转，长短交替，未用预算交给另一队。长请求剩余不超过 512 token 时进入短队尾。 |
| `adaptive` | 沿用 `mixed` 的选取次序。在一步开始时，如果短队与活跃长队同时非空，把这一步每个长切片上限从 1024 收至 512；短队包含已进入收尾阶段的长输入。仅一个请求时仍可用满 1024。 |

例如轮到长队、队中同时等着一个 512 token 的短请求时，原策略可以让长请求独占 1024；新策略可以在同一步拼入长请求的 512 token 和完整短请求。若没有短请求在等，则保持原计算粒度。策略只用服务端此刻可见的队列状态，不需要预测输出长度或预知下一次到达。

P 端提供四个累积计数，记录有队列竞争且提交了 forward 的次数、实际缩短长切片提议的 forward 次数、缩短的切片数和相对于原提议暂缓的 token 数。最后一项不是省下的总计算量。正式跑前后各保存一次空闲状态的 P/D 指标，原始计数可在 `after_metrics.json` 的 `workers.P` 审核。

### 复现

在已经备好模型、XSum 文件和环境的项目根目录执行。脚本自行启动并关闭 P、D。每个 seed 从不同策略开始，三轮分别为 current→fifo→adaptive、fifo→adaptive→current、adaptive→current→fifo。

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
python scripts/bench_prefill_policies.py --rate 30 --requests 300 --seeds 0 1 2
python scripts/bench_prefill_policies.py --diagnostic --rate 30 --requests 300 --seeds 1
```

各运行自动使用新目录，记录代码 SHA-256、设备、Python 包版本、各进程启动参数和每个请求的到达与 token 接收时间。每个 seed 的所有策略核对同一份到达计划哈希。诊断轮使用单独进程和目录，P 记录每个 forward，D 按步采样，不开启内核 profiler。

### 与已有研究的关系

PLA-Serve 已研究在同一个 P 实例上按输入长度分队组批，QoServe 已研究结合剩余 prefill 工作量、截止时间与动态分块。这个项目检验的是双 RTX 4090 上一个更窄的设计选择，即能否依据同一步的队列竞争临时收紧计算切片，并在保持 512-token KV 传输和 D 策略固定时观察首 token 延迟如何转移。这里不主张长度分组或动态分块本身是新算法。[PLA-Serve，MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/bbb7506579431a85861a05fff048d3e1-Abstract-Conference.html) · [QoServe，ASPLOS 2026](https://www.microsoft.com/en-us/research/wp-content/uploads/2025/10/QoServe_CC_final_v2.pdf)

### 第一轮正式结果

2026-12-02，种子 0、1、2，各策略每个种子 300 条请求，均成功收到全部目标 token，结束后各卡恢复 1024 个可分配 KV 页。表中单位为 ms。[正式结果和逐种子数值](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/formal/comparison.json)

| 策略 | 短 TTFT P99 | 长 TTFT P99 | 总体 TTFT P99 | 总体 ITL P99 |
|---|---:|---:|---:|---:|
| 现有长短轮转 | 305.9 | 816.9 | 646.0 | 73.1 |
| FIFO | 400.6 | 417.9 | 401.6 | 84.6 |
| 遇竞争缩长块 | 299.5 | 852.7 | 805.8 | 73.3 |

FIFO 在三个种子下的长请求和总体 TTFT P99 都优于现有长短轮转，短 TTFT P99 有两个种子更慢。竞争时缩块的策略实际缩短了 97、80、134 个长切片，短请求相对原策略在两个种子更快，一个更慢。种子 2 的 ITL P99 达到 139.1 ms。保留它作实验选项。

用种子 1 单独采集服务端事件，每组 300 条都与客户端匹配，TTFT 分段全部通过一致性校验。长输入的平均 prefill forward 次数分别为长短轮转 4.27、FIFO 3.33、遇竞争缩长块 4.90；长输入各个 forward 之间的累计间隔均值分别为 85.1、1.9、125.7 ms。FIFO 下它们等到第一次 forward 更久（平均 47.0 ms，长短轮转为 21.8 ms），但启动后更集中地完成计算。这给出了第二轮优先保护队首长请求进度的依据。[诊断对照](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/diagnostic/comparison.json)

对同一轮 adaptive 诊断按实际 P 切片重建。295 个 forward 中触发缩片 125 次。18 次在选择结束后仍留有足够 token 预算容纳原来的长片；另 107 次中，有 97 次在受限长片后实际拼入原始短输入，10 次后续切片仅属于原始长输入。批形状确实改变了，但整体延迟没有同步改善。可用 `python scripts/analyze_adaptive_batches.py <诊断目录>/seed1/adaptive` 重算。

## 第 2 轮 · 利用长请求最后一个分块的余量

比较严格 FIFO 与候选策略 `fifo_slack`。每步开始时，如果队首长请求还需要多轮、短请求在后面排队，先试算：把队首本步计算量按整页缩短，能否拼入最早的一个原始短输入，又保持长请求在理想满预算下所需的剩余 forward 数？两个条件都满足才允许这个短输入提前。每步最多提前一个短请求，长请求留在队首。

例如每轮预算 1024、页长 256。队首剩 2500 token，后面有一条 400 token 的短输入。先算长 512 和短 400，长请求余下 1988，仍能在两轮满预算内完成。若队首恰剩 2048，先算长 512 就会把它的总轮数从两轮增到三轮，这时按原 FIFO 执行。该条件控制名义轮数；真实 forward 时长、KV 分配和先前排队都会影响端到端结果。

本轮用到达种子 3、4、5，XSum 仍为同样 300 条，每组正式 900 条。在同一个新代码快照里重测 FIFO。单独用种子 4 做机制诊断。另在种子 3、4、5 对比固定 512 长上限与第一轮的竞争缩块，作为独立消融。固定 512 的单请求仍可使用 1024 全预算。这些种子检验新的到达间隔，样本仍为原先的文章。

```bash
python scripts/bench_prefill_policies.py --policies fixed512 adaptive --rate 30 --seeds 3 4 5
python scripts/bench_prefill_policies.py --policies fifo fifo_slack --rate 30 --seeds 3 4 5
python scripts/bench_prefill_policies.py --policies fifo fifo_slack --diagnostic --rate 30 --seeds 4
```

### 固定 512 的消融

| 策略，种子 3、4、5 | 短 TTFT P99 | 长 TTFT P99 | 总体 TTFT P99 | 总体 ITL P99 |
|---|---:|---:|---:|---:|
| 固定 512 | 275.0 | 908.4 | 645.3 | 67.2 |
| 遇竞争缩长块 | 309.1 | 796.5 | 692.7 | 74.4 |

每组 900 条均收到全部目标 token。逐种子看，adaptive 的长请求 P99 仅在种子 4 优于固定 512，两者跨种子中位数的排序不能代表每个种子的配对胜率。种子 3 的固定 512 组客户端发出请求的 P99 滞后达 52.0 ms，对照组为 5.6 ms，该种子的实际到达节奏有额外偏差。没有观察到稳定的四项优势。[消融结果](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/holdout/comparison.json)

### FIFO 允许短请求提前的结果

在 30 req/s 以外，另用相同三个到达种子在 20 req/s 实测。每行 900 条请求，均收齐参考长度的输出，结束后 P、D 的 KV 页全部可分配。下表均为 ms。[20 req/s](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/rate20/comparison.json) · [30 req/s](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/slack/comparison.json)

| 到达率 | 策略 | 短 TTFT P99 | 长 TTFT P99 | 总体 TTFT P99 | 总体 ITL P99 |
|---:|---|---:|---:|---:|---:|
| 20 | FIFO | 260.9 | 328.8 | 288.2 | 59.9 |
| 20 | FIFO + 条件拼批 | 245.4 | 365.0 | 284.2 | 63.9 |
| 30 | FIFO | 404.3 | 416.2 | 407.8 | 74.8 |
| 30 | FIFO + 条件拼批 | 489.4 | 586.2 | 530.5 | 72.9 |

20 req/s 下，短请求 TTFT P99 在三个种子上分别减少 15.5、10.1、45.9 ms。三个种子的短请求提前次数为 24、23、25。长请求有两个种子变慢，ITL 也有两个种子变慢。在这个负载下能观测到保护短请求的效果，同时存在代价。

30 req/s 下，三轮分别触发 31、28、31 次。短请求 TTFT P99 在种子 4 和 5 比 FIFO 少 18.6 和 40.9 ms，种子 3 多 85.1 ms。长请求在三个种子的 P99 均更高。种子 3 的 FIFO 客户端发出请求 P99 滞后为 158 ms，对照组为 6.2 ms；原始轮次全部保留。为检验这个异常，另用同一到达种子、颠倒两种策略的启动顺序复跑，不把复跑数值替换进主表。

独立的种子 4 诊断中，实际有 27 条短输入提前，总计 10,629 token。短组从 P 准入到首次 prefill 的平均等待从 65.6 降到 53.9 ms。长组实际平均 forward 数从 3.28 到 3.32。规则保护的是被旁路的队首在当时的理论剩余轮数；全组实测还受到入队时刻、同批请求和页对齐影响。[诊断数据](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/slack_diag/comparison.json)

```bash
python scripts/bench_prefill_policies.py --policies fifo fifo_slack --rate 20 --seeds 3 4 5
python scripts/bench_prefill_policies.py --policies fifo_slack fifo --rate 30 --seeds 3
```

颠倒顺序复跑种子 3 后，FIFO 与条件拼批的短 TTFT P99 分别为 455.7 和 496.7 ms，长 TTFT P99 为 490.1 和 582.2 ms，方向与原始种子 3 一致。客户端发送 P99 滞后分别仍有 139.5 和 56.2 ms。本组可作为顺序敏感性检查，但不能作为独立的新种子；在这个突发到达序列上，客户端也参与塑造了实际负载。[顺序复跑](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/r30_repeat/comparison.json)

## 输出正确性与复现位置

性能回放逐条检查输出长度。另选不同首 KV 页的 4 条约 2,500-token 长输入和 12 条短输入，分别冷启动 FIFO 和条件拼批服务，以相同次序并发请求，每条强制贪心生成 8 个 token。新策略两次各触发 4 次，均拼入 1,391 个短输入 token。首次两组 14/16 条的 8 个 token 完全相同，复跑时为 15/16。FIFO 自身两次 16/16 一致，条件拼批自身两次 15/16 一致。对独立的 HF eager BF16 单请求参考，首次 FIFO 和条件拼批分别有 6/16、5/16 条完全一致。这限制了能对逐 token 一致性作出的结论。[首次检查](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/token_smoke/comparison.json) · [复跑及独立参考](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/token_repeat/comparison.json)

对首次不一致的请求，以双方共同生成的前缀固定输入，使用同一 checkpoint 和 HF eager 重算下一 token 的词表分数。索引 2 的第 4 个 token，FP32 中 FIFO 候选 2692 比条件拼批候选 702 高 0.1835；HF BF16 分别排第 1 和第 3。索引 5 的第 2 个 token，FP32 中 7855 比 5450 高 0.0678，HF BF16 中两者均为 21.75，并列第 1。首轮两条分歧均发生在 decode。[固定前缀及完整分数](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/divergent_logits.json)

用远端同一张 4090 直接调用引擎，固定权重、prompt、共同输出前缀和 prefill KV，仅改变最后一步的 decode 批大小。对索引 2，batch=1 时选 2692，batch=6 时两个候选分数同为 22.25，选 702；无跨卡通信也能复现这对不同输出。对索引 5，远端测试的批形状都选了 7855，服务实跑出现 5450 的具体原因仍未确定。相同权重的 4090 Laptop 在 batch=2 时复现了 5450，只能作为数值敏感性的旁证。另在远端保持批形状不变、替换同批长请求的输入，12/12 个短请求的全词表 logits 及所有层的有效 KV 都逐位相同。这是针对跨请求干扰的检查。[远端单卡实验](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/remote_batch_numerics.json) · [Laptop 独立复核](../artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/local_batch_numerics.json)

远端实验根目录为 `/root/tinyserve/artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10`。其中 `slack-code` 是带条件拼批的完整源码快照，沿用远端原有虚拟环境、模型和 XSum。远端主工程中的旧服务文件未被本次运行覆盖。在相同机器开新轮次可用下列命令，结果会写入新目录。

```bash
RUN=/root/tinyserve/artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10
cd "$RUN/slack-code"
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
python scripts/bench_prefill_policies.py --policies fifo fifo_slack --rate 20 --seeds 3 4 5
```

本地原始数据位于 `artifacts/experiments/triton_xsum/pd_mixed_policy_CIAk2i10/`。各子目录的 `commands.json` 保存启动命令，`results.jsonl` 保存逐请求计时，诊断目录额外保留 `P.steps.jsonl`、`D.steps.jsonl` 与 `ttft_breakdown.json`。远端最终源码通过 65 项 PD 回归测试，包含 FIFO、公平轮转、KV 预留失败后的进度与随机长短请求无重复/漏算检查。

本轮共验证 8,700 个正式压测请求和 1,500 个独立诊断请求，另做了上面的输出比对。性能数值适用于这两张卡、这份短输出 XSum 回放和这些到达序列。下一轮最值得检验的是在决定让短请求提前时，引入实测的整批 prefill 耗时估计，观察能否在限制长请求墙钟耗时的同时保留 20 req/s 下的短尾收益；继续保留独立的逐 token 检查。

## 第 3 轮 · 预测 prefill 完成时间和减少 KV 搬运开销

每个策略仍使用独立启动的 1P1D。本轮分开检验两个因素。P 端的排队次序可以改变短、长请求之间的等待分配。P→D 交接则可能让两类请求同时少付一笔开销。

**预填充耗时门控。** 对第一次允许短请求提前的候选，分别构造 FIFO 和拼批后直至队首长请求完成所需的 forward。每一步只用调度前可知的前缀长度、输入 token 数和是否完成 prompt。历史 P 的已运行步按批内请求数、需做词表投影的请求数分组，并用输入 token 数和因果 attention 的计算量估计整步墙钟耗时。未被标定数据覆盖的形状回退 FIFO。严格模式 `fifo_cost` 只在预测队首完成时间无额外损失时放行，额外容忍值预先固定为 0 ms。训练和验证按完整运行拆分，避免相邻步泄漏；计时含 runner 内的 CPU 提交和必要同步。估的是运行时间，排队、KV 传输和客户端耗时另行观测。

**跨层整页搬运。** 旧路径为每一层分别取页，再把结果堆成发送缓冲，接收端再按层写回。新路径在进程启动时为现有缓存建立一份层地址表，每个消息用一次 GPU kernel 直接读取或写入所有层的目标物理页。线上保持原页号映射、全页 KV、有效长度和 NCCL wire 顺序。用 1、2、4、8 个打乱的页号分别比对两个实现的整块 payload 和写回后的完整目标池，再以不变的 FIFO 测实际服务。

30/20 req/s 的第一批对照使用新的到达种子 7、8、9；仍为同一批 XSum 文章。饱和时的客户端发出延迟和失败请求一起报告。跨层批量搬运和按上下文划分 decode 工作都已有相关工作；本项目的实验贡献是把实现接到同一条双 4090 的 chunk 交接路径，测出实际收益在哪些负载出现，并与调度变化和架构选择区分。[LMCache](https://arxiv.org/abs/2510.09665) · [Flash-Decoding](https://pytorch.org/blog/flash-decoding/)

### 先检验耗时预测能否用于改队列

校准使用种子 0、1 的 6 份历史诊断，验证使用种子 2、4 的 4 份独立运行。30 req/s 的 FIFO 和条件拼批留出运行中，单步平均绝对误差分别为 2.52、2.05 ms，约 98% 的步骤有模型覆盖。预测队首连续多步的累计误差增至 7.38 和 4.05 ms。20 req/s 的留出运行单步误差为 6.36 ms。同一到达种子、同一请求索引在两次实际运行中预测变化方向的测试仅有 16/24 符合观测，实际队列及同批请求也可能不同。[校准和留出记录](../artifacts/calibration/xsum_pd_prefill_1024/evaluation.json)

在新种子 7、8、9 上，严格门控面对 20 req/s 的 136 次候选和 30 req/s 的 144 次候选，实际旁路均为零。其中 249 次预计会让队首变慢，31 次超出校准范围。因此该配置与 FIFO 的延迟差异不能解释成调度收益。无耗时门控的 `fifo_slack` 分别实际旁路 77、87 次。20 req/s 原先三个种子上的短组优势未能在新种子中保持，短组 TTFT P99 中位数为 FIFO 269.3 ms、条件拼批 303.9 ms。20 req/s 的 FIFO 有 1/900 条请求在 7.3 ms 后返回失败，未收到 token，旧客户端保存的错误字符串为空。该请求计入失败数；新客户端保留空异常对应的类型名。[24 轮逐请求审计](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/cost_io_audit.json)

### 跨层搬运的独立消融

两个 GPU 进程分别作为 NCCL 发送端、接收端。对 1、2、4 页作原实现和 Triton 实现的 4 种收发组合，每页覆盖全部 65,536 种 BF16 位型。12 组的线上载荷错误、目标页位差和未选页哨兵错误均为零。这项检查覆盖跨卡搬运；模型数值变化另用固定排程比对。[跨卡逐位结果](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/kv_transport_bitwise.json)

| 单次消息 | 每层打包 → 跨层打包，ms | 每层写回 → 跨层写回，ms |
|---|---:|---:|
| 1 页，7 MiB | 0.530 → 0.095 | 0.351 → 0.089 |
| 2 页，14 MiB | 0.536 → 0.097 | 0.353 → 0.091 |
| 4 页，28 MiB | 0.530 → 0.128 | 0.350 → 0.131 |
| 8 页，56 MiB | 0.536 → 0.193 | 0.354 → 0.198 |

每个形状做 40 对、随机交换新旧执行次序，表为墙钟中位数。固定 FIFO、关闭 decode graph，在 30 req/s 的 3 个种子上单独替换搬运实现，6 轮 1,800 条请求全部完成。总体 TTFT P99 分别从 412.4、420.9、411.1 降至 369.8、399.6、361.4 ms；三个种子的短组、长组 P99 也分别都下降。总体 ITL P99 跨种子中位数从 90.9 降至 84.6 ms，其中种子 7 从 107.5 升至 122.3 ms。[微基准](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/copy_micro.json) · [端到端逐种子结果](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/cost_io_audit.json)

## 第 4 轮 · 解码执行与双副本公平对照

**以请求等待量决定能否提前。** `fifo_wait_cost` 比较同一个候选的两种排程。设 FIFO 队首预计在 A ms 后完成，条件拼批后在 B ms 后完成，候选短请求本步需要 C ms。短请求可提前的估计量取 max(0, A−C)。将队首额外耗时 max(0, B−A) 乘以其他已准入且未完成 prefill 的请求数，作为请求等待代价。收益严格大于代价才允许短请求提前，另外保留页对齐、不增加长队首理论剩余步数、形状在校准范围内的条件。决策仅用当前队列信息。这是估算等待量的启发式，未承诺单请求 TTFT 上界。

**统一 decode 后端。** 新轮次 P 保持 eager，D 的纯 decode 步启用 CUDA Graph。双副本同样为每张卡开启纯 decode 图。prefill 和混合步走 eager，包括只剩最后一个 prefill token 的请求。两组都用原 Triton batched paged attention、BF16、相同模型与每卡 32 个序列上限。PD 直连，双副本保留按可分配 KV 页选卡的路由器。正式对照在 20、30 req/s 下使用新的到达种子 10、11、12，每个种子轮换组别启动顺序，300 条请求一轮。另在 30 req/s 的相同三个种子单独对比 FIFO 的 eager 和 graph，并把按上下文拆分的 attention 单独放到 eager 组消融。

### 主实验结果

表内均为逐 seed P99 的中位数，单位 ms。24 轮正式架构与策略对照，加上 6 轮独立 eager 消融，共 9,000/9,000 个请求收齐目标 token；各轮结束后 KV 页均回收。表中“成本”指请求等待量门控，“旁路”指只检查能否保持页对齐和理论步数的 `fifo_slack`。[主实验审计](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/main_audit.json)

| req/s | 组别 | 短 TTFT P99 | 长 TTFT P99 | 总体 TTFT P99 | 总体 ITL P99 |
|---:|---|---:|---:|---:|---:|
| 20 | 1P1D FIFO | 246.0 | 265.0 | 251.7 | 24.0 |
| 20 | 1P1D 等待成本 | 255.2 | 286.9 | 266.7 | 25.2 |
| 20 | 1P1D 旁路 | 258.9 | 289.5 | 264.9 | 24.6 |
| 20 | 双副本最多空闲 KV | 496.5 | 553.1 | 524.1 | 41.6 |
| 30 | 1P1D FIFO | 353.8 | 354.6 | 358.1 | 33.2 |
| 30 | 1P1D 等待成本 | 505.3 | 464.7 | 502.2 | 30.6 |
| 30 | 1P1D 旁路 | 370.9 | 366.4 | 371.1 | 40.9 |
| 30 | 双副本最多空闲 KV | 610.7 | 622.9 | 614.1 | 52.1 |

![短、长、总体 TTFT P99 及 ITL P99 的逐种子对比](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/main_p99.png)

等待成本规则真正触发了。20 req/s 76 次候选、59 次实际旁路，剩下 17 次形状超出标定。30 req/s 100 次候选、83 次实际旁路，16 次超出标定，只有 1 次因为预计代价过大而退回。它在真实队列里很少通过“队列很长、额外等待太贵”这项条件筛掉候选；从覆盖内放行的次数和分组结果看，这项改动尚未改善总体 TTFT。使用严格零损失模式又会完全禁止旁路。当前可复现的高性能配置采用普通 FIFO。

**图重放与分段 attention 分开测量。** 同一 FIFO、跨层搬运，在 30 req/s 将 D 从 eager 切到 graph，总体 TTFT P99 从 424.4 降至 358.1 ms，ITL P99 从 76.6 降至 33.2 ms。维持 eager、在 decode 上按 256-token 上下文分区并以 FP32 合并，短上下文回退原 kernel，得到 TTFT 363.7 ms、ITL 86.3 ms。混合上下文的单层 attention 微基准 B=4/8/16 的 GPU 图内耗时比为 4.20/3.86/2.84 倍，而 eager 墙钟比为 1.00/1.07/1.18 倍。端到端 ITL 未随单层 GPU 耗时同步下降，主实验保持原 Triton 内核。[kernel 微基准](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/attention_micro.json)

**正确性。** 在远端真实 Qwen 基础模型、相同输入和每步固定 KV 上，使用 4、3、2、1、3 行五种动态批次。CUDA Graph 与同一补齐形状的 eager 比较，13/13 个真实请求行的全词表 BF16 logits 逐位相同。与未补齐的 eager 比较时，13/13 个贪心 token 相同，12/13 行 logits 逐位相同，余下一行最大绝对误差为 0.15625。覆盖的是这些固定前缀上的下一步，实际调度改变同批请求时仍有第 2 轮记录的数值敏感性。[真实 checkpoint 检查](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/graph_logits.json)

**请求级达标率。** 为避免单个总体 P99 掩盖体验差异，再按请求检查首 token 和生成全程最大相邻 token 间隔，失败计未达标。预先给定短 TTFT 200/300 ms、长 TTFT 350/500 ms、最大间隔 50/100 ms 的 8 种组合。以严格的 200/350/50 ms 为例，20 req/s 时 FIFO PD 和在线双副本的全请求达标率中位数为 96.3%、79.0%；30 req/s 时为 80.0%、57.3%。较宽松的 300/500/100 ms 对应 100%、92.7% 和 97.3%、88.0%。这些是指定业务阈值下的请求比例；主表的 ITL P99 则是成功请求的全部相邻间隔汇总后的分位数。[完整阈值网格](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/main_slo_grid.json)

### 混合输入为什么值得单独研究

短请求追求尽快第一次运行，长请求需要后续 chunk 连续推进。相同的“短请求提前”决策会改变每轮步长、长请求的轮间等待和 KV 交接次序。项目能指出哪一段延迟由谁承担，再决定是改排队还是改搬运。PLA-Serve 在多轮负载上研究长度分队、短批等待窗口与 CUDA Graph；Libra 在统一 GPU 实例上按 token 边界拆分请求并做两级调度。本项目保留固定 1P1D，以逐请求配对、两种实际服务架构、可核验的旁路计数及独立交接消融，定位双 4090 上的适用区间。两项论文的硬件、模型和请求分布与本文不同。[PLA-Serve，MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/bbb7506579431a85861a05fff048d3e1-Abstract-Conference.html) · [Libra，NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/ruan-libra)

检查历史 FIFO 诊断还排除了一个优先级改动方向。30 req/s、发送完成队列容量 16 的两次运行，各 240 个短输入，其中 16、14 个在交接末块排队时，前方存在其他长请求尚未发出的非末 KV 块；这些长请求当时均已完成 prefill。把“长请求仍在 prefill”作为允许跨请求调整 KV 发送次序的条件，在这两轮没有命中。另一轮 `fifo_slack` 则有 23/240 命中，说明 P 的排程会改变发送端调度的机会。已有数据不足以把整个传输排队时间视作可消除的首 token 延迟。[历史交接分析](../artifacts/diagnostics/xsum_handoff_priority_v1.json)

**原来的长短双队列有可测的价值。** 在 30 req/s、相同后端与到达种子下补跑原版短队优先交替、长队轮转策略（评测名 `current`），900/900 条完成。短 TTFT P99 在三个种子上都低于 FIFO，中位数从 353.8 降到 254.5 ms，改善 28.1%；长 TTFT P99 从 354.6 升到 693.7 ms。总体 TTFT P99 从 358.1 升到 556.0 ms，ITL P99 从 33.2 降到 28.9 ms。按 200/350/50 ms 的请求级条件，短组达标率从 75.4% 升至 87.1%，长组从 91.7% 降到 66.7%。80% 请求为短输入，全体达标率仍从 80.0% 升到 82.0%。需要保护长输入时选择 FIFO；业务重点是短输入交互时，保留长短轮转有直接的实测依据。补跑组启动时间晚于主矩阵，用相同文章、到达计划和服务端源码配对。[分组与配对结果](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/mixed_scheduler_audit.json) · [分组达标率](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/mixed_scheduler_slo.json)

**D 卡的图实际用了多少。** 单独用 30 req/s、种子 11 在预热后启动正式计数。PD 的 P 执行 295 个纯 prefill 步，D 的 1,105 个 decode 步全部重放图，覆盖 8,110 个 decode 请求行。双副本合计 869 个纯 decode 步全部重放图，另有 311 个混合步与 4 个纯 prefill 步；1,999/8,110 个 decode 行（24.6%）和 prefill 同步执行，走 eager。两组均计算 244,328 个 prefill token。这提供了阶段隔离与 ITL 表现关联的执行证据，无法单独解释所有架构差异。[PD 批构成](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/composition/delivery_r30_s11_fifo/seed11/fifo/results.batch_composition.json) · [双副本批构成](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/composition/delivery_r30_s11_replicas/seed11/most_free_kv/results.batch_composition.json)

### 换一批没有参与调度开发的文章

沿用同一 XSum revision、tokenizer、长度分层和参考输出长度回放，剔除原 300 条的 source ID 和 token 序列。两份候选分片共 84 条长输入满足原条件，原数据已用 60 条。留出集使用其余全部 24 条，加上未使用过的 96 条短输入；输入文本、token 序列和 ID 的交集分别核为零。输入范围 258–6,507 token，平均输入 871.8、输出 28.1。它检验同一任务的新文章，仍局限于 XSum 和短输出。30 req/s、到达种子 13、14、15，无需重新拟合参数。[留出集元数据](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/independent.meta.json)

在 FIFO 与等待成本、在线双副本三组中，每种部署每个种子均有 120/120 条完成。总体 TTFT / ITL P99 中位数分别为 FIFO 470.2 / 39.1 ms、等待成本 475.1 / 32.2 ms、双副本 539.8 / 63.4 ms。FIFO 的两个指标三个种子均优于在线双副本，其总体 TTFT 的相对差距比原 300 篇实验更小。等待成本模式共 40 次候选、实际旁路 28 次。长组每次只有 24 条，P99 很接近个别最慢文章。[留出集逐请求审计](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/holdout_audit.json) · [留出集 SLO](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/holdout_slo_grid.json)

再补跑长短轮转，同一批新文章三轮 360/360 成功。对比 FIFO，短 TTFT P99 从 445.6 降到 263.6 ms，长 TTFT P99 从 479.8 升到 1,088.7 ms，总体 TTFT P99 从 470.2 升到 781.3 ms，ITL P99 从 39.1 降到 29.3 ms。这组回放支持把短、长体验分别设为调度目标。按 80/20 混在一起只报一个延迟，无法描述长输入承担的代价。

### 双副本绕过代理以后

固定在线最多空闲 KV 路由已完成的逐条分卡结果，对应 20/30 req/s、三个相同到达种子、共 1,800 条。再次冷启动和独立预热相同两个副本，从客户端按原定时刻直发给先前被选中的卡。逐条核验文章、输入长度、输出目标、计划到达与 backend index，另外核对 21 个服务端文件内容相同。此对照依赖先前在线选卡记录，只用于估算去掉在线查询与 HTTP 转发后，端到端结论会变化多少。连接复用、实际到达服务端的时刻和后续批次也随之改变。[分配校验与配对结果](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/route_audit.json)

| req/s | 在线双副本 TTFT / ITL P99 | 同分配直连双副本 TTFT / ITL P99 | 直连 FIFO 1P1D TTFT / ITL P99 |
|---:|---:|---:|---:|
| 20 | 524.1 / 41.6 ms | 370.5 / 40.0 ms | 251.7 / 24.0 ms |
| 30 | 614.1 / 52.1 ms | 391.5 / 48.0 ms | 358.1 / 33.2 ms |

在 30 req/s，把在线双副本换成同分配直连，PD 总体 TTFT P99 的相对优势从 41.7% 缩小到 8.5%。其中种子 10 的 PD 为约 408 ms，直连双副本约 392 ms，另外两个种子 PD 更快；ITL P99 三个种子均是 PD 更低。可以将在线对照用于描述这套服务的部署效果，将固定分卡对照用于约束对架构收益的解释。

### 复现本版

远端可运行版本位于 `/root/tinyserve/releases/pd-mixed-xsum-g6cFvD6g`，逐请求原始结果和各轮冻结的源代码位于 `/root/tinyserve/artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g`。运行器自行启动并关闭服务。只测 PD 时，下面第一条评测命令启动相同的 1P1D；第二条用同一份冻结输入启动在线双副本与三种 PD 调度，额外的 eager 分组用来分离图与 attention 的作用。每次采用新的输出目录。

```bash
cd /root/tinyserve/releases/pd-mixed-xsum-g6cFvD6g
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
python scripts/bench_prefill_policies.py --policies fifo --rate 30 --seeds 10 \
  --requests 300 --kv-page-copy triton --decode-execution graph
python scripts/run_mixed_comparison.py --output-dir artifacts/my_comparison --include-ablations
```

复现同分配直连时，先按上一条命令生成本版本的在线记录。复现长短轮转时，把第一条命令中的 `--policies fifo` 换成 `--policies current`。开启 `TINYSERVE_BATCH_COMPOSITION=1` 可做独立诊断，基准计时轮保持关闭。

```bash
python scripts/bench_replicas.py --rate 30 --seeds 10 --requests 300 --decode-execution graph \
  --replay-assignments artifacts/my_comparison/delivery_r30_s10_replicas/seed10/most_free_kv/results.jsonl \
  --output-dir artifacts/my_direct_control
```

在新的解压目录，先按照随包 README 重建基础 300 条。再执行以下命令构建独立留出集，如当前目录已有相同文件，可直接校验 SHA。两种运行器均支持同一对 `--workload` 与 `--workload-sha256` 参数。冻结校准文件为 `calibrations/qwen25_15b_4090_xsum.json`。如要用完整历史逐步诊断重新拟合，可安装 SciPy，再运行 `python scripts/calibrate_prefill_cost.py --archive <历史实验根目录> --output-dir <新目录>`。使用已冻结参数运行服务无需安装 SciPy。

```bash
python prepare_xsum.py --model "$PWD/models/Qwen2.5-1.5B" --seed 1 --requests 120 \
  --exclude-workload artifacts/workloads/xsum_input_heavy_mixed_300.jsonl \
  --output artifacts/workloads/xsum_disjoint_120.jsonl
sha256sum artifacts/workloads/xsum_disjoint_120.jsonl
# 8c9f077f849a507be00a2e587d4906790c8aadd1dd20cc7bbd5c3ac1903ca365
python scripts/bench_prefill_policies.py --policies fifo current --rate 30 --seeds 13 14 15 \
  --requests 120 --decode-execution graph --kv-page-copy triton \
  --workload artifacts/workloads/xsum_disjoint_120.jsonl \
  --workload-sha256 8c9f077f849a507be00a2e587d4906790c8aadd1dd20cc7bbd5c3ac1903ca365
```

第 3、4 轮按唯一运行目录去重，共 75 轮正式实验、20,340 条请求，其中 20,339 条完成，全部 75 轮结束后 KV 资源恢复。另有 600 条批构成诊断。源码快照、原始结果归档和校验摘要均已保留。项目结论适用于该硬件、模型、分层输入和所测到达率；现有测量未与生产 vLLM、SGLang 做同配置比较。[总数与校验摘要](../artifacts/experiments/triton_xsum/pd_cost_io_g6cFvD6g/validation.json)
