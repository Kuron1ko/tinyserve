# D 端预留等待与多轮回访

**结论**　先保留 FIFO。主组 34 → 52 缺物理页，独立回访组只有 4 次在两种采样下都支持后继提前结束。独立组每轮都变慢的两条请求均直达 GPU，主要损失集中在 P 端。详见[五版本回放](#换成独立会话后复测五个版本)、[越过的代价](#独立组的有限越过有多大空间)和[逐请求定位](#哪些慢请求与越过队首无关)。

## 先区分两个队列

[暂存 FIFO 分析](V2_STAGING_FIFO.md)考察的是已经收完 KV 的两个请求能不能换顺序。这里继续往前看一步。后继请求可能还在等 D 端授权，甚至没有资格进入暂存队列。两处都会让用户等首个 token，需要分别计时。

[调度器的 admit](../pd/v2_workers.py)先处理恢复，再尝试提升暂存队首。队首拿不到 GPU 页就返回。即使暂存队列已空，只要还有一个走 CPU 暂存的请求在接收后缀且持有 GPU 前缀，D 也会暂停新的预留。这项检查避免在接收期间继续占用恢复所需的空间。这里保持两处检查和 FIFO 原样。

[等待分析](../scripts/analyze_v2_reserve_gates.py)按 D 端事件把每条请求从 `wait_reserve` 到 `reserve_decision` 的时长切开，按以下顺序互斥归类。

1. 暂存队首等待 GPU 页，截止到 `occupancy(promotion)`，此时尚未完成上传。
2. 暂存队列为空，另一个 CPU 接收者持有 GPU 前缀。该时间可能包括 P 端继续前向的时间。
3. 前两项均不可见，预留队首仍是其他请求。
4. 其余时间，包括处理本请求预留的时间。日志无法逐次确认是否调用过准入。

同一段时间在不同请求的等待窗口中可以重复出现。等待预留与 P 的计算也会重叠，不能把上述时间加到 TTFT 上，也不能将其直接当成可节省时间。

## 为什么后继会慢近半秒

复用[三批固定到达回放](V2_FIXED_KERNELS.md)，依次为合并 QKV 逐页回迁、四页任务、四页合并写入。每批 V2.2 和 V2.3 各十轮，每轮 57 条。三批使用同一张到达表，以下的 30 轮是三个实现下的重复观察。编号为 `results.jsonl` 中的零基 `index`，指请求，和实际进入队列的次序无关。

| 前序 → 后继 | 30 轮后继平均预留等待，V2.2 → V2.3 | V2.3 持前缀并遇到后继 | 这些轮次的后继 TTFT 平均差，V2.3 减 V2.2 | 后继变慢 |
|---|---:|---:|---:|---:|
| 2 → 49 | 129.48 → 311.52 ms | 10/30 | +464.82 ms | 10/10 |
| 34 → 52 | 57.34 → 563.97 ms | 11/30 | +461.91 ms | 9/11 |

右侧按 V2.3 发生占用的轮次筛选，和同实现、同轮、同卡的 V2.2 配对。V2.2 这两条前序请求没有出现对应的持前缀接收。其他请求的顺序和活跃集合可能同时改变，差值不能归为单一原因。

| 前序 → 后继 | 前序接收且持有前缀 | 接着等待前序获得 GPU 页 | 其中物理容量必然不足 | 首次可能满足容量条件的释放者 |
|---|---:|---:|---:|---|
| 2 → 49 | 75.23 ms | 439.57 ms | 437.36 ms | 56 共 8 次，38 共 2 次 |
| 34 → 52 | 148.65 ms | 1,069.48 ms | 1,022.75 ms | 28 共 11 次 |

上表只统计后继在预留队首时、对应前序引起的窗口，按出现该情况的轮次取算术平均。同一轮被其他暂存请求打断的接收时间先合并。前序的实际剩余需页量是 `x - restored_pages`。D 共 96 页，扣除仍有请求引用的物理页，得到可用页上界。多个请求共享一页只扣一次。只有上界严格大于需页量加 2 页预留，才有可能通过容量检查。通过后还要等实际空闲页、回收或写回。

- 2 持有 h 页，h 在 1～5 之间。56 和 38 分别持有 22、49 页。上界和需页量恰好都是 25 − h，达不到严格门槛。
- 34 持有 3 页，40、16、28 分别持有 54、19、11 页。上界仅 9 页，需 36 页。16 释放后上界也只有 28 页，等 28 再释放 11 页才首次大于 38。

**释放前缀对前序自身帮助有限。** 放掉 h 页 GPU 引用，恢复时又要多申请 h 页，容量差额不变。可能受益的是后继，它或许能提前获批，在前序等 GPU 页期间先把数据传到 CPU。后继也可能因此先进入暂存队列，推迟前序的解码。没有实际运行换引用或越过策略。

## 哪些页有可验证的 CPU 备份

[副本与驱逐分析](../scripts/analyze_v2_eviction_windows.py)核对两层目录发布版本、搬运和请求的物理页引用。同一前缀可能分别重算，键相同不足以确认同源。只有完整复制关联当前两个版本，且期间没有撤销或重新发布，才记为同源。独占从 CPU 授权持续检查至拿到 GPU 页。另行检查 L2 版本在后缀上传完成时是否仍然有效。这些是事后核对，未做逐字节校验，也不能在调度时提前知道未来的独占状态。

三批 V2.3 的 348 次持 GPU 前缀的 CPU 暂存中，270 次有完整 L2 副本，149 次能证实同源，67 次同时满足独占，66 次还观察到有后继在预留队首等待。若加上前缀短于暂存后缀的限制，剩 35 次，涉及 96 页次。这里面包括上表全部 21 次，共 59 页次，其中 2 号占 26、34 号占 33。59 页的 CPU 副本都保留到了上传完成。此条件仅用于离线计数。

## 五秒误驱逐率下降后，实际缺页也减少了吗

按[实验规程](V2_PROTOCOL.md)观察同一 worker 的历史驱逐。若完整观察了驱逐后的 5 秒，且这段时间里同一键再次被正式查询，就记一次误驱逐。窗口左开右闭，尾部未观察满 5 秒的样本单独计数，预取不算需求。该指标即使下一次成功命中也记一次，且同一需求可能对应多次驱逐。

为分辨实际状态，另筛出当时删除了最后一个本地副本、下一次正式查找又没有命中的事件。按 worker、请求、页位置去重，重复事件归入最后一次符合条件的驱逐层。再按查找时的目录版本区分两种情况。

- 查找时本地两层均缺失。仅说明查找时无可见副本。
- 查找时已重新发布，但没有计入连续命中前缀。例如它之前的页没有命中。没有证据表明这类页都要靠重算补回。

| D 端 L2，V2.2 → V2.3 | 5 秒误驱逐率 | 曾删除最后副本且后来未命中，去重 | 其中查找时仍缺失 | 其中查找时已重新发布 |
|---|---:|---:|---:|---:|
| 主组，逐页 | 64.46% → 56.69% | 1,542 → 1,452 | 1,316 → 1,441 | 226 → 11 |
| 主组，四页任务 | 63.34% → 58.46% | 1,519 → 1,496 | 1,357 → 1,496 | 162 → 0 |
| 主组，四页合并写入 | 58.66% → 55.17% | 1,475 → 1,377 | 1,428 → 1,377 | 47 → 0 |
| 独立回访，逐页 | 76.46% → 77.68% | 6,262 → 6,145 | 6,222 → 5,973 | 40 → 172 |

主组逐页的分子和分母分别是 2,247/3,486 和 2,051/3,618。若按下一次需求到达时间拆开，用户请求到达前的误驱逐从 1,663 增至 1,733，到达后但还未在 D 排队从 173 降到 39，在 D 入队后从 411 降到 279。最后一项还包括该请求在获得 CPU 空间时可能触发的驱逐。三项相加得到误驱逐次数。

三批主组误驱逐率都降低，其中两批查找时仍然缺失的页数反而增加。独立组则出现相反现象。P 的可复用历史也有类似的负载差异。主组逐页的同会话历史 token 命中率由 96.61% 升到 96.81%，重算从 80,896 降至 76,288 个 token。独立组由 72.80% 降到 72.48%，重算从 865,536 升至 875,776。这里按十轮可复用历史 token 总数加权，下表的 P、D 命中率则以全部输入 token 为分母。

## 换成独立会话后复测五个版本

采用 FreeInference Agentic Trace 中与主组无交集的 17 个完整根会话，之前做过闭环测量。每轮 85 条请求，68 条为续轮，51 条至少是第三轮，输入 430,159、输出 5,722 个 token。用该组种子 0 的 V2.1 闭环结果冻结全部请求的到达时刻，计划摘要 `611f0a566f34e648e39e82d3fb4f2620f26bebf83227beb36b77620f0a5ec1d7`。30 req/s 是来源的根会话到达参数，固定回放每轮约 31.96 秒，实际约 2.66 条请求/秒。

保持[逐页回迁组](V2_FIXED_KERNELS.md#统一口径)的其他设置。四张 RTX 4080 SUPER 分为两组，各跑 1P1D 和 Qwen2.5-1.5B BF16。P、D 的 GPU 池分别为 192、96 页，启用分层缓存的版本每个 worker 另有 192 页 CPU 缓存。每页 256 token，7 MiB。使用合并 QKV、分块 Decode、重叠调度，关闭原页复用和暂存前缀复用。每版各十轮，顺序轮换。A 是只使用 GPU 缓存的 1P1D 基线。B0、B、C、D 依次为 V2.0 分层缓存、V2.1 CPU 暂存、V2.2 联合抢占与恢复保护、V2.3 回访评分。

以下为各轮指标的十轮算术平均，延迟单位 ms。TTFT 从实际发送算起，ITL 汇总一轮全部 5,637 个间隔，TPOT 先按请求算首个到最后一个 token 之间的平均间隔。固定到达下的完成吞吐受发送节奏约束，无法推断饱和吞吐。

| 版本 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 | 输出 token/s | P 命中率 | D 命中率 |
|---|---:|---:|---:|---:|---:|---:|
| A | 2190.63 / 4654.51 | 7.22 / 16.05 | 7.29 / 8.67 | 179.05 | 40.12% | 18.39% |
| V2.0 | 1568.68 / 3445.46 | 7.12 / 15.81 | 7.26 / 8.97 | 179.05 | 58.50% | 29.96% |
| V2.1 | 970.63 / 2394.14 | 7.20 / 16.18 | 7.32 / 8.61 | 179.05 | 56.85% | 26.89% |
| V2.2 | 963.90 / 2381.74 | 7.20 / 16.16 | 7.31 / 8.65 | 179.04 | 56.11% | 26.65% |
| V2.3 | 954.92 / 2401.93 | 7.22 / 16.30 | 7.32 / 8.53 | 179.05 | 55.91% | 26.86% |

变化按同轮同卡的变化率取中位数，括号是改善轮数。它和上表均值的直接比值有差异。

| 对照 | 吞吐 | TTFT 均值 | TTFT P99 | ITL 均值 | ITL P99 | TPOT 均值 | TPOT P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A → V2.0 | -0.0069% (3/10) | -28.43% (10/10) | -25.73% (10/10) | -1.20% (9/10) | -2.63% (8/10) | -0.57% (7/10) | -0.98% (6/10) |
| V2.0 → V2.1 | +0.0014% (6/10) | -38.20% (10/10) | -30.32% (10/10) | +0.97% (0/10) | +1.59% (3/10) | +0.77% (1/10) | +0.60% (4/10) |
| V2.1 → V2.2 | -0.0018% (4/10) | -0.24% (6/10) | -0.08% (5/10) | -0.10% (7/10) | +1.40% (4/10) | -0.43% (6/10) | +0.52% (4/10) |
| V2.2 → V2.3 | +0.0022% (7/10) | -1.01% (7/10) | +1.14% (3/10) | +0.31% (3/10) | +0.43% (4/10) | +0.22% (4/10) | -1.44% (7/10) |

- 按原筛查标准，V2.0、V2.1 的平均 TTFT 和 P99 改善均超过 5%，十轮同向。V2.1 的平均 ITL 十轮都升高，配对中位数 +0.97%。本组没有 D 端抢占，V2.2 的抢占效果应查看[扩页专项](V2_FIXED_KERNELS.md#v22-扩页专项)。V2.3 七项均未超过 5% 变化，续轮单独看 TTFT 均值 −1.48%，P99 +0.93%。
- 固定合成历史允许前轮未结束就发送下一轮。五版各有 680 条带依赖的请求，分别有 392、274、7、6、9 条在前轮完成前发送。部分缓存尚未生成，不能按严格串行的多轮对话解读命中率。两对卡共完成 4,250/4,250 条请求，286,100 个输出 token，授权和回放审计均通过。远端与下载后本地复算的逐轮统计摘要一致。
- V2.0 第五轮的客户端发送偏迟，P99 为 241.58 ms，另九轮均不超过 12.23 ms。主表保留全部轮次。单独移除第五轮的所有配对，V2.0、V2.1 平均 TTFT 为 −27.90%、−36.93%，P99 为 −26.45%、−30.31%，均 9/9 改善。V2.3 平均 TTFT −1.39%，P99 +1.48%，判断不变。
- 按相邻版本顺序，各有 13、16、12、11 对请求的贪心输出不完全相同。用[首次分歧复验](../scripts/check_v2_fixed_outputs.py)在 GPU 1 重建原 P、D 批次形状，两侧共 104/104 条轨迹均复现各自到首次分歧为止的输出。用占位请求补齐批次，20 条轨迹还用 P 重建了共 108 页 D 驻留数据。此次排查未验证原始驻留字节，不能据此宣称各版输出完全一致。

## 独立组的有限越过有多大空间

只看 V2.1 至 V2.3 的 30 轮，合计 1,149 次 CPU 暂存。沿用[两种采样方法](V2_STAGING_FIFO.md#扩展到其他请求)。候选要求原队首确实过不了容量门槛，紧邻后继能通过且已有足够物理空闲页。每轮每个队首只记一次。两种采样会重复观察同一个请求，不能相加。

| 采样时刻 | 后继当场有空页 | 按原驻留时长来得及先结束 | 未结束，队首容量不够 | 未结束，容量可能够但仍要额外腾页 |
|---|---:|---:|---:|---:|
| 无缓存 I/O 的监控点 | 51 | 4 | 9 | 38 |
| 避开推算搬运区间的 Decode 批次边界 | 71 | 12 | 19 | 40 |

[计算方法](../scripts/analyze_v2_staging_fifo.py)分两步。先把后继从实际获得 GPU 页到结束的时长平移到采样点，检查能否在队首原先获得页前结束。如果仍在执行，固定其余引用不变，取队首实际开始分配前的无引用页数，减去两条请求的**新增**页数和 2 页预留。差额大于零时再检查物理页。假定所有无引用且不在空闲历史中的页都能直接用，页号不确定的已备份叶页也尽量算入，两种采样下的最后一列仍缺 2～19 页，中位数 14 页。这里没有模拟提前后台回收、请求间算力干扰或执行顺序变化。

例如 62 要 28 页，72 要 15 页。监控点找到 26 次，17 次在 62 开始分配前有 50 页无引用，两条并行后比严格门槛多 5 页，但还缺 4～15 个随时可用的页。其余 9 次只有 34 或 35 页，连容量门槛也过不了。**只看后继能不能立即拿到空闲页，会漏掉队首要启动时的成本。**

### 63 和 44 的顺序自然翻转

只有 4 次在两种采样下都能赶在原队首前释放，均为 63 → 44。对应 V2.2 第 3 轮和 V2.3 第 1、4、10 轮。按监控点估计，余量依次为 9.38、20.82、14.21、169.83 ms。即使把这四次从采样点到 44 原本获得页的全部等待都消掉，其他时间不变，平摊到 2,550 条请求也只约 0.29 ms。换用批次边界约 0.45 ms。该估计只描述这四次后继的直接贡献。

另有 5 次 44 自然先进入暂存队列。44 结束时有 32 页无引用，恰好等于 63 所需 30 页加预留 2 页。63 仍要等 1 号请求结束。以此为更严格的截止时刻，并用这五次 44 的最长驻留 116.85 ms 估计，两种采样各取更小余量，四次分别只余 −9.83、0.49、−7.51、150.25 ms。

只保留同版本、同卡对、1/63/44 已持有和新增页数均相同、63 和 44 相邻但顺序不同的观察。每个逆序样本与所有匹配正序样本的均值比较，三组等权。44 在前时自身 TTFT 平均少 316.92 ms，63 平均多 24.41 ms，1 获得页到 63 获得页期间还多写回 13.56 页。批次和其他请求也可能变化，不能将这三组观察当作越过策略的因果收益。

## 哪些慢请求与越过队首无关

独立组按同卡逐请求比较 V2.2 和 V2.3。以下均值覆盖十轮，单位 ms。

| 请求 | TTFT | P 命中页 | P 前向 token | P 查询到最后一次前向完成 | 变慢轮数 |
|---|---:|---:|---:|---:|---:|
| 26 | 91.86 → 218.89 | 30.9 → 21.8 | 537.6 → 2,867.2 | 45.81 → 164.40 | 10/10 |
| 20 | 68.37 → 152.35 | 27 → 27 | 236 → 236 | 28.03 → 52.03 | 10/10 |
| 76 | 2,317.43 → 2,383.51 | 44.8 → 38.9 | 756.2 → 2,266.6 | 116.90 → 288.56 | 8/10 |

仅 26 和 20 十轮全都变慢。两者的前轮均已完成，均直达 GPU，未遇到暂存队首或持 GPU 前缀的接收者拦住预留。26 在 V2.3 的 92 页次可复用未命中中，68 页次已经从两层驱逐，另 24 页次在 CPU 仍有副本，GPU 提升遇到高水位。20 的前向量未变，从请求到达至 P 查找的时间从 3.36 增至 58.17 ms，其中平均 53.59 ms 与 26 的前向重叠。

**尾部要另外看。** 每轮 85 条，线性插值的 TTFT P99 由最慢两条决定。26 和 20 都没进入这两条。76 在 V2.3 有 9 次进入最慢两条，虽然 P 更早开始查询，最后一步仍平均晚 57.1 ms。第 1、10 轮最慢请求为 3，分别达到 3,554 和 2,984 ms。78 持有 53 页后，最多还剩 43 页，无法满足 3 需要的严格大于 45 页。两轮分别约 1,507 和 1,733 ms 后才首次越过容量门槛。

独立组同样观察到持 GPU 前缀接收与后继预留等待重叠。要求同源、独占且前缀短于暂存后缀，V2.2 为 19 次、102 页次，V2.3 为 16 次、105 页次。对应接收窗口分别为 1.62、2.45 秒。只凭这种现象解释不了 26、20 的一致回退，也不能预测换引用后的真实收益。

**决策**　保留 FIFO。后续优先分开观察 P 端可复用前缀为什么无法命中，以及 D 端大请求何时能凑足真实空闲页。没有把观测值计入性能收益，没有启用越过、换引用或修改调度、驱逐、准入和水位。

## 复算

从[三组固定到达对照](V2_FIXED_KERNELS.md#复算与再现)取得 `qkv`、`tasks`、`scatter`、主组来源 `source_run`，沿用[主实验](V2_FIXED_DECODE.md#主实验)的 `run_fixed_pair`。以下路径均指各自实验的原始归档。复用同一闭环起点才能复算同一时间表。原始逐请求数据和模型不提交到仓库。

```bash
set -euo pipefail
measure_windows() {
    python scripts/analyze_v2_eviction_windows.py "$1"/fixedAll{01,23} \
        --source "$source_run" --output "$1/windows.json"
}
for run in "$qkv" "$tasks" "$scatter"
do
    python scripts/analyze_v2_reserve_gates.py "$run"/fixedAll{01,23} \
        --source "$source_run" --indices 49 52 --output "$run/gates.json"
    measure_windows "$run"
done
python - "$qkv" "$tasks" "$scatter" <<'PY'
from pathlib import Path
import sys, json
from statistics import mean
from collections import Counter
def load(path):
    return json.loads(Path(path).read_bytes())
def show(windows, gates=()):
    for v in ('C','D'):
        subset = [p for d in windows for r in d['runs'].values()
                  for p in r[v]['staged_pins'].values()
                  if 'follower' in p and p['exclusive'] and p['pages']==p['linked']]
        smaller = [p for p in subset if p['pages'] < p['suffix']]
        for ps in (subset,smaller):
            print(v,len(ps),sum(p['pages'] for p in ps),
                  round(sum(p['blocking_ms'] for p in ps),2),
                  sum(p['resident_until_copy']==p['pages'] for p in ps))
    for owner, index in ((2,49),(34,52)):
        if not gates:
            continue
        for v in ('C','D'):
            rows=[r[v][str(index)] for d in gates for r in d['runs'].values()]
            sub=[s for r in rows for s in r['segments'] if
                 s['owner']==owner and s['head']==index and 'capacity' in s]
            recv=[sum(s['ms'] for s in r['segments'] if s['gate']=='receiving'
                      and s['owner']==owner and s['head']==index) for r in rows]
            recv=[x for x in recv if x]
            print(v,index,round(mean(r['grant']['wait_ms'] for r in rows),2),len(sub),len(recv))
            if sub:
                print(round(mean(recv),2),round(mean(s['ms'] for s in sub),2),
                      round(mean(s['capacity']['insufficient_ms'] for s in sub),2),
                      Counter(s['capacity']['first_release']['index'] for s in sub))
roots = list(map(Path,sys.argv[1:]))
show([load(d/'windows.json') for d in roots], [load(d/'gates.json') for d in roots])
PY
```

独立回访按[冻结回访构造脚本](../scripts/v2_revisit.py)生成完整根会话列表。将 `return_run` 指向使用该列表、相同模型和种子 0 的 V2.1 闭环结果文件。保留同目录的计划与摘要。未指定时先用原矩阵的 gpu 套件重做闭环，后续到达时刻会变化。

```bash
(
    python scripts/v2_revisit.py
    visit=$(mktemp -d artifacts/opt/visit.XXXXXX)
    python - "$visit/matrix.json" <<'PY'
from pathlib import Path
import json, sys
cfg = json.loads(Path("artifacts/plans/tilesOn01.json").read_bytes())
cfg["roots_file"] = "artifacts/plans/revisit_holdout.roots"
Path(sys.argv[1]).write_text(json.dumps(cfg))
PY
    if [ -z "${return_run:-}" ]; then
        TRITON_CACHE_DIR="$PWD/$visit/closed-cache" python scripts/v2_series.py \
            --config "$visit/matrix.json" --root "$visit/closed" --devices 0,1
        return_run="$visit/closed/gpu/s0/B/attempt_001/results.jsonl"
    fi
    source_run="$return_run"
    python scripts/v2_fixed_plans.py --matrix "$visit/matrix.json" \
        --fixed-arrivals "$source_run" --io-switch prefill_history_progress \
        --decode-tiles --decode-qkv --out "$visit/plans"
    run_fixed_pair "$visit"
    measure_windows "$visit"
    python scripts/analyze_v2_staging_fifo.py "$visit"/fixedAll{01,23} \
        --source "$source_run" --output "$visit/fifo.json"
    python scripts/check_v2_fixed_outputs.py --adjacent "$visit"/fixedAll{01,23} \
        --source "$source_run" --export-plan "$visit/differences.json"
    CUDA_VISIBLE_DEVICES=1 python scripts/check_v2_fixed_outputs.py \
        --plan "$visit/differences.json" --output "$visit/replayed.json"
    python scripts/analyze_v2_reserve_gates.py "$visit"/fixedAll{01,23} \
        --source "$source_run" --indices 26 20 76 3 --output "$visit/gates.json"
    echo "$visit"
)
```

两个新分析脚本只处理完整成功、没有撤回和暂存前缀复用的 V2.2、V2.3 轨迹，遇到不支持的状态会报错。以上命令不会修改准入、调度或驱逐规则。

将 `visit` 设为上一段打印的路径，按两种采样分别复算有限越过，并核对 1、63、44 的自然逆序和 P 端前向量。以下请求编号只适用于这份独立组计划。

```bash
python - "$visit/fifo.json" "$visit/versions.json" <<'PY'
import json, sys
from statistics import mean
from pathlib import Path
from collections import Counter
fifo=json.loads(Path(sys.argv[1]).read_bytes())
def classify(x):
    if x['slack_ms']>=0:
        return 'finished'
    if x['concurrent_margin_pages']<=0:
        return 'capacity'
    return 'missing' if x['concurrent_shortfall_min']>0 else 'unresolved'
sets=[]
for field in ('runs','batch_runs'):
    rows={(v,k,x['head'],x['follower']):x
          for v,g in fifo[field].items() for k,r in g.items()
          for x in r['candidates'] if x['kind']=='free'}
    print(field,len(rows),Counter(map(classify,rows.values())))
    sets.append({k for k,x in rows.items() if classify(x)=='finished'})
print('both',sorted(sets[0]&sets[1]))
reverse, matched=[],[]
for v,g in fifo['runs'].items():
    for k,r in g.items():
        pages={x['index']:x for x in r['requests']}
        order=list(pages)
        if not {1,63,44}<=pages.keys() or abs(order.index(63)-order.index(44))!=1:
            continue
        a,h,s=[pages[i] for i in (1,63,44)]
        if [(p['held_pages'],p['need_pages']) for p in (a,h,s)]!=[(0,43),(0,30),(6,16)]:
            continue
        pair=(v,tuple(r['devices']))
        costs=(r['client']['44']['ttft_ms'],r['client']['63']['ttft_ms'],
               h['history_writes']-a['history_writes'])
        dest=reverse if s['enqueued']<h['enqueued'] else matched
        dest.append((pair,k,costs))
diff=[]
for pair,k,x in reverse:
    peers=[y for p,_,y in matched if p==pair]
    if peers:
        diff.append([a-mean(b) for a,b in zip(x,zip(*peers))])
print(len(reverse),len(diff),list(map(mean,zip(*diff))))

from scripts.analyze_v2 import read_rows
from scripts.run_v2_matrix import next_attempt
report=json.loads(Path(sys.argv[2]).read_bytes())
for v in ('C','D'):
    values={i:[] for i in (26,20,76,3)}
    for k,spec in report['rounds'].items():
        p,ok=next_attempt(Path(spec['root'])/k/'s0'/v,True)
        assert ok
        client={r['index']:r for r in read_rows(p/'results.jsonl')}
        events=list(read_rows(p/'events.jsonl'))
        for i,samples in values.items():
            c=client[i]
            req=[e for e in events if e.get('rid')==c['request_id']]
            hit,=[e for e in req if e['kind']=='cache_lookup' and e['role']=='P']
            steps=[e for e in req if e['kind']=='prefill_step']
            samples.append((c['ttft_ms'],len(hit['levels']),sum(e['tokens'] for e in steps),
                            1000*(steps[-1]['time']-hit['time'])))
    for i,rows in values.items():
        print(v,i,list(map(mean,zip(*rows))))
PY
```
