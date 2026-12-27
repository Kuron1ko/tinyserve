# 基线与 V2.0 至 V2.3 的固定到达对照

本文记录两个实现开关均关闭时的原始 50 次运行。后续沿用相同时间表，各用 50 次运行单独检查 [D 端原页复用和 P 端前向期间写回](V2_FIXED_IO.md)。

**这次没有复现 V2.1 → V2.2 平均 TTFT 稳定恶化 12% 的现象。** 固定同一张时间表后，10 对平均 TTFT 的变化率中位数是 **+0.15%**，单对仍有 −8.45% 至 +13.42% 的波动。V2.1 和 V2.2 都没有触发扩页或抢占。这组结果不能衡量抢占算法在显存不足时的收益。

最稳定的收益出现在 **V2.0 → V2.1**，平均 TTFT 和 TTFT P99 在 10 对中都下降，配对中位变化分别为 **−27.21% 和 −21.41%**。**V2.2 → V2.3** 的平均 TTFT 在 7 对中变慢，配对中位变化 **+9.91%**，主要差异集中在后继请求上。

## 每版结果

每版 10 次，各 570 条请求。延迟单位 ms。先在单次回放内统计，再对 10 次的统计量等权取均值。ITL 汇总所有相邻 token 间隔。TPOT 先对单条请求的首末 token 时间差除以间隔数，每个多 token 请求权重相同。每轮只有 57 个 TTFT 样本，P99 易受个别慢请求影响。

| 版本 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 | 输出 token/s | TTFT 均值跨轮标准差 |
|---|---:|---:|---:|---:|---:|
| A | 742.61 / 2294.34 | 7.14 / 14.84 | 7.44 / 9.07 | 227.99 | 16.25 |
| V2.0 | 765.51 / 2583.82 | 7.19 / 14.95 | 7.46 / 8.79 | 227.95 | 25.92 |
| V2.1 | 561.47 / 2072.75 | 7.25 / 14.97 | 7.47 / 9.04 | 227.95 | 31.32 |
| V2.2 | 568.61 / 2092.48 | 7.24 / 14.93 | 7.44 / 8.72 | 227.95 | 25.87 |
| V2.3 | 606.37 / 2260.05 | 7.21 / 14.66 | 7.43 / 9.00 | 227.97 | 32.86 |

每次回放的最后一条请求在约 18.74 秒时计划发出，总耗时约 20.31 秒，均输出 4,629 token。表中吞吐量是完成的输出 token 数除以整次回放耗时。固定负载的发送节奏限制了这个数值，无法据此判断各版的饱和吞吐能力。

## 同卡逐轮配对

每轮计算 `100 × (新版 / 前版 − 1)`，再对 10 个变化率取中位数。括号中为改善次数，延迟降低、吞吐升高记为改善。配对中位数与两列均值的比值分别回答典型轮次和整体平均耗时的变化。

| 对照 | TTFT 均值 | TTFT P99 | ITL 均值 | ITL P99 | TPOT 均值 | TPOT P99 | 吞吐 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A → V2.0 | +3.38% (3/10) | +13.68% (1/10) | +0.58% (0/10) | -0.01% (5/10) | +0.12% (4/10) | -3.24% (7/10) | -0.0119% (4/10) |
| V2.0 → V2.1 | -27.21% (10/10) | -21.41% (10/10) | +0.86% (0/10) | +1.39% (5/10) | +0.24% (4/10) | +2.90% (2/10) | +0.0070% (6/10) |
| V2.1 → V2.2 | +0.15% (4/10) | +0.32% (3/10) | -0.27% (7/10) | -0.57% (6/10) | -0.60% (8/10) | -5.00% (8/10) | +0.0004% (5/10) |
| V2.2 → V2.3 | +9.91% (3/10) | +1.30% (5/10) | -0.60% (7/10) | -2.01% (7/10) | -0.22% (6/10) | +1.24% (3/10) | +0.0052% (7/10) |

### 缓存、搬运与背压

命中率按本轮实际请求确认的 L1 和 L2 连续前缀命中 token 之和除以输入 token 总数计算。预取只在请求确认使用后计入。表中页数和请求数均为每次回放均值，传输指 P → D 的缺失 KV 整页。两种 P 暂停时间由状态切换累计，区间可能重叠，不能相加。

| 版本 | P 命中 | D 命中 | P 实算 token | P 暂停准入，秒 | P 暂停前向，秒 | CPU 暂存请求 | 传输页数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 67.23% | 28.80% | 109441.6 | 7.829 | 5.603 | 0.0 | 958.3 |
| V2.0 | 69.31% | 54.64% | 102478.4 | 6.991 | 5.790 | 0.0 | 621.3 |
| V2.1 | 68.87% | 41.88% | 103937.6 | 3.722 | 2.886 | 21.0 | 787.7 |
| V2.2 | 68.78% | 41.15% | 104244.8 | 3.965 | 2.970 | 21.3 | 797.3 |
| V2.3 | 67.81% | 41.50% | 107496.0 | 4.267 | 3.146 | 22.2 | 792.7 |

- **A → V2.0** 加入 CPU 历史缓存后，D 命中从 28.80% 升至 54.64%，P → D 平均少传 337 页。首 token 尾延迟却在 9 对中升高，命中率本身不足以解释端到端延迟。
- **V2.0 → V2.1** 平均每轮 21 条请求先落 CPU。D 命中下降 12.76 个百分点，每轮多传 166.4 页。P 暂停准入和暂停前向的时长分别减少 49.31% 和 53.22%（配对中位数）。首轮请求的平均 TTFT 变化为 −5.74%，后继为 −33.61%。同时平均 ITL 在 10 对中都略有上升，配对中位数为 +0.86%。
- **V2.1 → V2.2** 十轮算术均值从 561.47 增至 568.61 ms（+1.27%）。同卡配对后，典型差值仅 +0.84 ms，变化率中位数 +0.15%。两组卡各自的变化率中位数为 +1.54% 和 +0.12%。每轮用 `ceil((输入 + 输出 − 1) / 256)` 复核实际 KV 需求，14 条请求恰好用完初始预留，43 条还有富余。两版合计 1,140 条请求未触发扩容、抢占、停顿或恢复。TPOT P99 虽有 8 对下降，也不能归功于抢占保护。CPU 历史页仍有正常写回。
- **V2.2 → V2.3** 两组卡的平均 TTFT 配对变化中位数分别为 +9.29% 和 +10.53%。首轮请求为 −0.74%，后继为 +13.93%。十轮 P 的 L1 命中多 81 页，L2 命中少 208 页，合计多算 32,512 token。570 对请求中，111 对的 P 实算量发生变化，占全部 TTFT 净增量的约 82%。D 端只少接收 46 页，同时历史页回迁从 4,862 增至 5,821 页，其中预取增加 862 页。值得优先检查 P 端历史副本保留和 D 端预取后的实际复用，单凭搬运次数无法判定预取无效。

### 首 token 时间花在哪里

每列为 570 条请求的算术均值，单位 ms。以全局提交、P 进入 `prefilling`、首步开始、最后一步记录和 D 发出首 token 为分界。Prefill 跨度包含批间等待，交接尾段包含尚未完成的 KV 传输、暂存恢复、提交等，均为墙钟时间。余量为客户端 TTFT 扣除服务端这四段后的差值。

| 版本 | 提交到 P 准入 | 准入到首步 | Prefill 跨度 | 最后一步到 D 首 token | 余量 |
|---|---:|---:|---:|---:|---:|
| A | 210.13 | 39.38 | 277.30 | 204.05 | 11.74 |
| V2.0 | 241.73 | 40.94 | 292.53 | 178.56 | 11.75 |
| V2.1 | 92.30 | 28.20 | 197.07 | 231.59 | 12.32 |
| V2.2 | 92.03 | 28.16 | 201.67 | 234.25 | 12.50 |
| V2.3 | 100.45 | 32.15 | 216.44 | 244.92 | 12.41 |

V2.1 的代价与收益可同时看到。相比 V2.0，提交到 P 准入少 149.43 ms，Prefill 跨度少 95.46 ms，交接尾段多 53.03 ms，最终平均 TTFT 少 204.04 ms。V2.3 相比 V2.2 多出的 37.76 ms 中，Prefill 跨度增加 14.77 ms，交接尾段增加 10.67 ms。各段时间受批次和队列相互影响，仅用于定位。

## 平均 TTFT 逐轮值

| 轮次 | GPU | A | V2.0 | V2.1 | V2.2 | V2.3 | V2.1 → V2.2 | V2.2 → V2.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | 0/1 | 778.53 | 769.49 | 611.25 | 559.58 | 648.12 | -8.45% | +15.82% |
| 02 | 0/1 | 763.48 | 736.53 | 514.22 | 558.97 | 610.91 | +8.70% | +9.29% |
| 03 | 0/1 | 735.77 | 739.34 | 561.39 | 574.57 | 572.31 | +2.35% | -0.39% |
| 04 | 0/1 | 747.24 | 800.76 | 617.97 | 608.54 | 560.46 | -1.53% | -7.90% |
| 05 | 0/1 | 730.63 | 741.10 | 557.78 | 566.38 | 628.28 | +1.54% | +10.93% |
| 06 | 2/3 | 740.05 | 779.51 | 548.48 | 549.51 | 560.17 | +0.19% | +1.94% |
| 07 | 2/3 | 731.21 | 777.86 | 559.84 | 553.25 | 611.52 | -1.18% | +10.53% |
| 08 | 2/3 | 736.63 | 732.25 | 539.04 | 539.67 | 608.41 | +0.12% | +12.74% |
| 09 | 2/3 | 733.30 | 796.19 | 546.39 | 619.74 | 612.43 | +13.42% | -1.18% |
| 10 | 2/3 | 729.25 | 782.05 | 558.35 | 555.92 | 651.13 | -0.43% | +17.13% |

## 如何解释原来的 +12.05%

[原来的闭环结果](V2_AA.md#回看-v21-到-v22-的变化)来自 5 个种子，3 对变慢，2 对变快，其中种子 0 为 +12.14%。本次 10 轮沿用种子 0 的同一张 V2.1 时间表，后继到达不再跟随本轮前驱实际完成时刻移动。固定时间表仍有一对上升 13.42%，其余九对都低于 9%。这些重复用于估计给定时间表下的波动，无法替代五种子闭环，也不能证明两个版本等价或原差异完全由反馈引起。

固定时间表可能让同一会话的后继与前驱重叠。50 次回放共有 104 次后继发送时前驱仍未结束，涉及 7 个不同请求 ID，无后继先于前驱发出。统一剔除这些 ID 后，每轮剩下相同的 50 条请求，四组平均 TTFT 配对变化依次为 +3.17%、−25.52%、+0.67%、+8.82%。主要判断不变。这是事后筛选，其余请求仍共享原来的队列和缓存环境。

## 回放设计

- 基于 [服务代码 c748d76](https://github.com/Kuron1ko/tinyserve/commit/c748d76e6a0794089f010a2c163aaca114259828)，只增加实验计划和分析工具。用 4 张 RTX 4080 SUPER 并行运行两套 1P1D，GPU 0/1 跑第 1～5 轮，GPU 2/3 跑第 6～10 轮。每套服务各预热一次，每次回放前重置逻辑 KV 缓存。模型为 Qwen2.5-1.5B BF16，NCCL 传 KV，Triton 分页注意力，Decode CUDA Graph，开启宽分块、调度重叠、融合 RMSNorm 与 RoPE。
- 每页 256 token，P、D 的 GPU 池分别为 192、96 页。启用 CPU 缓存时每侧 192 页。每批最多 16 条请求、1,024 token，Prefill chunk 为 512 token，最大上下文 16,384 token。D 的 headroom 为 256 token，压力因子 1.2。
- 对照顺序为 A（仅 GPU 缓存）、B0（V2.0 分层 KV）、B（V2.1 增加 CPU 暂存）、C（V2.2 加入联合抢占与恢复保护）、D（V2.3 加入回访评分）。首组从 A 开始，每轮循环左移一位。第二组将对应轮次顺序反转。每版在每组卡的每个位置各出现一次。五版全部重新实测。
- 固定 FreeInference Agentic Trace 的合成历史。每轮有 12 条首轮和 45 条后继请求，合计 333,928 个输入 token、4,629 个输出 token、4,572 个相邻 token 间隔。种子为 0，30 个根会话/秒仅描述首轮到达。后继请求按[原 V2.1 闭环首轮](V2_AA.md)的计划发送时刻回放，后续输入不依赖本次服务实际输出。
- 原计划 SHA-256 为 `88ee69078e7838ea517cd7eef73880c0445b2e81e6a9f28fb5f7a520cba309b0`。50 次使用的固定计划 SHA-256 都是 `b99ac58c86fcd1615200b5cbece9dde38de6acf0424d442fbcfacc25801822b6`。

## 审计结果

- 共 50 次运行，2,850 条请求全部成功，审计 2,850 次授权、231,450 个输出 token。客户端相对计划发送时刻的偏差 P50 为 0.67 ms，P99 为 2.47 ms，最大 5.11 ms。
- 客户端 token 与对应服务端记录逐条一致。四组相邻版本中每组 570 对输出，分别有 4、1、3、10 对输出摘要不同。输入历史、请求输出长度和计划发送时刻固定。不能声称跨版本逐 token 一致。
- 两套服务均完成 25 次回放，归档校验通过。在本地使用相同来源重新计算，除归档所在路径外，结果与远端逐项相同。

## 复现与核验

先按[原 V2.1 闭环实验](V2_AA.md#复现方法)准备模型、冻结输入、SLO、`tilesOn01.json` 和闭环来源目录。以下命令使用同一个 shell 中的 `$work`。如已有归档，直接把 `closed` 指向原闭环结果目录，保留来源的 `results.jsonl`、`results.summary.json` 和 `results.plan.json`。重新跑一次闭环会改变后继时刻，产生新的时间表。不同时间表的结果应分开报告。

```bash
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
closed="$work/runs"
source_run="$closed/aa01/s0/B/attempt_001/results.jsonl"
mkdir -p artifacts/opt
dest=$(mktemp -d artifacts/opt/fixedAll.XXXXXX)
mkdir "$dest/cache01" "$dest/cache23"
python scripts/v2_fixed_plans.py --matrix artifacts/plans/tilesOn01.json \
    --fixed-arrivals "$source_run" --out "$dest/plans"
TRITON_CACHE_DIR="$PWD/$dest/cache01" python scripts/v2_series.py \
    --config "$dest/plans/fixedAll01.json" --root "$dest/fixedAll01" --devices 0,1 \
    > "$dest/01.log" 2>&1 &
left=$!
TRITON_CACHE_DIR="$PWD/$dest/cache23" python scripts/v2_series.py \
    --config "$dest/plans/fixedAll23.json" --root "$dest/fixedAll23" --devices 2,3 \
    > "$dest/23.log" 2>&1 &
right=$!
status=0
wait "$left" || status=1
wait "$right" || status=1
test "$status" = 0
python scripts/audit_v2_runs.py "$dest/fixedAll01"
python scripts/audit_v2_runs.py "$dest/fixedAll23"
python scripts/compare_v2_fixed.py "$dest/fixedAll01" "$dest/fixedAll23" \
    --source "$source_run" --output "$dest/fixedAll.json"
echo "$dest/fixedAll.json"
```

[生成计划](../scripts/v2_fixed_plans.py)和[对照分析](../scripts/compare_v2_fixed.py)分别负责安排顺序和检查原始记录。已有两组归档时，只需运行最后的对照分析命令。报告中 `runs` 为每次运行的原值，`versions` 为每版十次均值与样本标准差，`pairs` 为相邻版本各轮变化、配对中位数、改善次数与输出摘要差异。原始计划与运行日志留在实验目录。

### 复算重叠请求与 Prefill 实算分组

用所有版本、所有轮次的重叠请求 ID 并集统一剔除，避免不同版本各自剔除后比较对象不同。下方代码的 `same` 和 `diff` 在全部请求上按 P 端实算量是否相同分组。沿用上面的 `dest`。

```bash
python - "$dest" <<'PY'
from pathlib import Path
from statistics import median
import json, sys

runs, skip, lags = {}, set(), []
for p in Path(sys.argv[1]).glob("fixedAll??/fixed*/s0/*/attempt_001/results.jsonl"):
    s, v = p.parts[-5], p.parts[-3]
    rows = {r["client_id"]: r for r in map(json.loads, p.open())}
    hits = {e["rid"]: e["matched_tokens"]
            for e in map(json.loads, (p.parent/"events.jsonl").open())
            if e["kind"] == "cache_lookup" and e["role"] == "P"
            and e.get("reason", "demand") == "demand"}
    values = runs.setdefault(s, {})[v] = {}
    for k, r in rows.items():
        if any(rows[d]["completion_s"] > r["actual_send_s"] for d in r["depends_on"]):
            skip.add(k)
        lags.append(1000*r["dispatch_lag_s"])
        values[k] = (1000*r["token_times_s"][0], r["prompt_tokens"] - hits[r["request_id"]])
from pd.agentic_metrics import quantiles
print(len(skip), quantiles(lags), max(lags))
for a, b in zip(("A","B0","B","C"), ("B0","B","C","D")):
    for group in ("all","exclude","same","diff"):
        rates, deltas = [], []
        for run in runs.values():
            x, y = run[a], run[b]
            ids = [k for k in x if {"all": True, "exclude": k not in skip,
                   "same": x[k][1] == y[k][1], "diff": x[k][1] != y[k][1]}[group]]
            if ids:
                rates.append(100*(sum(y[k][0] for k in ids)/sum(x[k][0] for k in ids)-1))
                deltas.extend(y[k][0]-x[k][0] for k in ids)
        print(a, b, group, len(deltas), median(rates), sum(deltas))
PY
```

### 复算首 token 各阶段

```bash
python - "$dest" <<'PY'
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json, sys
parts = defaultdict(list)
for p in Path(sys.argv[1]).glob("fixedAll??/fixed*/s0/*/attempt_001/results.jsonl"):
    v = p.parts[-3]
    events = defaultdict(dict)
    for e in map(json.loads, (p.parent/"events.jsonl").open()):
        k, rid = e["kind"], e.get("rid")
        t = e.get("time")
        if k == "request":
            events[rid]["submit"] = t
        elif k == "state" and e["state"] == "prefilling" and e["role"] == "P":
            events[rid]["admit"] = t
        elif k == "prefill_step":
            events[rid].setdefault("start", e["start_s"])
            events[rid]["end"] = t
        elif k == "token" and e["index"] == 0:
            events[rid]["first"] = t
    for r in map(json.loads, p.open()):
        d = events[r["request_id"]]
        ts = [d[k] for k in ("submit","admit","start","end","first")]
        assert ts == sorted(ts), ts
        times = [1000*(b-a) for a,b in zip(ts, ts[1:])]
        parts[v].append(times+[1000*r["token_times_s"][0]-sum(times)])
for v in ("A","B0","B","C","D"):
    print(v, len(parts[v]), [round(mean(x),2) for x in zip(*parts[v])])
PY
```
