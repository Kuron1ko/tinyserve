# V2.1 固定请求到达时间的 A/A 实验

**固定时间表后，TTFT 跨轮波动明显缩小。** 每轮平均 TTFT 的样本标准差从 48.48 降到 26.98 ms，各轮 TTFT P99 的标准差从 328.63 降到 43.50 ms。相同后续请求的实际发送时刻跨轮极差中位数从 401.55 降到 0.91 ms。

这组实验只改变客户端如何确定下一条请求的发送时刻。它说明多轮反馈是本次负载的波动来源之一。实验没有更改服务、驱逐或调度策略，也没有运行 V2.2。

## 哪些条件相同

原组为[闭环 A/A 的十轮](V2_AA.md)，新组为同一台机器上紧接着执行的十轮开环回放。两组各用一个预热服务，轮间重置逻辑 KV 缓存，使用相同的 V2.1 服务源码、模型、参数、GPU 0/1、种子 0 和 30 个根会话/秒。GPU 2、3 均空闲。每轮 12 条首轮请求、45 条后继请求，共 333,928 个输入 token 和 4,629 个输出 token。

- **闭环**用前驱实际完成时刻加工具等待时间决定后继到达时刻。多前驱还要等其他依赖。
- **固定时间表**选用原组第 1 轮的 `planned_arrival_s`，排除原客户端发送偏差。按 `client_id` 关联 57 条请求，从每次回放开始计时。后继到达时刻不再随本轮的完成时刻变化。各请求使用完整、独立冻结的合成历史。
- 由[客户端](../bench_agentic.py)核验原计划、请求内容、时间和完成状态，把固定时刻写入新计划并保留原依赖。两种模式使用不同的计划摘要。未指定 `--fixed-arrivals` 时继续执行闭环回放。
- 原计划摘要为 `88ee69078e7838ea517cd7eef73880c0445b2e81e6a9f28fb5f7a520cba309b0`。开环十轮计划摘要均为 `b99ac58c86fcd1615200b5cbece9dde38de6acf0424d442fbcfacc25801822b6`。逐条比对了固定计划与第 1 轮原始记录，全部一致。新组 570 个请求、570 次授权和 46,290 个输出 token 通过审计，没有请求失败、重试或倒序发送。一个后继请求在不同轮次产生了不同的输出摘要，冻结的后续输入与输出目标长度不受影响。

## 两组各十轮的比较

箭头从闭环指向固定时间表。先对每轮的 57 条请求统计，再计算十轮的均值、样本标准差和变异系数。后者为样本标准差除以均值。命中率使用确认命中的 token 数除以全部输入 token 数，其标准差单位为百分点。前向暂停是准入暂停的子集。

| 指标 | 均值 | 样本标准差 | 变异系数 | 固定时刻范围 |
|---|---:|---:|---:|---:|
| 平均 TTFT（ms） | 586.97 → 567.98 | 48.48 → 26.98 | 8.26% → 4.75% | 530.69～616.80 |
| TTFT P50（ms） | 376.46 → 372.93 | 42.11 → 17.32 | 11.19% → 4.64% | 346.18～403.03 |
| TTFT P95（ms） | 1937.65 → 1922.55 | 253.23 → 80.22 | 13.07% → 4.17% | 1843.38～2094.55 |
| TTFT P99（ms） | 2246.13 → 2081.54 | 328.63 → 43.50 | 14.63% → 2.09% | 2040.40～2180.10 |
| P 命中率 | 69.92% → 68.74% | 1.02 → 0.77 | 1.46% → 1.12% | 67.39%～69.99% |
| D 命中率 | 40.36% → 41.23% | 1.49 → 1.20 | 3.70% → 2.92% | 39.71%～42.93% |
| P 实算 token | 100430.4 → 104398.4 | 3410.0 → 2563.4 | 3.40% → 2.46% | 100200.0～108904.0 |
| 准入暂停（s） | 3.278 → 3.855 | 1.302 → 0.501 | 39.73% → 13.00% | 3.503～4.782 |
| 前向暂停（s） | 2.478 → 2.868 | 1.236 → 0.520 | 49.90% → 18.13% | 2.552～4.029 |
| 输出 token/s | 229.48 → 227.93 | 4.75 → 0.04 | 2.07% → 0.02% | 227.82～227.97 |

每轮的 57 个样本中只有最慢两条决定 P99。观察到 P99 波动收窄时，也要关注它们是否来自同一批请求。十轮合计 20 个最慢两条的位置中，闭环被 7 个不同请求占据，固定后只有 5 个，且其中 15 个位置来自同两个请求。

**解读限制。** 准入和前向暂停的变异系数都下降了，但平均暂停时间分别增加 17.62% 和 15.75%。每轮的最后一次计划发送都在约 18.74 秒，整轮耗时 20.30～20.32 秒。固定的发送节奏限制了实测吞吐，不能把其波动极小解释成容量提升。十轮复用一个模板，两组先后运行，尚未检验不同模板和其他种子。

## 固定时刻逐轮结果

TTFT 单位为 ms。暂停单位为秒。重叠数为本轮前驱尚未完成就发出的后继请求数。

| 轮次 | 平均 TTFT | TTFT P99 | P 命中率 | D 命中率 | 准入暂停 | 前向暂停 | 重叠数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 556.95 | 2085.37 | 68.92% | 40.32% | 3.542 | 2.601 | 0 |
| 2 | 551.93 | 2053.21 | 69.15% | 40.86% | 3.503 | 2.552 | 1 |
| 3 | 565.09 | 2046.62 | 69.07% | 40.09% | 3.601 | 2.740 | 0 |
| 4 | 616.80 | 2180.10 | 69.99% | 42.32% | 4.782 | 4.029 | 2 |
| 5 | 567.72 | 2062.23 | 67.39% | 41.01% | 3.881 | 2.619 | 1 |
| 6 | 530.69 | 2040.40 | 68.08% | 42.93% | 3.547 | 2.596 | 0 |
| 7 | 561.97 | 2067.13 | 68.46% | 39.71% | 3.784 | 2.616 | 1 |
| 8 | 552.34 | 2052.48 | 69.23% | 42.01% | 3.535 | 2.578 | 1 |
| 9 | 562.75 | 2119.78 | 69.15% | 40.17% | 3.602 | 2.712 | 1 |
| 10 | 613.61 | 2108.06 | 67.92% | 42.85% | 4.777 | 3.638 | 2 |

## 固定时间表消除了哪些变化

| 同一请求跨十轮的变化 | 闭环 | 固定时间表 |
|---|---:|---:|
| 45 条后继的发送时刻极差中位数 | 401.55 ms | 0.91 ms |
| 45 条后继的发送时刻最大极差 | 3,471.96 ms | 2.83 ms |
| 45 条后继的 TTFT 极差中位数 | 426.74 ms | 107.26 ms |
| 后继 P 实算长度发生变化 | 20/45 | 17/45 |
| 后继 D 命中长度发生变化 | 37/45 | 22/45 |
| 12 条首轮的 TTFT 极差中位数 | 112.06 ms | 214.71 ms |

固定后客户端实际发送相对计划的延迟 P50 为 0.72 ms、P99 为 3.00 ms、最大为 4.62 ms。仍有 17 条后继的 P 实算量变化。说明给定同一份到达时间表，服务内部仍可能产生不同的拼批和缓存命中。首轮请求的波动也没有同步下降。

**重叠检查。** 450 条后继中，181 条早于按本轮完成时间和原工具间隔推算的时刻，其中 9 条在前驱完成前发出，占 2.00%。它们来自两个请求，最大重叠约 326 ms。原依赖关系中的前后顺序在服务入口、P 查找和 D 查找均未反转。

作为敏感性检查，同时从两组的每一轮剔除这两个请求，每轮保留相同的 55 条。平均 TTFT 的变异系数从 8.41% 降到 4.73%，P99 的变异系数从 14.60% 降到 2.06%。这只能检查它们对汇总值的直接影响，不能消除当时的并发对其他请求的间接影响。正式结果使用全部 57 条请求。

## 如何看原来的 +12.05%

固定后，平均 TTFT 在任意两轮间的绝对变化率中位数从 6.96% 降到 3.85%。按先后顺序计算，最大上涨仍有 15.62%，最大下降为 13.96%。这些组合共享同一批测量，无法视为独立重复。原来的 +12.05% 来自五个种子各自的 B → C 变化率中位数。本次单种子 B → B 只能说明固定时刻改善了重复性，不能判定 V2.2 是否稳定变慢。后续若要区分版本影响，可让两版共用同一时间表，在相同硬件上交替运行。真实多轮体验仍应以保留依赖的闭环为准。

后续已完成[五个版本的固定到达对照](V2_FIXED_VERSIONS.md)。V2.1 和 V2.2 的平均 TTFT 配对变化率中位数为 +0.15%，统一剔除前驱重叠的请求后为 +0.67%。该结果只覆盖同一张种子 0 时间表。

## 复现与复算

先按[闭环 A/A 实验](V2_AA.md#复现方法)生成只包含 V2.1 的 10 轮数据。如果已保存原始目录，无需再次运行闭环。以下命令在项目根目录执行，沿用该实验中 `work` 指向的目录，或将 `closed` 改为包含闭环 `matrix.json` 的路径。用于固定到达时刻的源文件必须保留同名的 `.summary.json`。

```bash
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
closed="$work/runs"
source_run="$closed/aa01/s0/B/attempt_001/results.jsonl"
dest=$(mktemp -d artifacts/opt/aaFixed01.XXXXXX)
export TRITON_CACHE_DIR="$PWD/$dest/triton"
mkdir "$TRITON_CACHE_DIR"
python scripts/v2_repeat.py plan artifacts/plans/tilesOn01.json \
    --suite gpu --count 10 --seed 0 --fixed-arrivals "$source_run" --output "$dest/matrix.json"
python scripts/v2_series.py --config "$dest/matrix.json" --devices 0,1 --root "$dest/runs"
python scripts/audit_v2_runs.py "$dest/runs"
python scripts/v2_repeat.py report "$dest/runs" --output "$dest/fixed.json"
python scripts/v2_repeat.py report "$closed" --output "$dest/closed.json"
```

如果重新生成原始闭环，第一轮完成时间将改变，新时间表的摘要也会改变。原始日志保留在实验目录，未提交到 Git。使用同一个模板才能直接比较两次开环回放。每轮的 `overlapping_dependencies` 为前驱未完成的后继数，`out_of_order_sends` 为前驱尚未发出的后继数，`dispatch_lag_ms` 为客户端发送偏差统计。

以下脚本从两边已完成的回放目录复算统计，先核对源时间表与所有固定计划，再检查依赖重叠和剔除相同请求后的敏感性。使用 `$closed`、`$dest` 和上面命令相同的取值。

```bash
python - "$closed" "$dest/runs" <<'PY'
from pathlib import Path
import sys
from scripts.v2_repeat import read_rows, distribution, stats

def collect(path):
    files = sorted(Path(path).glob("aa*/s0/B/attempt_001/results.jsonl"))
    assert len(files) == 10
    return [{r["client_id"]: r for r in read_rows(f)} for f in files]

closed, fixed = map(collect, sys.argv[1:])
template = {k: r["planned_arrival_s"] for k,r in closed[0].items()}
skipped = set()
ahead = 0
lag = []
for group in fixed:
    assert {k: r["planned_arrival_s"] for k,r in group.items()} == template
    for key, row in group.items():
        lag.append(1000 * row["dispatch_lag_s"])
        deps = [group[d]["completion_s"] for d in row["depends_on"]]
        if not deps:
            continue
        due = max([deps[0] + row["dependency_wait_s"], *deps[1:]])
        ahead += int(row["actual_send_s"] + 1e-5 < due)
        if row["actual_send_s"] + 1e-5 < max(deps):
            skipped.add(key)
print("lag ms", distribution(lag), "early", ahead, "overlapping IDs", len(skipped))
for group in (closed, fixed):
    for mask in (set(), skipped):
        results = [distribution(v["ttft_ms"] for k,v in r.items() if k not in mask) for r in group]
        print(results[0]["n"], {k: stats([d[k] for d in results]) for k in ("mean","p99")})
PY
```
