# V2.0 预填充背压恢复阈值

## 为什么单独测这个参数

V2.0 主组曾采到 80 个 P 已暂停且有新请求等待的时刻，其中 20 个时刻的待交接 KV 已回落到 224 MiB 以内。250 ms 一次的采样只能提出假设。要知道提前放行能否缩短 TTFT，需要记录门控状态的每一次切换，并检查更早提交的请求是否在 D 等更久。

[实验实现](https://github.com/Kuron1ko/tinyserve/commit/7ef25581b47aa0d80fbc24f9c9b485dfd01ae1d8)使用已有的 `--resume-kv-bytes`。两组在待交接 KV **严格大于 256 MiB** 时暂停，在 **小于等于 128 MiB 或 224 MiB** 时恢复，默认仍为 128 MiB。每个物理页只计一次，统计待确认页，包含可能由 D 前缀命中抵扣的部分。它不等于线上传输了多少字节，也不等于 GPU 已占显存。单个前向可以使累计值超过阈值。

- **准入暂停**阻止新的普通请求进入 P，已授权任务和紧急重建仍可继续。因此还要单独统计 **前向暂停**。后者是前者的子区间，二者时长不能相加。一次准入暂停内可以多次暂停或恢复前向。
- [事件记录](../pd/v2_workers.py)在采样限流前发出 `p_backpressure`。任一状态变化时记录同机单调时钟、两个门的当前状态、待确认字节数、等待数量和两个阈值。重置后从两个门都开放开始。[分析工具](../scripts/analyze_v2_backpressure.py)重放高低阈值校验每次切换。未闭合区间单列并使检查失败。没有该事件的旧服务日志不能用来推断暂停时长。
- 请求级分解只用于未发生抢占的组。服务端从全局接入开始依次划分为等 P 准入、申请传到 D、等待 D 决策、授权后剩余的 P 计算、交接、CPU 暂存等待及提升、提交至首 token。与 D 决策并行的 P 计算全算在等待 D 的区间。客户端 TTFT 还包含网络和服务外层的时间。P 暂停与请求等待的重叠只用来解释等待，不能再加一次。
- 同时保留 P 的 FIFO、紧急重建预留、D 授权规则、整页交接、固定 headroom 和所有驱逐策略。沿用 [RMSNorm 主组](V2_RMS.md#服务回放口径)，开启两种融合，使用原版 Triton 逐页提交。每个版本每侧五轮，每轮 57 条请求。0/1 号卡跑种子 0～2，先 128 后 224。2/3 号卡跑种子 3、4，顺序相反。每次切换重启服务，各版本在同一服务内轮换和重置。没有将旧 RMSNorm 的结果作为本轮的对照。

## 主压力组的直接对照

每行固定版本，只把恢复点从 128 MiB 提到 224 MiB。A 仅保留 GPU 历史，B0、B、C、D 依次为 V2.0、V2.1、V2.2、V2.3。按[统一约定](V2_OPTIMIZATION.md#判读约定)，吞吐越高越好，时延越低越好。变化率为五个同卡同种子配对的中位数，改善超过 5% 且至少 4/5 同向才标粗。升高超过 5% 的时延列作回归。

| 版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A | +0.49% | +5.53% / +8.78% | −0.34% / −0.62% | −0.13% / +6.69% |
| B0 | +0.49% | −3.91% / −6.15% | −0.22% / +0.18% | +0.19% / −0.40% |
| B | −0.56% | −3.09% / +4.08% | +0.07% / +3.06% | −0.07% / −3.82% |
| C | +1.22% | −3.15% / +3.60% | +0.15% / −1.99% | +0.01% / +0.26% |
| D | −0.98% | **−6.34%** / −1.43% | +0.12% / −2.78% | +0.45% / +1.77% |

**V2.0。** TTFT 均值和 P99 各有 3/5 改善。五轮 P99 分别变化 +7.81%、+15.79%、−12.73%、−6.15%、−25.25%。方向不够稳定。吞吐和生成指标变化不到 0.5%。

**V2.3。** 平均 TTFT 有 4/5 改善，唯一退化的一轮上升 12.01%。这是主组唯一达到筛选标准的同版本改善。A 有 4/5 轮 TTFT 均值和 P99 升高，TPOT P99 也发生回退，不能统一上调阈值。

50 轮、2,850 条请求均成功，231,450 个输出 token 通过审计。1,425 对中有 1,400 对贪心输出序列完全相同。其余 25 对中，22 对在第 1 个 token 分叉，3 对在第 4 个分叉。取两侧各自记录的形状重放，50 个输出片段均复现，未替代 D 常驻页。复验范围限于生成形状，不能代替搬运字节、时序或完整输出的校验。

## 暂停变化与等待转移

五轮累计，单元格为“次数 / 秒数”。全部区间都已闭合。最后一列只报告切换时刻观察到的最大待确认量。

| 版本 | 128 准入 | 224 准入 | 128 前向 | 224 前向 | 切换点最大值 MiB，128 → 224 |
|---|---:|---:|---:|---:|---:|
| A | 81 / 46.57 | 113 / 47.56 | 115 / 34.25 | 140 / 36.06 | 609 → 728 |
| B0 | 63 / 39.23 | 83 / 36.69 | 83 / 31.40 | 96 / 30.84 | 567 → 560 |
| B | 44 / 18.52 | 60 / 15.23 | 52 / 13.54 | 67 / 10.07 | 511 → 476 |
| C | 49 / 22.18 | 60 / 19.02 | 58 / 17.10 | 71 / 13.05 | 623 → 511 |
| D | 44 / 16.52 | 59 / 16.38 | 50 / 11.80 | 67 / 11.42 | 497 → 497 |

下表每列取每版每侧 285 条请求的算术平均，单位 ms。阶段只列关键几项。它们与上表的进程累计时长以及首表的配对变化率口径不同。

| 版本 | 等 P 准入 | 其中与暂停重叠 | 等 D 决策 | 授权后剩余 P 计算 | 暂存至提交 | 客户端 TTFT |
|---|---:|---:|---:|---:|---:|---:|
| A | 213.99 → 213.23 | 172.49 → 167.55 | 324.98 → 387.15 | 146.11 → 140.73 | 0 → 0 | 781.32 → 847.09 |
| B0 | 209.66 → 203.20 | 159.56 → 148.97 | 346.70 → 344.93 | 132.27 → 120.80 | 0 → 0 | 758.94 → 740.99 |
| B | 101.13 → 100.27 | 45.90 → 35.26 | 106.88 → 139.60 | 189.27 → 186.82 | 124.21 → 109.89 | 611.39 → 627.74 |
| C | 117.20 → 95.23 | 56.68 → 32.89 | 138.63 → 147.58 | 194.57 → 186.89 | 119.04 → 123.34 | 666.69 → 648.41 |
| D | 120.47 → 114.26 | 62.46 → 55.56 | 105.75 → 126.87 | 193.37 → 180.32 | 116.57 → 97.73 | 625.66 → 608.62 |

1. 阈值间隔从 128 缩小到 32 MiB，所有版本的暂停次数都增加。B0 的准入暂停合计缩短 2.54 秒，前向暂停只缩短 0.56 秒。每条请求平均少等 6.46 ms 准入，D 决策等待基本不变。
2. 同一会话内的收益不一定累积。B0 的 `e0d3c6…-5` 五轮平均 TTFT 缩短约 630 ms，`e0d3c6…-6` 却增加约 750 ms。后一条的 P 准入和 D 决策等待分别增加约 374 和 402 ms。但后一条平均提前 1,183 ms 发出，首 token 在整轮时间轴上仍提前约 434 ms。整条根会话在五轮都更早完成，配对时长差的中位数为 −327 ms。这说明只看后续请求自身的 TTFT 会错过上轮完成得更早这一影响。
3. A 的 D 决策平均多等 62.17 ms。B 的 D 决策平均多等 32.72 ms，种子 3 的 TTFT 均值升高 22.47%，足以让合并均值和配对中位数方向相反。对 D 版而言，D 决策也多等 21.12 ms，但暂存至提交缩短 18.84 ms，授权后剩余 P 计算缩短 13.05 ms。仅看 P 暂停时长会漏掉这些变化。

以每个根会话的计划到达为起点、最后一个依赖请求的完成为终点，逐轮求 12 个根会话的平均用时。128 → 224 MiB 下，A、B0、B、C、D 的配对变化率中位数依次为 +1.64%、−1.03%、−0.73%、−0.79%、−1.30%。均未超过 5% 筛选线。

## 同一恢复阈值下的相邻版本

128 MiB 的新对照组。

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | −2.56% | −4.02% / +0.39% | +0.31% / −1.30% | +0.59% / +2.64% |
| B0 → B | +3.97% | **−21.49%** / −4.38% | +0.65% / +1.64% | +0.85% / −0.08% |
| B → C | −1.15% | +6.32% / +0.09% | −0.62% / +2.52% | −0.04% / −2.91% |
| C → D | +1.55% | −6.88% / +1.99% | −0.03% / +0.35% | −0.35% / +1.37% |

224 MiB 的实验组。

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | −2.56% | **−13.31%** / **−22.28%** | +0.64% / +1.09% | +0.94% / −3.28% |
| B0 → B | +0.44% | **−16.57%** / +4.42% | +0.10% / −0.34% | +0.46% / **−5.79%** |
| B → C | +0.80% | +5.03% / +5.72% | +0.01% / −1.64% | +0.55% / +2.14% |
| C → D | −0.98% | **−8.78%** / **−9.44%** | +0.02% / −0.09% | −0.18% / +0.72% |

A → B0 在 224 MiB 下的 TTFT P99 降幅 22.28% 包含 A 变慢的影响，不能当作 B0 自身上调阈值的收益。B0 → B 的平均 TTFT 在两种阈值下均有 5/5 改善。两组主压力回放均未触发抢占，B → C 的差异不能归因于抢占算法。C → D 在 224 MiB 下的 TTFT 均值和 P99 各有 4/5 轮下降，仍需独立回访验证。

## 独立回访复验

主组中 V2.3 提前恢复后平均 TTFT 有 4/5 改善，因此追加独立回访。使用与 [RMSNorm 独立组](V2_RMS.md#独立回访)相同的另 17 个根会话，只重跑 C 与 D，换用同一版带门控记录的服务。每轮 85 个请求。0/1 号卡跑种子 0、1，先 224 后 128。2/3 号卡跑种子 2～4，顺序相反。两侧均关闭单页启动器缓存，矩阵只改阈值。测试衡量这些已冻结会话上的表现，未额外选取新的样本。

固定版本，128 → 224 MiB。

| 版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| C | −0.31% | **−6.43%** / +0.57% | +0.55% / −0.80% | +0.24% / +2.78% |
| D | −0.93% | +5.82% / +8.74% | −0.15% / +0.26% | +0.27% / +3.47% |

固定阈值，V2.2 → V2.3。

| 阈值 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| 128 MiB | +0.85% | **−8.91%** / **−7.08%** | +0.22% / −0.36% | +0.36% / +0.27% |
| 224 MiB | +0.05% | +1.72% / +5.18% | −0.05% / +3.85% | −0.08% / +0.75% |

- V2.2 上调阈值后，平均 TTFT 五轮全部缩短。累计准入暂停从 80 次、34.39 秒变为 122 次、31.24 秒。每请求平均等 P 准入从 610.71 降至 522.85 ms。
- **V2.3 的主组收益没有复现。** 上调阈值后，平均 TTFT 4/5 轮升高，P99 五轮分别升高 16.33%、8.67%、15.23%、8.74%、5.73%。累计准入暂停从 81 次、29.84 秒增至 125 次、32.08 秒，前向暂停从 112 次、12.44 秒增至 150 次、13.13 秒。窗口全部闭合。
- V2.3 合并每侧 425 条请求后，等 P 准入从 504.54 增至 520.97 ms，等 D 决策从 163.59 增至 182.08 ms，交接从 94.30 增至 120.09 ms。三段合计多出 60.71 ms，客户端 TTFT 均值从 1,056.99 增至 1,120.27 ms。这里的交接取最后一个 P 步和授权二者更晚者，计到进入暂存等待或提交，包含软件等待。
- 在 128 MiB 下，C → D 的 TTFT 均值、P99 在这次独立组都下降，而[上一批同样恢复点的独立回访](V2_RMS.md#独立回访)分别升高 3.24%、7.80%。两批服务代码的诊断事件与执行时序有差异。不得只保留较好的那次，或据此宣称 V2.3 稳定优于 V2.2。

**P 排队期间的前缀损失。** 按同机单调时钟合并 global 的请求接入记录和 P 的位置变更。在接入时统计本地 L1 或 L2 仍有副本的最长连续前缀，截到本次允许复用的页数。若其中一页在接入后、P 首次取得命中引用前被 L2 驱逐，且正式查询时两个层级都没有副本，则计一次损失。未命中任何页时使用查询时刻作终点。下表的命中页包含接入后才出现的页，因此不能简单用接入页数减去损失推导命中数。页次按请求计算，多个请求可能重复计入同一物理页。

| 阈值及版本 | 到达时 P 连续前缀页次 | P 实际命中页次 | 排队期间 L2 损失页次 | 受影响请求 | `c3bd6d…-1` 实际命中页次 |
|---|---:|---:|---:|---:|---:|
| 128 MiB，C | 5,906 | 4,788 | 622 | 54 | 50 |
| 128 MiB，D | 5,859 | 4,846 | 567 | 52 | 57 |
| 224 MiB，C | 5,869 | 4,872 | 595 | 50 | 46 |
| 224 MiB，D | 5,799 | 4,740 | 519 | 45 | 42 |

D 提前恢复后，排队期间损失减少 48 页次，但到达时可见的前缀已少 60 页次，实际命中少了 106 页次。先前观察到的慢请求 `c3bd6d…-1` 也少命中 15 页。只用排队时驱逐次数解释尾延迟并不充分。后续分析应按同一会话拆开“到达前已缺失”“排队期间被逐出”“查询时存在但未复用”三种情况。

**决定。** 继续使用 128 MiB。224 MiB 保留为显式实验参数。它让 P 更频繁地暂停和恢复，在两批会话中对部分版本有益，但 V2.3 的独立回访出现清晰回归。本次未改变请求排序、抢占、缓存打分或默认准入策略。

### 为什么同一段前缀要分开追踪 P 和 D 的页来源

20 轮、1,700 个请求全部成功，114,440 个输出 token 通过审计。850 对请求有 830 对贪心输出完全相同。其余 20 对的 40 个形状中，15 个涉及 D 常驻前缀。最初用 P 前缀代替 D 的常驻页，在首个分叉位置复现了 39/40。

唯一例外是 `revisitHigh23` 的 V2.3、种子 2、`4f8517…-1`。服务记录前两个 token 为 `[324, 632]`，旧复验返回 `[324, 2356]`。按 worker、物理页号和分配代次关联 `cache_ref` 命中与申请，看到两个差异。

1. 逻辑第 5 页在 P 来自 `572b76…-0`，在 D 来自 `795cee…-0`。只在最后一次 prefill 后、第一次 decode 前换入 D 的来源，第二个 token 仍是 2356。
2. 逻辑第 6 页在本会话前一轮也计算过，但本轮 P 命中的是 `572b76…-0` 发布的页。继续按实际来源重建这页后，第二个 token 为 632，复验时 632 和 2356 的 logits 同为 7.71875。把所有形状重新执行，40/40 的分歧片段都复现，另外 39 个形状的报告未变。

[复验脚本](../scripts/refine_v2_resident.py)只接收有直接 L1 命中和 GPU 授权证据的页，按冻结输入校验生产者前缀及其实际计算范围。修正的是离线重放的页来源，没有改服务、请求或计时数据。L2 回迁等未追溯的页仍使用重建前缀，不能证明所有物理副本逐字节相同。不同次回放可能在不同位置分叉，下方对指定请求的修正只适用于出现相同差异和来源证据的日志。

## 复算

按 [RMSNorm 实验](V2_RMS.md#复算)准备相同环境和冻结输入。输出目录需要是新目录。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/v2_plans.py --optimization
o=artifacts/opt/out
mkdir -p "$o"
run_threshold() {
    cards=$1
    shift
    for tag in "$@"; do
        python scripts/v2_series.py --devices "$cards" \
            --config "artifacts/plans/$tag.json" --root "$o/$tag"
        python scripts/audit_v2_runs.py "$o/$tag"
    done
}
run_threshold 0,1 resumeLow01 resumeHigh01 & left=$!
run_threshold 2,3 resumeHigh23 resumeLow23 & right=$!
wait "$left"
wait "$right"
for arm in resumeLow resumeHigh; do
    roots=("$o/${arm}01" "$o/${arm}23")
    python scripts/compare_v2_latency.py "${roots[@]}" --merge-seeds --suites gpu \
        --versions A B0 B C D --output "$o/$arm-report.json"
    python scripts/analyze_v2_backpressure.py "${roots[@]}" --requests --output "$o/$arm-pressure.json"
    python scripts/analyze_v2_fifo_pressure.py "${roots[@]}" --suites gpu --output "$o/$arm-waiters.json"
done
pairs=("$o/resumeLow01" "$o/resumeHigh01" --also-pair "$o/resumeLow23" "$o/resumeHigh23")
python scripts/compare_v2_trials.py "${pairs[@]}" --suite gpu --versions A B0 B C D \
    --allow-setting resume_kv_bytes --output "$o/resume-paired.json"
python scripts/prepare_v2_rope_rows.py --resume-kv "${pairs[@]}" \
    --export-plan "$o/resume_shapes.json" --export-expected "$o/resume_expected.json"
if python -c 'import json,sys;sys.exit(not bool(json.load(open(sys.argv[1]))))' "$o/resume_shapes.json"; then
    CUDA_VISIBLE_DEVICES=2 python scripts/prepare_v2_rope_rows.py --resume-kv \
        --plan "$o/resume_shapes.json" --output "$o/resume_replay.json"
    python scripts/prepare_v2_rope_rows.py --resume-kv \
        --report "$o/resume_replay.json" --expected "$o/resume_expected.json"
fi
python - "$o" <<'PY'
import json,sys,statistics
from pathlib import Path
o=Path(sys.argv[1])
for tag in ("resumeLow","resumeHigh"):
 d=json.loads((o/f"{tag}-pressure.json").read_bytes())
 assert not d["unfinished_runs"]
 print(tag,d["pending_limit_bytes"],d["resume_kv_bytes"])
 for name, result in d["versions"].items():
  s=result["totals"]
  print(name,[(s[k]["count"],round(s[k]["total_ms"]/1000,2)) for k in ("admission","forward")],
        s["max_pending_kv_bytes"]//(1<<20))
  rows=[v for seed in result["seeds"].values() for v in seed["requests"].values()]
  print({k:round(statistics.mean(r[k] for r in rows),2) for k in rows[0] if k.endswith("_ms")})
PY
python - "$o" <<'PY'
import json, sys
from pathlib import Path
from statistics import mean, median
from scripts.compare_v2_sessions import timeline, compare
o=Path(sys.argv[1])
d=json.loads((o/"resume-paired.json").read_bytes())
for version,v in d["versions"].items():
    pairs={}
    for p in d["pairs"]:
        for seed in p["seeds"]:
            paths=[Path(root)/v["seeds"][str(seed)][side]["directory"]/"results.jsonl"
                   for root,side in zip(p["roots"],("before","after"))]
            pairs[seed]=[timeline(list(map(json.loads,f.open("rb")))) for f in paths]
    s=compare(pairs)
    x=s['mean_root_ms']
    print(version,"root",round(x['paired_pct'],2),x['improved'])
    if version=="B0":
        for rid,r in s['roots'].items():
            if rid.startswith('e0d3c6'):
                print("root delta",round(r["delta_ms"]),r["improved"])
        for k in (5,6,7):
            steps=[(x,y) for a,b in pairs.values() for cid,x in a["requests"].items()
                   if cid.startswith("e0d3c6") and cid.endswith(f"-{k}") for y in (b["requests"][cid],)]
            print(k,[round(mean(y[key]-x[key]for x,y in steps),1)
                     for key in ("send_ms","ttft_ms","first_ms","end_ms")])
PY
```

`versions.<版本>.totals` 中的 `admission` 和 `forward` 分别包含次数和毫秒数。`seeds.<种子>.requests` 按客户端 ID 对齐，`admission_paused_ms` 为接入至准入间与暂停重叠的部分。与多个请求重叠的同一段暂停对每条请求都计入，因此单请求平均值不能由进程暂停总时长直接相除。

## 独立回访复验命令

主组跑完后，在同一 Bash 会话中执行。读取 `rmsReturn01`、`rmsReturn23` 的冻结回访计划，分别生成 128 和 224 MiB 的 C、D 版本矩阵，反转两对卡各自的阈值运行顺序。使用独立结果目录。

```bash
python - "$o" <<'PY'
from pathlib import Path
import sys, json
for suffix in ("01","23"):
    for t, mib in (("Low",128),("High",224)):
        cfg=json.loads(Path(f"artifacts/plans/rmsReturn{suffix}.json").read_bytes())
        cfg["resume_kv_bytes"]=mib << 20
        cfg["suites"][0]["variants"]=["C","D"]
        with (Path(sys.argv[1])/f"revisit{t}{suffix}.json").open("x") as out:
            json.dump(cfg,out)
PY
run_revisit() {
    cards=$1
    shift
    for tag in "$@"; do
        python scripts/v2_series.py --devices "$cards" --config "$o/$tag.json" --root "$o/$tag"
        python scripts/audit_v2_runs.py "$o/$tag"
    done
}
run_revisit 0,1 revisitHigh01 revisitLow01 & left=$!
run_revisit 2,3 revisitLow23 revisitHigh23 & right=$!
wait "$left"
wait "$right"
for arm in revisitLow revisitHigh; do
    roots=("$o/${arm}01" "$o/${arm}23")
    python scripts/compare_v2_latency.py "${roots[@]}" --merge-seeds --suites gpu \
        --versions C D --output "$o/$arm-report.json"
    python scripts/analyze_v2_backpressure.py "${roots[@]}" --versions C D \
        --requests --output "$o/$arm-pressure.json"
done
pairs=("$o/revisitLow01" "$o/revisitHigh01" --also-pair "$o/revisitLow23" "$o/revisitHigh23")
python scripts/compare_v2_trials.py "${pairs[@]}" --suite gpu --versions C D \
    --allow-setting resume_kv_bytes --output "$o/revisit-paired.json"
python scripts/prepare_v2_rope_rows.py --resume-kv "${pairs[@]}" \
    --export-plan "$o/revisit_shapes.json" --export-expected "$o/revisit_expected.json"
if python -c 'import json,sys;sys.exit(not bool(json.load(open(sys.argv[1]))))' "$o/revisit_shapes.json"; then
    CUDA_VISIBLE_DEVICES=2 python scripts/prepare_v2_rope_rows.py --resume-kv \
        --plan "$o/revisit_shapes.json" --output "$o/revisit_replay.json"
    if ! python scripts/prepare_v2_rope_rows.py --resume-kv \
        --report "$o/revisit_replay.json" --expected "$o/revisit_expected.json"; then
        # 仅当未复现项与本轮同名，且分配记录可证明这页的两端来源时执行。
        sample=resume_kv_bytes/D/s2/4f8517-1/224MiB
        python - "$o" "$sample" <<'PY'
from scripts.prepare_v2_rope_rows import summarize, read
import sys
from pathlib import Path
p=Path(sys.argv[1])
result=summarize(read(p/"revisit_replay.json"),read(p/"revisit_expected.json"))
if result["unreproduced"] != [sys.argv[2]]:
    raise SystemExit("Check the physical page lineage for this new run")
PY
        python scripts/refine_v2_resident.py "$o/revisitHigh23/gpu/s2/D/attempt_001" \
            --case "$sample" --plan "$o/revisit_shapes.json" --page 4 --output "$o/revisit_exact.json"
        CUDA_VISIBLE_DEVICES=2 python scripts/prepare_v2_rope_rows.py --resume-kv \
            --plan "$o/revisit_exact.json" --output "$o/revisit_exact_replay.json"
        python scripts/prepare_v2_rope_rows.py --resume-kv \
            --report "$o/revisit_exact_replay.json" --expected "$o/revisit_expected.json"
    fi
fi
python - "$o" <<'PY'
from collections import Counter
from pathlib import Path
import json,sys
o=Path(sys.argv[1])
def lifetime(file):
    keep={"request","location","cache_ref","cache_lookup","cache_evict"}
    with file.open("rb") as f:
        events=[e for e in map(json.loads,f) if e.get("role") in ("global","P") and e["kind"] in keep]
    resident={1:set(),2:set()}
    eviction, arrivals, first, measured = {}, {}, {}, {}
    for e in sorted(events,key=lambda e:e["time"]):
        k,t,r=e["kind"],e["time"],e.get("rid")
        if k=="location":
            pool=resident[e["level"]]
            (pool.add if e["present"] else pool.remove)(e["key"])
        elif k=="cache_evict":
            eviction[e["key"]]=(e["level"],t)
        elif k=="request":
            arrivals[r]=(t,e["client_id"],resident[1]|resident[2])
        elif k=="cache_ref" and e["action"]=="hit":
            first.setdefault(r,t)
        elif k=="cache_lookup":
            start,client,before=arrivals[r]
            keys=e["keys"][:e["limit"]]
            prefix=next((i for i,key in enumerate(keys) if key not in before),len(keys))
            hits=e["l1_pages"]+e["l2_pages"]
            lost=0
            for key in keys[hits:prefix]:
                lev,when=eviction.get(key,(0,0))
                if (lev==2 and start<=when<=first.get(r,t)
                        and key not in resident[1] and key not in resident[2]):
                    lost+=1
            assert client not in measured
            measured[client]=Counter(arrival=prefix,hits=hits,lost=lost,affected=int(lost>0))
    assert len(measured)==len(arrivals)==85
    return measured

for arm in ("revisitLow","revisitHigh"):
    for v in ("C","D"):
        totals,case=Counter(),Counter()
        logs=sorted(o.glob(arm+"??/gpu/s*/"+v+"/attempt_001/events.jsonl"))
        assert len(logs)==5
        for log in logs:
            for label,c in lifetime(log).items():
                totals.update(c)
                if label.startswith("c3bd6d") and label.endswith("-1"):
                    case.update(c)
        print(arm,v,totals,case)
PY
```
