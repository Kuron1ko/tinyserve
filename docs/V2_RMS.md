# V2 长上下文解码与会话准入

## 从最慢的会话找原因

[上一轮 RoPE 融合组](V2_ROPE.md#相邻版本)的五个种子中，A → B0 的 TTFT P99 升高 11.42%。A 仅复用 GPU 历史，B0 是 V2.0 分层缓存。两者都要等 D 端能容纳请求后才发 GPU 授权。对照两版的同一请求，可区分提交时间变化、首 token 等待和整条会话的完成时间。

- **回访次序变化。** 在 A 中，`98d957…-3` 先于 `554c57…-3` 提交。B0 的 `554c57…-3` 五轮都提前提交，提前 296～517 ms，两条长请求的提交顺序五轮都反转。两者输入分别是 9,677 和 13,323 token，输出分别为 180 和 309 token。D 授权容量分别是 39 和 54 页。
- **受影响的会话。** `bfdc1c…-3` 要 32 页。两条竞争请求同时占用 93/96 个不同的物理页时，即便给它抵扣 8 页共享前缀，仍然放不下。它在 B0 中提交时间反而晚了 30 ms，TTFT 增加 590 ms，请求完成晚了 649 ms，整条会话结束晚了 1,089 ms。各列是配对差值的中位数，不可直接相加。
- **尾部影响。** 整批 12 条根会话的平均完成时间缩短 1.57%，五轮同向。最慢会话拖长整批回放，吞吐降低 4.51%。固定其他 56 条请求，仅将 B0 的 `bfdc1c…-3` 的 TTFT 换为 A 的观测值，P99 增幅从 11.42% 变为 0.58%。这只衡量单点敏感性，未重新调度，也没有把它计作优化收益。

[准入诊断](../scripts/analyze_v2_fifo_pressure.py)按页号和分配代次重建 D 的持页集合。对排在队首之后的每个请求，忽略队首试探性引用，假设所有无引用的页能立即回收，并抵扣最乐观的共享前缀。如果仍不满足严格大于目标页数加保底页数的条件，该段计入 `queue_page_blocked_ms`。同一时刻可以有多个等待者，累计单位为请求秒。`queue_room_ms` 是即便不抵扣共享页也通过静态容量检查的时间，未模拟驱逐、搬运或绕行对后续调度的影响。

仅看上述 B0 请求，五轮排在其他请求之后共 5.10 请求秒，其中 4.91 请求秒即使轮到它也放不下。成为队首后又等待 3.97 秒，其中 3.84 秒受物理容量限制。继续使用 FIFO，先测能否通过缩短持页者的解码步骤减少等待。

## 实现和单卡核验

[算子开关](https://github.com/Kuron1ko/tinyserve/commit/852cd2a24026a265c5a24d873bb19c1eeedca5c1)为 `--fused-rms 1`，默认关闭，与 `--fused-rope` 独立。P、D 都作用于每层的两次 RMSNorm 和模型末尾的一次 RMSNorm，Q/K 逐头归一化保持原状。只支持 BF16、隐藏宽度为 256 整数倍的稠密推理行。D 在启动时捕获 CUDA Graph，切换后需重启。

[实现](../pd/rms.py)使用 Triton 将输入转成 FP32 并平方，保留 PyTorch 对最后一维的 FP32 均值归约，再一次性完成加 epsilon、求平方根倒数、归一化、乘权重和转回 BF16。保留原归约可避免改变求和顺序，仍会写入 FP32 平方值中间张量。

RTX 4080 SUPER，PyTorch 2.6.0+cu124，Qwen2.5-1.5B BF16。两侧均启用分页写入和 RoPE 融合。原始及打包两种输入路径各处理 25,047 个 prefill token 和 8 步共 19 个 decode token。每条路径的 718,692,352 字节有效 KV、25 行 logits 及 25 个贪心 token 逐一相同。下表使用合成 token，按实际长请求的输入长度测试。CUDA Event 计时六轮，每轮每侧十次，交替顺序，D 包括图重放和 GPU 贪心采样，P 取中间块。未计排队和通信。

| 形状 | 关闭 ms | 开启 ms | 配对耗时变化 |
|---|---:|---:|---:|
| D，2 行，13,323 和 9,677 | 8.0652 | 7.6440 | −5.22% |
| D，1 行，9,677 | 6.5196 | 6.1221 | −6.09% |
| D，1 行，13,323 | 6.6131 | 6.2218 | −5.92% |
| D，3 行，最长 511 | 7.1337 | 6.7157 | −5.86% |
| D，5 行，最长 13,323 | 8.2090 | 7.8024 | −4.96% |
| P，两个 512 token 块 | 35.7509 | 34.4157 | −3.74% |
| P，长上下文一个 1,024 token 块 | 59.1532 | 57.7462 | −2.39% |

## 服务回放口径

沿用[原实验](V2_ROPE.md#服务回放条件)的 1P1D、固定合成历史、增量 KV 交接和页池。每页 256 token，P/D 各 192/96 个 GPU 页，CPU 每端 192 页，保底 2 页，固定预留 256 token，压力因子 1.2。关闭按输出上限收紧预留、额外等待代价和两种 L2 驱逐对照。保持分段 Triton 解码、D 端 CUDA Graph 和重叠调度、P 端打包输入、两端融合 RoPE。扩页专项另设页池，单独报告。

- 主组用 FreeInference Agentic Trace 的 12 个根会话，每轮 57 个请求。GPU 0/1 跑种子 0～2，先关后开。GPU 2/3 跑种子 3、4，顺序相反。开关切换时重启服务，每轮重置缓存。根会话到达率 30/s，后续提交取决于前序完成和工具等待。
- 独立回访组使用[另 17 个根会话](../scripts/v2_revisit.py)，每轮 85 个请求。固定开启两个融合算子，0/1 跑种子 0、1，2/3 跑种子 2～4。用它验证相邻版本的表现，不能据此单独估算 RMSNorm 的贡献。
- 所有相邻版本的比较在同一物理卡对、同一种子、相同算子配置下进行，各版本轮换运行。先算每对变化率，再取五对中位数。吞吐取整轮完成输出 token/s，越高越好，时延越低越好。按[预设筛选标准](V2_OPTIMIZATION.md#判读约定)，改善超过 5% 且至少 4/5 同向才计为稳定改善，退化超过 5% 列作回归。此标准不代表统计显著性。

## 单独切换 RMSNorm

主组共 50 轮，2,850 个请求全部成功，231,450 个输出 token 通过审计。每行都在该版本内比较关闭和开启融合，A 是仅 GPU 的对照版。B0、B、C、D 依次对应 V2.0、V2.1、V2.2、V2.3。

| 版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A | +3.24% | −4.87% / +12.17% | **−5.87%** / **−5.30%** | **−5.75%** / −3.38% |
| B0 | +2.73% | −3.17% / −1.26% | **−5.71%** / −1.36% | **−5.76%** / **−5.78%** |
| B | +2.64% | −7.29% / −0.49% | **−6.32%** / **−5.80%** | **−5.67%** / **−7.83%** |
| C | +4.58% | −4.73% / −13.30% | **−6.02%** / −1.62% | **−5.56%** / **−5.18%** |
| D | +3.63% | −0.68% / −0.26% | **−5.85%** / **−6.22%** | **−5.61%** / −5.00% |

V2.0 至 V2.3 的平均 ITL 和平均 TPOT 在全部 20 对上都下降。B0 的七项变化率中位数都向好。四个版本吞吐各提升 2.64%～4.58%，均未超过 5% 筛选线。A 的 TTFT P99 有三轮升高，配对中位数升高 12.17%，所以保留开关，未改默认值。

**输出核对。** 1,425 对请求中，1,402 对的全部贪心 token 相同。其余 23 对分别在第 1、2、4 个 token 首次分叉，数量为 18、1、4。[固定形状复验](../scripts/prepare_v2_rope_rows.py)将每对的两种执行形状都拿来重放，止于首个分叉 token。46 个形状的原服务输出片段全部复现，无 D 常驻页替代。对同一个形状切换 RMSNorm 开关，46 个形状的有效 KV、logits 和贪心输出全部一致。说明在已检查的片段中，批次和分块的差异足以重现分叉。整轮服务输出并非逐 token 完全一致。

## 相邻版本

主组关闭 RMSNorm 融合，仅融合 RoPE。

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | −4.44% | −3.53% / +5.05% | +0.44% / +0.94% | +0.81% / +3.87% |
| B0 → B | +2.54% | **−16.61%** / −1.56% | +0.38% / +3.20% | +0.26% / −1.09% |
| B → C | −0.11% | +5.31% / +11.23% | −0.22% / −0.70% | +0.06% / −1.60% |
| C → D | −0.19% | −0.09% / −3.30% | +0.29% / +4.45% | −0.40% / +1.60% |

主组开启 RMSNorm 和 RoPE 融合。

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | −3.53% | −3.76% / +1.35% | +0.72% / +5.87% | +0.66% / +1.29% |
| B0 → B | +1.74% | **−16.20%** / +3.42% | +0.06% / −1.44% | −0.34% / −4.45% |
| B → C | +0.09% | **−6.42%** / **−7.49%** | −0.08% / +0.47% | −0.26% / +0.02% |
| C → D | −0.16% | +5.35% / −2.39% | +0.46% / +3.30% | +0.22% / +2.13% |

- A → B0 的 TTFT P99 增幅缩小要结合 A 自身变慢看。B0 的 `bfdc1c…-3` 在队首受物理页限制的五轮总时长从 3.39 秒降至 0，排在其他请求之后且容量不足的时长从 3.99 秒增至 5.30 秒。等待位置发生变化。B0 两处等待之和仍超过 A。
- **ITL 尾部。** 开启组 A → B0 的 ITL P99 升高 5.87%，种子 1、2、3 退化。统一按各轮 A 的客户端 ITL P99 划线，首到次 token 的超阈间隔从 180 降至 178，其余间隔从 50 增至 85。这 35 个净增间隔中，D 端同样超阈的从 2 增至 16，其余从 48 增至 69。B0 的 16 个 D 端超阈间隔全与历史页搬运窗口重叠，其中 15 个与按需提升重叠、7 个与写回重叠，可重复计数。窗口含等待和轮询，不能据此认定 DMA 是唯一原因。
- B0 → B 在两组都降低平均 TTFT，分别有 5/5、4/5 同向。B → C 在这两组均未触发抢占，两次 TTFT 变化方向相反，不能把降幅算给抢占策略。
- C → D 开启组平均 TTFT 变化率中位数为 +5.35%，3/5 退化。合并每侧 285 个请求的原始均值为 615.53 和 616.94 ms，增幅 0.23%。两个口径权重不同。种子 3 的 `76d82b…-2` 在 P 都命中 5 页，D 都未命中，TTFT 从 316 增至 2,474 ms，其中进入 P 前多等约 1,716 ms。这是单个请求的诊断，不能解释所有退化。

## 独立回访

25 轮、2,125 个请求全部成功，143,050 个输出 token 通过审计。

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | +1.29% | **−23.58%** / **−12.22%** | +1.82% / +0.97% | +1.78% / +1.88% |
| B0 → B | +3.99% | **−20.44%** / **−22.83%** | +0.76% / +3.90% | −0.15% / +1.03% |
| B → C | −0.07% | −2.10% / −0.05% | +0.13% / −3.19% | −0.36% / −2.83% |
| C → D | −0.29% | +3.24% / +7.80% | +0.03% / +3.50% | +0.25% / +2.50% |

A → B0 平均 TTFT 五轮都缩短。五轮累计，排在其他请求后且页数不足的时长从 81.06 降至 51.46 请求秒，队首受物理页限制从 76.38 降至 58.46 请求秒。B0 → B 的 TTFT 均值和 P99 五轮都下降，吞吐五轮都升高。C → D 的 TTFT P99 有 3/5 回退，ITL P99 五轮都升高，仍需定位。

进一步按请求看，`c3bd6d…-1` 在 C 五轮都位于最慢两条内，在 D 有三轮。它在 P 命中的累计前缀页从 66 降至 45，五轮都减少。这个局部损失与整个回访组的趋势相反，整组 P 确认命中从 4,774 升到 4,816 页，D 从 2,200 升到 2,331 页。总命中数无法判断处于尾部的请求是否受益。

## V2.2 扩页专项

从[冻结会话](../scripts/v2_growth.py)选出需要至少两次扩页的首轮请求，按两个共享前缀组、三个独立前缀组分别设定 D 页池和到达间隔，取消预留和保底。各组分别跑 B 和 C，同种子先合并各组请求和时间间隔，再算相应的均值与分位数。吞吐分母为各组用时之和。首次启动的工作目录缺少根会话清单，在发出评测请求前中止。补齐五份原始清单、逐份核对哈希后完整重跑，结果目录为 `rmsFix01`、`rmsFix23`，矩阵与下方 `rmsGrowth` 相同。

| B → C | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| 全部 | +2.26% | −0.05% / +0.01% | +0.86% / +2.38% | +0.09% / **−8.96%** |
| 共享前缀 | −0.01% | −0.17% / −0.33% | +0.03% / −1.14% | +0.03% / −0.09% |
| 独立前缀 | +3.43% | +0.09% / +0.02% | +1.53% / +3.32% | +0.11% / **−9.34%** |

50 轮、130 个请求和 83,370 个输出 token 全部通过审计，65 对贪心输出全部一致。每版发生 25 次抢占，累计抢占写回从 598 减至 224 页，降幅 62.54%。共享前缀组均为 105 页，减少的 374 页全来自独立前缀组。TPOT P99 五轮都下降，ITL 均值和 P99 五轮都上升。累计停顿从 66.16 秒降到 65.98 秒。两版均无重复抢占或恢复后零进度，未触发保护，因此不能宣称已验证保护机制消除了反复抢占。

三部分合计 125 轮、5,105 个请求和 457,870 个输出 token。主组展示算子收益、独立组展示回访表现、专项展示扩页抢占的影响，三组不合并计算性能提升。

## 复算

按[冻结输入与阈值准备](V2_INPUT_AND_RESERVATION.md#复算命令)创建实验输入。项目根目录开启同一 Python 环境，选择新的结果目录执行下列命令。主组的两个开关顺序在两对 GPU 上相反。每条命令占用自己的卡对，不在同一对卡上同时压两个服务。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/v2_growth.py
python scripts/v2_revisit.py
python scripts/v2_plans.py --optimization
o=artifacts/opt/out
mkdir -p "$o"
CUDA_VISIBLE_DEVICES=0 python scripts/check_v2_rope.py --rms \
  --model models/Qwen2.5-1.5B --rounds 6 --repeats 10 --output "$o/rmscheck.json"
run_series() {
    cards=$1
    shift
    for tag in "$@"; do
        python scripts/v2_series.py --devices "$cards" \
          --config "artifacts/plans/$tag.json" --root "$o/$tag"
    done
}
run_series 0,1 rmsOff01 rmsOn01 rmsReturn01 rmsGrowth01 & left=$!
run_series 2,3 rmsOn23 rmsOff23 rmsReturn23 rmsGrowth23 & right=$!
wait "$left"
wait "$right"
for tag in rms{On,Off,Return,Growth}{01,23}; do
    python scripts/audit_v2_runs.py "$o/$tag"
done
for arm in rmsOff rmsOn rmsReturn; do
    roots=("$o/${arm}01" "$o/${arm}23")
    python scripts/compare_v2_latency.py "${roots[@]}" --merge-seeds --suites gpu \
        --versions A B0 B C D --output "$o/$arm-report.json"
    python scripts/compare_v2_sessions.py "${roots[@]}" --output "$o/$arm-sessions.json"
    python scripts/analyze_v2_fifo_pressure.py "${roots[@]}" --suites gpu --output "$o/$arm-waiters.json"
    python scripts/analyze_v2_handoff.py "${roots[@]}" --suites gpu --output "$o/$arm-gap.json"
done
python scripts/compare_v2_growth.py "$o"/rmsGrowth{01,23} --output "$o/rms-growth.json"
python scripts/analyze_v2_intervals.py "$o"/rmsOn{01,23} --suites gpu --versions A B0 \
    --intervals "$o/rmsOn-itl.jsonl" --output "$o/rmsOn-itl.json"
python - "$o" <<'PY'
from collections import Counter
from pathlib import Path
import json,sys

o = Path(sys.argv[1])
runs = json.loads((o/"rmsOn-report.json").read_bytes())["gpu"]["runs"]
counts = {"A": Counter(), "B0": Counter()}
with (o/"rmsOn-itl.jsonl").open("rb") as f:
    for r in map(json.loads, f):
        cutoff = runs[str(r["seed"])]["A"]["itl_p99_ms"]
        if r["client_ms"] <= cutoff:
            continue
        c = counts[r["version"]]
        if r["first_to_second"]:
            c["first"] += 1
        else:
            c["later"] += 1
            if r["d_ms"] > cutoff:
                c["D"] += 1
                c["demand"] += int(bool(r["overlap"].get("demand")))
                c["writeback"] += int(bool(r["overlap"].get("writeback")))
                c["either"] += int(bool(set(r["overlap"]) & {"demand", "writeback"}))
print(counts)
PY
pairs=("$o/rmsOff01" "$o/rmsOn01" --also-pair "$o/rmsOff23" "$o/rmsOn23")
python scripts/compare_v2_trials.py "${pairs[@]}" --suite gpu --versions A B0 B C D \
    --allow-setting fused_rms --output "$o/rms-paired.json"
python scripts/prepare_v2_rope_rows.py --rms "${pairs[@]}" \
    --export-plan "$o/rms_shapes.json" --export-expected "$o/rms_expected.json"
if python -c 'import json,sys;sys.exit(not bool(json.load(open(sys.argv[1]))))' "$o/rms_shapes.json"; then
    CUDA_VISIBLE_DEVICES=2 python scripts/prepare_v2_rope_rows.py --rms \
        --plan "$o/rms_shapes.json" --output "$o/rms_replay.json"
    python scripts/prepare_v2_rope_rows.py --rms \
        --report "$o/rms_replay.json" --expected "$o/rms_expected.json"
fi
```

若保留了上一批的 `ropeOn01` 和 `ropeOn23`，可代入上述循环中的 `arm` 来复算第一节。由[会话脚本](../scripts/compare_v2_sessions.py)的 `summary.requests` 读取各请求提交、首 token、完成时刻和单点替换结果。`summary.roots` 以根会话计划到达时刻为起点，以最后一个依赖请求完成为终点。`waiters.json` 中的 `by_head` 按完整请求 ID 查找，按种子累计各段等待。
