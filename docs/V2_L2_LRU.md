# V2.3 只在 GPU 使用回访评分

## 试验问题

[前一批独立回访](V2_ROPE.md#v23-独立回访)中，V2.3 的 D 端从 CPU 提升后、还没有确认命中就又从 GPU 驱逐的历史页次由 1,288 降到 821。不过，删除最后的 CPU 副本后需要再次从 P 接收的页次从 3,142 增到 3,245。两层驱逐的后果不同，GPU 失去的页可能仍在内存，CPU 失去的最后一个副本则可能导致重算或重收。本轮检验把回访预测的使用范围缩小到 GPU 是否更合适。

## 实现和对照

[实现、计划和验证工具](https://github.com/Kuron1ko/tinyserve/commit/d681ff6a3df3f40dae70aae95668b1f0e894b3ee)沿用本地 Radix Tree、引用保护、按叶节点回收、双水位及增量交接。P 和 D 两个 worker 使用同一组策略。开关 `--l2-lru 1` 仅支持 `--variant D`，默认关闭，与 `--l2-recency 1` 互斥。

| 组别 | L1 GPU | L2 CPU | 含义 |
|---|---|---|---|
| C | 叶页 LRU | 叶页 LRU | V2.2 基线 |
| D | 回访评分 | 回访评分 | V2.3 原版，两个 L2 开关均关闭 |
| D-L1 | 回访评分 | 叶页 LRU | V2.3 打开 `--l2-lru 1` |

L2 在容量申请和水位回收时都选 `(最后访问时刻, 页键)` 最小的空闲叶页。多页申请继续在模拟移除后更新可选叶节点，计划完整后才执行。即使有会话记录且历史复用为零，L2 也按访问时间排序。L1 仍会优先驱逐有明确零复用记录的候选。D → D-L1 隔离 L2 的改动，C → D-L1 隔离 L1 的改动，C → D 作为同一轮的原版参照。

### 运行条件

使用同一台机器上的两组 1P1D，GPU 0/1 跑主压力，2/3 跑独立回访。各组在同一对物理卡上用五个种子轮换三种配置，每轮重置缓存。不同负载不直接比较绝对速度。FreeInference Agentic Trace 固定合成历史，根会话到达率 30/s，主组每轮 57 条请求，独立回访每轮 85 条。前驱完成时刻会影响下一轮的提交时刻和拼批。

统一采用 Qwen2.5-1.5B BF16、256 token 页、P/D 各 192/96 GPU 页、每端 192 CPU 页、压力因子 1.2、固定预留 256 token、保底 2 页。执行路径沿用[上一批的融合组](V2_ROPE.md#服务回放条件)，全部启用 `--fused-rope 1`，不改变服务默认值。三版都使用同一套叶节点刷新去重实现。

先对每个种子求变化率，再取五对中位数。吞吐为整轮成功输出 token/s，越高越好。TTFT、ITL、TPOT 依次为首 token 耗时、逐 token 间隔、逐请求平均 token 间隔，越低越好。按[统一约定](V2_OPTIMIZATION.md#判读约定)，改善超过 5% 且至少四对同向才算稳定改善，任一退化超过 5% 需追查。

## 主压力结果

15 轮共 855 条请求全部成功，69,435 个输出 token 与 855 次授权通过审计。表中贪心一致按整条输出比较。

| 对照 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 | 贪心一致 |
|---|---:|---:|---:|---:|---:|
| C → D | +0.10% | +1.07% / +0.95% | +0.20% / −1.17% | −0.08% / −2.41% | 279/285 |
| C → D-L1 | +0.002% | −1.32% / +0.83% | +0.20% / +1.83% | +0.56% / +4.52% | 280/285 |
| D → D-L1 | +0.49% | −2.36% / −3.46% | −0.01% / +0.62% | +0.21% / +4.61% | 284/285 |

仅调整 L2 后，TTFT 均值与 P99 都是三轮下降，TPOT P99 四轮升高。三组对照七项都未跨过 5% 的筛选线。此次 C → D 未复现[前一轮](V2_ROPE.md#相邻版本)主组的 TTFT P99 改善。同一批会话和种子下，服务速度会改变后续提交、缓存及拼批时机。

| 版本 | P 可复用前缀命中 | P 重算 token | L2 五秒错误驱逐 | D 删除本地最后副本后实际重收页次 |
|---|---:|---:|---:|---:|
| C | 95.24% | 56,832 | 1,080/1,876 (57.57%) | 694 |
| D | 94.38% | 67,072 | 950/1,903 (49.92%) | 615 |
| D-L1 | 94.47% | 66,048 | 1,084/1,981 (54.72%) | 704 |

历史复用以同会话可复用前缀 token 为分母。五秒错误驱逐将两端事件合并，只统计有完整五秒后续观察的驱逐。同一 worker 在五秒内再次需求该页即计一次。最后副本跟踪则关联下一次确认查询和真实接收区间，不限制为五秒，两者不能直接比较。

D → D-L1 后，每轮最慢两条请求在 D 的平均等待授权从 850 降到 444 ms，暂存后等 GPU 页从 837 增到 959 ms，复制到完成可见从 13.3 到 14.1 ms。十条入选请求可随版本改变，未暂存的后两段计零。

## 独立回访结果

15 轮 1,275 条请求全部成功，85,830 个输出 token 与 1,275 次授权通过审计。

| 对照 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 | 贪心一致 |
|---|---:|---:|---:|---:|---:|
| C → D | −1.13% | +1.55% / −0.98% | −0.11% / +1.48% | −0.38% / −0.23% | 417/425 |
| C → D-L1 | −0.04% | −4.52% / −4.75% | +0.49% / +3.97% | +1.08% / +2.52% | 418/425 |
| D → D-L1 | +1.39% | −6.46% / **−5.89%** | +0.81% / +2.45% | +1.11% / −0.87% | 416/425 |

仅调整 L2 时，TTFT P99 的五轮中位值从 2,975.81 降到 2,793.26 ms，平均 TTFT 的五轮中位值从 1,245.75 降到 1,167.71 ms。按种子分别计算的变化如下，表中位数使用未舍入的数值。

| D → D-L1 | 种子 0 | 种子 1 | 种子 2 | 种子 3 | 种子 4 | 改善次数 |
|---|---:|---:|---:|---:|---:|---:|
| TTFT 均值 | −16.11% | −6.46% | −17.50% | +5.98% | +0.94% | 3/5 |
| TTFT P99 | −15.11% | +5.02% | −17.60% | −4.31% | −5.89% | 4/5 |

只有 TTFT P99 通过本轮的稳定改善筛选。平均 TTFT 同向次数不足，ITL P99 则五轮均升高。相对上一版本 C，D-L1 的 TTFT 均值四轮下降，P99 三轮下降，七项指标的配对中位变化都在 5% 以内。

| 版本 | P 可复用前缀命中 | P 重算 token | L2 五秒错误驱逐 | D 删除本地最后副本后实际重收页次 | D 提升后尚未确认命中又被 L1 驱逐的页次 |
|---|---:|---:|---:|---:|---:|
| C | 73.71% | 418,304 | 4,332/5,867 (73.84%) | 3,179 | 648 |
| D | 73.29% | 424,960 | 4,252/5,730 (74.21%) | 3,063 | 1,149 |
| D-L1 | 74.11% | 411,904 | 4,251/5,840 (72.79%) | 3,117 | 852 |

D → D-L1 后，P 少重算 13,056 token。D 提升后未用即驱逐的页次减少 297（25.85%），但最后副本删除后的重收增加 54 页次。L2 五秒错误驱逐率降低主要来自可观察的驱逐总数增多，错误事件只少了 1 次。这组结果不支持把 TTFT 改善归因于减少跨卡重收。

每轮最慢两条请求在 D 端的平均等待授权从 413.6 降至 249.7 ms，暂存后等待 GPU 页由 367.6 降至 321.9 ms，复制到完成可见由 14.2 增至 16.0 ms。主压力和独立回访都观察到慢请求的授权等待缩短，但主压力下等 GPU 页的时间增加，抵消了部分收益。

## 哪些轮次变快了

把请求按 `turn == 0` 与 `turn > 0` 分开。主压力每个种子 12 条首轮、45 条续轮，独立回访每个种子 17 条首轮、68 条续轮。先在每轮内对各组 TTFT 求均值，再做同种子配对。按会话把最后一个请求完成时刻减去第一个请求实际发送时刻，对所有会话等权求均值，包含轮间等待。括号内为改善次数。

| 负载 | 对照 | 首轮 TTFT | 续轮 TTFT | 会话完成时间 |
|---|---|---:|---:|---:|
| 主压力 | C → D-L1 | +0.19% (2/5) | +2.48% (2/5) | −0.48% (3/5) |
| 主压力 | D → D-L1 | −0.63% (4/5) | −3.20% (3/5) | −0.66% (3/5) |
| 独立回访 | C → D-L1 | −0.17% (3/5) | **−5.97% (4/5)** | −1.86% (4/5) |
| 独立回访 | D → D-L1 | +0.82% (2/5) | −8.72% (3/5) | −2.84% (3/5) |

独立回访中，平均 TTFT 的改善集中在续轮。相对 V2.2，每轮续轮平均 TTFT 的五轮中位值从 1,130.88 降至 1,062.46 ms。这个分组是查看汇总结果后补做的分析，不能代替预设的全量指标。主压力未复现相同方向。

部分请求的等待在轮次间转移。例如独立回访的 `60e26c…` 在 C → D-L1 下，编号 3 的请求五轮都变慢，分别多等 301、580、162、369、243 ms。紧接着的编号 4 五轮都变快，分别少等 168、364、613、26、1,044 ms。若只统计最后一个请求，会高估这一会话的收益。

## 输出差异复验

仅对 D → D-L1 做逐条分歧回放。两组共 700/710 对完整贪心输出相同。10 对分歧中，7 对从第一个 token 开始，另 3 对分别从第 2、10、12 个 token 开始。使用两侧记录的批次形状和请求位置，在对应物理卡上各重放到首次不同的 token。预期输出与形状文件分开，其他批次行用独立占位输入。

种子 3 的独立回访请求 `8e4adb…-0` 在首轮命中 6 页。三条并发请求分别贡献了 4、1、1 页，最后一个生产者也计算了已由其他请求发布的页。原回放程序要求最后一个生产者贡献连续后缀，在此处拒绝复算。[诊断工具](../scripts/check_v2_trace_rows.py)改为用物理页号及版本追到各自的分配记录，核对逻辑页位置以及到该页末尾的完整输入，按生产依赖顺序保存所需页并拼回。找不到来源、依赖成环或前缀不符仍会报错。该逻辑只用于诊断，不改变服务的 KV 交接。

20/20 个形状均复现各自的原始 token 序列至分歧位置。固定形状、只切换 RoPE 融合时，有效 KV、logits 和 token 在 20 个样本中逐一相同。D-L1 的 `8e4adb…-0` 用 P 重建的 6 页替代 D 驻留页。普通续轮沿冻结历史重建同会话前缀。这项检查未核验线上驻留副本的原始字节，也未复现传输、竞争和调度时序。

## 驱逐选择校验

普通日志只记录已选中的页。为核实排序，在[独立诊断进程](../scripts/check_v2_lru.py)中对 D-L1 复跑两个负载的种子 0，在同一时刻和同一组实际候选上，用原始会话统计量重新计算回访得分，并单独按访问时间和页键排序。每次要求 L1 与独立回访评分的选择一致，L2 与叶页 LRU 的选择一致。单个候选也纳入核对。多页申请会在模拟移除叶页后再次比较。

两轮诊断 142 条请求、10,351 个输出 token 通过审计，不计入性能结果。共核对 5,331 次选择，未发现不一致。下表为两套规则会选择不同页的次数除以该层的决策次数。

| 负载 | P 的 L1 | P 的 L2 | D 的 L1 | D 的 L2 |
|---|---:|---:|---:|---:|
| 主压力 | 136/334 | 13/32 | 66/1,217 | 219/413 |
| 独立回访 | 308/900 | 189/252 | 174/1,331 | 589/852 |

L2 上有 1,010/1,549 次（65.2%）选择不同。这个比例描述 D-L1 当时的候选集，不等于独立运行 D 时会改变的实际页数。选择后可能暂缓搬运或放弃整组计划，选择次数也不一定等于最终驱逐次数。

## 取舍

保留 `--l2-lru 0` 默认值和独立对照开关。相对原 V2.3，独立回访组 TTFT P99 有收益，同时 ITL P99 升高。相对 V2.2，两个负载都没有七项指标中任一项通过改善筛选。前一批 C → D 独立回访的 TTFT P99 回退 10.46% 在本批的原版对照中也未复现，不能将跨批差异计入新开关的收益。

## 复算

按[输入与容量实验](V2_INPUT_AND_RESERVATION.md#复算命令)准备环境、冻结数据、阈值及原始计划。使用独立空目录，在项目根目录的 Bash 中运行。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/v2_revisit.py
python scripts/v2_plans.py --optimization
o=artifacts/opt/out
mkdir -p "$o"
run_lru() {
    python scripts/v2_series.py --config "artifacts/plans/$1.json" --devices "$2" --root "$o/$1"
}
run_lru lru01 0,1 & left=$!
run_lru lru23 2,3 & right=$!
wait "$left"
run_lru lruAudit01 0,1
wait "$right"
python scripts/audit_v2_runs.py "$o/lruAudit01"

for tag in lru01 lru23; do
    root="$o/$tag"
    python scripts/audit_v2_runs.py "$root"
    python scripts/compare_v2_recency.py "$root" --l2-lru --cache --output "$o/$tag-report.json"
    python - "$o/$tag-report.json" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean, median

report = json.loads(Path(sys.argv[1]).read_bytes())
def split(arm):
    f = Path(report["root"]) / arm["directory"] / "results.jsonl"
    rows = list(map(json.loads, f.read_bytes().splitlines()))
    assert rows and all(r["ok"] for r in rows)
    groups = {}
    for r in rows:
        groups.setdefault(r["session_id"], []).append(r)
    span = mean(max(r["completion_s"] for r in g) - min(r["actual_send_s"] for r in g)
                for g in groups.values())
    return (mean(r["ttft_ms"] for r in rows if r["turn"] == 0),
            mean(r["ttft_ms"] for r in rows if r["turn"] > 0), span)

for base in ("C", "off"):
    pairs = [(split(seed[base]), split(seed["on"])) for seed in report["seeds"].values()]
    for i, field in enumerate(("first_ttft_ms", "later_ttft_ms", "session_s")):
        changes = [100 * (b[i] / a[i] - 1) for a, b in pairs]
        print(base, "-> on", field, round(median(changes), 2), sum(x < 0 for x in changes))
PY
    python scripts/analyze_v2_reuse_distance.py "$root" \
        --suite 'lru{seed}control' --versions C --output "$o/$tag-control-distance.json"
    for arm in off on; do
        python scripts/analyze_v2_reuse_distance.py "$root" \
            --suite "lru{seed}$arm" --versions D --output "$o/$tag-$arm-distance.json"
    done
    python scripts/prepare_v2_rope_rows.py "$root" --l2-lru \
        --export-plan "$o/$tag-shapes.json" --export-expected "$o/$tag-expected.json"
    if python -c 'import json,sys;sys.exit(not bool(json.load(open(sys.argv[1]))))' "$o/$tag-shapes.json"; then
        gpu=0
        if [[ "$tag" == lru23 ]]; then gpu=2; fi
        CUDA_VISIBLE_DEVICES=$gpu python scripts/prepare_v2_rope_rows.py \
            --plan "$o/$tag-shapes.json" --output "$o/$tag-replay.json"
        python scripts/prepare_v2_rope_rows.py --report "$o/$tag-replay.json" --expected "$o/$tag-expected.json"
    fi
done
```

`pairs` 下的 `C->off`、`C->on`、`off->on` 分别对应 C → D、C → D-L1、D → D-L1。`cache` 按组给出命中、重算、分层错误驱逐与每轮最慢两条请求的阶段耗时。独立诊断按 `events.jsonl` 中的 `victim_check` 事件数统计选择次数，按 `role` 和 `level` 分组，`different=true` 表示两种排序会选不同的页。
