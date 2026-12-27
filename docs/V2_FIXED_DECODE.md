# 固定到达时间下的 D 端注意力与扩页

**结论**　V2.2 相比 V2.1 在扩页组少写回 61.21% 的页，TPOT P99 在两套内核下都下降。分块内核本身在长上下文算子测试中更快，但完整服务的吞吐没有提高，继续默认关闭。

## 这次测什么

本轮沿用[固定到达时间的 KV 搬运对照](V2_FIXED_IO.md)的主实验，另用扩页压力验证 V2.2。先比较同一种实现下的相邻版本，再用同一版本比较内核开关。P 端写回进度检查在两组都开启，D 端原页复用关闭。服务默认值不变。没有调整预留、驱逐、回访评分、保护时长、抢占对象选择或提前提交条件。

- **主实验**采用 FreeInference Agentic Trace 的固定合成历史，种子 0，57 条请求共 333,928 个输入和 4,629 个输出 token。全程重放同一张计划发送时间表，摘要 `b99ac58c86fcd1615200b5cbece9dde38de6acf0424d442fbcfacc25801822b6`。每版 10 轮，GPU 0/1 轮换首发顺序，GPU 2/3 反向轮换。A 只用 GPU，V2.0 引入分层缓存，V2.1 引入 CPU 暂存，V2.2 增加抢占保护和子树选择，V2.3 引入回访评分。A 也运行同样的 D 内核。
- **扩页专项**从冻结集另取两组共享前缀、三组独立前缀，只回放第一轮。每组按固定时刻到达，没有后继依赖。D 端按组缩小页池，`headroom_tokens=efloor_blocks=0`。每轮 13 条请求、8,337 个输出 token、8,324 个 ITL，V2.1 和 V2.2 交替先跑，逐轮轮换起始组。每个内核共 100 次运行。每轮合并五组的请求与间隔，吞吐分母为五次测量时长之和。只在同一专项内比较，不把专项和主实验合并。
- **统计**对每一轮、同一物理卡对计算变化率，再取十轮中位数。括号内是十轮中改善次数。绝对值按十轮分别计算指标后取算术平均。延迟单位为 ms，吞吐单位为输出 token/s。平均 ITL 合并所有相邻 token 间隔，TPOT 先对每条请求计算首尾 token 时间差除以输出数减一，再跨请求统计。固定到达不固定执行顺序，客户端的真实发送延后另行报告。固定节奏下的完成吞吐不能推算饱和容量。
- **判断标准**沿用改善超过 5% 且至少 8/10 轮同向，任何配对回退超过 5% 都保留标记。重复同一计划衡量运行波动，不等于十份独立负载。内核组分先后执行，机器随时间的变化也可能影响差值。环境为同机四张 RTX 4080 SUPER，两组各自 1P1D，Qwen2.5-1.5B BF16，PyTorch 2.6.0+cu124，Triton 3.2.0。

## 为什么先看长上下文解码

### 一次抢占改变了留下的批次

关闭新内核的扩页组里，V2.1 → V2.2 的抢占写回由 1,160 降至 450 页，独立前缀 950 → 240，共享前缀 210 → 210。但客户端 ITL P99 增加 6.25%，十轮中八轮变慢。两对卡各自的中位变化为 +0.35% 和 +10.44%。

在 `disjoint2` 中，V2.1 十次都暂停输入 12,451 token 的请求，V2.2 十次都暂停输入 2,853 token 的请求。暂停完成至恢复前，留下的两行上下文总长中位数从 9,279 增至 18,748，D 端 token 间隔中位数从 7.88 增至 8.60 ms。两个版本在这段时间都没有提前提交。每轮取客户端最慢的 1% 间隔，五组汇总后有 390/840 和 478/840 落在这类双请求批次中。诊断时暂时排除这类间隔，ITL P99 变化由 +6.25% 变为 −0.55%。正式结果保留全部间隔。

### GPU 时间线

用 [Nsight 补丁](../scripts/v2_overlap.patch)和[时间线分析器](../scripts/analyze_v2_decode_completion.py)各录一次 V2.0、V2.1 主实验。两轮分别匹配 2,433、2,361 批，使用 41、39 组时钟标记，时序倒置均为零。此处只做诊断。

| 记录 | V2.0 | V2.1 |
|---|---:|---:|
| 结果 D2H 结束至 CPU 首行 decode_step 的 P50 / P99，ms | 0.421 / 3.63 | 0.443 / 5.13 |
| 连续批次有共同请求时，前批 D2H 结束至下批 H2D 开始的中位数，µs | 6.24 | 6.24 |
| 上述间隙内 D 进程无已记录 GPU 活动的累计时间，ms | 95.98 | 120.57 |
| 最慢 1% 的 46 个间隔中，首至次 token 占比 | 34/46 | 29/46 |

大部分连续批次在 CPU 处理上一批结果前已经启动。不能把 CPU 观察延迟直接折算成吞吐提升。该次录制也没有稳定重现上一轮第 15 号请求的退化，故不据此修改提交时机。

## 分页注意力改动

[服务实现](https://github.com/Kuron1ko/tinyserve/commit/5912d0136efee49c5a3823458744fb12027f76e3)的 `--decode-tiles 1` 在 D 端捕获执行图前开启，默认关闭。V2.0 到 V2.3 共用这条路径。沿用 16,384 token 图上界、32 个分片、每片 512 token、每块 64 token 和 FP32 归并顺序。旧实现空分片已跳过 KV 读取且写入带掩码，新实现让空分片在读取 Q 和执行后续指令前直接返回，归并端仍屏蔽这些分片。256 token 页按 64 对齐，一个块只查询一次物理页号。图的填充行和重放残留不能参与输出。

### 独立算子

[检查脚本](../scripts/check_v2_decode_tiles.py)以记录到的上下文长度生成测试输入，CUDA Event 计时，28 层，每轮每侧 40 次图回放，10 轮交替顺序。表中为单层注意力含归并的中位耗时。两张卡各核对 1,118,208 个 BF16 输出元素，新旧内核逐字节一致，连续重放稳定。收益依赖形状，五行混合批次反而慢约 2% 至 3%。不能把单层加速比当作整条请求的加速比。

| 录制场景 | 上下文长度 | 图宽 | GPU 2 关 → 开（µs） | 变化 | GPU 3 关 → 开（µs） | 变化 |
|---|---|---:|---:|---:|---:|---:|
| short_1 | 2222 | 1 | 34.90 → 34.64 | -0.73% | 33.65 → 33.70 | +0.16% |
| short_2 | 2267、742 | 2 | 42.35 → 41.23 | -2.64% | 41.71 → 40.60 | -2.69% |
| mixed_3 | 2260、2891、735 | 4 | 39.87 → 38.62 | -3.13% | 39.30 → 38.08 | -3.10% |
| mixed_5 | 791、3965、7074、2645、1519 | 8 | 50.88 → 52.22 | +2.60% | 50.07 → 51.22 | +2.27% |
| long_1 | 16258 | 1 | 49.54 → 49.41 | -0.28% | 48.91 → 48.78 | -0.27% |
| long_2 | 13631、9766 | 2 | 87.85 → 56.96 | -35.17% | 86.55 → 56.50 | -34.74% |
| long_3 | 5372、12277、3680 | 4 | 80.65 → 55.17 | -31.54% | 79.69 → 54.82 | -31.38% |
| long_4 | 9800、2260、7888、2528 | 4 | 83.73 → 56.88 | -32.16% | 82.75 → 56.94 | -31.17% |

## 五版本主实验

| 版本 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 | 输出 token/s | P 命中率 | D 命中率 |
|---|---:|---:|---:|---:|---:|---:|
| A | 750.77 / 2304.81 | 7.25 / 15.07 | 7.54 / 9.13 | 227.67 | 67.22% | 28.86% |
| V2.0 | 721.06 / 2244.80 | 7.30 / 15.10 | 7.58 / 8.79 | 227.66 | 70.70% | 55.07% |
| V2.1 | 576.82 / 2093.35 | 7.31 / 14.85 | 7.56 / 9.11 | 227.62 | 70.47% | 41.29% |
| V2.2 | 598.25 / 2197.91 | 7.31 / 15.12 | 7.55 / 8.96 | 227.69 | 69.71% | 41.43% |
| V2.3 | 574.67 / 2091.89 | 7.31 / 15.07 | 7.56 / 9.23 | 227.66 | 70.84% | 40.69% |

命中率是该端确认复用的 token 数除以全部输入 token 数。CPU 中存在的副本不一定能被准入流程采用。

### 新内核下的相邻版本

| 对照 | 吞吐 | TTFT 均值 | TTFT P99 | ITL 均值 | ITL P99 | TPOT 均值 | TPOT P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A → V2.0 | -0.0121% (2/10) | -4.30% (9/10) | -3.37% (9/10) | +0.57% (0/10) | -0.99% (5/10) | +0.40% (1/10) | -2.37% (9/10) |
| V2.0 → V2.1 | -0.0178% (4/10) | -19.54% (10/10) | -6.72% (9/10) | +0.27% (2/10) | -0.74% (6/10) | -0.05% (6/10) | +4.63% (1/10) |
| V2.1 → V2.2 | +0.0275% (7/10) | +2.30% (3/10) | +4.41% (4/10) | +0.04% (4/10) | +0.72% (4/10) | -0.06% (6/10) | -1.64% (7/10) |
| V2.2 → V2.3 | -0.0092% (4/10) | -6.57% (8/10) | -3.70% (7/10) | +0.23% (4/10) | +1.13% (4/10) | +0.27% (4/10) | +1.04% (3/10) |

- **V2.0** 相对 A，平均 TTFT 和 P99 都是 9/10 轮降低。P 实际前向 token 均值从 109,467 降至 97,845，下降 10.62%。两项时延的改善幅度未跨过 5%。
- **V2.1** 平均 TTFT 和 P99 达到筛查线。P 每轮暂停准入由 6.88 降至 3.98 秒，暂停前向由 5.70 降至 3.24 秒，两种暂停可能重叠。TPOT P99 有 9 轮变慢，配对中位数 +4.63%。虽低于 5%，仍需关注短输出。索引 15 仅输出 7 个 token，在 V2.1 十轮都进入 TPOT 最慢两条，首至次 token 间隔中位数从 17.89 增至 20.45 ms。离线只把这条请求的 TPOT 换成同轮 V2.0 值，P99 变化缩至 −0.35%，正式指标未做替换。
- **V2.2** 两版在这组负载都没有发生抢占。平均 TTFT +2.30%、P99 +4.41%，无法从这组测量推断抢占代价函数的效果。
- **V2.3** 平均 TTFT 的配对中位数下降 6.57%，十轮中八轮改善。按十轮绝对均值之比仅降 3.94%。GPU 0/1 和 2/3 各五轮的配对中位数分别为 −9.70% 和 −1.26%。P 实际前向从 101,147 降至 97,358 token，D 确认命中率反而下降 0.74 个百分点。两组卡的改善幅度不同，先限定在本时间表和配置下。

### 同版本关 → 开

| 对照 | 吞吐 | TTFT 均值 | TTFT P99 | ITL 均值 | ITL P99 | TPOT 均值 | TPOT P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | -0.1323% (0/10) | +0.91% (2/10) | +0.46% (1/10) | +1.59% (0/10) | +2.67% (3/10) | +1.30% (0/10) | -0.05% (5/10) |
| V2.0 | -0.1291% (0/10) | +0.99% (1/10) | -0.26% (5/10) | +1.50% (0/10) | +1.97% (2/10) | +1.33% (0/10) | +0.59% (5/10) |
| V2.1 | -0.1522% (0/10) | +0.92% (5/10) | -0.93% (5/10) | +1.05% (0/10) | +0.34% (5/10) | +1.34% (0/10) | -0.16% (5/10) |
| V2.2 | -0.1229% (0/10) | +3.96% (3/10) | +3.21% (4/10) | +1.04% (0/10) | +4.62% (2/10) | +1.09% (0/10) | +1.08% (3/10) |
| V2.3 | -0.1304% (0/10) | -1.07% (6/10) | -1.56% (7/10) | +0.76% (0/10) | -0.10% (5/10) | +1.13% (0/10) | +4.56% (3/10) |

同版开启内核后，五版的平均 ITL 全部上升 0.76% 至 1.59%，每版都为 10/10 轮变慢。该时间表没有显示普遍加速。V2.3 相对 V2.2 的 TTFT 收益也不能直接归到内核上，同版 V2.3 关 → 开只有 −1.07%，其中六轮改善。

## 扩页专项

| 专项 | 吞吐 | TTFT 均值 | TTFT P99 | ITL 均值 | ITL P99 | TPOT 均值 | TPOT P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 关 · V2.1 | 214.58 | 389.86 | 882.05 | 8.76 | 9.00 | 8.77 | 13.98 |
| 关 · V2.2 | 218.35 | 391.09 | 884.46 | 8.82 | 9.47 | 8.76 | 13.10 |
| 开 · V2.1 | 208.07 | 389.34 | 879.79 | 9.09 | 9.34 | 9.09 | 14.52 |
| 开 · V2.2 | 213.17 | 389.57 | 882.79 | 9.04 | 9.57 | 8.97 | 13.42 |

| 对照 | 吞吐 | TTFT 均值 | TTFT P99 | ITL 均值 | ITL P99 | TPOT 均值 | TPOT P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 关 · V2.1 → V2.2 | +1.89% (9/10) | +0.15% (5/10) | -0.16% (6/10) | +0.37% (2/10) | +6.25% (2/10) | +0.06% (5/10) | -5.09% (10/10) |
| 开 · V2.1 → V2.2 | +2.76% (10/10) | -0.14% (6/10) | +0.32% (4/10) | -0.22% (7/10) | +2.72% (2/10) | -1.00% (9/10) | -6.69% (10/10) |
| V2.1 · 关 → 开 | -2.76% (0/10) | -0.46% (6/10) | -0.36% (7/10) | +3.41% (0/10) | +4.12% (1/10) | +3.49% (0/10) | +3.15% (4/10) |
| V2.2 · 关 → 开 | -2.34% (0/10) | -0.09% (5/10) | -0.28% (6/10) | +2.54% (0/10) | +0.89% (3/10) | +2.51% (0/10) | +2.28% (1/10) |

**V2.2 在两套内核上都降低了 TPOT P99。** 使用新内核时，V2.2 相比同内核的 V2.1，TPOT P99 配对中位数下降 6.69%，合计吞吐提高 2.76%，均为十轮同向。单轮只有 13 个请求，TPOT P99 的权重为最慢请求 88%、次慢请求 12%。十轮改善幅度从 0.95% 到 15.32% 不等。独立前缀的 TPOT P99 下降 6.73%，共享前缀仅下降 0.13%。该结论限于需要扩页的专项。

**抢占代价和次数分开看。** 两个内核各自在 B、C 各发生 50 次单请求抢占。每组累计写回都从 1,160 减至 450 页，少 61.21%，对应 4.85 GiB。没有发生重复抢占或恢复后无进展再次暂停。V2.2 旧、新内核各有 2、3 条请求进入保护。不能据此声称子树联合抢占或五秒保护解决了反复抢占。新内核中，累计停顿从 140.91 降至 136.64 秒，单次停顿中位数从 2.421 变为 2.433 秒，P99 从 5.561 降至 5.159 秒。

**内核单独比较仍有代价。** V2.1 → V2.2 的 ITL P99 差距从 +6.25% 缩到 +2.72%，两套内核各有八轮回退。但同版比较，V2.2 开启后 ITL P99 仍上升 0.89%，V2.1 升幅更大。在 `disjoint2` 的双请求阶段，V2.1 的 D 间隔中位数从 7.88 升至 8.50 ms，V2.2 从 8.60 升至 8.63 ms。差距缩小主要因为对照组变慢。V2.2 自身的平均 ITL 升高 2.54%，吞吐降低 2.34%。保留内核开关用于复现，默认继续关闭。

## 完整性与输出复验

- 新内核主组 50 次实测共 2,850 条请求，231,450 个输出 token，全部成功。客户端发送延后 P99 2.48 ms，最大 6.12 ms，有 102 条后继请求实际发送时前驱还在执行。关闭和开启内核的主组分别用同一份[已有 P 写回进度组](V2_FIXED_IO.md)和本次回放。比较结果由原始日志在本地独立复算，除归档路径外与远端一致。
- 扩页两种配置各 260 条，总计 520 条请求、333,480 个输出 token，全部成功。关闭时 V2.1、V2.2 发送延后 P99 为 1.15、1.09 ms，开启时为 1.52、1.15 ms。两套报告分别在本地与远端一致，五个计划摘要相同。
- 同版关 → 开的主组有 19/2,850 对贪心输出不同，A 至 V2.3 分别为 1、2、8、5、3 对。扩页组比较 V2.1 和 V2.2，关闭时 5/130 对、开启时 4/130 对不同，均在 `disjoint2`。全部在首 token 分歧，此时还没有执行 D 端注意力。用 GPU 回放各自记录的批次形状，主组 38/38、专项 10/10 和 8/8 均复现对应首 token，支持 Prefill 批次形状变化足以造成这些差异。不能把这项检查算成 D 内核验证。
- 对另选的 8 个观测样本、4 个请求索引，使用本地 RTX 4090 Laptop 运行两套图。包含输入长 12,002 的样本和索引 15 的短输出样本。每套图连续回放 461 个 Decode 步，覆盖 1 至 6 行。8/8 样本的目标 token 一致，目标 logits、P 前缀 KV 和 D 最终有效 KV 的摘要均相同，并复现原输出。使用 PyTorch 2.14.1+cu130、Triton 3.8.0，本地结果只用于正确性核对。同行用填充数据，未验证在线并发与传输字节。

## 复现与分析

从[固定对照规程](V2_FIXED_VERSIONS.md#复现与核验)取得原始 `tilesOn01.json`、模型、冻结数据、阈值和闭环来源 `source_run`。从[搬运对照](V2_FIXED_IO.md#复现方法)沿用最后的 `trial`，即只开 P 写回检查的两套矩阵所在目录。重新采集闭环来源会生成另一张表，需要两侧一起重测。不要将不同机器的实验配成同卡对照。

### 主实验

```bash
set -euo pipefail
source .venv/bin/activate
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
base="$trial"
dt=$(mktemp -d artifacts/opt/decode.XXXXXX)
for gpu in 2 3
do
    CUDA_VISIBLE_DEVICES="$gpu" python scripts/check_v2_decode_tiles.py --output "$dt/gpu$gpu.json"
done
python scripts/v2_fixed_plans.py --matrix artifacts/plans/tilesOn01.json \
  --fixed-arrivals "$source_run" --io-switch prefill_history_progress --decode-tiles --out "$dt/plans"
run_fixed_pair() {
    local dest=$1 left right status=0
    for pair in 01 23
    do
        TRITON_CACHE_DIR="$PWD/$dest/cache$pair" python scripts/v2_series.py \
          --config "$dest/plans/fixedAll$pair.json" --root "$dest/fixedAll$pair" \
          --devices "${pair:0:1},${pair:1:1}" >"$dest/$pair.log" 2>&1 &
        if [ "$pair" = 01 ]; then left=$!; else right=$!; fi
    done
    wait "$left" || status=1
    wait "$right" || status=1
    test "$status" = 0
    python scripts/audit_v2_runs.py "$dest/fixedAll01"
    python scripts/audit_v2_runs.py "$dest/fixedAll23"
    python scripts/compare_v2_fixed.py "$dest"/fixedAll{01,23} \
      --source "$source_run" --output "$dest/versions.json"
}
run_fixed_pair "$dt"
args=(--switch decode_tiles --off "$base"/fixedAll{01,23}
      --on "$dt"/fixedAll{01,23} --source "$source_run")
python scripts/compare_v2_fixed_io.py "${args[@]}" --output "$dt/io.json"
python scripts/check_v2_fixed_outputs.py "${args[@]}" --export-plan "$dt/shapes.json"
CUDA_VISIBLE_DEVICES=1 python scripts/check_v2_fixed_outputs.py \
  --plan "$dt/shapes.json" --output "$dt/outputs.json"
CUDA_VISIBLE_DEVICES=1 python scripts/check_v2_decode_tile_shapes.py \
  --plan "$dt/shapes.json" --output "$dt/cross.json"
```

`cross.json` 中的 `without_decode` 只计数，不能视为通过了 D 端交叉核验。复算索引 15 的影响时，可在[短输出敏感度脚本](V2_FIXED_IO.md#复算-tpot-尾部的敏感度)中把 `trial` 指向这里的 `dt`。

对独立选出的完整序列，以下命令使用本轮的八个观测位置。重跑后批次与驻留情况可能变化。若某行需要替代 D 端缓存，脚本会拒绝该观测，可用多个 `--sample 轮次:代号:索引` 显式指定其他无驻留行。

```bash
python scripts/check_v2_decode_samples.py --roots "$dt"/fixedAll{01,23} --export-plan "$dt/samples.json"
CUDA_VISIBLE_DEVICES=1 python scripts/check_v2_decode_samples.py --plan "$dt/samples.json" \
  --model models/Qwen2.5-1.5B --workload artifacts/frozen/evaluation.jsonl --output "$dt/samples-report.json"
```

### 扩页专项

五组均为外生到达。共享 1、27 页的两组分别相隔 288、1,216 ms，三组独立前缀在 0、62.020、109.308 ms 发送。程序从原始冻结输入重建根会话与时间摘要。两侧关闭和开启内核的计划、报告与尾部分析要传入同一组参数。

```bash
for mode in off on
do
    opt=()
    if [ "$mode" = on ]; then opt=(--decode-tiles); fi
    growth=$(mktemp -d "artifacts/opt/growth-$mode.XXXXXX")
    python scripts/v2_fixed_growth.py plan "${opt[@]}" --out "$growth/plans"
    for pair in 01 23
    do
        TRITON_CACHE_DIR="$PWD/$growth/cache$pair" python scripts/v2_series.py \
          --config "$growth/plans/fixedGrowth$pair.json" --root "$growth/fixedGrowth$pair" \
          --devices "${pair:0:1},${pair:1:1}" >"$growth/$pair.log" 2>&1 &
        if [ "$pair" = 01 ]; then left=$!; else right=$!; fi
    done
    status=0
    wait "$left" || status=1
    wait "$right" || status=1
    test "$status" = 0
    python scripts/audit_v2_runs.py "$growth/fixedGrowth01"
    python scripts/audit_v2_runs.py "$growth/fixedGrowth23"
    roots=("$growth"/fixedGrowth{01,23})
    python scripts/v2_fixed_growth.py report "${roots[@]}" "${opt[@]}" --output "$growth/report.json"
    python scripts/analyze_v2_growth_tail.py "${roots[@]}" "${opt[@]}" --output "$growth/tail.json"
    python scripts/export_v2_growth_outputs.py "${roots[@]}" "${opt[@]}" \
      --frozen artifacts/frozen --output "$growth/shapes.json"
    CUDA_VISIBLE_DEVICES=1 python scripts/check_v2_fixed_outputs.py \
      --plan "$growth/shapes.json" --output "$growth/outputs.json"
    echo "$growth"
done
```

### 录制 D 端时间线

在单独的实验副本应用 `patch -p1 < scripts/v2_overlap.patch`，保持相同的模型、输入和路径。只取 `base/plans/fixedAll01.json` 的第一个 suite，分别把 variants 设成 `["B0"]` 和 `["B"]`，每次单独启动服务并输出一份 SQLite。以下 `cfg`、`v` 为对应配置路径和版本代号。需要支持 CUDA Graph 跟踪的 Nsight Systems。测性能时使用未加补丁的代码。

```bash
t=$(mktemp -d artifacts/opt/trace.XXXXXX)
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=graph \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$t/profile" \
  python scripts/v2_series.py --config "$cfg" --root "$t/run" --devices 0,1
python scripts/analyze_v2_decode_completion.py "$t/profile.sqlite" \
  "$t/run/fixed01/s0/$v/attempt_001" --device 1 --index 15 --output "$t/completion.json"
```
