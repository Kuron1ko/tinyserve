# V2.0 单页 KV 搬运的启动开销

## 目标和边界

[RMSNorm 主组](V2_RMS.md#相邻版本)中，B0 有 16 个持续生成间隔在 D 和客户端都高于同种子 A 的 ITL P99，15 个与按需提升窗口重叠。将这个现象作为排查线索。一次历史页提升涉及 CPU 到 GPU 的异步复制、各层散写和完成事件。即使 GPU 复制本身没有变慢，控制线程反复提交这些操作的时间也可能影响下一步调度。

[单页搬运](../pd/page_copy.py)在原有的 Triton 实现上增加一条可选路径。加载模型后分别预热整页聚集和散写，保留各自的已编译启动器，避免每一页重新做 Triton JIT 的参数解析与查找。每次调用仍传入真实的缓冲区地址、物理页号，使用当前 CUDA 流。指针未按 16 字节对齐等不满足复用条件的输入仍走常规派发。跨卡张量打包、单页 DMA、每页完成事件、引用计数、历史页顺序、水位和预取策略均保持不变。

- 默认服务与已有实验配置不变。V2 可显式指定 `--kv-page-copy triton_cached`，矩阵顶层写 `"kv_page_copy": "triton_cached"`，切换时重启服务。要求 NVIDIA CUDA 和 Triton 3.2.0，该版本编译产物的调用参数与其他版本可能不同。
- [服务预热](../pd/worker.py)会在 P、D 分别校验两个方向的真实复用。显式请求时若版本不支持或自检失败，启动报错。预热完成后清零 `launcher_hits`，后续 P/D 的指标按进程累计，实验轮次重置不会归零。只读同一轮内的增量。
- 独立算子测试核对动态页号、偏移缓冲区、不同 CUDA 流、跨层逐字节一致性以及未选中的页面。微基准测量主机提交和等到最后一个完成事件的总时长。服务对照另算客户端指标，不能用发射耗时的降幅推算用户收益。

## 单卡微基准

在远端 RTX 4080 SUPER 上，10 项定向测试通过。模型布局为 28 层、每页 256 个 token、2 个 KV 头、每头 128 维，BF16，每页 7 MiB。物理池可用 96 页。种子 47 和 73 分别生成 40 对相同的随机页号，轮换常规与缓存版的先后顺序。计时前后均核验选中页和其余物理页。变化率为每对变化率的中位数。

| 路径 | 方向 | 种子 47 主机提交 | 种子 73 主机提交 | 种子 47 等待完成在内 | 种子 73 等待完成在内 |
|---|---|---:|---:|---:|---:|
| 只运行单页算子 | 聚集 | −59.05% | −62.03% | −46.57% | −48.90% |
| 只运行单页算子 | 散写 | −62.22% | −63.37% | −50.90% | −51.82% |
| 单页带 DMA | 写回 | −26.65% | −27.75% | −6.89% | −7.00% |
| 单页带 DMA | 提升 | −30.64% | −31.90% | −0.11% | −0.14% |
| 连续 8 页 | 写回 | −30.97% | −32.06% | −1.40% | −1.21% |
| 连续 8 页 | 提升 | −36.03% | −37.12% | +0.06% | −0.05% |

连续 8 页的提交列先算每轮每页的平均主机提交耗时，完成列为整批等到最后一个事件的时间。种子 47 的单页写回提交中位数从 106.32 降至 79.21 微秒，等待完成在内从 415.50 降至 387.35 微秒。单页提升提交从 90.51 降至 63.00 微秒，等待完成在内从 354.41 到 357.02 微秒。单侧中位数之比和配对变化率中位数可能方向不同。

## V2.0 服务回放

采用[主压力组](V2_RMS.md#服务回放口径)同一份 12 条根会话，固定 128 MiB 恢复、256 MiB 暂停、两种融合算子和 1P1D 的页池。只运行 B0。[常规派发与启动器缓存](https://github.com/Kuron1ko/tinyserve/commit/a4d101a0c9d7bb1fa37f2611b057fa9738e78606)在 0/1 号卡按关、开回放种子 0～2，在 2/3 号卡按开、关回放种子 3、4。五轮同卡配对，每次切换重启服务。

| 常规 → 缓存 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| B0 | −0.12% | −4.37% / +2.05% | −0.56% / −2.47% | −1.22% / **−5.49%** |

10 轮、570 个请求全部成功，46,290 个输出 token 通过审计。285 对中有 280 对贪心输出完全相同。5 对分叉的 10 个形状都重现了各自原始输出到首次分歧的部分。2 个形状使用从 P 重建的前缀代替 D 的常驻页。形状复验无法证明在途 KV 正确，独立字节核对由前面的算子测试和微基准提供。

| 角色与方向 | 页次，常规 → 缓存 | 每页提交中位数，微秒 | 逐页提交耗时合计，ms |
|---|---:|---:|---:|
| P 写回 | 1,088 → 1,092 | 160.4 → 110.2 | 278.8 → 212.7 |
| P 提升 | 808 → 796 | 312.4 → 202.3 | 306.0 → 188.6 |
| D 写回 | 2,135 → 2,102 | 511.8 → 402.2 | 1,717.9 → 1,080.4 |
| D 提升 | 2,277 → 2,409 | 339.6 → 229.2 | 997.2 → 763.3 |

**可复核的直接收益。** D 两个方向合并的单页主机提交中位数从 419.9 降至 304.8 微秒，降低 27.4%。五个种子分别计算中位数也全部下降。D 的总搬运页次反而增加 99。计时覆盖控制线程进入复制路径到返回，包含可能的线程调度延迟，不能直接相加算成用户节省的时间。

**异常点及结论。** TPOT P99 按种子变化 −8.29%、−1.21%、−5.49%、−48.60%、−2.21%。常规路径种子 3 的第一笔 D 端写回在提交调用内花费 409.02 ms，`d94cfb…-0` 和 `bfdc1c…-0` 各出现一次超过 400 ms 的客户端间隔。该轮保留在主表。仅作敏感性检查，排除种子 3 的完整配对后，其余四对的 TPOT P99 变化率中位数约 −3.85%。常规路径在启动时预热打包与解包，缓存路径还自检两个方向的单页调用。没有独立观测可区分首次使用、线程调度和其他系统开销。TTFT P99 只有 2/5 改善，种子 2 升高 31.44%。保留默认关闭，不能据此认定有稳定的吞吐或首 token 收益。

## 复算

按 [RMSNorm 实验](V2_RMS.md#复算)准备环境和冻结数据。以下选择独立空目录。生成计划后将对照范围缩至 B0，保留主组所有请求和种子。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
o=artifacts/opt/out
mkdir -p "$o"
for seed in 47 73; do
    CUDA_VISIBLE_DEVICES=3 python scripts/bench_v2_page_launch.py --pool 96 --pages 8 \
        --repeats 40 --seed "$seed" --output "$o/page_launch_$seed.json"
done
python scripts/v2_plans.py --optimization
python - "$o" <<'PY'
from pathlib import Path
import json, sys
for suffix in ("01", "23"):
    for arm in ("Off", "On"):
        cfg = json.loads(Path(f"artifacts/plans/launch{arm}{suffix}.json").read_bytes())
        cfg["suites"][0]["variants"] = ["B0"]
        with (Path(sys.argv[1]) / f"launchB0{arm}{suffix}.json").open("x") as out:
            json.dump(cfg, out)
PY
run_copy() {
    cards=$1
    shift
    for tag in "$@"; do
        python scripts/v2_series.py --devices "$cards" --config "$o/$tag.json" --root "$o/$tag"
        python scripts/audit_v2_runs.py "$o/$tag"
    done
}
run_copy 0,1 launchB0Off01 launchB0On01 & left=$!
run_copy 2,3 launchB0On23 launchB0Off23 & right=$!
wait "$left"
wait "$right"
pairs=("$o/launchB0Off01" "$o/launchB0On01" --also-pair "$o/launchB0Off23" "$o/launchB0On23")
python scripts/compare_v2_trials.py "${pairs[@]}" --suite gpu --versions B0 \
    --allow-setting kv_page_copy --output "$o/launch-paired.json"
python scripts/prepare_v2_rope_rows.py --page-launch "${pairs[@]}" \
    --export-plan "$o/launch_shapes.json" --export-expected "$o/launch_expected.json"
if python -c 'import json,sys;sys.exit(not bool(json.load(open(sys.argv[1]))))' "$o/launch_shapes.json"; then
    CUDA_VISIBLE_DEVICES=2 python scripts/prepare_v2_rope_rows.py --page-launch \
        --plan "$o/launch_shapes.json" --output "$o/launch_replay.json"
    python scripts/prepare_v2_rope_rows.py --page-launch \
        --report "$o/launch_replay.json" --expected "$o/launch_expected.json"
fi
python - "$o" <<'PY'
from pathlib import Path
from statistics import median
import json, sys
o = Path(sys.argv[1])
for switch in ("Off", "On"):
    rows = {k: [] for k in ("P", "D")}
    for suffix in ("01", "23"):
        root = o / ("launchB0"+switch+suffix)
        for file in sorted(root.glob("gpu/s*/B0/attempt_001/events.jsonl")):
            with file.open("rb") as f:
                events = list(map(json.loads, f))
            for role, store in rows.items():
                hits = [e.get("launcher_hits") for e in events
                        if e.get("role")==role and e["kind"]=="metrics"]
                assert hits and (all(x is None for x in hits) if switch=="Off" else
                                 all(type(x) is int for x in hits) and hits[-1] > hits[0])
                moves = [e for e in events if e.get("role")==role and e["kind"]=="cache_move"
                         and e["bytes"] and not e.get("copy_elided", False)]
                assert moves and all(e["bytes"] == 7 * 2**20 for e in moves)
                store.append(moves)
    for role, runs in rows.items():
        assert len(runs) == 5
        for direction in ("L1->L2", "L2->L1", "both"):
            groups = [[m["copy_submit_ms"] for m in run if direction=="both"
                       or m["direction"]==direction] for run in runs]
            samples = [d for group in groups for d in group]
            print(switch, role, direction, len(samples), round(1000*median(samples), 1),
                  round(sum(samples), 1), [round(sum(g),1) for g in groups],
                  [round(1000*median(g),1) for g in groups], round(max(samples),2))
PY
```
