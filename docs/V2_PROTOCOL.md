# V2.0–V2.3 双卡实验规程

**当前主对照采用固定到达时刻。** 参见[固定时间表及五版本复现命令](V2_FIXED_VERSIONS.md#复现与核验)和[两项 KV 搬运对照](V2_FIXED_IO.md)。将 V2.1 闭环记录中全部 57 条请求的计划时刻冻结，每版在相同物理卡上配对 10 次。按实际发出时刻计算客户端延迟，另报发送偏差和前后轮重叠。下文的闭环流程用于构造来源、验证真实的前后轮依赖和单独施加压力，几类实验分开报告。

## 原闭环与专项实验

实验代码固定为 [bfa5282](https://github.com/Kuron1ko/tinyserve/tree/bfa5282e54a3053d547fc16106a85cef7248e8fe)。见[原始设计](核心设计.txt)、[实现调整](V2_ADJUSTMENTS.md)和[统计口径](PD_V2_PLAN.md)。每套服务为单机 1P1D，P、D 分别完整加载一份 Qwen2.5-1.5B。四卡时两套服务并行跑独立的实验组，同一组的对照、实验版本始终使用相同物理卡。没有启用多 P、多 D 调度。

## 1. 准备和校准

按[部署说明](../README.md)安装 cu124 环境、下载指定版本权重，按[回放手册](AGENTIC_REPLAY.md)第 1 节下载带清单的 FreeInference。下文所有命令都从仓库根目录开始，另开终端时重新激活环境。固定模型相对路径，便于跨服务核对请求体哈希。

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
mkdir -p artifacts/lab
python prepare_freeinference.py --source artifacts/freeinference \
  --model models/Qwen2.5-1.5B --max-model-len 16384 --max-turns 16 \
  --max-output-tokens 1024 --min-turns 2 --per-split 300 --seed 0 \
  --output-dir artifacts/frozen
python scripts/v2_cohorts.py artifacts/frozen
```

- 整个发布版本共 12,002 个根、1,222,199 步。有效多轮完整根在 8,192、16,384、32,768 token 限制下分别为 168、557、1,623 个。选择 16,384 兼顾单请求可用页数和高并发测量。再限制总步数与单步输出后剩 318 个根，占全部根约 2.65%。校准和评测分别保留 64 根 486 步、254 根 2,062 步。
- 主回放只从每组中选总等待不超过 11 秒、总输出不超过 800 token 的完整会话。按总输出计数排序并以根 ID 破同分，划分 12 个等频区间取各区间中点。此范围偏向较短、等待较少的会话。校准 12 根 64 步，评测 12 根 57 步，后者共输入 333,928、输出 4,629 token。真实生成不拼入后续输入。主回放没有子代理分支，不能据此评价子代理并行。
- 另取原速组。在完整评测根中筛选总等待少于 25 秒的会话，取同周开始时间最接近的一对，间隔 252 ms，共 5 步。保留全部等待与依赖。五次原速回放只反映同一对会话的运行波动。还在校准集选一条含历史改写、总等待最短的完整会话做功能对照。
- 筛选和回放可使用离线长度，在线打分不读取未来轨迹。真实回访分母只按连续完整页计算。分组边界取 486 条校准输入中位数 5,172 token，和调度器的 512 token 分块独立。

运行下列命令前先完成 README 第 5 节的功能检查。用预热后的 B0 服务校准，确保已启用重置和独立事件日志，运行期间不要另发业务请求。

```bash
cat > artifacts/calibration.json <<'JSON'
{
  "model": "models/Qwen2.5-1.5B",
  "url": "http://127.0.0.1:8000",
  "workload_file": "artifacts/frozen/calibration.jsonl",
  "roots_file": "artifacts/frozen/calibration.roots",
  "suites": [{"name":"slo","variants":["B0"],"rate":0.35,"seeds":[0],
              "write_slo":"artifacts/lab/thresholds.json"}]
}
JSON
python scripts/run_v2_matrix.py --config artifacts/calibration.json \
  --root artifacts/calibration --trace artifacts/lab/events.jsonl
python scripts/v2_plans.py
```

本次用短输入 56 条和长输入 8 条的 TTFT P95 确定相对门槛，分别约 170.16、196.47 ms。请求内最长相邻间隔的门槛为 51.04 ms。全部版本使用同一份未取整的阈值，重跑校准会得到新的参照。以上门槛仅用于该实验，长组样本少，不能推为业务 SLO。

校准负载 0.35、1.5、6、30 根/秒下，B0 分别完成 103.88、155.53、166.88、164.84 输出 token/s。按这四次试跑，选 0.35 低压、1.5 接近本批次吞吐平台、30 集中突发。每档只有 12 个根，不能把瞬时突发当作可持续容量。6 根/秒下另在 P/D 各 192/96 页和每端 CPU 192 页的同一对设备上扫描压力因子。单次结果只用于选参数。

| a | CPU 暂存比例 | GPU 预占 GiB·s/请求 | P99 TTFT 毫秒 |
|---:|---:|---:|---:|
| 1.2 | 39.06% | 0.0098 | 4,282 |
| 1.5 | 45.31% | 0.0099 | 4,361 |
| 2.5 | 50.00% | 0.0118 | 4,334 |
| 4.0 | 56.25% | 0.0104 | 4,484 |

1.2 在以上扫描中预占最低、暂存较少，正式实验保留该值。另在另一对设备试过 1.0，因卡对不同单独留档。保持 G=256、λ=1、单个保护位、严格超过 5 秒才保护、ε=1 秒。错误驱逐观察窗固定为 5 秒，覆盖校准组常见短回访，将右端不足 5 秒的驱逐剔除。

## 2. 正式运行

停止校准服务，保证 8000 和 8001 端口可用。复现本次四卡实验时开三个终端。每个终端先进入项目并执行 `source .venv/bin/activate`。所有版本使用 16 条批上限、1,024 token 前向预算、512 token 分块、256 token 页、Triton 注意力和页拷贝、NCCL 数据通道，控制消息使用本机进程队列。超时为 120 秒。虚拟页上限不改变 GPU 预分配张量的大小。

终端一持续采样，两个实验终端结束后按 Ctrl+C 停止。

```bash
python scripts/v2_resources.py --output artifacts/lab/gpu.jsonl --devices 0,1,2,3 --interval .5
```

终端二使用卡 0、1。脚本每个 V1 种子重新启动服务，V2 每轮重新初始化策略、引用和历史。服务启动后先用 1,024 和 513 token 两条独立输入预热。每个实验都等待服务排空才归档。

```bash
python scripts/v2_series.py --config artifacts/plans/v1.json --root artifacts/lab/v1 --devices 0,1
python scripts/v2_series.py --config artifacts/plans/main.json --root artifacts/lab/main --devices 0,1
```

终端三并行使用卡 2、3。两卡机器可在终端二完成后串行运行此组，将设备参数和所有资源采集命令中的卡号改成 0、1。

```bash
python scripts/v2_series.py --config artifacts/plans/limited.json --root artifacts/lab/limited --devices 2,3
```

- `v1` 单独运行 5 轮。主组含 A 的 5 轮首步回归、原速组及三档压力，合计 125 轮。容量组另 120 轮。每个种子比较 A、B0、B、C1、C、D，顺序循环平移。首步仅比较 V1 和 A。固定种子 0–4，保留全部成功和失败的请求。若中途退出，检查日志后在相同命令后加 `--resume`。不可改写本轮输入或配置，失败尝试保留。
- 容量组统一使用 30 根/秒。先跑同卡对的完整物理池对照，再把 P/D 的可用 GPU 页从各 1,024 页限制为 192/96。之后以这个 GPU 条件为基线，分别单独将 CPU 页从每端 192 降至 72，或将解码余量从 256 token 降为 0。扩页保底始终为 2 页。
- 每个条件逐请求比对 ID、输入哈希、目标输出和计划哈希。端到端时长包括所有依赖、等待和排空。跨轮输入固定，批次相关的 BF16 输出哈希差异另报。版本对的时延只在各自成功请求上统计，成功集合不同再核对共同成功部分。没有抢占时不评价抢占缓解效果。

## 3. 汇总

```bash
for run in v1 main limited; do
  cards=0,1
  if [ "$run" = limited ]; then cards=2,3; fi
  python scripts/v2_resources.py --input artifacts/lab/gpu.jsonl \
    --summarize "artifacts/lab/$run" --devices "$cards"
  python scripts/audit_v2_runs.py "artifacts/lab/$run"
done
python scripts/report_v2.py --root artifacts/lab/main --v1-root artifacts/lab/v1 \
  --window-s 5 --output artifacts/lab/main/report.md
python scripts/report_v2.py --root artifacts/lab/limited --window-s 5 \
  --output artifacts/lab/limited/report.md
```

按种子先做配对差，再报中位数和范围。链接的代码版本、配置生成器和回放哈希用于复核。逐 token 时刻、设备采样、请求记录、日志以及自动生成的明细表只保存在本地实验目录。

离线复核脚本在服务版本冻结后添加，用当前分支运行。它独立检查请求依赖、每个成功请求的原始传输量及序号、唯一 commit、输出长度与逐 token 哈希、引用计数和排空后的资源。重建流量独立计量。V1 缺少 V2 事件，只检查工作量、依赖与排空，另在配对报告中按输出哈希做回归核对。

使用当前分支的离线汇总脚本时，同目录还会生成 `report.groups.csv`。按负载、版本对和 `group` 筛选全部、短输入、长输入、首轮或续轮。比率的原始值为 0–1，配对差单位为百分点。相对改善只对非零基线计算，每列的 `n` 是可计算的种子数。空值表示没有有效观测。子组吞吐均以该轮的完整时长作分母。单轮样本数和失败数见同组的 `requests`、`failed`、`ttft_ms.samples`、`itl_ms.samples`、`max_gap_ms.samples` 行。

## 4. 额外的扩页诊断

原定矩阵中生成长度常被 256 token 的余量覆盖。为单独观察抢占，在正式方案冻结后增加以下诊断，不改正式组的样本、参数或统计。仅用校准集中首轮输出最长的三个根，各保留首轮，合计 87 个输入页，D 限为 89 页。关闭预留余量和扩页保底，观察输出增长跨页时的暂停与恢复。三条首轮没有共享整页，不能测试共享子树联合释放的性能。以实际触发次数为准。

等主组释放 0、1 卡后执行，保持设备采样。该组没有参与调参或正式结论。

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('artifacts/frozen')
with (p/'calibration.jsonl').open() as f:
    roots = sorted(map(json.loads, f), key=lambda r: (-r['turns'][0]['output_tokens'], r['root_id']))[:3]
selected = Path('artifacts/plans/expansion.roots')
selected.write_text(''.join(r['root_id']+'\n' for r in roots))
config = json.loads(Path('artifacts/plans/main.json').read_bytes())
config.update(workload_file=str(p/'calibration.jsonl'), roots_file=str(selected),
              suites=[dict(name='expand', variants=['B','C1','C'], seeds=list(range(5)), rate=30,
                           first_turn_only=True, settings=dict(gpu_pages_d=89, headroom_tokens=0, efloor_blocks=0))])
Path('artifacts/plans/expansion.json').write_text(json.dumps(config, indent=2)+'\n')
PY
python scripts/v2_series.py --config artifacts/plans/expansion.json \
  --root artifacts/lab/expansion --devices 0,1
python scripts/v2_resources.py --input artifacts/lab/gpu.jsonl \
  --summarize artifacts/lab/expansion --devices 0,1
python scripts/audit_v2_runs.py artifacts/lab/expansion
python scripts/report_v2.py --root artifacts/lab/expansion \
  --window-s 5 --output artifacts/lab/expansion/report.md
```

## 5. 额外的预计提升对照

在 GPU 受限组发现重复预取后，另用 0、1 卡运行 B 版的配对诊断。固定相同的 GPU 配额、压力因子与 CPU 页数，保留按需提升。每个种子分别运行 `prefetch_k=2` 与 `0`，交替先后顺序。此参数同时作用于 P 和 D，不能据此把全部差异归因于单端。两种设置都在同一卡对重跑，不借用 2、3 卡上的正式 B 版数据。

```bash
python - <<'PY'
import json
from pathlib import Path
plans = Path('artifacts/plans')
config = json.loads((plans/'main.json').read_bytes())
config['settings'].update(gpu_pages_p=192, gpu_pages_d=96)
config['suites'] = [
    dict(name=f'k{k}_seed{s}', variants=['B'], seeds=[s], rate=30, settings=dict(prefetch_k=k))
    for s in range(5) for k in ((2,0) if s%2 == 0 else (0,2))]
(plans/'prefetch.json').write_text(json.dumps(config, indent=2)+'\n')
PY
python scripts/v2_series.py --config artifacts/plans/prefetch.json \
  --root artifacts/lab/prefetch --devices 0,1
python scripts/v2_resources.py --input artifacts/lab/gpu.jsonl \
  --summarize artifacts/lab/prefetch --devices 0,1
python scripts/audit_v2_runs.py artifacts/lab/prefetch
python scripts/report_v2_prefetch.py --root artifacts/lab/prefetch \
  --output artifacts/lab/prefetch.json
```

最后两步用当前分支执行。脚本先检查计划、服务配置和逐请求身份，再比较每个种子的服务指标。预取量按已完成的历史页提升次数计。D 端提升前排队只统计已完成提升的暂存请求，扣除异步复制启动到控制器观察到完成的时间。优先查看失败数、TTFT P99、ITL P99、用户达标率和实际吞吐，避免用预取次数减少本身评价性能。
