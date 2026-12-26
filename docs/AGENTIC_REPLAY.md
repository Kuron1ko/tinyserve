# FreeInference 多轮回放

这套客户端适用于 [V2 开发与实验计划](V2_START_BRIEF.md)。各版本对同一批输入做真实推理，逐轮输出只用于计时和回归核对。下一轮直接取清单里的固定合成历史。结果可以用于比较缓存复用、资源占用和服务延迟，不能用于评价回答质量或真实对话续写。

## 1. 获取带校验清单的原始轨迹

数据来自 William Nixon、Muxin Tian、Yunjia Zheng、Haryadi S. Gunawi、Juncheng Yang 的 [FreeInference Agentic Trace](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/tree/f65ece8f88f53e3d4e86766b565b8bc3f79344b1) 和[配套论文](https://arxiv.org/abs/2612.11778)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。TinyServe 从匿名链式块生成合成 token，并将一条顶层会话及其子会话转换为带依赖的请求。保留原始数据和运行结果在本地 `artifacts/` 下。

在 [README](../README.md) 所述环境中激活虚拟环境，进入仓库根目录运行。

```bash
source .venv/bin/activate
MODEL="$PWD/models/Qwen2.5-1.5B"
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("harvardMadsys/freeinference_agentic_trace", repo_type="dataset",
                  revision="f65ece8f88f53e3d4e86766b565b8bc3f79344b1",
                  local_dir="artifacts/freeinference",
                  allow_patterns=["release/*/traces/*.jsonl.zst", "release/*/manifest.json"])
PY
```

脚本会核对每个日期解压后的 SHA-256、字节数、行数，以及发布格式、周标识、分词器和块长。`--source` 也可指向单个日期文件，但需保留对应周的 `manifest.json` 和目录层级。按日或按周下载时，覆盖率分母仅包含实际读取的文件，具体范围见 `coverage.json` 的 `sources`。

## 2. 准备固定输入

下面的命令展示如何限定完整上下文与会话规模。按硬件和校准结果确定正式上限后，冻结两组清单及其 `.meta.json`，各版本共用同一份文件。

```bash
python prepare_freeinference.py \
  --source artifacts/freeinference --model "$MODEL" \
  --max-model-len 16384 --min-turns 2 --max-turns 16 \
  --max-output-tokens 1024 --per-split 100 --seed 0 \
  --output-dir artifacts/agentic
```

- 按顶层会话 ID 和准备阶段的种子确定分组，默认 `--calibration-fraction 0.2`。分组先于长度筛选，同一顶层会话的所有分支始终同组。组内按独立哈希排序，各保留至多 `--per-split` 个根。
- `--min-turns` 只看根自身的请求数，`--max-turns` 计入所有分支。`--max-output-tokens` 逐请求检查。任一轮的合成输入加输出目标超出上下文、输出目标缺失或非正、输入计数矛盾或时间无效，整根排除。
- `--max-session-seconds` 限制原始首个请求开始到最后一个分支结束的跨度。`--max-wait-seconds` 限制任意一次依赖等待。两项默认均不限。`--roots-file` 可指定每行一个根 ID 的文本或筛选过的 `sessions.jsonl`，有遗漏会报错。

| 文件 | 可核查的内容 |
| --- | --- |
| `coverage.json` | 全部及各组的上下文覆盖率、有效完整会话数、多轮会话数、平均输入与输出、筛选与抽样前后差异。`--contexts` 可追加候选上限。一个会话可有多个排除原因 |
| `sessions.jsonl` | 每根的原始起点、自然时长、等待、请求数、分支数、长度分布摘要、分组和入选情况 |
| `calibration.jsonl`、`evaluation.jsonl` | 每行一根，`turns` 内按依赖顺序保存会话、输入 token ID、输入哈希、输出目标及原始时间。以 `client_id` 对齐各次运行 |
| `*.meta.json` | 来源清单哈希、词表哈希、数据哈希、校准集输入中位数、前缀和整页数量、误差与尾部长度 |

### 前缀和依赖的边界

按上游 [release 的输入块定义](https://github.com/HarvardMadSys/freeinference_agentic_trace/blob/58e7fc5934b446b33b8eb9c5c28977eace4dc154/release/schema.py) 和[会话嵌套规则](https://github.com/HarvardMadSys/freeinference_agentic_trace/blob/58e7fc5934b446b33b8eb9c5c28977eace4dc154/release/trace_lines.py#L123-L149) 读取数据。

1. 每个 `(week, block_id)` 确定性映射为 16 个普通模型 token。周内相同链式块生成相同输入。完整长度取 `role_tokens` 之和，尾部不足 16 个 token 的内容按请求单独合成。单独保存供应商的 `provider_prompt`，输出目标取 `provider_tokens.completion`。
2. 对每个会话，比较此前输入中出现过的最长连续块前缀与实际合成输入的连续块前缀。每 16 个完整块组成 256-token 物理页。`reusable_pages` 是清单中同一会话先前输入所能解释的上界，`overhang_tokens` 汇总对齐到整页时剩余的 token。实际命中还要核对服务端计算、写入、引用和驱逐事件。
3. `turn` 是本会话的请求序号，从 0 开始。`user_turn` 保留轨迹标记的用户轮次。一次用户输入可能产生多次模型调用。相邻请求按前次结束到下次开始的间隔等待，重叠时钳到零并保留原始差值。子会话等待触发它的父请求结束，兄弟分支可并发。父请求的下一步同时等待原始间隔到期和依赖分支结束，避免把工具等待累计两次。
4. 首次发送后，无论成功、超时或流中断，后续请求都沿同一张依赖图继续。请求体包含 `x_session_id`、`x_turn`、`x_request_id`，只传当前输入。采样固定 `temperature=0`、`ignore_eos=true` 和该轮输出目标，禁止向调度策略提供未来回访信息。

## 3. 单独核对一次回放

启动服务并确认 `/health` 正常后，先检查到达计划。首次仅预览，再用相同参数去掉 `--plan-only` 发送。每轮使用新输出路径。

```bash
RUN="$(mktemp -d artifacts/agentic/check_XXXXXX)"
python bench_agentic.py \
  --model "$MODEL" --url http://127.0.0.1:8000 \
  --workload-file artifacts/agentic/calibration.jsonl --sessions 4 \
  --output "$RUN/results.jsonl" --plan-only
```

`root_arrival_span_s` 只计顶层到达跨度。抽样后会话间隔可能很长，还需查看 `sessions.jsonl` 中各根的持续时间。默认使用原始到达差及轮间等待，模型耗时按当前运行计。

| 参数 | 用途 |
| --- | --- |
| `--sessions N` 或 `--roots-file FILE` | 取冻结顺序前 N 根，或在本组内点选完整根，均不重复 |
| `--first-turn-only --save-token-ids` | V1 对 A 只发每根的首个请求并保存输出序列。所有轮次默认保存输出哈希 |
| `--rate R --seed S` | 顶层会话以每秒 R 根的泊松过程到达，种子只决定间隔。根内请求继续按依赖发送 |
| `--arrival-scale F` | 将原始根到达间隔乘 F，0 表示突发。与 `--rate` 互斥 |
| `--wait-scale F` | 将依赖等待乘 F，0 表示只等上游完成。加速或突发条件与原速结果分开报告 |
| `--timeout S` | 每轮请求从发出到整个流结束的截止时间，默认 120 秒 |
| `--no-warmup` | 独立客户端默认预热一次且不计时。矩阵在已预热服务上使用此开关 |

到达过程参考 [vLLM 的 get_request](https://github.com/vllm-project/vllm/blob/8a24dabe22883c1640cc81b5e1f8a55b7b558cbf/vllm/benchmarks/serve.py#L503-L604)。这里按顶层会话抽取指数间隔，沿用 TinyServe 的随机数生成器，不强制把采样总跨度缩放到目标时间。对比时核对实际到达率。

### 指标与低负载校准

默认以校准清单的输入 token 中位数向下取整作为长短分界，等于分界算短。服务端调度粒度独立设置。低压 B0 校准时可加 `--write-slo artifacts/agentic/slo.json`。校准必须有两组成功请求及至少一个多 token 成功输出。后续所有组传 `--slo-file artifacts/agentic/slo.json`，冻结短输入、长输入各自的 TTFT P95 及全体成功多 token 请求的逐请求最大间隔 P95。该阈值仅作相对实验参照。

- `results.plan.json` 在发送前写入清单、依赖、计划到达、请求体哈希、截止时间和预热规则。`plan_sha256` 不包含服务地址和实际耗时。同一对照要求相同的计划哈希与 SLO 文件。
- `results.jsonl` 按完成顺序逐条追加。`client_id` 关联服务端请求事件，`request_id` 是 SSE 返回的 ID。`token_times_s` 相对实际发送时刻。失败保留部分输出、错误与耗时。只在收到完整目标、结束原因和 `[DONE]` 时计成功。
- `results.summary.json` 汇总全部、长短、首轮、续轮的 TTFT 和合并 ITL 分位数、每请求最大间隔、首至第二 token 间隔、失败原因及完整会话成功率。分位数只统计成功样本，未配置 SLO 时达标率与 Goodput 为 `null`。
- 计时从预热后到末次请求结束，包含所有等待和排空。到达率取 `(N−1)/(末次发送−首次发送)`。达标请求必须成功且同时满足本组 TTFT 与单请求最大间隔约束，单 token 只判断 TTFT。达标数除以整轮时长得到 Goodput。`pd.agentic_metrics.paired(left, right)` 对齐两份 `results.jsonl`，另算共同成功集合的延迟并列出输出不一致的请求。

## 4. 运行配对矩阵

用仅监听回环地址的 V2 服务，启用 `--experiment-reset 1 --trace artifacts/agentic/server.jsonl`。服务启动后先独立预热一次，矩阵每轮重置缓存和策略，保留已加载权重与编译结果。运行期间独占该服务，避免其他请求混入。下面的 `plan.json` 仅演示配置语法，负载和压力参数由校准决定。

```json
{
  "url": "http://127.0.0.1:8000",
  "model": "models/Qwen2.5-1.5B",
  "workload_file": "artifacts/agentic/evaluation.jsonl",
  "slo_file": "artifacts/agentic/slo.json",
  "timeout": 120,
  "settings": {},
  "suites": [
    {
      "name": "paired",
      "variants": ["A", "B0", "B", "C1", "C", "D"],
      "seeds": [0, 1, 2, 3, 4],
      "sessions": 10,
      "rate": 1,
      "wait_scale": 1,
      "settings": {}
    }
  ]
}
```

```bash
python scripts/run_v2_matrix.py --config plan.json --root artifacts/matrix --dry-run
python scripts/run_v2_matrix.py --config plan.json --root artifacts/matrix \
  --trace artifacts/agentic/server.jsonl
```

每个套件可覆盖 `workload_file`、`roots_file`、`slo_file` 与 `settings`。低负载校准可用单个 B0 种子和 `write_slo` 指定新阈值文件，输出成功后再运行正式套件。V1 独立启动，单独使用 `variants=["V1"]`，不传重置参数，运行前确认 `/health`、`/metrics` 和对应的 `--trace`。首轮回归 A 也要显式设 `first_turn_only=true`，使用相同的输入、模型路径和定时参数。每个 V1 种子重新启动空缓存服务，随后用 `--resume` 继续。

按种子轮换版本顺序。在 `<root>/<suite>/s<seed>/<variant>/attempt_001/` 保存客户端结果、重置配置、前后指标及独立 `events.jsonl`。每轮预留至少 350 毫秒刷新指标，确认双端请求和入口在途数都为零后截取日志。`run.json` 中 `status=ok` 表示调度与留档完整，仍需报告请求失败数。中断后用原命令添加 `--resume`，完整轮校验后跳过，失败轮保留原目录并另开下一次尝试。同一套件的会话、输入、输出目标必须一致，同一种子还要求计划哈希一致。
