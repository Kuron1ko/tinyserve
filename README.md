# TinyServe · 分离式推理与多轮 KV 缓存管理

当前可以在同一台双卡机器上启动 **1P1D 推理服务**。P 负责 Prefill 和 HTTP 入口，D 负责 Decode。两端各加载一份完整模型，通过 Unix socket 交换控制消息，通过 NCCL 传输 KV 页。

**V2 支持固定合成历史的多轮回放、增量 KV 交接、分层缓存、抢占恢复和回访驱逐。** 采用 [FreeInference Agentic Trace](https://github.com/HarvardMadSys/freeinference_agentic_trace)。第 3、4 节用于检查原有 V1 路径，第 5 节启动 V2。SSD 只留接口，本轮为同机单对 P、D。

| 需要了解的内容 | 入口 |
| --- | --- |
| CPU/GPU 同步、缓存抖动、调度和输出链路的实测审查 | [V2 全链路性能审查](docs/V2_PERFORMANCE_REVIEW.md) · [优化与对照记录](docs/V2_OPTIMIZATION.md) |
| 固定到达下的相邻版本比较、扩页抢占及回访达标率 | [V2.0 至 V2.3 压力对照](docs/V2_PRESSURE_CHECK.md) |
| 250 轮正式对照与扩页、预取诊断的结论 | [V2.0–V2.3 实验报告](docs/V2_EXPERIMENTS.md) |
| V2 分阶段任务、对照组和指标计算方式 | [V2 开发计划表](docs/PD_V2_PLAN.md) |
| 数据准备、基准入口与配对回放 | [多轮回放手册](docs/AGENTIC_REPLAY.md) |
| 复现本次校准、四卡分组和正式实验 | [V2 实验规程](docs/V2_PROTOCOL.md) |
| 基础框架参考与边界条件 | [实现调整记录](docs/V2_ADJUSTMENTS.md) |
| 当前服务结构和请求调用链 | [项目结构](PROJECT_STRUCTURE.md) · [当前 PD 实现](docs/PD_DESIGN.md) |
| 抢占保护和 Radix 子树选择 | [V2.2 设计](docs/PD_V2_2.md) |
| 开发分支与 GitHub 同步 | [开发约定](AGENTS.md) |

## 1. 获取代码与安装环境

在同一台 Linux x86_64 双卡主机上操作。推荐 Ubuntu 22.04 和 Python 3.11，安装脚本支持 Python 3.10–3.12。下面使用 Bash 和 CUDA 12.4。先确认两张 GPU 均可见，磁盘能容纳虚拟环境、下载缓存和模型权重。

首次部署从开发分支克隆。若已有项目目录，先核对分支和工作区，再从安装步骤继续。

```bash
git clone --branch tinyserve-1.0 https://github.com/Kuron1ko/tinyserve.git ~/tinyserve
```

```bash
cd ~/tinyserve
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
python3 --version
df -h . /tmp
export CUDA_VISIBLE_DEVICES=0,1
mkdir -p "$PWD/artifacts/tmp" "$PWD/artifacts/pip-cache"
export TMPDIR="$PWD/artifacts/tmp" PIP_CACHE_DIR="$PWD/artifacts/pip-cache"
bash scripts/setup_env.sh cu124
source .venv/bin/activate
python -c 'import sys, torch, triton; print(sys.executable, torch.__version__, torch.version.cuda, triton.__version__)'
python -m pip check
python scripts/check_env.py --min-gpus 2 --expected-cuda 12.4 --transport nccl --attention-backend triton
```

预期显示当前项目的 `.venv/bin/python`、`2.6.0+cu124`、`12.4`、`3.2.0`，自检 JSON 中 `ok` 为 `true`。每个新终端都要重新执行 `source .venv/bin/activate`，也可以直接用 `.venv/bin/python`。下载中断后可在相同目录重新执行安装命令。若平台限制外网，需确保能访问 PyTorch 官方 wheel 索引和 Python 包源。

**选择已有环境或其他驱动版本**

| Linux 驱动版本 | `auto` 的选择 | PyTorch | Triton | 依赖文件 |
| --- | --- | --- | --- | --- |
| 550.54.15 至 559 分支 | `cu124` | 2.6.0+cu124 | 3.2.0 | [requirements.txt](requirements.txt) |
| 560 至 579 分支 | `cu126` | 2.14.1+cu126 | 3.8.0 | [requirements-cu126-cu130.txt](requirements-cu126-cu130.txt) |
| 580 及以上分支 | `cu130` | 2.14.1+cu130 | 3.8.0 | [requirements-cu126-cu130.txt](requirements-cu126-cu130.txt) |

无参数运行 `bash scripts/setup_env.sh` 等同于 `auto`。复现 CUDA 12.4 时即使驱动更新也请显式指定 `cu124`。所有组合都读取 [requirements-common.txt](requirements-common.txt)，请将三个依赖文件一同上传。更新依赖时重跑对应的安装命令。安装脚本要求至少一张可见 GPU，对所有可见卡执行自检，通过后写入 `artifacts/environment.freeze.txt`。

若旧 `.venv` 中已有 cu126 或 cu130，保留原环境，使用独立目录安装 cu124。此后将本文所有 `.venv/bin/` 路径换为 `.venv.cu124/bin/`。

```bash
cd ~/tinyserve
export CUDA_VISIBLE_DEVICES=0,1
VENV_DIR="$PWD/.venv.cu124" bash scripts/setup_env.sh cu124
source .venv.cu124/bin/activate
python scripts/check_env.py --min-gpus 2 --expected-cuda 12.4
```

Triton 首次运行需要 C 编译器和对应 Python 的开发头文件。使用 Ubuntu 系统 Python 且缺少这些组件时，可以安装 `apt-get update && apt-get install -y gcc python3-dev python3-venv`。使用自选解释器时可通过 `PYTHON_BIN=python3.11 bash scripts/setup_env.sh cu124` 指定版本，开发头文件也要匹配。

自检覆盖 BF16、Triton 批量 Prefill 和 Decode、本卡跨层 KV 页复制、NCCL 后端可用性。跨卡通信由第 3 节的真实模型检查验证。

## 2. 准备模型

下面用 Qwen2.5-1.5B 验证部署。已有本地模型时可跳过下载，后续命令中的路径要与本地目录一致。

```bash
cd ~/tinyserve
source .venv/bin/activate
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B",
    revision="8faed761d45a263340a0528343f099c05c9a4323",
    local_dir="models/Qwen2.5-1.5B",
    allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt"],
)
PY
```

## 3. 验证双卡服务

先确保没有其他 P、D 进程占用端口或 GPU。下列脚本会自动启动和关闭两个 Worker，检查跨卡交接、流式输出、取消回收和参考 token 一致性。

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
PYTHONPATH=. python tests/smoke_launchers.py \
  --model "$PWD/models/Qwen2.5-1.5B" --devices 0,1 --transport nccl \
  --attention-backend triton --output-dir artifacts/check_pd_triton
```

检查输出中的 `ok` 和 `matched_reference`。运行日志保存在本机 `artifacts/` 下。

## 4. 手动启动 1P1D

三个终端在同一台机器、同一容器、同一用户下运行。先启动 P 和 D，再用第三个终端发送请求。

### 终端 1 · P 和 HTTP 入口

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
python p_server.py --model "$PWD/models/Qwen2.5-1.5B" \
  --devices 0,1 --transport nccl --attention-backend triton \
  --host 127.0.0.1 --port 8000
```

### 终端 2 · D

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
python d_server.py
```

D 从 P 接收模型路径和配置。P 显示 `Application startup complete` 后再发送请求。

### 终端 3 · 验证请求与队列

```bash
cd ~/tinyserve
source .venv/bin/activate
curl -fsS http://127.0.0.1:8000/health
curl -fsS -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":16,"temperature":0,"stream":true}'
curl -fsS http://127.0.0.1:8000/metrics | python -m json.tool
```

流式响应以 `data: [DONE]` 结束。服务空闲时队列为 0 属于正常现象。只启动服务不会自动发送请求。需要连续观察时，在单独终端执行以下命令。

```bash
cd ~/tinyserve
source .venv/bin/activate

watch -n 1 '
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv
echo "===== PD metrics : 8000 ====="
if state=$(curl -fsS --max-time 2 http://127.0.0.1:8000/metrics); then
  printf "%s\n" "$state" | python -m json.tool
fi
'
```

P 端可查看 `short`、`active_long`、`pending_kv_bytes` 和 `paused`。D 端可查看 `decoding`、`wait_reserve`、`wait_expand` 和 `free_kv_blocks`。停止服务时在 P 终端按 Ctrl+C，D 会随之退出。

## 5. 多轮实验准备

正式对照采用同一批 FreeInference 会话。先固定轨迹版本和合成 token 映射，检查共享前缀与上下文覆盖率。用首轮请求做框架回归，完整会话用于 V2 各阶段对照。具体步骤和指标以 [V2 开发计划表](docs/PD_V2_PLAN.md) 为准。

先停下此前的测试服务。下方命令会同时创建两个独立的 GPU Worker，监听回环地址。也可用第 4 节的双终端方式，把同样的策略参数交给 P。

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
mkdir -p artifacts/lab
python pd_server.py --model "$PWD/models/Qwen2.5-1.5B" \
  --variant B0 --devices 0,1 --port 8000 --transport nccl --attention-backend triton \
  --kv-page-copy triton --max-model-len 16384 --max-num-seqs 16 \
  --max-batched-tokens 1024 --prefill-chunk-tokens 512 \
  --experiment-reset 1 --trace artifacts/lab/events.jsonl
```

另开终端，激活同一环境，进入仓库根目录。以下检查会重置服务缓存、改变策略，勿和正式请求同时运行。

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8000/health
python tests/smoke_v2.py --trace artifacts/lab/events.jsonl --output artifacts/lab/smoke.json
python tests/smoke_v2_recovery.py --trace artifacts/lab/events.jsonl --output artifacts/lab/recovery.json
```

之后按[多轮回放手册](docs/AGENTIC_REPLAY.md)准备数据。使用 `--variant A` 只保留 GPU 历史，`B0` 启用分层历史，`B` 加入压力暂存，`C1` 加入五秒停顿保护，`C` 再加入子树抢占，`D` 再加入回访评分。省略该选项时仍为 V1。独立运行服务时省略 `--experiment-reset 1`，只在专用实验机开放本地重置入口。

### 5.1 D 端两项可选实验

沿用第 5 节的 B0 启动命令，三组都加上 `--decode-execution graph`，将原来的 `--attention-backend triton` 改为 `--attention-backend triton_split_decode`，再按下表选择一行参数。两项优化默认均关闭。

| 运行方式 | 附加参数 | 变化 |
| --- | --- | --- |
| 基线 | `--overlap-schedule 0 --history-batch-pages 1` | 每步等采样返回，历史 KV 逐页提交 |
| 只开重叠调度 | `--overlap-schedule 1 --history-batch-pages 1` | D 端用前一批的 GPU token 提前提交下一批，最多两批在途 |
| 只合并搬运任务 | `--overlap-schedule 0 --history-batch-pages 4` | D 端把同一次回收或前缀查找中同方向的历史 KV 合成每任务至多 4 页，尾批立即提交 |

重叠调度要求 CUDA Graph 且不能同时指定 `--profile-dir`，包含非贪心采样的批次自动串行。多页合并可以独立用于 eager 或 graph，也兼容 `--async-history 1`，每页的 DMA 和内存布局保持原样。A 组没有历史页搬运。

在 `/metrics` 顶层确认两个开关。查看 `workers.D.overlap_lookahead_batches` 和 `workers.D.overlap_future_rows` 判断实际提前提交量。在 `workers.D.cache` 下对比 `kv_history_copy_tasks` 和 `kv_history_copy_pages` 判断合并效果。详见[六组配对实验与复算步骤](docs/V2_OPTIMIZATION.md#d-端重叠调度与多页搬运)。

### 5.2 V2 输入准备和预留上限对照

在第 5 节的 V2 服务启动命令中按需添加以下参数。若使用独立进程启动，只给 `p_server.py` 添加参数，`d_server.py` 会通过 IPC 接收配置。省略时继续使用原来的输入路径和预留量。

| 参数 | 适用范围 | 行为 |
| --- | --- | --- |
| `--input-staging legacy` | 默认 | 原输入准备路径 |
| `--input-staging prefill` | P eager | 合并本批输入、页表和最终行索引，异步上传 |
| `--input-staging decode` | D CUDA Graph | 复用锁页缓冲和页表行，需 `--decode-execution graph` |
| `--input-staging both` | P 和 D | 同时开两条路径，需 `--decode-execution graph` |
| `--cap-headroom 0` | 默认 | 按配置预留，默认 256 token，受剩余上下文限制 |
| `--cap-headroom 1` | V2 实验组 | 额外限制为至多 `max_tokens - 1` 个 KV 位置，仍按整页分配 |
| `--l2-lru 1` | 仅 `--variant D` | P、D 的 GPU 保留回访评分，CPU 使用叶页 LRU。与 `--l2-recency 1` 互斥，默认关闭。[对照与复算](docs/V2_L2_LRU.md) |
| `--l2-recency 1` | 仅 `--variant D` | 对近期访问且有复用记录的主存叶页限制驱逐分数，L1 保持不变，默认关闭 |

[逐版结果和复算命令](docs/V2_INPUT_AND_RESERVATION.md)使用 `--input-staging prefill` 做预留开关对照。缩减预留会改变准入时序，V2.0 的 TTFT 有回退，未设为默认。[L2 近期访问保护三组对照](docs/V2_OPTIMIZATION.md#v23-主存近期访问保护)中，主压力组减少了 P 端重算，但首 token 尾延迟上升，默认仍关闭。

### 5.3 V2 旋转位置编码与 KV 写入融合

在 V2 的服务启动命令中加入 `--fused-rope 1`，P、D 同时启用 Triton 融合算子。原版用 `--fused-rope 0`，也是默认值。两端必须使用相同设置。D 捕获 CUDA Graph 后需要重启才能切换，不能用 `/v2/reset` 修改。实验矩阵使用顶层整数 `fused_rope`。

使用以下命令在一张空闲卡上检查模型的有效 KV、logits 和贪心结果，并测量固定批次的耗时。只做正确性检查可追加 `--repeats 0`。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/check_v2_rope.py \
  --model "$PWD/models/Qwen2.5-1.5B" --rounds 6 --repeats 10 \
  --output artifacts/ropecheck.json
```

[双卡服务对照及复算步骤](docs/V2_ROPE.md)分别报告同版本算子开关和相邻版本调度策略的差异。

### 5.4 V2 的 RMSNorm 融合

可在 V2 服务器启动时添加 `--fused-rms 1`。P、D 同时使用，默认关闭。当前支持 BF16、隐藏维度为 256 的整数倍的模型，例如本项目的 Qwen2.5-1.5B。矩阵使用顶层整数 `fused_rms`，改变后重启服务。它与 `--fused-rope` 可独立切换。

[长上下文和整轮回放对照](docs/V2_RMS.md)固定启用 RoPE 融合，再单独开关 RMSNorm 融合。以下命令会在单张 GPU 上核对两种执行路径。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/check_v2_rope.py --rms \
  --model "$PWD/models/Qwen2.5-1.5B" --rounds 6 --repeats 10 \
  --output artifacts/rmscheck.json
```

### 5.5 V2 的背压和历史页搬运对照

两项对照可独立运行，服务默认值均保持不变。矩阵配置均放在 JSON 顶层，修改后重启服务。

| 实验 | 启动参数 | 矩阵参数 | 测量方法 |
|---|---|---|---|
| P 提前恢复 | `--resume-kv-bytes 234881024` | `"resume_kv_bytes": 234881024` | [128 与 224 MiB 同卡对照](docs/V2_BACKPRESSURE.md)，暂停仍为超过 256 MiB |
| 单页 KV 启动器复用 | `--kv-page-copy triton_cached` | `"kv_page_copy": "triton_cached"` | [提交开销与 V2.0 服务复测](docs/V2_PAGE_LAUNCH.md)，需 NVIDIA CUDA 和 Triton 3.2.0 |

只改背压时保持 `--kv-page-copy triton`，只测搬运时保持默认的 128 MiB 恢复值。启用启动器复用后，两端的 `/metrics` 结果会包含 `launcher_hits`。

### 5.6 V2 长查询的 Prefill 分页注意力

在第 5 节 V2 服务命令中加入 `--prefill-tiles 1` 可试用 P 端的宽分块。默认值为 `0`，切换时重启服务。独立启动时只在 `p_server.py` 传参。实验矩阵使用顶层整数 `prefill_tiles`。

- 选择 `triton` 或 `triton_split_decode` 后，BF16、每头 128 维、页长为 64 的倍数且批内最长新增查询至少 256 token 时，每个程序块处理 32 行查询。其他形状回退到原算子，D 的解码路径不变。
- 已启用 `--input-staging prefill` 或 `both` 的服务会自动对齐输入包内的页表和长度数组，减少因指针对齐发生的首次编译。该修复与宽分块开关相互独立。

[同版本开关、逐版结果和复算步骤](docs/V2_PREFILL_TILES.md)记录了 200 轮实验。修正后主组中开启宽分块让 V2.1 的 TTFT P99 降低 16.92%，V2.3 的 ITL P99 增加 5.02%。保留原默认值。

## 6. 常见问题

| 现象 | 检查方式 |
| --- | --- |
| Python 缺包或运行库版本不符 | 在当前终端执行 `source .venv/bin/activate`，核对 `which python` 与 `python -m pip check` |
| P 一直等待 D | 确认两个终端使用相同用户、代码版本、可见 GPU 和 IPC 目录 |
| HTTP 连接失败 | 查看 P 和 D 启动日志，等待 P 完成初始化。客户端仅连接 P 的 8000 端口 |
| NCCL 交接失败 | 先检查两张卡是否可见，再查看第 3 节保存的两端日志 |
| 请求超时 | 检查两端队列、空闲 KV 页数与服务端错误，保留失败请求和部分输出 |
