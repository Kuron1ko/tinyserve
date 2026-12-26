# TinyServe · 分离式推理与多轮 KV 缓存管理

当前可以在同一台双卡机器上启动 **1P1D 推理服务**。P 负责 Prefill 和 HTTP 入口，D 负责 Decode。两端各加载一份完整模型，通过 Unix socket 交换控制消息，通过 NCCL 传输 KV 页。

**V2 开发目标**是在多轮会话中减少重复 Prefill、D 端显存预占和抢占引发的长停顿。使用 [FreeInference Agentic Trace](https://github.com/HarvardMadSys/freeinference_agentic_trace) 设计回放。多轮回放器、分层 KV 管理和后续策略仍在开发计划中。下方命令只用于部署和验证当前服务。

| 需要了解的内容 | 入口 |
| --- | --- |
| V2 分阶段任务、对照组和指标计算方式 | [V2 开发计划表](docs/PD_V2_PLAN.md) |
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

下面用 Qwen2.5-1.5B 验证部署。已有本地模型时可跳过下载，后续命令中的路径要与本地目录一致。V2 的正式模型和上下文长度需结合轨迹覆盖率与显存容量确定。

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

`bench_pd.py` 可发送独立请求并统计延迟，不能直接读取原始 Agentic Trace 或模拟轮间依赖。缺少多轮回放器时，单次服务验证结果只能说明部署情况。

## 6. 常见问题

| 现象 | 检查方式 |
| --- | --- |
| Python 缺包或运行库版本不符 | 在当前终端执行 `source .venv/bin/activate`，核对 `which python` 与 `python -m pip check` |
| P 一直等待 D | 确认两个终端使用相同用户、代码版本、可见 GPU 和 IPC 目录 |
| HTTP 连接失败 | 查看 P 和 D 启动日志，等待 P 完成初始化。客户端仅连接 P 的 8000 端口 |
| NCCL 交接失败 | 先检查两张卡是否可见，再查看第 3 节保存的两端日志 |
| 请求超时 | 检查两端队列、空闲 KV 页数与服务端错误，保留失败请求和部分输出 |
