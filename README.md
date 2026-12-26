# tinyserve 双卡 PD 实验书

当前开发分支为 [Kuron1ko/tinyserve · tinyserve-1.0](https://github.com/Kuron1ko/tinyserve/tree/tinyserve-1.0)。提交与同步流程见[开发约定](AGENTS.md)。

以下为 V1 双卡服务的运行说明。后续开发见 [V2 阶段计划表](docs/PD_V2_PLAN.md)，主数据集为 FreeInference Agentic Trace。V2.0 至 V2.3 依次规划分层 KV 管理、显存压力分流、[停顿保护与子树联合抢占](docs/PD_V2_2.md)、基于会话回访的缓存驱逐。V2.4 的多实例 KV 传递方案待定。

近期长短输入实验默认使用 1P1D。最新性能对照采用跨层整页 KV 搬运和纯 decode CUDA Graph。完成下方环境与数据准备后，可用 `python scripts/run_mixed_comparison.py --output-dir artifacts/my_comparison` 运行。单跑 1P1D、双副本对照、逐轮优化、适用范围和实测结果见[长短输入 PD 调度实验记录](docs/PD_MIXED_EXPERIMENTS.md)。

**RTX 4080 SUPER 32 GB、驱动 550.163.01 的新机器**请先按 [第 3 节](#3-准备代码环境和数据)部署，选择 `cu124`。当前服务每组使用同机两张卡，即使租用四张卡也先指定 `CUDA_VISIBLE_DEVICES=0,1`。现有启动器只支持一组 1P1D。

此前的性能记录来自双 RTX 4090、Qwen2.5-1.5B、冻结的 300 条 XSum 长短混合负载和
**Triton 批量分页 attention**。下文沿用这套 V1 工作负载比较 1P1D 与双副本的 TTFT、P99 ITL。
以下 Linux 命令以 `~/tinyserve` 为项目目录，root 用户对应 `/root/tinyserve`。

文件与调用链见 [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)，
调度和显存规则见 [docs/PD_DESIGN.md](docs/PD_DESIGN.md)。
已有环境和数据时，先完成第 3 节校验，再按第 4 节选择轮次。
第 5、6 节分别写全各组的启动、监控和发送命令；轮次参数说明见第 7 节。

## 1. 实验对象与固定条件

两组分开占用同一台机器的两张卡：

| 组别 | GPU 0 | GPU 1 | 客户端入口 |
| --- | --- | --- | --- |
| `pd_direct` | Prefill | Decode | 直连 P：`http://127.0.0.1:8000` |
| `free_kv` | 完整 Prefill + Decode 副本 | 完整 Prefill + Decode 副本 | 路由器：`http://127.0.0.1:9000` |

双副本路由器按请求体接收完成的先后逐个选择可分配 KV 页最多的副本，相同时轮转。
只串行做路由决策，各请求的推理并发执行；选定后在该副本完成整个请求。
PD 直接访问 P，不启动代理。

| 配置 | 固定值 |
| --- | --- |
| 模型 | `Qwen/Qwen2.5-1.5B`，基础模型 |
| 模型 revision | `8faed761d45a263340a0528343f099c05c9a4323` |
| Attention | `triton`：整个 batch 每层一次 attention kernel，直接读取分页 KV |
| 精度 / CUDA Graph | BF16。下方手工基线使用 eager；最新主对照两组均启用纯 decode 图 |
| 每个引擎最大并发 / batch token 预算 | 16 / 1024 |
| KV 页大小 / 最大上下文 | 256 / 8192 token |
| `gpu_memory_utilization` | 0.8；以实际分配的 KV 页数为准 |
| PD Prefill chunk / 长请求 active 上限 | 512 token / 4 |
| P 单请求计算 | 每轮开始仅有一个未完成 Prefill 请求时，最多使用总预算 1024 token |
| PD headroom / efloor | 256 token / 2 页 |
| PD KV 背压高、低水位 | 256 MiB / 128 MiB |
| PD 扩容优先级等待 / 扩容失败超时 | 100 ms / 5000 ms |
| 服务请求期限 | `--request-timeout-s 120` |
| 生成方式 | greedy；按每条参考回答的长度生成，`ignore_eos=True` |
| 到达方式 | 开环 Poisson；相同请求数、速率和 seed 使用相同到达计划 |

P 的单请求判断计入调度器内 short、active、waiting 中所有未完成 Prefill 请求；
多个请求时，每请求仍最多一个 512-token chunk，按原规则交替组批。单请求可在一轮计算
`min(剩余输入, max_batched_tokens)`；若较大的 KV 分配失败，则回退尝试原 chunk。
最终不足预算的输入不补 token。长短分界仍为 512，KV 仍按最多 512 个有效 token
对应的整页分块交接，因此一次 1024-token forward 可产生两个 KV 传输消息。

D 使用独立控制线程持续处理预留、KV 接收完成、异步导入和 commit；Decode forward
在进程主线程的独立 CUDA stream 上串行执行，同一时刻最多一个 batch。导入有自己的 stream，
CUDA Event 确认完成后才 ACK/commit，首次 Decode 还会等待该事件。取消/超时请求若仍被
forward 或导入使用，其页会保持占用，直到对应事件完成再回收。无需新增启动参数。
控制循环由 IPC 到达、接收完成和计算完成事件唤醒；等待导入 CUDA Event 时短暂轮询，
空闲时保留最多 10 ms 的期限/停止命令检查，避免持续高频轮询争用 CPU。
`/metrics` 中 D 的 `forward_inflight`、`pending_imports`、`retiring` 可观察计算、导入和延迟回收。

P 和双副本各自启用前缀缓存，D 不做前缀复用。每个正式轮次开始前重启对应模型服务，
清空上一轮缓存，再由评测脚本预热；同一轮中允许自然产生前缀缓存命中。

这比较的是两个完整 serving 方案：调度方式、缓存分布和入口路径不同。
PD 只有一张 Decode 卡，双副本的两张卡都能 Decode，结果不能单独归因于某一个调度策略。

## 2. 本次唯一测试数据

使用已经筛选好的 `artifacts/workloads/xsum_input_heavy_mixed_300.jsonl` 和同名 `.meta.json`。
来源为 [EdinburghNLP/xsum](https://huggingface.co/datasets/EdinburghNLP/xsum)，新闻原文与单句参考摘要。
固定 revision 为 `7d4d486c2f8ef850b1a11aead99b894ff3dd7da9`，从 validation 和 test
两个 split 合计 22,666 条样本中筛选；这是 serving 长度回放负载，不用于模型训练或质量打分。

保持 **80% 短请求、20% 长请求**，长短定义仍为完整输入是否超过 prefill chunk 的 512 token。
筛选短输入 256–512、长输入 2048–7168、完整参考输出 16–64 token，且每条输入至少为输出的 8 倍。
完整新闻和摘要均不截断，不拼接或重复样本；输入长度包含提示模板。实际入选统计如下：

| 属性 | 冻结数据的实际值 |
| --- | --- |
| 请求数 | 300，输入 token IDs 无重复 |
| 短 / 长请求 | 240 / 60；按完整输入 `<=512` / `>512` 区分 |
| 平均输入 | 814.43 token |
| 平均目标输出 | 28.03 token |
| 总输入 / 总目标输出 | 29.052 |
| 短输入实际范围 / 均值 | 257–508 / 378.16 token |
| 长输入实际范围 / 均值 | 2050–5548 / 2559.48 token |
| 短组 / 长组平均目标输出 | 26.83 / 32.85 token |
| 目标输出实际范围 | 16–60 token |
| 每条输入 / 目标输出 | 8.06–200.82 倍 |
| 数据 SHA256 | `05777bbbb63bd6640ac4294f922e5b2fdd7eb95ca00f0a009b0f1ad4aaf15159` |

这是**参考摘要长度回放**：输入为完整原文加摘要指令，目标输出取完整参考摘要的 token 数，
实际文本由本模型生成，仍用 `ignore_eos=True`。不代表本模型自然生成的摘要长度或质量。
词数不是 token 数，以上全部使用同一 Qwen2.5 tokenizer 实测。

每个连续 10 条的区段随机排列 8 短、2 长，因此前 10/40/100/300 条均保持 80/20。
更长输入和更短输出能检验 Prefill 干扰、KV 交接开销与 Decode 隔离，但不保证固定 1P1D
胜过双副本；比例过高也可能使 P 饱和、D 空闲。两种方案必须回放同一份数据。

重新筛选使用 `prepare_xsum.py --model models/Qwen2.5-1.5B --output artifacts/workloads/xsum_rebuilt.jsonl`；
默认固定源版本、过滤范围和 seed，拒绝覆盖已有输出。数据来源及摘要格式见包内 `XSum_SOURCE.txt`。

回放按文件固定顺序取前 N 条，`--seed` 只改变到达时间，不重新抽样或打乱数据。
前 10/40/100/300 条均保证 80/20 配比；其他长度的前缀不保证精确配比。请求数不能超过 300。
本实验不重新筛选数据，也不设置固定的输入或输出长度参数。

## 3. 准备代码、环境和数据

### 3.1 部署当前代码

将新版代码包 `tinyserve-pd-cu124.tar.gz` 和数据包 `xsum_input_heavy_mixed_300.tar.gz` 上传到远端。
旧的 `tinyserve-pd.tar.gz` 缺少 CUDA 12.4 安装逻辑。只部署环境时可以暂时跳过数据包的解压。
如果已有服务在运行，先在各自终端停止它们，再覆盖代码。

已有项目、两个压缩包均放在 `~/tinyserve/artifacts/` 时：

```bash
cd ~/tinyserve
tar -xzf artifacts/tinyserve-pd-cu124.tar.gz -C ~
tar -xzf artifacts/xsum_input_heavy_mixed_300.tar.gz -C .
```

全新机器、两个包均放在 `~/` 时：

```bash
tar -xzf ~/tinyserve-pd-cu124.tar.gz -C ~
cd ~/tinyserve
mkdir -p artifacts
tar -xzf ~/xsum_input_heavy_mixed_300.tar.gz -C .
```

代码包包含顶层 `tinyserve/`，解压到 `~`；数据包包含 `artifacts/workloads/`，解压到项目根目录。
代码包不包含虚拟环境、模型和实验数据。

### 3.2 环境与 CUDA 12.4 安装

目标 RTX 4080 SUPER 主机的驱动为 `550.163.01`。脚本按 [NVIDIA CUDA 12.4 Update 1 的 Linux 驱动版本](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html) 设置保守下限 `550.54.15`，这台机器可以直接选择 [PyTorch 官方 cu124 包](https://pytorch.org/get-started/previous-versions/)。保留宿主机驱动即可，无需单独安装完整 CUDA Toolkit、cuDNN 或 NCCL。安装脚本会在独立环境中安装对应运行库。

建议使用 Ubuntu 22.04 x86_64 和 Python 3.11，支持 Python 3.10–3.12。若平台仍提供旧列表中的镜像，可选 `pytorch:2.5.1-cuda12.4-cudnn9-py311-ubuntu22.04`。镜像只提供基础系统，项目的隔离环境会安装 PyTorch 2.6.0。

先确认可见设备和磁盘。如果系统盘只有 20 GB，建议把项目、虚拟环境、临时文件和模型放在数据盘。下方使用 `~/tinyserve`，如数据盘挂载在其他位置，请将该目录指向数据盘上的项目目录。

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

默认自检覆盖 BF16、Triton 的批量 Prefill 和 Decode、本卡跨层 KV 页复制、NCCL 后端可用性。加 `--with-data-tools` 可一并检查 pandas 和 datasets。两张卡之间的 NCCL 交接由第 3.5 节的真实模型检查验证。

### 3.3 模型

已有 `models/Qwen2.5-1.5B` 时直接使用。全新环境运行固定版本下载命令：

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

### 3.4 校验冻结数据

在项目根目录执行；这一步不加载 GPU 模型，也不重新下载数据：

```bash
source .venv/bin/activate
python - <<'PY'
from transformers import AutoTokenizer
from pd.workloads import load_workload
tokenizer = AutoTokenizer.from_pretrained("models/Qwen2.5-1.5B")
rows, meta = load_workload("artifacts/workloads/xsum_input_heavy_mixed_300.jsonl", tokenizer, 300)
assert meta["data_sha256"] == "05777bbbb63bd6640ac4294f922e5b2fdd7eb95ca00f0a009b0f1ad4aaf15159"
assert all(r["input_tokens"] >= 8 * r["output_tokens"] and 16 <= r["output_tokens"] <= 64 for r in rows)
assert all(256 <= r["input_tokens"] <= 512 or 2048 <= r["input_tokens"] <= 7168 for r in rows)
for start in range(0, 300, 10):
    assert sum(r["input_tokens"] <= 512 for r in rows[start:start+10]) == 8
assert len({tuple(r["prompt_token_ids"]) for r in rows}) == 300
short = sum(r["input_tokens"] <= 512 for r in rows)
assert short == 240
print("requests:", len(rows), "short:", short, "long:", len(rows) - short)
print("mean_input:", sum(r["input_tokens"] for r in rows) / len(rows))
print("mean_target_output:", sum(r["output_tokens"] for r in rows) / len(rows))
print("data_sha256:", meta["data_sha256"])
PY
```

JSONL 和元数据必须成对保留。加载器还会校验数据哈希、模型词表、token IDs 和上下文限制。

### 3.5 首次部署的正确性检查

此时不要手动运行模型服务。两个 smoke 脚本依次执行，会自动启动并关闭各自服务：

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/smoke_launchers.py \
  --model "$PWD/models/Qwen2.5-1.5B" --devices 0,1 --transport nccl \
  --attention-backend triton --output-dir artifacts/check_pd_triton
PYTHONPATH=. python tests/smoke_routing.py \
  --model "$PWD/models/Qwen2.5-1.5B" --devices 0,1 \
  --attention-backend triton --output-dir artifacts/check_free_kv_triton
```

应看到测试通过、`ok: true`、`matched_reference: true`。这些脚本检查输出正确性、
HTTP/SSE、取消回收、关闭及路由行为，其短请求不属于正式实验数据。

## 4. 轮次安排

先校准负载，再跑完整数据。以下是本次实验的起步安排；可依据试跑结果向上扩展速率，
但对照的两组必须使用相同的速率、请求数和 seed。

| 阶段 | `STAGE` | `REQUESTS` | `RATE`（请求/秒） | `SEED` | 目的 |
| --- | --- | ---: | --- | --- | --- |
| 数据链路试跑 | `probe` | 10 | 0.5 | 0 | 检查实际负载能完成、长度正确 |
| 负载探测 | `probe` | 40 | 依次 1、2、4 | 0 | 看延迟、失败和队列变化 |
| 当前压力对照 | `probe` | 300 | 10 | 0 | 两组同负载检查，保留失败率与排队情况 |
| 正式首轮 | `main` | 300 | 两组都测过的速率，起步 1、2、4 | 0 | 完整数据对照 |
| 重复实验 | `main` | 300 | 与正式首轮相同 | 1、2 | 观察不同到达计划的波动 |

若 4 下两组仍稳定，可按同一流程增加 8、10 等速率；发生失败的轮次也保存，作为过载结果。
低负载链路试跑就失败时先查原因，再继续正式实验。10 条或 40 条不用于正式 TTFT P99
结论；正式结果也应保留每个 seed 的结果。

**每个正式轮次，即每组、每个速率、每个 seed，均重新启动对应模型服务和路由器。**
上一轮 bench 完成后再停止服务；两组不能同时占用 GPU。尽量交替两组的运行先后顺序。
正式测量不启用 worker trace 或 `--profile-*` 参数。

seed=0 时，最后一条请求的计划发送时间如下；实际结束还需要预热和尾部排空：

| 请求数 | 到达率 | 从测量开始到最后一条请求发送 |
| ---: | ---: | ---: |
| 10 | 0.5 | 约 15.8 秒 |
| 40 | 1 / 2 / 4 | 约 47.46 / 23.73 / 11.86 秒 |
| 300 | 1 / 2 / 4 | 约 5.14 / 2.57 / 1.28 分钟 |

两组各做 seed=0、300 条、三个起步速率，派发时间合计约 18 分钟，另加启动和排空。
40 条高到达率试跑很短，只用于链路和初步过载检查；持续压力结论使用完整 300 条。
seed 改变后时间也会变化。

## 5. PD 组：四个终端，直连 8000

先停止旧双副本、路由器或旧 P/D，等待 GPU worker 退出。以下四个代码块各在独立的
**远端 Bash 终端**执行；所有终端在同一台机器、同一容器、同一用户下运行。
本节和第 6 节的评测默认均为 `probe / 300 请求 / 10 req/s / seed=0`，不启用深度 profiler。
首次部署仍先按第 4 节做低负载试跑；当前 10 req/s 是待测压力点，不代表已验证能稳定承载。

### 终端 1：P，GPU 0，HTTP 8000

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1

python p_server.py \
  --model "$PWD/models/Qwen2.5-1.5B" \
  --devices 0,1 \
  --transport nccl \
  --attention-backend triton \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --max-num-seqs 16 \
  --max-batched-tokens 1024 --gpu-memory-utilization 0.8 \
  --block-size 256 --prefill-chunk-tokens 512 --long-active-limit 4 \
  --headroom-tokens 256 --efloor-blocks 2 \
  --pending-kv-bytes 268435456 --resume-kv-bytes 134217728 \
  --expand-priority-ms 100 --expand-timeout-ms 5000 \
  --request-timeout-s 120
```

P 等待 D 连接是正常状态，接着启动终端 2。

### 终端 2：D，GPU 1

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1

python d_server.py
```

D 从 P 继承全部配置。两侧都应打印 `attention backend: triton`，
P 出现 `Application startup complete` 后才能发送请求。

### 终端 3：观察 GPU 和 P/D 队列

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

P 观察 `short`、`active_long`、`waiting_long`、`waiting_admission`、`pending_kv_bytes`、`paused`；
D 观察 `decoding`、`wait_reserve`、`wait_expand`、`free_kv_blocks`，以及交接版本新增的
`forward_inflight`、`pending_imports`、`retiring`；入口的 `inflight_requests` 表示尚未结束的请求。
这些是周期快照，短暂的导入可能没有被采到。发送请求前 GPU 利用率接近 0 是正常的。
监控终端只运行 `watch`，不要在该界面粘贴评测命令；按 Ctrl+C 可以返回 shell。

### 终端 4：检查并发送实验请求

整段执行；当前参数为 300 请求、10 req/s。健康检查通过后才会创建结果目录和预热。
确认 P/D 都为 `triton`，初始 `inflight_requests` 为 0。需要换轮次时按第 7 节修改参数。

```bash
(
set -e
set -o pipefail

cd ~/tinyserve
source .venv/bin/activate

MODE=pd_direct
STAGE=probe
REQUESTS=300
RATE=10
SEED=0

URL=http://127.0.0.1:8000
WARMUP=http://127.0.0.1:8000
MODEL="$PWD/models/Qwen2.5-1.5B"
WORKLOAD=artifacts/workloads/xsum_input_heavy_mixed_300.jsonl
WORKLOAD_META=artifacts/workloads/xsum_input_heavy_mixed_300.meta.json

# 检查模型、数据和服务
test -d "$MODEL"
test -f "$WORKLOAD"
test -f "$WORKLOAD_META"
curl -fsS --max-time 5 "$URL/health" | python -m json.tool
curl -fsS --max-time 5 "$URL/metrics" | python -m json.tool

# 每次创建独立目录，保留本轮环境和配置
mkdir -p artifacts/experiments/triton_xsum
RUN_DIR="$(mktemp -d \
  "artifacts/experiments/triton_xsum/${MODE}_${STAGE}_r${RATE}_n${REQUESTS}_s${SEED}_XXXXXX")"
printf '\nResults: %s\n\n' "$RUN_DIR"

python -m pip freeze > "$RUN_DIR/environment.freeze.txt"
nvidia-smi --query-gpu=index,name,driver_version,memory.total \
  --format=csv > "$RUN_DIR/gpus.csv"
cp "$WORKLOAD_META" "$RUN_DIR/workload.meta.json"
sha256sum *.py pd/*.py requirements*.txt scripts/setup_env.sh > "$RUN_DIR/code.sha256"
pgrep -af '[p]_server.py|[d]_server.py' > "$RUN_DIR/server_commands.txt"
curl -fsS --max-time 5 "$URL/metrics" > "$RUN_DIR/before_metrics.json"

# 先预热，再发送计时请求；所有请求结束后打印汇总
python -u bench_pd.py \
  --model "$MODEL" \
  --workload-file "$WORKLOAD" \
  --urls "$URL" --warmup-urls "$WARMUP" \
  --requests "$REQUESTS" --rate "$RATE" --seed "$SEED" --timeout 120 \
  --output "$RUN_DIR/results.jsonl" | tee "$RUN_DIR/bench.log"

curl -fsS --max-time 5 "$URL/metrics" > "$RUN_DIR/after_metrics.json"
printf '\nBenchmark finished. Results: %s\n' "$RUN_DIR"
)
```

本轮结束后在 P 终端按 Ctrl+C，等待 D 退出；在监控终端按 Ctrl+C 停止 `watch`。
确认 GPU worker 已退出，再开始下一轮或切换组别。

## 6. 双副本组：五个终端，路由入口 9000

先停止旧 P/D、旧副本及旧路由器，等待进程退出。两个副本和路由器分别运行，
监控与评测各用一个终端；下列五个代码块各放到独立的远端 Bash 终端。

### 终端 1：副本 0，GPU 0，HTTP 8001

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1

python baseline_server.py \
  --model "$PWD/models/Qwen2.5-1.5B" \
  --device 0 --host 127.0.0.1 --port 8001 \
  --attention-backend triton \
  --max-model-len 8192 --max-num-seqs 16 \
  --max-batched-tokens 1024 --gpu-memory-utilization 0.8 \
  --request-timeout-s 120
```

### 终端 2：副本 1，GPU 1，HTTP 8002

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1

python baseline_server.py \
  --model "$PWD/models/Qwen2.5-1.5B" \
  --device 1 --host 127.0.0.1 --port 8002 \
  --attention-backend triton \
  --max-model-len 8192 --max-num-seqs 16 \
  --max-batched-tokens 1024 --gpu-memory-utilization 0.8 \
  --request-timeout-s 120
```

两个副本的 KV 页大小固定为 256。都显示 `Application startup complete` 后启动路由器。

### 终端 3：按最大空闲 KV 页路由，HTTP 9000

```bash
cd ~/tinyserve
source .venv/bin/activate

python baseline_router.py \
  --backends http://127.0.0.1:8001,http://127.0.0.1:8002 \
  --policy most_free_kv \
  --host 127.0.0.1 --port 9000 --timeout 120
```

### 终端 4：观察 GPU 和两个副本的 KV 状态

```bash
cd ~/tinyserve
source .venv/bin/activate

watch -n 1 '
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv
echo "===== Replica 0 : 8001 ====="
if state=$(curl -fsS --max-time 2 http://127.0.0.1:8001/routing_state); then
  printf "%s\n" "$state" | python -m json.tool
fi
echo "===== Replica 1 : 8002 ====="
if state=$(curl -fsS --max-time 2 http://127.0.0.1:8002/routing_state); then
  printf "%s\n" "$state" | python -m json.tool
fi
'
```

观察 `running`、`waiting`、`free_kv_blocks`。路由依据引擎的可分配 KV 页数，包含可淘汰
的空闲前缀缓存页。快照不预估未来输出增长，密集到达也可能看到相同快照。
切换到双副本后，监控访问 8001/8002；原 PD 的 8000 端口此时没有服务是正常的。
请求发送到 9000；不要把评测命令粘贴进正在运行的 `watch`。

### 终端 5：检查并发送实验请求

整段执行，当前参数同样为 300 请求、10 req/s、seed=0。`MODE` 固定为 **`free_kv`**，
不要写成 `kv_free`。路由器的 `/health` 会同时检查两个副本，成功应返回：

```json
{"status":"ok","policy":"most_free_kv","backends":["http://127.0.0.1:8001","http://127.0.0.1:8002"]}
```

两个副本的 `routing_state` 应为 `triton`、`block_size: 256`、`max_model_len: 8192`，
初始 `requests: 0`。健康检查失败时，回到副本/路由器终端检查启动日志。

```bash
(
set -e
set -o pipefail

cd ~/tinyserve
source .venv/bin/activate

MODE=free_kv
STAGE=probe
REQUESTS=300
RATE=10
SEED=0

URL=http://127.0.0.1:9000
WARMUP=http://127.0.0.1:8001,http://127.0.0.1:8002
MODEL="$PWD/models/Qwen2.5-1.5B"
WORKLOAD=artifacts/workloads/xsum_input_heavy_mixed_300.jsonl
WORKLOAD_META=artifacts/workloads/xsum_input_heavy_mixed_300.meta.json

# 检查模型、数据和服务
test -d "$MODEL"
test -f "$WORKLOAD"
test -f "$WORKLOAD_META"
curl -fsS --max-time 5 "$URL/health" | python -m json.tool
curl -fsS --max-time 5 http://127.0.0.1:8001/routing_state | python -m json.tool
curl -fsS --max-time 5 http://127.0.0.1:8002/routing_state | python -m json.tool

# 每次创建独立目录，保留本轮环境和配置
mkdir -p artifacts/experiments/triton_xsum
RUN_DIR="$(mktemp -d \
  "artifacts/experiments/triton_xsum/${MODE}_${STAGE}_r${RATE}_n${REQUESTS}_s${SEED}_XXXXXX")"
printf '\nResults: %s\n\n' "$RUN_DIR"

python -m pip freeze > "$RUN_DIR/environment.freeze.txt"
nvidia-smi --query-gpu=index,name,driver_version,memory.total \
  --format=csv > "$RUN_DIR/gpus.csv"
cp "$WORKLOAD_META" "$RUN_DIR/workload.meta.json"
sha256sum *.py pd/*.py requirements*.txt scripts/setup_env.sh > "$RUN_DIR/code.sha256"
pgrep -af '[b]aseline_server.py|[b]aseline_router.py' > "$RUN_DIR/server_commands.txt"
curl -fsS --max-time 5 "$URL/metrics" > "$RUN_DIR/before_metrics.json"
curl -fsS --max-time 5 http://127.0.0.1:8001/routing_state > "$RUN_DIR/replica0.json"
curl -fsS --max-time 5 http://127.0.0.1:8002/routing_state > "$RUN_DIR/replica1.json"

# 先预热，再发送计时请求；所有请求结束后打印汇总
python -u bench_pd.py \
  --model "$MODEL" \
  --workload-file "$WORKLOAD" \
  --urls "$URL" --warmup-urls "$WARMUP" \
  --requests "$REQUESTS" --rate "$RATE" --seed "$SEED" --timeout 120 \
  --output "$RUN_DIR/results.jsonl" | tee "$RUN_DIR/bench.log"

curl -fsS --max-time 5 "$URL/metrics" > "$RUN_DIR/after_metrics.json"
printf '\nBenchmark finished. Results: %s\n' "$RUN_DIR"
)
```

本轮结束后依次在路由器、两个副本终端按 Ctrl+C，并停止监控的 `watch`。
确认 GPU worker 退出后，再开始下一轮或切换到 PD。

## 7. 轮次参数、输出目录与终端操作

第 5、6 节已分别包含完整的请求发送代码，按本轮组别执行其中一套即可。
两组当前默认均为 `STAGE=probe`、`REQUESTS=300`、`RATE=10`、`SEED=0`。
`STAGE` 只用于目录标记，不会切换模型参数或开启 profiler；准备记为正式轮次时改成 `main`。
首次链路试跑使用 `probe / 10 / 0.5 / 0`；其他压力点及重复 seed 按第 4 节选择。
对照的两组必须使用相同请求数、rate、seed 和冻结数据，正式轮次前重启对应服务。

| 组别 | 启动终端 | 监控终端 | 请求终端 | 入口 / 预热 |
| --- | --- | --- | --- | --- |
| `pd_direct` | 1：P；2：D | 3，查询 8000 | 4 | 8000 / 8000 |
| `free_kv` | 1、2：副本；3：路由器 | 4，查询 8001/8002 | 5 | 9000 / 8001、8002 |

每段评测命令包在 `( ... )` 子 shell 中；`set -e` 和 `pipefail` 使检查或评测失败时
结束这段命令，同时保留交互终端。第 5、6 节分别固定 URL，不再需要手动修改 `case` 分支。
`MODE` 只是该代码块的结果目录标签；切换组别要使用对应组的完整代码块。

`mktemp` 每轮创建独立目录，不覆盖已有结果。记下终端打印的 `Results: ...` 路径，
例如 `artifacts/experiments/triton_xsum/free_kv_probe_r10_n300_s0_随机后缀/`。
子 shell 退出后，当前终端不会保留其中的 `RUN_DIR` 或 `URL`；第 8 节会要求重新输入实际结果路径。

脚本先预热，预热不计入测量；双副本分别直连两张卡预热，然后通过路由器评测。
客户端 `--timeout 120` 是 HTTPX 超时设置，包含等待下一段响应的读超时，不是请求总时长
的硬截止。服务请求期限由第 5、6 节的 `--request-timeout-s` 设置。

bench 不持续打印进度，也不逐条落盘；全部请求结束后才写 `results.jsonl` 和
`results.summary.json`。`python -u` 保证已有输出及时显示，不会增加逐请求进度日志。
窗口安静时看监控终端，不要重复启动 bench。成功执行后还会保存 `after_metrics.json`，
并再次打印结果目录；服务保持运行不表示实验尚未结束。

第 5、6 节的启动命令不包含 worker trace 或 `--profile-*` 参数，用于性能对照。
深度诊断单独按第 9 节运行，不与正式评测或另一组模型服务同时占用 GPU。

## 8. 结果检查和汇总

### 8.1 每轮结束后

在发送终端执行，并粘贴刚才打印的 `Results:` 后面的实际路径（只粘贴路径）。
以下读取本轮保存的结果，不依赖评测子 shell 中的变量或服务仍在运行：

```bash
cd ~/tinyserve
source .venv/bin/activate
read -r -p "本轮 Results 目录：" RUN_DIR
python -m json.tool "$RUN_DIR/results.summary.json"
python analyze_lengths.py "$RUN_DIR/results.jsonl"
if [ -f "$RUN_DIR/after_metrics.json" ]; then
  python -m json.tool "$RUN_DIR/after_metrics.json"
fi
```

检查 `requests`、`succeeded`、`failed`，以及 `lengths.all` 的输入、目标输出和实际输出。
全部成功时，实际输出总数应等于目标输出总数；失败请求可能已经收到部分 token。
两组的 `workload.data_sha256`、请求数、rate 和 seed 必须一致，输入及目标输出均值也应相同。

若有失败，在同一终端查看原因：

```bash
python - "$RUN_DIR/results.jsonl" <<'PY'
import json, sys
from collections import Counter
with open(sys.argv[1]) as f:
    rows = [json.loads(line) for line in f if line.strip()]
failed = [r for r in rows if not r["ok"]]
print("failure reasons:", Counter(str(r["error"]) for r in failed))
print("received tokens before failure:", Counter(len(r["token_times_s"]) for r in failed))
PY
```

### 8.2 指标口径

| 指标 | 当前脚本的定义 |
| --- | --- |
| TTFT P50/P95/P99 | 客户端开始发送至收到第一个 token；只统计最终成功的请求 |
| P99 ITL | 成功请求的所有相邻 token 间隔合并后的 P99，包含第 1→2 个 token 间隔 |
| 首二 token 间隔 P99 | 每个成功请求的第 1→2 个 token 间隔单独统计 |
| 失败率 | 失败请求数 / 发出的总请求数 |
| `output_tokens_per_s` | 成功请求收到的输出 token 总数 / 测量总时长；含派发和排空时间 |
| 派发延迟 P99 | 实际开始发送相对计划到达时刻的偏差；不计入上述 TTFT |
| `lengths.all` | 包含全部请求，实际输出也包含失败请求的部分输出 |

TTFT 和 ITL **必须连同失败率报告**。合并 token 间隔的 P99 会让长输出请求占更大权重，
不能替代逐请求体验指标。低到达率时，吞吐可能由客户端负载决定，不能当作最大处理能力。

每个正式轮次至少记录以下一行：

| 组别 | rate | seed | 成功/总数 | 失败率 | 平均输入/目标输出 | TTFT P50/P99 | P99 ITL | 首二间隔 P99 | 输出 token/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 待测 | — | — | — | — | — | — | — | — | — |

各 seed 分别展示，可附中位数和范围；不要把几轮的 P99 平均值称为“合并后的 P99”。
本实验书没有填入性能结论，最终以远端本次结果为准。

### 8.3 实验目录

```text
artifacts/experiments/triton_xsum/
└── pd_direct_probe_r10_n300_s0_<本轮标识>/
    ├── results.jsonl          # 每请求发送时间、token 接收时间、结果及错误
    ├── results.summary.json   # 配置、数据标识、长度与延迟汇总
    ├── bench.log
    ├── before_metrics.json
    ├── after_metrics.json     # bench 成功返回后采集
    ├── replica0.json          # 仅双副本组
    ├── replica1.json          # 仅双副本组
    ├── server_commands.txt
    ├── environment.freeze.txt
    ├── gpus.csv
    ├── code.sha256
    └── workload.meta.json
```

## 9. 需要定位问题时，单独做诊断轮次

P 的 `paused` 或待交接 KV 持续增大时检查交接和下游压力；D 的等待队列持续增长时
检查预留、扩容和资源；队列短但 ITL 大时再测 forward 内部。这些线索需要结合时间记录判断。

### 9.1 一条命令采集 TTFT 深度诊断

先停止当前 P/D 和双副本服务，释放两张卡。把最新代码包上传、解压后，在**远端双卡机器**
的一个终端执行下面命令；脚本会启动独立 P、D、客户端和 GPU 监测，结束后关闭它自己启动的进程。
不需要额外手动启动 P/D。默认策略与正式实验相同，保留单请求可用全预算的改动。

```bash
cd ~/tinyserve
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
python scripts/profile_ttft.py \
  --model "$PWD/models/Qwen2.5-1.5B" \
  --workload-file artifacts/workloads/xsum_input_heavy_mixed_300.jsonl \
  --devices 0,1 --transport nccl \
  --requests 100 --rate 4 --seed 0 \
  --trace-role both --trace-steps 6 --trace-after-s 5
```

脚本每 10 秒打印队列进度，每次创建唯一目录
`artifacts/diagnostics/ttft_r4_n100_随机后缀/`，不覆盖旧结果。
最后显示 `Download this archive: ...tar.gz`；下载**这个完整压缩包**，包含：

| 文件 | 用途 |
| --- | --- |
| `results.jsonl` / `results.summary.json` | 客户端首 token/逐 token 时间与请求 ID |
| `events.jsonl` | HTTP、准入、P/D 状态、逐块 KV 传输/导入时间 |
| `P.steps.jsonl` / `D.steps.jsonl` | forward 起止时间、batch 成员、CPU/CUDA span、队列 |
| `P.timeline.json` / `D.timeline.json` | 两个 worker 各自的短窗口 CPU/CUDA 内核时间线 |
| `ttft_breakdown.json` / `analyze_ttft.log` | 逐请求 TTFT 分解、长短分组、最慢请求的逐块明细 |
| `forward_report.json` | 按 batch 的 forward 统计及 P/D 主要内核 |
| `P.log` / `D.log` / `bench.log` / `gpu.log` | 服务、评测、GPU 利用率/功耗记录 |
| `commands.json` / `code.sha256` / `environment.txt` / `workload.meta.json` | 命令、代码、环境与数据版本 |
| `run_status.json` | 成功/失败、请求关联覆盖率、时间分解检查与缺失时间线 |

诊断固定使用 Triton、直连 P 的 8000 端口；默认 BF16、1024 总预算、512 chunk、256 页、
8192 上下文、16 并发和 0.8 显存配置。`--rate` 应设为能复现问题的实际速率。
内核窗口从各 worker 首次 forward 后 5 秒开始，分别采集 6 个 forward；如果工作过早结束，
可能没有对应 timeline，脚本会提示。可用 `--trace-role P` 专门观察 Prefill。

还应另跑一次相同负载、`--trace-steps 0` 的诊断：只保留阶段计时，不开启重型内核 profiler。
它用于确认阶段瓶颈在较少采样干扰下仍存在。两类诊断都不填入正式性能表。

### 9.2 如何读 TTFT 分解

对每个请求，`analyze_ttft.py` 将服务端首 token 延迟拆成以下可相加区间：

1. HTTP 处理开始到提交引擎：请求读取、校验、分词、流式响应初始化。
2. 提交到 P 准入：进程通信、准入等待、前缀查询及页分配。
3. 准入到首次 Prefill：首次调度等待及组批。
4. 该请求参与的 Prefill forward 墙钟耗时之和。
5. 该请求两次 Prefill forward 之间的等待。
6. 最后一次 Prefill 返回到 D commit：尚未完成的交接尾部。
7. D commit 到 P HTTP 首个 SSE yield：回传、事件循环与解码文本处理。

客户端 TTFT 减去上述总和的余量包含 HTTP/网络、ASGI 发送及客户端读取开销，不能直接称为网络时延。
整个 batch 的 forward 墙钟时间是参与请求经历的延迟，不代表各请求独占的 GPU 时间。
分解仅对同一请求可加；不同阶段的 P99 不能相加。

`requests_detail[].chunks` 进一步显示预留/发送队列等待、打包及 CUDA 就绪等待、阻塞 send、
接收排队/接收、D 等待控制线程导入、导入及完成观察时间。阻塞 send 包含接收方就绪等待，不能当作纯链路传输时间。
当前异步导入版本保留 `d_import_and_sync_ms` 字段以便对照，其含义是“开始导入到控制线程
观察到 CUDA Event 完成”，包括导入执行及事件轮询延迟，并非逐块调用 stream.synchronize。
对比旧结果时，重点检查 `d_wait_import_ms`、`post_prefill_handoff_ms`、TTFT 和 P99 ITL；
计算和导入并发可能竞争 GPU 资源，不能只看 TTFT。D 的 forward profile 在执行线程记录，
`busy_gap` 不包含执行线程空等任务的时间。
D 可以在其他 Decode forward 执行期间 commit 并发出 P 算好的首 token；新请求随后仍要
等当前 batch 结束，再参加首次 Decode。因此 TTFT 下降时，首二 token 间隔也可能上升。
同时检查首二间隔、整体 ITL 和从请求发送到第二 token 的绝对延迟；后者可由
`results.jsonl` 中每请求的 `token_times_s[1]` 计算（仅包含至少收到两个 token 的成功请求）。

这些区间与 Prefill 和其他块传输重叠，**不能再加到 TTFT 总和中**。
长短分组按原始输入是否超过 512；Profiler 窗口（含导出）重叠的请求会被标记，另列而不混入未受该窗口影响的分位数。

下载后可仅用 Python 标准库重新分析；替换为实际解压目录：

```bash
python analyze_ttft.py /path/to/ttft_r4_n100_随机后缀
python analyze_pd_profile.py /path/to/ttft_r4_n100_随机后缀 \
  --after-s 0 --output /path/to/ttft_r4_n100_随机后缀/forward_report.json
```

手动启动服务时，P 加 `--profile-dir 新目录 --profile-sample-every 1 --profile-trace-role both
--profile-trace-steps 6 --profile-trace-after-s 5` 即启用相同记录，D 自动继承。
客户端 `--output` 本身不会开启服务端 profile；两端应使用更新后的代码，才能按请求 ID 关联。
CUDA Event span 包括 launch 间隙，不等于 GPU kernel 活跃时间。
后续正式轮次重新启动服务，不带任何 profile/trace 参数。

## 10. 运行状态与常见问题

| 现象 | 检查或处理 |
| --- | --- |
| 缺 Python 包 | 当前终端激活 `.venv`，检查 `python -m pip check` |
| 驱动 550 仍提示需要 560 或 580 | 正在使用旧脚本。用第 3.1 节新版代码包覆盖项目代码后执行 `bash scripts/setup_env.sh cu124` |
| `Expected CUDA 12.4` 或加载到 cu130 | 核对 `which python`，按第 3.2 节新建独立环境，避免混装不同 CUDA 版本的运行库 |
| `pandas.util.version` 导入失败 | 按下方命令重装 pandas；服务启动路径已移除对它的直接依赖 |
| P 等待 D | 启动同机、同用户、同环境的 D；两端 GPU 可见范围相同 |
| 编译或后端加载失败 | 检查 requirements、自检和启动日志，修复后再正式评测 |
| CUDA/NCCL 交接失败 | 先跑模型 smoke；若改变传输方式，作为明确的新配置重新检查并记录 |
| bench 窗口没有输出 | 监测队列/GPU；脚本在全部请求结束后才打印汇总 |
| 队列为 0 | 可能尚未发请求，也可能已排空；结合 bench 进程和结果文件确认 |
| `request_timeout` | 保留失败和部分输出，结合负载、Decode 延迟和等待队列定位 |
| 双副本监控报 `8000 Connection refused` | 这是 PD 的端口；停止旧 watch，换成第 6 节查询 8001/8002 的监控 |
| curl 后又报 `Expecting value` | curl 没收到 JSON；先检查连接。新版监控只在 curl 成功后解析 |
| 原通用命令写成 `MODE=kv_free` 后退出 | 正确组名是 `free_kv`；旧代码的 `exit 1` 会退出当前 shell。新版使用独立组命令和子 shell |
| 粘贴评测命令后仍显示 `Every 1.0s` | 当前还在 watch 中；使用独立请求终端，或 Ctrl+C 返回 shell |
| 结果查看时 `RUN_DIR` 为空 | 评测在子 shell 中执行；按第 8.1 节重新输入打印出的实际目录 |
| `9000/health` 连接失败或返回 503 | 检查路由器及 8001/8002 两个副本；该健康检查会请求两个后端 |
| 服务重复启动或端口占用 | 停止上一轮实例，确认退出后再启动 |

可在另一个终端检查 bench 是否存在：

```bash
pgrep -af '[b]ench_pd.py'
```

若当前环境报 `pandas.util.version` 缺失或 `C extension ... not built`，先重新安装项目固定版本
的预编译 wheel。`--no-deps` 保持其他包版本；[`pip check`](https://pip.pypa.io/en/stable/cli/pip_check/)
只检查依赖关系，不能代替实际导入：

```bash
cd ~/tinyserve
.venv/bin/python -m pip install --no-cache-dir --force-reinstall --no-deps \
  --only-binary=:all: pandas==2.3.3
.venv/bin/python -c "import sys, pandas; print(sys.executable); print(pandas.__version__, pandas.__file__)"
.venv/bin/python -m pip check
```

新版 P/D、双副本和冻结 JSONL 回放不导入 pandas/datasets；这些依赖只在使用对应数据/报表
功能时加载。更新代码后可用 `python scripts/check_env.py --min-gpus 2 --attention-backend triton`
检查服务环境，完整数据工具检查另加 `--with-data-tools`。

**CUDA 12.4 验证范围**　本地 WSL Ubuntu 22.04、Python 3.10、RTX 4090 Laptop 单卡、驱动 610.88 上，已通过安装自检、可选数据工具导入、冻结 XSum 300 条数据校验和 Qwen2.5-1.5B 单卡双进程 Gloo 检查。输出与参考结果一致，流式响应、取消回收和正常关闭均通过。目标 4080 SUPER 主机上的双卡 NCCL 交接仍需按第 3.5 节验证。
