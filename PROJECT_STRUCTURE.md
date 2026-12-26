# tinyserve PD 项目结构与双卡部署

本项目基于上游 `serve.py` 扩展同机双卡、固定 1P1D 推理服务，使用 Triton 批量分页 attention。P 和 D 各加载
一份完整模型，分别负责 prefill 与 decode；并非将一个模型的权重切到两张卡上。
当前支持 Linux/WSL。这里的“远端部署”指把整个项目放到**同一台远端双卡机器**，
在该机器的两个终端运行 `p_server.py`、`d_server.py`。

## 1. 项目结构

```text
tinyserve/
├── AGENTS.md                # 开发与 GitHub 同步约定
├── PROJECT_STRUCTURE.md     # 目录、职责与调用链
├── README.md                # 安装、服务启动与验证
├── requirements.txt         # CUDA 12.4，PyTorch 2.6.0 与 Triton 3.2.0
├── requirements-common.txt  # 各 CUDA 版本共用的模型、服务与数据依赖
├── requirements-cu126-cu130.txt  # 保留 CUDA 12.6 / 13.0 原有环境
├── scripts/
│   ├── setup_env.sh         # 创建隔离 .venv、安装 CUDA wheel 和依赖
│   ├── check_env.py         # 导入、GPU、BF16 与批量分页 attention 自检
│   ├── profile_ttft.py      # 通过指定的工作负载诊断 P/D 延迟
│   ├── mixed_slo.py         # 按给定长度分界和延迟上限计算达标率及达标吞吐
│   └── bench_attention.py   # 算子开发诊断工具，不属于正式服务实验
├── docs/
│   ├── PD_DESIGN.md         # 当前 1P1D 策略与实现边界
│   ├── PD_V2_PLAN.md        # V2.0 至 V2.4 开发计划、版本边界和回访驱逐公式
│   ├── PD_V2_2.md           # D 端停顿保护、Radix 子树选择与抢占成本
│   └── README_UPSTREAM.md   # 保留上游原说明
├── serve.py                 # 基于上游的引擎：模型、attention 后端选择、KV、采样、混合调度
├── paged_attention.py       # Triton 批量分页 Prefill/Decode，直接读页表、原生 GQA
├── p_server.py              # 独立 P 入口：HTTP 服务 + P GPU worker
├── d_server.py              # 独立 D 入口：连接 P、获取配置、启动 D GPU worker
├── pd_server.py             # 共用 HTTP API；也保留单命令启动 P+D 的入口
├── baseline_server.py       # 单 GPU 混合 P+D 基线；发布 KV 资源快照
├── baseline_router.py       # FIFO 路由：空闲 KV 页最多优先 / 轮转
├── bench_pd.py              # 独立请求回放与 TTFT / ITL / 失败率统计
├── analyze_lengths.py       # 离线统计输入、目标输出、实际输出均值及长短分布
├── analyze_pd_profile.py    # 按 batch 汇总 forward/轮次间隔、首次 Decode 等待与 CUDA 时间线
├── analyze_ttft.py          # 按请求 ID 分解 TTFT、长短分组、逐 KV 块等待与传输明细
├── trace_local.py           # 原有本机调用链追踪工具
├── pd/
│   ├── config.py            # PDConfig：模型、GPU、通信与策略参数
│   ├── mixed.py             # 混合基线计算线程、GPU 绑定、HTTP token 适配、KV 快照
│   ├── routing.py           # 多副本选择策略：最大空闲页与轮转平局处理
│   ├── workloads.py         # 校验冻结数据、tokenizer 与长度，按固定顺序回放
│   ├── policy.py            # 长短队列、chunk 调度、D 预留/扩容、背压策略
│   ├── worker.py            # PrefillWorker / DecodeWorker 请求状态机
│   ├── decode.py            # 单个在途 Decode batch；与控制/导入循环分离的执行器
│   ├── profiling.py         # 可选 CPU/CUDA Event 计时与 P/D 短窗口 Profiler；默认关闭
│   ├── transport.py         # 整页 KV 打包/导入，NCCL 或 Gloo 张量收发
│   ├── ipc.py               # 独立启动时的 Unix socket 控制通道与队列桥接
│   ├── standalone.py        # 独立 P/D 的握手、配置同步、进程生命周期
│   ├── runtime.py           # 请求路由、流式 token 分发、trace、worker 管理
│   └── __init__.py
├── tests/
│   ├── test_pd_policy.py    # 不需要 GPU 的调度、预留、扩容策略测试
│   ├── test_pd_handoff.py   # 并发交接、事件门控、取消后页/暂存生命周期测试
│   ├── test_runtime_imports.py # pandas/datasets 损坏时服务导入与自检边界
│   ├── test_paged_attention.py # GPU 数值、散页/页尾、混合 batch、共享前缀和单 kernel 验证
│   ├── test_pd_kv.py        # KV 物理页重映射测试
│   ├── test_pd_metrics.py   # 延迟百分位、失败率及长度汇总测试
│   ├── test_pd_profiling.py # 异步 Event、空闲/Profiler 样本剔除、重叠内核时间统计
│   ├── test_ttft_analysis.py # TTFT 可加分解、交叠 KV 区间、跨 worker Profiler 干扰剔除
│   ├── test_lengths.py      # 部分/零输出统计、旧结果兼容和离线 CLI 测试
│   ├── test_workloads.py    # 数据完整性、上下文限制、变长输出回放测试
│   ├── test_pd_routing.py   # 路由选择、FIFO、并发、流转发和失败行为
│   ├── test_pd_ipc.py       # 控制消息顺序、断连、重复启动、启动超时
│   ├── smoke_pd.py          # 原单入口运行时的真实模型正确性检查
│   ├── timeout_pd.py        # 扩容超时与资源回收检查
│   ├── smoke_launchers.py   # 两个独立入口的 HTTP/SSE、取消、退出、参考输出检查
│   └── smoke_routing.py     # 负载感知对照、取消回收、参考输出和评测脚本检查
└── artifacts/              # 本机测试产生的 trace、评测数据、日志（不提交 git）
```

多轮实验采用 [FreeInference Agentic Trace](docs/PD_V2_PLAN.md)。当前的 `bench_pd.py` 和 `pd/workloads.py` 处理独立请求。多轮依赖与跨轮前缀映射属于 V2 的待实现部分。

## 2. 两个入口如何配合

```text
客户端
  │ HTTP / SSE
  ▼
p_server.py：HTTP + P supervisor
  │ 本地进程队列                 ▲ D 的 token / metrics / error
  ▼                             │
P GPU worker ── 控制消息 ── Unix socket IPC ── D supervisor：d_server.py
  │                                                  │ 本地进程队列
  │ NCCL：KV 张量；或 Gloo：CPU 暂存后传输              ▼
  └─────────────────────────────────────────────► D GPU worker
```

两个脚本各自监督一个 GPU 子进程。后台线程桥接控制消息，让计算线程继续使用本地
进程队列；KV 张量不经过 JSON 或 HTTP。D 不单独监听 HTTP 端口，客户端只访问 P。
建立 torch.distributed 进程组时还使用自动选择的本机 TCP rendezvous 端口。

启动握手由 P 提供整份 `PDConfig` 和 rendezvous 地址。D 无需重复填写模型路径、
chunk、headroom、efloor 等参数，避免配置漂移。两端需要运行相同代码版本。

## 3. 部署入口

按 [README](README.md) 创建环境，在同机两个终端启动 P、D。客户端访问 P 的 `8000` 端口。服务启动和单次请求验证无需准备正式实验数据。可选的 `baseline_server.py` 和 `baseline_router.py` 是独立的混合推理与路由工具。

以下工具按需使用，参数由调用者指定。

| 工具 | 输入 |
| --- | --- |
| `scripts/profile_ttft.py` | `--model`、`--workload-file`、`--requests`、`--rate`。独立请求的 JSONL 必须带同名 `.meta.json`，脚本会自行启动 P 和 D |
| `scripts/mixed_slo.py` | `bench_pd.py` 输出的 JSONL 及同名 `.summary.json`。显式传入 `--short-max-tokens`、`--short-ttft-ms`、`--long-ttft-ms`、`--max-gap-ms`。含排空时间的达标吞吐为 `goodput_wall_rps` |
| `scripts/check_decode_graph_logits.py`、`scripts/check_ppd_graph_rows.py` | `--model`、`--workload`、`--output`。使用含 `prompt_token_ids` 的 JSONL，前者还需 `source_id`。两者分别检查不同的分页和批形状 |

## 4. 策略参数在哪里改

下表列出当前服务的默认值。启动时可通过 P 端参数覆盖 `pd/config.py` 的配置，D 端从 P 接收配置。V2 实验的对照条件见[开发计划](docs/PD_V2_PLAN.md)。

| 参数 | 当前默认值 | 含义 |
| --- | ---: | --- |
| `--block-size` | 256 | KV 页大小，首版固定；扩容一次一页 |
| `--prefill-chunk-tokens` | 512 | 多请求时的单请求计算上限、KV 传输粒度，也是原始请求长短分界 |
| `--max-batched-tokens` | 1024 | P 一次 forward 的总 token 预算；每轮开始仅一个待 Prefill 请求时可独占 |
| `--long-active-limit` | 4 | active 长请求容量 |
| `--max-num-seqs` | 16 | 并发执行/引擎容量配置 |
| `--max-model-len` | 8192 | 输入 + 输出最大 token 数 |
| `--headroom-tokens` | 256 | D 初次预留额外容量 |
| `--efloor-blocks` | 2 | 仅扩容可动用的保底页数 |
| `--pending-kv-bytes` | 268435456 | P 背压高水位，256 MiB |
| `--resume-kv-bytes` | 134217728 | 背压恢复水位，128 MiB |
| `--expand-priority-ms` | 100 | 扩容等待优先级阈值 |
| `--expand-timeout-ms` | 5000 | 扩容超时终止该请求 |
| `--request-timeout-s` | 120 | 请求总超时 |
| `--gpu-memory-utilization` | 0.8 | 每个引擎的显存利用率配置 |
| `--startup-timeout-s` | 300 | P 等待 D / worker 就绪的期限；D 上单独控制等待 P |
| `--communication-timeout-s` | 60 | 分布式通信超时 |

chunk 和 batch 预算都必须是 256 的倍数，chunk 不超过 batch 预算。
完整参数见 `python p_server.py --help`。若需修改调度算法，编辑 `pd/policy.py`；
状态机处理在 `pd/worker.py`；KV 传输实现则在 `pd/transport.py`。

## 5. 单次请求调用链

1. P 的 HTTP 层分词、检查长度，调用 `runtime.generate()`，建立请求流。
2. P worker 接收请求，查前缀缓存，放入短队列或长请求 waiting/active 队列。
3. 调度器在预算内交替选择长短工作；每轮开始仅一个待 Prefill 请求时可使用全预算，
   多请求时每个请求最多一个 chunk。调用上游 ModelRunner 完成本轮 packed forward。
4. P 向 D 申请 `prompt + headroom` 的块容量。D 按 efloor 与等待队列策略决定预留。
5. 获得预留后，P 通信线程按 FIFO 发送已完成 chunk 对应的整页 KV，携带有效长度。
6. D 控制线程在独立 stream 异步导入 KV，检查顺序与覆盖范围；全部导入事件完成后 commit。
7. D 发回 commit ACK，并向客户端输出首 token。P 在传输完成且收到 commit ACK 后
   释放该请求引用；缓存中可复用的页仍由原有 KV/LRU 管理。
8. D 执行器在独立 stream 持续 decode，控制线程同时处理交接；需要扩容时申请一页。
   超时终止请求，仍被计算/导入引用的页延迟到 CUDA Event 完成才回收，首版不抢占。
9. D 的 token 经控制 IPC 回到 P HTTP 层，以 SSE 或完整 JSON 返回。取消同步到两端。

## 6. 停止、故障与测试

正常关闭时先在 P 终端按 Ctrl+C，P 会通知 D 停止并清理本机 socket；D 入口随后退出。
单独停止 D 会让 P 的健康检查返回 503，并使正在执行的请求报错。异常退出后应重启
两端，不会自动接入新的 D 或恢复未完成请求。强制杀死 P 留下的 socket，会在下一次
成功取得目录锁后清理；第二个 P 不能抢占仍在运行的实例。

两个入口与原 `pd_server.py` 共用 HTTP、调度器和 GPU worker，但独立入口额外经过
控制桥接。做性能对比时固定启动方式，避免将控制路径差异混入策略实验。

当前测试包括策略、页重映射、IPC、路由、统计与数据完整性，以及批量分页 attention
的 GPU 数值和调用方式验证。真实模型 smoke 检查独立入口、流式输出、取消回收、
正常关闭和参考 token 一致性。真实模型检查见 [README 第 3 节](README.md#3-验证双卡服务)。
