# 同机双卡 PD：调度与显存设计

环境创建与依赖安装统一按 [根目录 README](../README.md) 执行；本页命令均在项目根目录运行。

`serve.py` 基于上游增加批量 attention 后端接入，内核位于 `paged_attention.py`。
PD 实现位于 `pd/`。独立启动使用 `p_server.py` +
`d_server.py`；原 `pd_server.py` 仍可一次启动两端。
项目结构、调用链和远端双卡部署步骤见 [PROJECT_STRUCTURE.md](../PROJECT_STRUCTURE.md)。
该实现固定 1P1D，每个 worker 加载完整模型。控制消息走进程队列 IPC；
整页 KV 张量走 NCCL，或显式选择 Gloo + CPU 暂存。使用 NCCL 不代表一定走
NVLink/GPU P2P，实际路径取决于硬件、驱动与 NCCL；4090 无 NVLink。
独立启动时，两侧本地进程队列通过 Unix socket 控制通道连接，KV 张量仍走上述数据通道。

### 已确认的策略

* `block_size=256`，扩容一次一页，即 256 token。固定 chunk 和 batch token
  预算是两个参数，均为 256 的倍数；最终不足一页的真实 token 不补入 prompt。
* P 在一个 packed batch 内按短、长轮流选择工作，偏好延续到下一轮；每个请求
  在一次 forward 中只贡献一个计算切片。每轮开始时若调度器仅有一个未完成 Prefill
  请求（含 short、active、waiting），该切片可使用整个 batch token 预算；多个请求时
  长请求受计算 chunk 上限约束，中途完成其他请求不会改变本轮上限。
  大切片若分配 KV 失败，回退尝试原 chunk。某队列无法使用剩余预算时交给另一队列，
  预算不足时缩到整页。短队列 FCFS；长请求 active 最多 4 个，waiting FIFO，
  active 按 chunk 轮转，剩余不超过 chunk 时移到短队列尾部。
* P 的 `--long-compute-chunk-tokens` 控制多个请求竞争时长队列每次可用的计算 token 数。
  默认值 0 表示继承 `--prefill-chunk-tokens`。例如两者分别取 1,024 和 512 时，长短队列以
  512 为界，每条 KV 消息最多传 512 tokens，轮到长请求时可用最多 1,024 tokens 做一次 forward。
* P 与双副本共用同一个模型执行器。整个 batch 都做 Transformer forward 并写 KV，
  只有到达当前序列末尾的请求做词表投影和采样。纯中间 chunk 的 batch 可直接记录
  KV 就绪事件，混合 batch 中的短请求仍能在本轮产出首 token。
* P 保留上游前缀缓存和空闲页 LRU；缓存命中的 KV 同样发送给 D。D 无前缀复用。
* D 每请求只成功预留一次 `prompt + headroom`，headroom 不超出最大上下文。
  P 默认在首段 Prefill 返回后申请。P 启动参数 `--reserve-timing admission` 将申请提前到
  本地 KV 准入成功后，使 D 预留与 P 首段计算重叠。发送仍需 D 授权和对应 KV 就绪。
  在扣除之前判断 `free_blocks > requested_blocks + efloor_blocks`。
  扩容可使用 efloor。先服务扩容，再按 FIFO 服务新预留；当前扩容大小相同，
  扩容顺序为到达顺序。等待优先级阈值与失败超时分开配置。
* 扩容超时后终止请求并回收资源，首版不抢占。恢复/抢占策略可扩展
  `DecodeMemoryPolicy` 的事件处理。整个请求还有总期限；不可能满足的预留立即报错。
* 只有 KV 已就绪且已获 D 预留的 chunk 才进入发送 FIFO；未获预留的内容单独等待。
  计算切片扩大不改变传输粒度：按配置的 chunk 分割其已完成 KV，单次 forward 可产生
  多个有序传输消息，均等待该次 forward 的 CUDA Event；最终页保留有效长度。
  P 可继续计算尚未获预留的请求，直到背压阈值。通信线程按实际入队次序串行发送，
  使用独立 CUDA stream，可与后续 forward 重叠；实际重叠效果需要 profile。
* P 待交接数据超过高水位时，停止引擎准入与 forward，但继续 IPC、传输和清理；
  降到恢复水位后继续。水位按尚未 ACK 的唯一源 KV 页计数，已 ACK 但后续 prefill
  仍需读取的历史页继续保留，不属于待交接队列。
* chunk ACK 只结束该 chunk 的传输占用。P 必须完成整个 prompt 且收到最终
  commit ACK 后才能释放请求引用。D 在所有 chunk 导入完成后 commit，随后发送
  首 token；其第一轮 decode 只计算这个 token 的 KV，不重新 prefill。
* D 控制线程独占请求、页分配、预留/扩容、commit 和输出状态；进程主线程独占
  ModelRunner、forward profiler 和 Decode CUDA stream，最多一个在途 batch。
  IPC reader 只按序转发消息并唤醒控制线程；接收/计算完成也通过本地队列唤醒它，
  没有 GPU 导入事件等待时不高频轮询。请求状态与页管理仍只由控制线程修改。
  控制线程不等待 Decode 返回即可投递 recv，并在独立 import stream 导入其他请求的 KV。
  导入的 CUDA Event 查询完成后才更新接收进度、ACK 和 commit；首次 Decode 显式等待
  该请求最后的导入事件。模型/KV 初始化完成后先做一次发布同步，运行中不做逐块全局同步。
* 取消在 commit 前后都传播到两端；已宣布的张量接收必须排空，避免 NCCL 消息错位。
  取消/超时会立即退出可调度队列；已有 forward 或导入引用时标为 retiring，待对应 CUDA
  Event 完成后才同时释放物理页与逻辑预留。取消请求的在途 Decode 结果丢弃，不再输出 token。
  已排入导入的 payload 也保持引用到事件完成，防止内存复用。通信器/worker 故障使当前服务报错，
  需要重启服务，不自动重试。

这些数值是可调实验初值，不代表最优配置：chunk=512、batch=1024、headroom=256、
efloor=2 页、背压高/低水位=256/128 MiB、扩容优先级阈值=100 ms、扩容失败=5 s。
本次实验固定 BF16、关闭 CUDA Graph，统一使用 Triton 批量分页 attention。
基线必须使用相同后端、精度、页大小和上下文配置。

### 当前实验入口

实验统一按 [README 实验书](../README.md) 执行：使用冻结的 XSum 长短混合 300 条数据，
P、D 和双副本都使用 Triton 批量分页 attention。PD 直连 8000；双副本经
`most_free_kv` 路由器访问 9000。启动命令、试跑与正式轮次、监测和统计口径均以实验书为准。

两组分开运行，每个正式轮次重启模型服务和路由器，再执行相同预热规则。
固定模型、精度、页大小、上下文、后端、负载文件、请求数、rate 和 seed。
两组调度器、缓存分布和入口路径不同，结论描述完整方案，不单独归因某个策略。

### 接口与实现边界

HTTP 接口包含 `/health`、`/metrics`、`/v1/models`、`/v1/completions` 和
`/v1/chat/completions`。本次基础模型实验使用 `/v1/completions` 和 SSE，每个生成 token
对应一个事件，附带 `x_token_id`。非流式请求可设置 `return_token_ids=true`。

接收完成队列最多保留两个 GPU payload，异步导入队列最多两个，通信线程还可持有一个
当前 payload；不会随请求数无限累积。此上限不改变 chunk 的 FIFO 次序。
正在 Decode 的请求不会被导入路径改写；其 token/page 表在 forward 完成事件之前保持稳定。

`--trace` 和 `--profile-*` 只用于独立诊断轮次；正式实验关闭这些选项。
请求超时或扩容失败会明确返回错误并回收资源，当前不做抢占或自动重试。
