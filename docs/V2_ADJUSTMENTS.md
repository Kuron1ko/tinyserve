# V2 实现调整记录

本文件只记录相对[核心设计](核心设计.txt)和[执行方案](V2_START_BRIEF.md)的细化。V2.4 多实例、SSD 实际读写均留待后续。V1 保留单独路径。下列决定适用于同机 1P1D。

## 核对的上游实现

- SGLang [decode.py](https://github.com/sgl-project/sglang/blob/18d1810b87b183902d357d70e200fa4756aca8c8/python/sglang/srt/disaggregation/decode.py#L1253-L1276) 与 [prefill.py](https://github.com/sgl-project/sglang/blob/18d1810b87b183902d357d70e200fa4756aca8c8/python/sglang/srt/disaggregation/prefill.py#L957)。参考接收端前缀匹配、发送起点与恢复优先级。复用 TinyServe 的 IPC 授权和顺序 NCCL 张量通道。P 在授权前可完成多个分块，收到授权后重切后缀并重编号。
- SGLang [UnifiedRadixCache](https://github.com/sgl-project/sglang/blob/18d1810b87b183902d357d70e200fa4756aca8c8/python/sglang/srt/mem_cache/unified_radix_cache.py#L2368-L2385)。参考主存回收与备份的职责划分，分别统计历史、副本暂存、恢复快照，三者共用每个 Worker 的一份主存页配额。
- vLLM [V1 Scheduler](https://github.com/vllm-project/vllm/blob/e110b3b0156d0a50f1e49b9e40722e900a775f62/vllm/v1/core/sched/scheduler.py#L2092-L2119)。参考回收已分配块及重算。TinyServe 保留采样结果和已返回的 token 数。恢复时首先锁定仍驻留的连续前缀，若后缀快照有缺失则交给 P 重算。重算输入包含本轮真实生成、已写入 KV 的 token。最后一次采样作为 D 下一步输入，丢弃重算产生的样本。

## V2.0

- Global 在单对 Worker 下固定路由，维护按前缀哈希分桶的副本目录。位图从低位到高位为 P GPU、P CPU、D GPU、D CPU。每个 Worker 的位置更新按单调序号去重。位图仅表示可能命中，Worker 对照实际 token 链并持有引用后才能复用。
- P 至少执行最后一个输入 token 才能算首 token。D 允许完整输入整页命中，零传输时收到完成消息可直接提交。单个请求的实际输入不足整页时只传有效长度元数据和完整物理页，部分页不共享。
- SSD 只定义异步接口。CPU 空间紧张时先回收无引用可重算的历史叶页。若只剩不可回收的 CPU 页且当前真实分配受阻，允许丢弃 L1 的可重算冷历史叶页，记录 `host_saturated`。后台水位回收不使用该回退。禁止释放传输中的页面。
- P 限制尚未完成交接的请求总页数。物理池能容纳两条最大上下文时，给紧急重算留一条上下文。背压时暂停新准入，允许已获授权的工作和恢复请求排空，避免相互等待。
- 仅显式开启 `--experiment-reset 1` 时允许回环地址在两端空闲后清空缓存和策略状态。每轮参数以启动值为基准，保留模型、编译缓存与通信器，V1 单独重启。

## V2.1

- F 采用已锁定 GPU 命中页之后、扣除扩容保底的可分配页数。x 包含输入和有效余量，扣除已锁定的 GPU 命中，不扣 CPU 命中。已为本次按需提升分配的目标页在 F 中加回一次，防止重复扣减。采用严格大于，等于阈值且有后缀时走 CPU。
- CPU 接收仍需要 NCCL 的有界 GPU 临时张量。D2H 复制完成后才确认该块，整个缺失后缀收齐再提升，H2D 完成后释放暂存。全命中无需暂存，但仍检查解码余量。占用积分单列首次 decode 前为该请求独占的新页。

## V2.2

- 严格超过五秒才取得保护资格。默认一个名额，按停顿起点排序，直至真正生成下一 token。重入执行队列本身不清零。
- 联合抢占仅在逐步扩页且无足够空闲及可回收页时触发。决策时临时汇总活跃请求，分开记录预计和实际释放页数。共享快照按物理页去重，最后一个使用者归还 CPU 配额。单页线性扫描，多页按子树选择，超出决策预算或拓扑不可用时退化。不能释放足够空间时缩小可运行批次或等待。

## V2.3

- a 按距上次访问的秒数计算。q 使用已观测历史转移中匹配整页数之和除以上轮有效完整页数之和，部分页不参与。无历史时按叶页年龄加 ε 排序，已知 q 为零优先驱逐。共享叶取最值得保留的会话评分。打分只使用当时已可观测的历史，不读取未来轨迹。
