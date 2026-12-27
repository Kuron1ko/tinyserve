# V2 长上下文 Prefill 的分页注意力

**结论**　保留 P 端输入对齐修复。宽分块仍是默认关闭的实现选项。修正后，V2.1 的配对平均 TTFT 降低 11.81%，P99 降低 16.92%，5 对方向一致。V2.3 虽然首 token 提前，但 ITL P99 增加 5.02%。相邻版本仍有回退，尚未达到逐版全面改善的目标。

建议先看[修正后的主压力组](#修正后的主压力组)、[独立回访组](#独立回访组)和[V2.2 扩页专项](#v22-扩页专项)。[首次实验](#首轮主组和冷启动诊断)单列，用于说明为何重跑。

## 为什么看这一段

[上次回访](V2_PREFIX_LIFETIME.md)发现，前缀有三种常见的损失时点。它们都会增加 P 的实际计算量。P 更快完成长上下文计算有机会缩短排队，也可能把瓶颈移到 D 等待授权或 CPU 暂存。这次只调整 P 端分页注意力和输入布局。背压恢复点仍为 128 MiB，准入、预留、预取、驱逐、抢占、P → D 的增量传输和首 token 提交时机均不变。

## 实现与边界

[实现提交](https://github.com/Kuron1ko/tinyserve/commit/c014ce76aeec3b35b5680cbd3ffa0588134f87e0)给 V2.0 的 [Triton 分页注意力](../paged_attention.py)增加 `--prefill-tiles 1`，V2.1 至 V2.3 复用同一条路径。默认关闭，启动时确定。只传给 P。D 的单 token 解码和分区归并不变。

- **同一批次重用 K/V。** 原来一个程序块处理 16 行 Q。新实现处理 32 行 Q，仍按每 64 个位置读取 K/V，使用 4 个 warp 和两级流水。这样同一块历史 K/V 可以服务更多查询行。仍按每行的真实位置做因果遮罩，分块内无效行不写出。没有增加调度器的 token 预算。
- **减少页表寻址。** 每次读取从 64 的倍数开始。当页长为 64 的倍数，整块 K/V 位于一个物理页内。循环起点严格小于有效上下文长度，因此只查一次页表即可得到整块基址。最后不足 64 个位置仍按有效长度遮罩。
- **短查询回退。** 只在批内最大新增长度至少 256、BF16、每头维度 128、页长能被 64 整除时启用。判断依据是本次新增的最长一行，不按历史总长判断。混合批次中不足 256 的行共用同一次启动。形状不满足时继续使用原实现。预热同时覆盖原版和新版。

## 单层验证

[微基准](../scripts/bench_v2_prefill_tiles.py)在远端 RTX 4080 SUPER、PyTorch 2.6.0+cu124、Triton 3.2.0 上运行。12 个查询头、2 个 KV 头、每头 128 维、每页 256 token。页表打散，行尾有无效物理页号。与 FP32 参考输出校验，并逐位对比两种实现。首次调用单列，预热后用 CUDA Event 测量 40 对，每侧连续执行 8 次取平均，每对交替先后顺序。变化率为各对相对变化的中位数。

| 批次，每行是新增长度 / 上下文总长 | 原版 μs | 新版 μs | 配对变化 | 更快次数 |
|---|---:|---:|---:|---:|
| 1024 / 10000 | 1,316.42 | 942.71 | −28.33% | 40/40 |
| 512 / 4096，512 / 8000 | 854.16 | 654.01 | −23.46% | 40/40 |
| 127 / 7698，51 / 5060，512 / 512，303 / 5239 | 479.94 | 405.44 | −15.58% | 40/40 |
| 128 / 11001，回退原实现 | 282.36 | 282.35 | +0.02% | 19/40 |

四种形状的 BF16 输出逐位相同。[边界测试](../tests/test_v2_prefill_tiles.py)还覆盖 255 与 256 的分界、非连续页、不同页长、FP16、其他头维和解码路径。这里测量单层注意力，整轮生成还要经过线性层、交接、排队和自回归解码。

## 服务口径

同机 4 张 RTX 4080 SUPER，同时运行两个独立的 1P1D 服务。每个卡对在同一批冻结请求上依次测试两种实现。0/1 号卡先关后开，2/3 号卡顺序相反，切换实现时重启服务。模型为 Qwen2.5-1.5B BF16，使用 NCCL、Triton 分区解码、CUDA Graph、P 输入合并、重叠调度、RoPE 和 RMSNorm 融合，保留普通 Triton 页拷贝。P 和 D 的 GPU 限额分别为 192、96 页，各有 192 页 CPU 容量。

FreeInference Agentic Trace 采用固定合成历史，根会话到达率为 30 次/秒，后继请求等待前驱完成。主组 12 个根、57 条请求，卡对分别负责种子 0～2 和 3～4。独立回访组 17 个根、85 条请求，卡对分别负责种子 0～1 和 2～4。每个种子内轮转五个版本，实际的并发、完成次序和拼批形状可能变化。

按[逐版判读约定](V2_OPTIMIZATION.md#判读约定)，先在同卡、同种子、同负载的两次运行中算变化率，再取五对的中位数。吞吐为输出 token/s，越高越好。三类时延均越低越好。改善超过 5% 且至少 4/5 同向才加粗。时延增加或吞吐下降超过 5% 列作回归。五对适合筛选，不能当成显著性检验。A 仅 GPU 历史，B0、B、C、D 对应 V2.0 至 V2.3。

## 首轮主组和冷启动诊断

### 首轮只切换内核

| 版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A | +1.27% | −2.80% / +4.27% | +0.10% / +1.70% | +0.39% / +3.48% |
| B0 | +0.47% | **−6.88%** / −8.40% | +0.67% / −0.33% | +0.58% / +0.14% |
| B | −2.39% | **−13.77%** / **−8.09%** | +0.55% / +2.16% | +0.94% / +1.60% |
| C | −1.85% | +1.18% / +3.40% | +1.11% / −3.61% | +1.40% / −1.52% |
| D | +1.46% | **−10.81%** / **−7.93%** | +0.23% / +0.10% | +0.63% / +2.39% |

### 首轮相邻版本

原算子

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | −2.33% | **−5.36%** / +0.74% | +0.58% / +2.34% | +1.12% / +3.99% |
| B0 → B | +2.89% | **−12.86%** / **−9.52%** | −0.06% / −0.43% | +0.21% / −2.97% |
| B → C | +0.52% | −3.13% / +6.67% | +0.58% / −1.10% | +0.25% / −0.62% |
| C → D | +0.23% | +4.07% / +5.09% | +0.39% / +3.93% | +0.15% / −0.91% |

新算子

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | −3.38% | **−10.08%** / **−15.35%** | +0.98% / −0.63% | +1.31% / +1.40% |
| B0 → B | +3.15% | **−21.23%** / −9.21% | −0.29% / −2.71% | −0.52% / −2.02% |
| B → C | +0.42% | −3.04% / −0.29% | +0.86% / −0.72% | +0.65% / +1.32% |
| C → D | +0.05% | **−5.96%** / −3.48% | −0.23% / +2.05% | −0.01% / +3.24% |

最初 50 轮的 2,850 条请求都成功，231,450 个输出 token 通过日志审计。只比 V2.3 自身，平均 TTFT 和 P99 分别下降 10.81%、7.93%，五轮同向。但这一批有明显冷启动问题，不能只看总表。

### 为什么要重跑

在 6,287 个 P 批次中，10 个批次的前向开始到第一条 `prefill_step` 之间超过 500 ms。它们只出现在最先启动的两个服务中。0/1 号卡是原算子的 A、种子 0，2/3 号卡是新算子的 C、种子 3。每批恰好是这种对齐组合首次出现，耗时 597～791 ms。这个区间是主机看到的前向返回耗时，不等于纯算子时间。

以新算子 C → D 为例，五对结果的平均 TTFT 变化率中位数为 −5.96%。单独做敏感性检查，去掉含有上述 C 异常的整对种子 3 后为 −4.53%。原始五对都保留，最终主组在修复后整组重测。

[输入布局修复](https://github.com/Kuron1ko/tinyserve/commit/151ca7bec3eb98de94b7e9c8db64ee1e3c86b266)适用于合并上传的 P 输入。一个包中依次包含 64 位输入和 32 位元数据。令 `T` 为本批新增 token 总数，`R` 为需要采样的行数，`B` 为请求数。按 32 位字计算，旧版 QSL 起点为 `6T + 2R`，CUK 和块表依次再偏移 `B + 1`。这三个指针是否 16 字节对齐一共有六种组合，预热张量仅覆盖全部对齐的一种。Triton 会为不同组合重新编译。

新实现把 QSL 起点和两段边界数组的跨度分别向上补齐到 4 个字的倍数。第一段最多补 2 个字，后两段各补 3 个字，整包最多多 32 字节，仍然只上传一次。逻辑长度、复制流、锁页缓冲区轮转和释放时机都不变。此修复随原有 `--input-staging prefill` 和 `both` 生效。短查询也可受益，独立于宽分块开关。

[独立探针](../scripts/check_v2_prefill_alignment.py)在每个卡对上各用一个全新的 Triton 缓存，先预热对齐输入，再交替传入内容相同、地址偏移不同的元数据。计数依据是新增的分页 Prefill CUDA 二进制文件。两次探针每种内核均从新增 5 个变成 0 个，六种形状的有效输出逐位相同。下表是预热后六种布局的**最慢单次调用**，含主机编译和同步。它说明编译停顿，不能当成业务 TTFT 或稳态吞吐提升。

| 测试卡 | 原算子，紧排 → 对齐 | 新算子，紧排 → 对齐 |
|---|---:|---:|
| GPU 0 | 570.57 → 1.40 ms | 622.82 → 0.68 ms |
| GPU 2 | 567.14 → 1.68 ms | 626.00 → 0.55 ms |

## 修正后的主压力组

给每个卡对的每种实现各建一个空的 Triton 缓存。重新运行全部 50 轮，2,850 条请求、231,450 个输出 token 通过审计。原算子 3,174 批、新算子 3,158 批，前向返回耗时最长分别为 198.14、170.96 ms。合计 6,332 个 P 批次，没有再出现超过 500 ms 的停顿。这两轮批次形状和执行顺序有差异，不直接用两次整轮耗时推算对齐修复的收益。

### 固定版本，只开关宽分块

| 版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A | +0.04% | −2.78% / −0.18% | +0.27% / −0.28% | −0.21% / +4.15% |
| B0 | +0.09% | −5.67% / −4.45% | +0.30% / +1.13% | +0.36% / +0.16% |
| B | +2.61% | **−11.81%** / **−16.92%** | +1.62% / +3.91% | +1.24% / +0.29% |
| C | +4.13% | +4.15% / −4.01% | +0.55% / +2.90% | +0.74% / −3.33% |
| D | +1.28% | **−9.83%** / **−10.68%** | +0.07% / +5.02% | +0.86% / +1.96% |

### 原算子的相邻版本

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | −3.34% | −1.75% / −6.55% | +0.78% / +1.51% | +1.10% / +0.83% |
| B0 → B | +1.30% | **−12.61%** / +0.34% | −0.11% / −4.49% | −0.32% / −3.20% |
| B → C | +1.29% | **−12.14%** / −9.81% | +0.64% / +2.09% | +0.12% / +1.35% |
| C → D | −0.57% | +1.37% / +1.13% | −0.13% / −1.13% | −0.84% / +1.38% |

### 新算子的相邻版本

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | −1.09% | +0.63% / −6.04% | +0.77% / +5.19% | +1.06% / +2.88% |
| B0 → B | +1.60% | **−29.84%** / **−17.18%** | +0.56% / +1.36% | +0.32% / −4.42% |
| B → C | +1.69% | +12.05% / +6.87% | −0.46% / −1.68% | −0.29% / +2.34% |
| C → D | −1.57% | **−10.32%** / **−16.87%** | −0.05% / +2.79% | −0.25% / −1.47% |

### 同版本时间分解

| 版本 | 符合长度的批次 / 总批次 | 等 P 准入 | 准入至 P 末步 | P 末步至首 token | 客户端 TTFT |
|---|---:|---:|---:|---:|---:|
| A | 608/657 → 600/651 | 254.56 → 242.99 | 334.86 → 319.73 | 211.81 → 227.23 | 813.15 → 802.26 |
| B0 | 573/614 → 576/616 | 250.91 → 222.06 | 325.05 → 352.61 | 211.73 → 206.47 | 799.55 → 793.64 |
| B | 580/641 → 571/626 | 123.45 → 83.45 | 255.12 → 212.48 | 289.6 → 265.43 | 680.65 → 574.64 |
| C | 574/628 → 585/637 | 105.17 → 115.74 | 241.69 → 256.42 | 259.46 → 240.96 | 619.07 → 626.55 |
| D | 585/634 → 577/628 | 107.99 → 92.78 | 251.02 → 228.2 | 262.51 → 228.69 | 633.93 → 562.7 |

每侧每版 285 条请求，合并所有种子取算术平均，单位 ms。箭头从原算子指向新算子。准入至 P 末步含拼批与背压，不等于 GPU 忙碌时间。客户端 TTFT 另含网络及流式交付开销。

**V2.1 对宽分块的反应最稳定。** 五对平均 TTFT 和 P99 均下降，主要来自等 P 准入和准入至 P 末步两个区间，各缩短约 40 ms、43 ms。V2.0 平均 TTFT 的配对中位数下降 5.67%，只有三对同向，合并请求后仅缩短 5.91 ms。后者准入节省的时间大半被准入后的等待抵消。

**V2.2 和 V2.3 需结合会话形状看。** 新算子下，B → C 的平均 TTFT 和 P99 分别增加 12.05%、6.87%，原算子的均值方向相反。这批没有发生抢占。开启新算子时，C 比 B 多处理 17,920 个新增 token，D 又比 C 少处理 13,824 个。P 端同会话前缀确认命中从 C 的 4,400 页增加到 D 的 4,454 页，正好相差 54 页。C → D 的 TTFT 降幅不能直接推广到其他回访分布。下文独立回访组的命中与时延方向都发生了变化。

[后续 V2.1 A/A 十轮复测](V2_AA.md)在固定种子 0 时观察到平均 TTFT 跨轮变异系数 8.26%。历史 B → C 的 +12.05% 需结合实际 Prefill 长度和两端命中变化解释。

### 两处 ITL 回归

- **固定新算子，A → B0。** 完整 ITL P99 增加 5.19%。排除首到次 token 后仍增加 7.41%，只看首到次增加 4.11%。独立回访组的分布不同，不能只优化首到次间隔。
- **固定 V2.3，只切换算子。** ITL P99 五对都上升，各侧五个 P99 的中位数从 14.55 ms 变为 15.18 ms，配对变化率中位数为 +5.02%。分开计算时，首到次间隔 P99 下降 16.51%，后续间隔 P99 下降 0.42%。两类各自的 P99 对应不同的绝对时长。合并分布的尾部取决于同一个阈值以上的间隔数。

以下每行固定该种子原算子的全量 ITL P99，按未取整的阈值统计严格超过它的次数。每侧每个种子有 4,572 个间隔。首到次和后续间隔在原阈值附近都变多，可以解释整体 P99 上移。计数本身无法区分 D 端计算、交接等待与客户端交付的贡献。

| 种子 | ITL P99 原 → 新，ms | 首到次超阈值 | 后续超阈值 |
|---|---:|---:|---:|
| 0 | 15.024 → 15.178 | 27 → 31 | 19 → 18 |
| 1 | 14.500 → 15.228 | 32 → 34 | 14 → 22 |
| 2 | 14.612 → 15.626 | 24 → 36 | 22 → 20 |
| 3 | 14.555 → 14.563 | 27 → 28 | 19 → 18 |
| 4 | 13.863 → 14.841 | 34 → 36 | 12 → 20 |
| 合计 | 各种子使用自己的原阈值 | 144 → 165 | 86 → 98 |

## 独立回访组

原布局的第一批实验，主组之后启动，沿用已生成的 Triton 磁盘缓存。50 轮共 4,250 条请求，286,100 个输出 token 与授权检查均通过。未在这一组重复跑修正布局，不将它和新布局主组拼成同一轮。

### 只切换 Prefill 内核

| 版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A | −0.48% | **−8.76%** / +1.79% | −0.01% / −3.49% | +0.08% / +1.87% |
| B0 | +0.78% | **−7.62%** / **−6.32%** | +0.17% / +4.93% | +0.92% / +1.38% |
| B | +1.45% | **−11.36%** / **−15.26%** | +0.25% / −1.36% | +0.15% / +2.23% |
| C | +1.83% | **−6.91%** / **−7.49%** | +0.91% / −1.79% | +1.09% / +3.72% |
| D | +0.67% | −7.05% / −0.66% | +0.45% / −1.43% | +0.01% / −1.67% |

### 关闭新算子时的相邻版本

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | +0.87% | **−23.23%** / **−12.35%** | +0.88% / −2.14% | +0.87% / +1.08% |
| B0 → B | +4.82% | **−22.38%** / **−22.00%** | +0.85% / +3.92% | +0.59% / +1.24% |
| B → C | −0.02% | −1.86% / −0.69% | −0.59% / +0.70% | −1.71% / −2.24% |
| C → D | +0.63% | −5.11% / −4.61% | +0.93% / +1.52% | +1.59% / +1.31% |

### 开启新算子时的相邻版本

| 相邻版本 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| A → B0 | +1.17% | **−21.21%** / **−14.03%** | +1.66% / +5.81% | +1.38% / +2.22% |
| B0 → B | +4.43% | **−32.17%** / **−31.42%** | +0.77% / +0.37% | +1.08% / +1.40% |
| B → C | +0.35% | −1.86% / +0.47% | −0.20% / −0.88% | +0.38% / −0.96% |
| C → D | −0.10% | +1.09% / +2.89% | +0.27% / −0.36% | −0.26% / −1.87% |

**V2.1 的收益最清楚。** 只切换算子时，V2.1 平均 TTFT 和 P99 分别下降 11.36%、15.26%，都是 4/5 同向。固定新算子，V2.1 相对 V2.0 的平均 TTFT 和 P99 降幅分别为 32.17%、31.42%。两项实验的基线不同，不能叠加。

**V2.0 触及回归线。** 同开新算子，A → B0 的五轮 ITL P99 分别从 16.02、15.66、15.68、16.09、15.32 ms 变成 15.15、16.58、16.80、16.77、16.21 ms。四轮上升，配对中位数 +5.81%。两侧各有 28,185 个间隔，各自最慢的 282 个间隔中均有 216 个是首个到第二个 token。这 282 个间隔的客户端均值从 18.93 变成 19.48 ms，同一批间隔在 D 侧的均值从 15.17 变成 16.26 ms。B0 中有 56 个间隔与历史 KV 写回重叠。即使时间重叠，也不能全算作搬运造成的延迟。

仅作敏感性检查，分别在每个种子内去掉每个请求的第一个间隔，重算 ITL P99，配对中位数变为 −1.05%。只看第一个间隔的 P99 为 +1.76%。把两个分布混合再取分位数，结果不等于分组 P99 的加权平均。正式报告仍使用全量 ITL。

**V2.3 没有稳定胜过 V2.2。** 开启新算子，D 对 C 的 TTFT 均值和 P99 分别上升 1.09% 和 2.89%。按[前缀分析](V2_PREFIX_LIFETIME.md)核对同会话的 6,215 页，确认命中 4,772 → 4,685。早失 489 → 460，排队丢失 505 → 603，连续未提升 449 → 467。保留原回访评分。

### 耗时去了哪里

| 版本 | 符合长度的批次 / 总批次 | 等 P 准入 | 准入至 P 末步 | P 末步至首 token | 客户端 TTFT |
|---|---:|---:|---:|---:|---:|
| A | 1410/1442 → 1400/1437 | 1066.05 → 979.56 | 590.22 → 559.27 | 254.15 → 227.25 | 1922.7 → 1778.39 |
| B0 | 1024/1072 → 1042/1082 | 880.54 → 830.48 | 402.54 → 382.22 | 208.22 → 181.67 | 1503.74 → 1407.22 |
| B | 1024/1075 → 978/1033 | 588.59 → 506.34 | 324.19 → 288.89 | 234.44 → 239.62 | 1160.64 → 1048.95 |
| C | 989/1044 → 960/1017 | 567.84 → 505.43 | 314.85 → 288.13 | 246.11 → 219.3 | 1142.24 → 1026.31 |
| D | 1002/1048 → 984/1033 | 516.62 → 508.74 | 320.29 → 287.67 | 228.73 → 239.29 | 1078.9 → 1048.98 |

三个服务端区间互不重叠。P 末步指该请求最后一次 Prefill 前向返回后的记录点。准入至末步包含等待拼批、背压、与授权重叠的时间，不能当作纯 GPU 时间。客户端 TTFT 还包含入口和流式交付开销。表内按本版本本侧全部 425 条请求算术平均，单位 ms。批次按相同的 `start_s` 合并，最长新增查询至少 256 才满足长度条件。

V2.1 从准入到 P 末步缩短了约 35 ms，等待准入缩短了约 82 ms，即使 P 末步到首 token 多了约 5 ms，整体仍改善。V2.3 也在 P 内缩短了约 33 ms，等待准入仅少约 8 ms，后段还多了约 11 ms。同一算子在不同版本里受益程度不同。

## V2.2 扩页专项

主压力和独立回访均未出现有效抢占，无法用这两组 B → C 的差异证明抢占机制收益。按[冻结分组](../scripts/v2_growth.py)另测两个共享、三个独立前缀小组。采用原先的抵达间隔和 D 端页数，取消保底和预留。沿用首轮主组的紧排输入布局，B、C 均用宽分块，未更改抢占成本和恢复策略。每种子先按分组汇总请求和 token 间隔，再计算分位数，吞吐分母为总用时。

| V2.1 → V2.2 | 吞吐 | TTFT 均值 / P99 | ITL 均值 / P99 | TPOT 均值 / P99 |
|---|---:|---:|---:|---:|
| 全部 | +2.29% | +0.01% / −0.66% | +0.93% / +0.83% | −0.04% / **−8.40%** |
| 共享前缀 | +0.07% | −0.46% / −0.76% | −0.09% / −1.58% | −0.09% / −0.25% |
| 独立前缀 | +3.40% | −0.10% / −0.67% | +1.29% / +0.73% | −0.02% / **−8.76%** |

50 轮、130 条请求、83,370 个输出 token 通过审计。两版各发生 25 次抢占，累计停顿 66.45 → 65.88 秒。抢占写回 605 → 224 页，减少 62.98%。共享前缀两侧均为 105 页，独立前缀 500 → 119 页。TPOT P99 五轮全部下降，降幅为 3.27%～12.09%。无重复抢占、恢复后零进展或进入保护，不能宣称验证了保护机制或共享子树收益。与[上次扩页专项](V2_RMS.md#v22-扩页专项)的 TPOT P99 降幅 8.96% 方向一致。

65 对中 64 对贪心输出完全相同。唯一分叉是 `disjoint2` 种子 0 的 `b75017…-0`，发生在抢占前的首个 token。2,853 个输入 token 在 B 分成 1,024、1,024、512、293，C 分成 1,024、1,024、805。按两侧真实批次各复算一次，再切换内核复算。B 均产生 ID 220，C 均产生 ID 62。每个形状内的 KV、logits 摘要和 token 均相同。两个最高分的间距仅 0.03125。批次差异足以重现这次分叉。

## 输出一致性与复核边界

四组共 200 轮、10,080 条请求、832,370 个输出 token。服务完成率与每个 token 的内容一致性分开检查。前三组在各版本内比较开关，扩页组比较 B 和 C。

| 实验 | 请求对 | 贪心输出有分叉 | 复查形状 | 最初用 P 页代替 D 历史的形状 | 首次未重现 |
|---|---:|---:|---:|---:|---:|
| 首轮主组 | 1,425 | 11 | 22 | 3 | 0 |
| 修正后主组 | 1,425 | 16 | 32 | 0 | 0 |
| 独立回访 | 2,125 | 44 | 88 | 21 | 3 |
| 扩页专项 | 65 | 1 | 2 | 0 | 0 |
| 总计 | 5,040 | 72 | 144 | 24 | 3 |

**分叉排查。** 对每一对有分叉的请求，分别固定两边实际的 Prefill 分块、前缀来源和解码批次形状，重放到首个不同的 token。每个形状再各跑一次原算子和新算子。相同形状下没有发现 P 的 KV 摘要、解码后的 KV 摘要（如有）、logits 摘要或贪心 token 不一致。服务中请求到达、拼批、命中的前缀来源可以不同，5,040 对的完整输出中只有 4,968 对相同。

**为何有三个片段要重新构造。** P 和 D 可能分别保留了不同请求算出的相同前缀。两端的 token 一致，但产生 KV 时的浮点运算形状可能不同。通用重放工具对无法追溯的 D 历史会先用 P 页做替代并标记。以下按原始日志中的页键、物理页版本、分配、释放、回迁和最终有效引用核对了两个来源。请求 ID 只列前六位和轮次，页和来源下标从 0 开始。

- `A` 和 `B0` 的种子 3，`8e4adb-0/on`。P 的六页来自 `[0,0,0,0,1,2]`，对应的源请求依次为 `75261a-0`、`795cee-0`、`572b76-0`。D 的六页由 `572b76-0` 交接，前两页又来自 `75261a-0`。因此 D 实际为 `[0,0,2,2,2,2]`。预留重试已释放的临时引用不计入最终来源。
- `C` 的种子 2，`4f8517-1/off`。两侧均按 `75261a-0`、`572b76-0`、`4f8517-0`、`795cee-0`、`4f8517-1` 重建。P 八页来自 `[0,0,0,0,1,1,2,2]`，D 六页来自 `[0,0,0,0,3,1]`。D 第五页的来源在原 P 重放图中缺失，需补入独立请求。

保留原始导出，并另建复核计划。以上三对共六个片段重新执行后都重现了当时的输出，累计 144 个形状均能重现到首次分叉。测试检查的是重建结果，服务日志没有保存当时全部 D 驻留页的原始字节，不能据此宣称每一次传输都经过逐字节校验。

[重放工具修复](https://github.com/Kuron1ko/tinyserve/commit/4e8b5f9fa9e41fd6308a312297600bbe1a38516a)还处理了重叠解码队列排空的情况。例如 B0 种子 0 的 `de63af-2` 从批次 438 切换到 439 时，前一批已经释放。此时从主机提交重算的上一个 token，避免误用已失效的 GPU 前驱。修复只影响离线核对。开发机共 536 项测试，其中跳过 4 项，远端运行 39 项专项测试，均无失败。

## 复算

使用[基础实验](V2_RMS.md#复算)中的模型、冻结输入和 `revisit_holdout.roots`，在项目根目录激活虚拟环境。每次服务复跑使用新目录。首次主组、独立回访和扩页专项的服务源码为 [a1dec91](https://github.com/Kuron1ko/tinyserve/commit/a1dec91fcdbb35102893ed6912cc6a1f10b1da91)，修正后主组为 [151ca7b](https://github.com/Kuron1ko/tinyserve/commit/151ca7bec3eb98de94b7e9c8db64ee1e3c86b266)。下方分两段启动，复现首次布局时在旧服务源码下先运行第一段，离线分析和修正布局复验使用当前源码。单层基准依赖仓库的 `tests/test_paged_attention.py`。

```bash
set -eu
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
python scripts/v2_plans.py --optimization
python scripts/v2_growth.py
o=artifacts/opt/out
mkdir -p "$o"
python scripts/bench_v2_prefill_tiles.py --repeats 40 --output "$o/tile-bench.json"
python -B -m unittest tests.test_v2_prefill_tiles tests.test_v2_tiles_config tests.test_v2_rope_rows

run_tiles() {
    local cards=$1 suffix=$2 group arm tag
    for group in tiles tilesReturn; do
        for arm in "$3" "$4"; do
            tag="$group$arm$suffix"
            python scripts/v2_series.py --devices "$cards" \
                --config "artifacts/plans/$tag.json" --root "$o/$tag"
            python scripts/audit_v2_runs.py "$o/$tag"
        done
    done
}
run_tiles 0,1 01 Off On & left=$!
run_tiles 2,3 23 On Off & right=$!
wait "$left"
wait "$right"
python scripts/v2_series.py --devices 0,1 --config artifacts/plans/tilesGrowth01.json --root "$o/tilesGrowth01" & left=$!
python scripts/v2_series.py --devices 2,3 --config artifacts/plans/tilesGrowth23.json --root "$o/tilesGrowth23" & right=$!
wait "$left"
wait "$right"
for pair in 01 23; do python scripts/audit_v2_runs.py "$o/tilesGrowth$pair"; done
python scripts/compare_v2_growth.py "$o"/tilesGrowth{01,23} --output "$o/tiles-growth.json"
```

在当前源码下复验输入对齐。每次启动的 `TRITON_CACHE_DIR` 都是新目录，防止已经编译好的其他变体掩盖预热遗漏。开关配置复用原先的 `tiles` 文件，输出目录前缀为 `aligned`。

```bash
set -eu
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
o=artifacts/opt/out
mkdir -p "$o"
python scripts/v2_plans.py --optimization
run_aligned() {
    local cards=$1 suffix=$2 arm tag
    CUDA_VISIBLE_DEVICES="${cards%,*}" python scripts/check_v2_prefill_alignment.py \
        --output "$o/aligned-probe$suffix.json"
    for arm in "$3" "$4"; do
        tag="aligned$arm$suffix"
        mkdir "$o/triton-$tag"
        TRITON_CACHE_DIR="$PWD/$o/triton-$tag" python scripts/v2_series.py --devices "$cards" \
            --config "artifacts/plans/tiles$arm$suffix.json" --root "$o/$tag"
        python scripts/audit_v2_runs.py "$o/$tag"
    done
}
run_aligned 0,1 01 Off On & left=$!
run_aligned 2,3 23 On Off & right=$!
wait "$left"
wait "$right"
```

对两种负载和修正后的主组分别复算。若只有当前源码的主组，循环只保留 `aligned`。相邻版本的表来自 `*-report.json` 中的 `gpu.pairs`，同版本开关表来自 `*-paired.json` 中的 `versions`。两个报告都有每轮的绝对值，便于复查中位数和同向次数。

```bash
set -eu
o=artifacts/opt/out
for group in tiles tilesReturn aligned; do
    for arm in Off On; do
        tag="$group$arm"
        roots=("$o/${tag}01" "$o/${tag}23")
        python scripts/compare_v2_latency.py "${roots[@]}" --merge-seeds --suites gpu \
            --versions A B0 B C D --output "$o/$tag-report.json"
        python scripts/analyze_v2_backpressure.py "${roots[@]}" --requests \
            --versions A B0 B C D --output "$o/$tag-pressure.json"
        python scripts/analyze_v2_prefix_lifetime.py "${roots[@]}" --output "$o/$tag.lifetime.json"
    done
    pairs=("$o/${group}Off01" "$o/${group}On01" --also-pair "$o/${group}Off23" "$o/${group}On23")
    python scripts/compare_v2_trials.py "${pairs[@]}" --suite gpu --versions A B0 B C D \
        --allow-setting prefill_tiles --output "$o/$group-paired.json"
    python scripts/prepare_v2_rope_rows.py --prefill-tiles "${pairs[@]}" --versions A B0 B C D \
        --export-plan "$o/$group-shapes.json" --export-expected "$o/$group-expected.json"
    if python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1])))' "$o/$group-shapes.json"; then
        CUDA_VISIBLE_DEVICES=0 python scripts/prepare_v2_rope_rows.py --prefill-tiles \
            --plan "$o/$group-shapes.json" --output "$o/$group-replay.json"
        python scripts/prepare_v2_rope_rows.py --prefill-tiles \
            --report "$o/$group-replay.json" --expected "$o/$group-expected.json"
    fi
done
```

核对 `operator_mismatches` 和 `unreproduced`。前者比较同一个形状下只改变内核的结果。后者比较重建输出与当时服务记录。二者应分别报告，重建不能代替原始传输和驻留字节校验。

### 复核独立回访的三个片段

下面的索引只适用于本次已核实物理页来源的三个片段。若新跑的日志有其他未复现项，应从当次的最终引用重新追溯。先复制计划而不修改原始导出，预期 token 始终从原日志读取。

```bash
python - "$o" <<'PY'
import json, sys
from pathlib import Path
from scripts.check_v2_trace_rows import trace, export_plan
root = Path(sys.argv[1])
shapes = json.loads((root / "tilesReturn-shapes.json").read_bytes())
expected = json.loads((root / "tilesReturn-expected.json").read_bytes())
subset = {}
for arm in ("off", "on"):
    for v in ("A", "B0"):
        name = f"prefill_tiles/{v}/s3/8e4adb-0/{arm}"
        case = shapes[name]
        assert case["turns"][-1]["source_turns"] == [0,0,0,0,1,2]
        if arm == "on":
            case["decode_sources"] = [[2,2],[3,2],[4,2]]
        subset[name] = case
    name = f"prefill_tiles/C/s2/4f8517-1/{arm}"
    case = shapes[name]
    folder = root / f"tilesReturn{arm.title()}23/gpu/s2/C/attempt_001"
    extra = trace(folder, "795cee", 0, 0, shared_source=True, substitute_prefix=True)["turns"]
    assert len(extra) == 2 and len(case["turns"]) == 4
    assert extra[0]["digest"] == case["turns"][0]["digest"]
    assert extra[1]["source_turns"] == [0,0,0,0]
    case["turns"].insert(3, extra[1])
    case["turns"][-1]["source_turns"] = [0,0,0,0,1,1,2,2]
    case["decode_sources"] = list(enumerate([0,0,0,0,3,1]))
    subset[name] = case
export_plan(root / "verified-shapes.json", subset)
(root / "verified-expected.json").write_text(json.dumps({k: expected[k] for k in subset}))
PY
CUDA_VISIBLE_DEVICES=0 python scripts/prepare_v2_rope_rows.py --prefill-tiles \
    --plan "$o/verified-shapes.json" --output "$o/verified-replay.json"
python scripts/prepare_v2_rope_rows.py --prefill-tiles \
    --report "$o/verified-replay.json" --expected "$o/verified-expected.json"
```

### 复算修正后主组的尾部间隔

```bash
for arm in Off On; do
    python scripts/analyze_v2_intervals.py "$o/aligned${arm}01" "$o/aligned${arm}23" \
        --versions A B0 C D --suites gpu --output "$o/aligned$arm-itl.json" \
        --intervals "$o/aligned$arm-itl.jsonl"
done
python - "$o" <<'PY'
import json, statistics, sys
from pathlib import Path
data = {}
for arm in ("Off", "On"):
    with (Path(sys.argv[1]) / f"aligned{arm}-itl.jsonl").open() as f:
        data[arm] = list(map(json.loads, f))
def p99(rows):
    return statistics.quantiles([r["client_ms"] for r in rows], n=100, method="inclusive")[-1]
for x,y in ((("On","A"),("On","B0")), (("Off","D"),("On","D"))):
    changes = [[],[],[]]
    for seed in range(5):
        a,b = [[r for r in data[arm] if r["seed"] == seed and r["version"] == v] for arm,v in (x,y)]
        cutoff = p99(a)
        for rows in (a,b):
            print(seed, round(p99(rows),3), [sum(r["first_to_second"] == first and
                  r["client_ms"] > cutoff for r in rows) for first in (True,False)])
        for c,first in zip(changes, (None, True, False)):
            def q(rows):
                return p99([r for r in rows if first is None or r["first_to_second"] == first])
            c.append(100*(q(b)/q(a)-1))
    print(x, y, "all, first, later", [round(statistics.median(c),2) for c in changes])
PY
```

### 检查独立回访首到次 token 的影响

```bash
python scripts/analyze_v2_intervals.py "$o"/tilesReturnOn{01,23} --versions A B0 \
    --suites gpu --output "$o/itl.json" --intervals "$o/itl.jsonl"
python - "$o/itl.jsonl" <<'PY'
import json, statistics, sys
with open(sys.argv[1]) as f:
    data = list(map(json.loads, f))
for subset in ("all", "after_second", "first_only"):
    changes = []
    for seed in range(5):
        def p99(v):
            gaps = [x["client_ms"] for x in data if x["seed"] == seed and x["version"] == v
                    and (subset == "all" or x["first_to_second"] == (subset == "first_only"))]
            return statistics.quantiles(gaps, n=100, method="inclusive")[-1]
        changes.append(100 * (p99("B0") / p99("A") - 1))
    print(subset, statistics.median(changes))
PY
```

### 核对扩页专项的首处分叉

以下复算只适用于出现相同请求和分叉位置的日志。用 B、C 各自记录的原始预填充批次，在固定形状下分别执行两种内核。

```bash
CUDA_VISIBLE_DEVICES=0 python - "$o/tilesGrowth01" <<'PY'
from pathlib import Path
import sys, json, torch
from scripts import check_v2_trace_rows as rows
from scripts.check_v2_rope import select
from serve import Config, ModelRunner

root = Path(sys.argv[1]) / "disjoint2/s0"
cases = {v: rows.trace(root/v/"attempt_001", "b75017", 0, 0, shared_source=True) for v in ("B","C")}
inputs = rows.prompts(Path("artifacts/frozen/evaluation.jsonl"), cases)
torch.set_num_threads(1)
with torch.inference_mode():
    runner = ModelRunner(Config(model="models/Qwen2.5-1.5B", attention_backend="triton_split_decode",
                          block_size=256, max_model_len=16384, max_num_seqs=16,
                          max_num_batched_tokens=1024, gpu_memory_utilization=.8))
    runner.allocate_kv_cache()
    select(runner, True, {}, rms=True)
    for v, case in cases.items():
        rows.validate(case,inputs)
        a, b = [rows.replay(runner,inputs,case,"prefill",prefill_tiles=f) for f in (False,True)]
        print(v,json.dumps([case["expected"], a["tokens"], b["tokens"], b["top2"], a==b]))
        assert a == b and b["tokens"] == case["expected"]
PY
```
