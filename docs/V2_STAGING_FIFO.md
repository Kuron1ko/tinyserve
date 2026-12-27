# CPU 暂存 FIFO 的离线分析

**建议保留 FIFO。** 在两次固定到达实验的 60 轮里，索引 34 阻塞索引 52 共出现 30 次。单纯允许下一条拿走现成的空闲页，无法解决这 30 次阻塞。要提前执行 52，还要为它启动回收并等待写回。提前解码有机会让 34 也更早恢复，同时会与已有的 Decode 请求争用计算资源。

本次只读[暂存复用实验](V2_STAGED_PREFIX.md)的归档。没有更改调度器、重启服务或生成新跑分。编号是 `results.jsonl` 的零基 `index`，在 D 上的到达顺序由 KV 交接完成时刻决定。文中的“提升”指从 CPU 暂存队列获得 GPU 页，随后才开始上传和解码。

## 为什么 30 个可用页还不够

[D 调度器](../pd/v2_workers.py)的 `promote` 先检查 `available > need + efloor_blocks`，再调用 [RadixKV.ensure](../pd/v2_cache.py) 取得实际物理页。这里每个 GPU 页 256 token、7 MiB，D 共 96 页，预留下限为 2 页。暂存复用免去传输的前缀仍需要 GPU 页。需要新分配的页数为 `reserve_decision.x - restored_pages`，已扣除 GPU 上锁定的前缀。

在 V2.1 开启复用第一轮，34 输入 9,677、输出 180 个 token，需要再申请 39 页。52 输入 6,706、输出 55 个 token，已锁定 1 页，还要 27 页。两条都已经完整进入 CPU 暂存队列。16 完成后的第一个稳定监控点上，40、28、52 分别持有 54、11、1 页，共有 30 页无请求引用。

| 检查 | 34 先排队 | 52 紧随其后 |
|---|---:|---:|
| 容量门槛 | 30 > 41 不成立 | 30 > 29 成立 |
| 物理空闲 | 20 页 | 20 页 |
| 另有 10 页空闲历史，其中有 CPU 备份且可直接回收 | 0 页 | 0 页 |
| 物理空闲与直接回收后仍缺 | 19 页 | 7 页 |

这时 8 个同时存在于 L1、L2 的页都被引用，40 持有 7 页，52 持有 1 页。30 次阻塞中首次满足 52 容量条件的稳定快照，物理空闲和可直接回收分别为 20+0（17 次）、18+2（3 次）、12+8（10 次）。上下界一致，均缺 7 页，相当于 49 MiB。这里只计算当时的最低缺口。水位驱逐、异步写回、其他请求释放和 CPU 空间都会影响最终回收量。

## 一页如何决定两个请求的等待时间

当 52 在后面等待时，它持有的一页不能归还。等 28 完成后，30 轮都只有 41 页无引用，仍达不到 34 严格大于 41 的门槛。等 40 完成后 34 才能拿到页。从 28 完成到 34 获得页的中位间隔为 621.39 ms。

另有 17 轮 52 自然先进入暂存队列，两个请求的需页数和已持有页数与阻塞组相同。16 结束至 52 获得页的中位间隔为 27.67 ms，区间内每轮 D 都有 15 页历史写回完成，包含水位驱逐等后台活动。52 全部赶在 28 之前结束，中位提前 43.13 ms。此时 28 完成后有 42 页无引用，34 再等 14.35 ms 即可获得页。其余 13 轮页面需求不同或没有同时排队，未用于这两组比较。

| 版本 | 复用关，阻塞次数 | 复用开，阻塞次数 | 同页需求且 52 自然在前，关 / 开 |
|---|---:|---:|---:|
| V2.1 | 4/10 | 10/10 | 5 / 0 |
| V2.2 | 3/10 | 9/10 | 0 / 0 |
| V2.3 | 2/10 | 2/10 | 7 / 5 |

### 要多快才可能让 34 提前

从首次容量允许的稳定快照到 34 原本获得页的时刻，减去 52 同轮从获得页到结束的实测时长，30 次的余量中位数为 530.93 ms。它只回答能否在原排队窗口内放下 52，不能当成 TTFT 节省时间。

为了在 28 完成时就够 34 使用，需更早释放那一页。用原阻塞轮次估算，留给回收和启动的时间等于 `28 完成时刻 − 16 完成时刻 − 52 从获得页到完成的时长`，最小 23.18 ms、中位 37.68 ms、最大 60.50 ms。把 17 个自然样本中的启动间隔代入，保持其他请求时间和 52 的执行时长不变，得到以下敏感性分析。

| 假设从 16 完成到 52 获得页 | 52 来得及在 28 完成前释放的轮数 |
|---|---:|
| 19.66 ms，观测最小值 | 30/30 |
| 27.67 ms，观测中位数 | 26/30 |
| 45.47 ms，观测最大值 | 4/30 |

这是条件估算。提前执行 52 会改变批大小，28 和 40 的完成时刻也会变化。即使 52 晚于 28 几毫秒结束，仍可能在 40 之前让出空间。

## 同卡配对中的代价

只保留同版本、同轮次、同一物理卡对、相同固定到达计划，且 34、52 需页和已持有页数相同、两侧队列顺序恰好相反的样本。共 8 对，V2.1 第 1、5、6、8、9 轮和 V2.3 第 1、8、10 轮。16、28、40 的页需求和预留也相同。表内为各侧八轮算术平均。

| 指标 | 34 在前 | 52 在前 | 差异 |
|---|---:|---:|---:|
| 52 TTFT | 2,064.56 ms | 943.74 ms | −1,120.82 ms |
| 34 TTFT | 2,046.32 ms | 1,462.25 ms | −584.07 ms |
| 整轮 57 条平均 TTFT | 609.88 ms | 551.49 ms | −58.40 ms |
| 40 TPOT | 7.175 ms | 7.523 ms | +4.85% |
| 28 TPOT | 7.394 ms | 7.534 ms | +1.89% |

两条等待请求均在 8/8 对里更快，另两条正在解码的请求均在 8/8 对里变慢。40 和 28 在回放中的完成时刻分别平均推迟 104.21 和 19.37 ms。两条等待请求直接贡献整轮平均值约 −29.91 ms，其他 55 条请求的平均值也少了 29.52 ms。8 对中有 7 对的 52 先到组同时关闭了暂存复用，另 1 对方向相反。选择了顺序翻转的样本，不能据此宣称有限越过会让全局 TTFT 降低 9.58%。

## 扩展到其他请求

[分析脚本](../scripts/analyze_v2_staging_fifo.py) 在 60 轮里跟踪 1,367 次暂存，重建每次入队、实际提升、完成、引用变化和目录版本。只考察容量条件挡住队首、紧邻下一条通过容量条件的时刻。若队首已通过容量条件但仍在等待现有写回，该情况不在此次统计范围。

- **稳定快照**　核对 D 的 5,398 条监控记录，检查等待数、引用数、空闲历史页和可用量。排除存在缓存 I/O、待完成搬运或驱逐的快照。每轮每个队首最多记一次，优先保留首次可直接执行的记录。共 36 次候选，30 次缺页，6 次有足够物理空闲页。
- **Decode 批次边界**　另按每个 `decode_batch` 检查。根据已完成的 `cache_move` 和耗时反推搬运区间，两端各加 0.25 ms 保护，仍可能有边界误差。共 38 次候选，30 次是 34 → 52，均未找到无需写回即可调度的快照。其余 8 次当场空闲页足够，分别为 37 → 32 六次、31 → 46 两次。保持后继实测时长不变，仅前者中的 4 次能赶在原队首获得页前结束，余量为 2.75～43.25 ms。两个采样口径有重叠，不能相加。
- **直接回收的边界**　用目录版本区分同一哈希键的不同副本，借助同一存活期内的搬运或驱逐记录确认物理页。只允许已有 L2 副本、无活跃引用的 L1 叶子，逐层解开父节点。无法还原页号时，下界排除、上界假定无引用并受空闲历史页总数限制。不把 CPU 满时丢弃可重算页的兜底路径算作无代价回收。没有采到机会也不能证明期间完全没有机会。

**决策**　现成空闲页可直接利用的机会少。34 → 52 需要重排回收和解码，且对写回耗时敏感。先不引入有限越过。若后续单独验证，应固定暂存复用开关，同时检查队首及后继 TTFT、原有活跃请求 TPOT、整轮 ITL P99 和写回字节数。

## 复算

复用[同版对照](V2_STAGED_PREFIX.md#配对回放和输出复验)已核验的目录和闭环来源。以下命令不加载模型，不访问服务。示例针对这张固定计划的请求编号，换数据后需重新选择请求。

```bash
for run in "$dt" "$stage"
do
    python scripts/analyze_v2_staging_fifo.py "$run"/fixedAll{01,23} \
        --source "$source_run" --output "$run/fifo.json"
done
python - "$dt/fifo.json" "$stage/fifo.json" <<'PY'
import json, sys
from statistics import median, mean

off, on = [json.load(open(p, encoding="utf8")) for p in sys.argv[1:]]
assert off["plan_sha256"] == on["plan_sha256"]
blocked, natural = {}, {}
for arm in (off, on):
    for version, trials in arm["runs"].items():
        for label, trial in trials.items():
            queue = {r["index"]: r for r in trial["requests"]}
            if not {34, 52} <= queue.keys():
                continue
            a, b = queue[34], queue[52]
            if (a["need_pages"], b["need_pages"], a["held_pages"], b["held_pages"]) != (39, 27, 0, 1):
                continue
            if max(a["enqueued"], b["enqueued"]) >= min(a["promoted"], b["promoted"]):
                continue
            key = version, label, trial["devices"]
            release = {r["index"]: r for r in trial["releases"]}
            t = release[16]["time"]
            row = dict(client=trial["client"], pages=release[28]["unreferenced"])
            if b["enqueued"] < a["enqueued"]:
                row.update(delay=1000*(b["promoted"]-t), margin=1000*(release[28]["time"]-b["done"]),
                           writes=b["history_writes"]-release[16]["history_writes"])
                natural.setdefault(key, []).append(row)
            else:
                obs = next(o for o in trial["candidates"] if (o["head"], o["follower"]) == (34, 52))
                row.update(slack=obs["slack_ms"], shortage=obs["shortage_pages"],
                           budget=1000*(release[28]["time"]-t-(b["done"]-b["promoted"])))
                blocked.setdefault(key, []).append(row)

def values(group, field):
    return [r[field] for rows in group.values() for r in rows]

for group, fields in [(blocked, ["pages","shortage","slack","budget"]),
                      (natural, ["pages","delay","margin","writes"])]:
    for field in fields:
        x = values(group, field)
        if x:
            print(field, len(x), min(x), median(x), max(x))
delay = values(natural, "delay")
if delay:
    for t in (min(delay), median(delay), max(delay)):
        print(t, sum(b >= t for b in values(blocked, "budget")))

flips = sorted(blocked.keys() & natural.keys())
print(flips)
for metric, index in [("ttft_ms",52), ("ttft_ms",34), ("tpot_ms",40), ("tpot_ms",28),
                      ("completion_ms",40), ("completion_ms",28), ("ttft_ms",None)]:
    for group in (blocked, natural):
        x = [group[k][0]["client"] for k in flips]
        if x:
            print(metric, index, mean(r[str(index)][metric] if index is not None else
                                      mean(y[metric] for y in r.values()) for r in x))
PY
```
