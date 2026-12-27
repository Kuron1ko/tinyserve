# CPU 暂存 FIFO 的离线分析

**建议保留 FIFO。** 在两次固定到达实验的 60 轮里，索引 34 阻塞索引 52 共出现 30 次。单纯允许下一条拿走现成的空闲页，无法解决这 30 次阻塞。要提前执行 52，还要为它启动回收并等待写回。提前解码有机会让 34 也更早恢复，同时会与已有的 Decode 请求争用计算资源。

首批离线研究只读[暂存复用实验](V2_STAGED_PREFIX.md)的归档。没有更改调度器、重启服务或生成新跑分。编号是 `results.jsonl` 的零基 `index`，在 D 上的到达顺序由 KV 交接完成时刻决定。文中的“提升”指从 CPU 暂存队列获得 GPU 页，随后才开始上传和解码。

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

## 用三批新回放复核

[合并投影和历史回迁实验](V2_FIXED_KERNELS.md)仍按 FIFO 调度，三批都关闭暂存前缀复用。针对每批 V2.1、V2.2、V2.3 十轮，沿用前文两种采样方式，检查后继通过容量门槛时可立即回收的页。这里单列实际缺页数，不要求 34 和 52 的申请量与最初 30 次完全相同。

| D 端实现 | 34 阻塞 52，V2.1 / V2.2 / V2.3 | 无需写回即可提前提升 52 | 最低缺口及次数 |
|---|---:|---:|---|
| 合并 QKV，逐页搬运 | 7 / 10 / 3 | 0/20 | 4 页 × 2，6 页 × 2，7 页 × 16 |
| 再合并搬运任务 | 8 / 8 / 5 | 0/21 | 5 页 × 1，6 页 × 4，7 页 × 16 |
| 再合并四页写入 | 4 / 5 / 1 | 0/10 | 6 页 × 1，7 页 × 3，8 页 × 6 |

- 两个采样口径对这 51 次得出相同结论。加上最初 30 次，共 81 次，后继至少还缺 4～8 页，即 28～56 MiB。以上是观测到的稳定时刻，不能排除采样之间的短窗口。其他请求中只有 37 → 32 出现 3 次现成空闲页足够的机会，按监控快照均无法在原队首启动前完成，改用批次边界估算时其中一次来得及。
- 以上各组用同一张到达表，不代表 81 个不同会话。回放中自然发生顺序变化，未实际运行越过策略。单独解除 FIFO 没有得到足够证据支持。

### 缩短一条请求的等待，会把成本移到哪里

表中为同卡 V2.3 减去 V2.2 的十轮**算术平均差值**，单位 ms。负数表示等待缩短。这里看完整平均值的贡献，和[版本对照](V2_FIXED_KERNELS.md)里的配对变化率中位数分别统计。D 等待预留从 `wait_reserve` 到 `reserved`，可能和 P 计算重叠。暂存等待从 `wait_promote` 到拿到 GPU 页。最后一列取其他请求暂存等待区间的并集，再和本请求等待预留区间求交，计算交集时长的版本差。该列已经包含在等待预留中。

| 实现 | 索引 | TTFT | D 等待预留 | D 暂存等待 | 等预留期间与其他暂存等待重叠 |
|---|---:|---:|---:|---:|---:|
| 逐页 | 34 | −383.38 | −39.71 | −409.87 | −40.59 |
| 逐页 | 52 | −396.08 | +408.52 | −759.73 | +363.34 |
| 逐页 | 49 | +173.18 | +241.80 | −0.44 | +185.02 |
| 四页任务 | 34 | −112.75 | −18.83 | −120.85 | −19.26 |
| 四页任务 | 52 | −129.78 | +263.75 | −345.72 | +230.02 |
| 四页任务 | 49 | +233.22 | +266.94 | 0.00 | +242.63 |
| 四页合并写入 | 34 | −5.61 | +43.17 | −1.10 | +40.29 |
| 四页合并写入 | 52 | +201.31 | +847.60 | −469.14 | +758.15 |
| 四页合并写入 | 49 | +66.86 | +37.40 | +0.17 | +51.25 |

逐页、四页任务两批中，34 和 52 合计对每轮 57 条请求的平均 TTFT 分别贡献 −13.67 和 −4.25 ms，占净降幅约 82% 和 90%。第三批里，52 的暂存等待仍减少 469 ms，但等预留多了 848 ms，整条请求反而慢了 201 ms。只看它在暂存队列里的停留时间会误判。

[D 端准入](../pd/v2_workers.py)优先处理已有的待提升请求。队首无法提升时，当次准入会在处理新的预留申请前返回。索引 49 的额外预留等待有相当一部分与其他请求排队重叠。这里没有记录每次返回的具体原因，也没有固定同时活跃的请求，不能把全部差异归为前缀评分或队首阻塞。

复算三批先按[三组固定到达复现流程](V2_FIXED_KERNELS.md#复算与再现)得到 `qkv`、`tasks`、`scatter` 下的 `versions.json` 和 `fifo.json`。沿用原运行目录，队首缺口使用该页提供的统计命令，等待阶段另用下列脚本。

```bash
python - "$qkv/versions.json" "$tasks/versions.json" "$scatter/versions.json" <<'PY'
import sys
from pathlib import Path
from statistics import mean
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_prefetch import analyze
from scripts.run_v2_matrix import read

for report in map(Path, sys.argv[1:]):
    rounds = read(report)['rounds']
    print(report)
    def phases(v, k):
        p = Path(rounds[k]['root']) / k / "s0" / v / "attempt_001"
        r = {x['request_id']: x for x in read_rows(p/'results.jsonl')}
        by_client = {x['client_id']: x['index'] for x in r.values()}
        events = iter(read_rows(p/'events.jsonl'))
        assert next(events)['kind'] == 'config'
        events = list(events)
        rows = analyze(events, r)['requests']
        state, end = {}, {}
        for e in events:
            if e.get('role') != 'D':
                continue
            if e['kind'] == 'state':
                state.setdefault(e['rid'], {})[e['state']] = e['time']
            if e['kind'] == 'occupancy' and e['reason'] == 'promotion':
                end[e['rid']] = e['time']
        at = {x['client_id']:x['phases_ms'] for x in rows}
        for rid, rec in r.items():
            t = state[rid]
            # Integrate exactly once while the other staged queue is nonempty.
            a,b = t['wait_reserve'],t['reserved']
            left = a
            overlap = 0
            for x,y in sorted((state[j]['wait_promote'],end[j]) for j in end if j!=rid):
                overlap += max(0,min(y,b)-max(left,x))
                left = max(left,y)
            at[rec['client_id']]['queue'] = 1000*overlap
        return {by_client[x['client_id']]: x for x in rows}
    pairs = [(phases('C', k), phases('D', k)) for k in rounds]
    for n in (34,52,49):
        changes = [d[n]['ttft_ms']-c[n]['ttft_ms'] for c,d in pairs]
        print(n, round(mean(changes),2), sum(x<0 for x in changes),
              *[round(mean(d[n]['phases_ms'][f]-c[n]['phases_ms'][f] for c,d in pairs),2)
                for f in ['reserve_wait','promotion_wait','queue']])
PY
```

## 独立回访和预留等待

[后续离线分析](V2_RESERVE_GATES.md)在另一组 17 个完整会话上复核。监控显示 51 次后继可立即拿到空闲页。其中 4 次按原驻留时长来得及提前结束，9 次在原队首获得页时容量不足，另 38 次即使把直接可回收的备份页计入仍缺 2～19 页。两种采样均支持提前结束的 4 次全部是 63 → 44。保留 FIFO，同时把等待预留和等待从 CPU 提升分开观察。

## 首批复算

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
