"""Advisory replica directory for the global 1P1D scheduler.

Worker notifications are FIFO per role. Never use a directory bit as a lease.
"""
from threading import Lock


class Directory:
    def __init__(self):
        self.buckets = {}
        self.lock = Lock()
        self.counts = [0] * 4
        self.entries = 0
        self.latest = {"P": -1, "D": -1}

    def update(self, event):
        key, parent = event["key"], event["parent"]
        index = 2 * int(event["role"] == "D") + int(event["level"]) - 1
        bit = 1 << index
        # Keep the complete digest and parent in each hash chain.
        with self.lock:
            if event["version"] <= self.latest[event["role"]]:
                return
            self.latest[event["role"]] = event["version"]
            chain = self.buckets.setdefault(key[:4], {})
            identity = key, parent
            bits, versions = chain.get(identity, (0, [None] * 4))
            if event["present"]:
                versions[index] = event["version"]
                if not bits:
                    self.entries += 1
                if not bits & bit:
                    self.counts[index] += 1
                chain[identity] = (bits | bit, versions)
            elif bits & bit:
                self.counts[index] -= 1
                if bits == bit:
                    del chain[identity]
                    self.entries -= 1
                else:
                    chain[identity] = (bits & ~bit, versions)
            if not chain:
                del self.buckets[key[:4]]

    def replicas(self, key, parent):
        with self.lock:
            return self.buckets.get(key[:4], {}).get((key, parent), (0,))[0]

    def stats(self):
        with self.lock:
            return dict(entries=self.entries, **dict(zip(("P_gpu", "P_cpu", "D_gpu", "D_cpu"), self.counts)))


def trim_ungranted(job, matched, block_size):
    """A grant may cross several chunks the P scheduler has already finished."""
    if (job["reservation"] or job["pending_sends"] or matched % block_size
            or not 0 <= matched <= job["req"].prompt_len):
        raise ValueError("Invalid or repeated KV grant")
    keep = []
    for task in job["ready_chunks"]:
        meta = task["meta"]
        end = meta["start"] + meta["valid_tokens"]
        if end <= matched:
            continue
        start = max(meta["start"], matched)
        task["page_ids"] = task["page_ids"][(start - meta["start"]) // block_size:]
        meta.update(seq=len(keep), start=start, valid_tokens=end - start)
        keep.append(task)
    job["ready_chunks"].clear()
    job["ready_chunks"].extend(keep)
    job.update(next_token=max(matched, job["next_token"]), seq=len(keep),
               unacked={i: t["page_ids"] for i, t in enumerate(keep)})


def placement(variant, free, need, factor):
    if variant in ("B", "C1", "C", "D") and free <= factor * need:
        return "cpu"
    return "gpu" if free > need else None
