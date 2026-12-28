"""Diagnostic P worker. Evaluate both orders at the exact live selection.

Keep the actual winner. Also record the other order's first choice on these
same leaves, including planned CPU victims. A selection need not commit.
No extra events or changes are installed on the decode worker.
"""
from functools import partial
from pathlib import Path
import sys
from weakref import proxy

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.v2_cache import RadixKV
from scripts.check_v2_lru import revisit


def trace_choice(cache, candidates, level=1):
    if cache.role != "P" or cache.l2_lru or cache.l2_recency:
        raise ValueError("Expected plain P worker eviction policies")
    nodes = list(candidates)
    clock = cache._clock
    now = clock()
    cache._clock = lambda: now
    try:
        picked = RadixKV._victim(cache, nodes, level)
    finally:
        cache._clock = clock
    lru = min(nodes, key=lambda n: (n.used, n.key))
    scored = min(nodes, key=lambda n: (-revisit(n, cache._sessions, now, cache.epsilon),
                                       n.used, n.key))
    if picked is not (scored if cache.weighted else lru):
        raise RuntimeError("Recorded P order disagrees with actual victim")
    cache._log("p_leaf_choice", level=level, candidates=len(nodes), selection_s=now,
               picked=picked.key, lru=lru.key, lru_version=lru.replicas[level],
               scored=scored.key, scored_version=scored.replicas[level])
    return picked


if __name__ in ("__main__", "__mp_main__"):
    from pd import v2_workers

    class CheckedPrefill(v2_workers.V2Prefill):
        def new_cache(self):
            super().new_cache()
            # One P controller owns this cache. Do not retain the old KV pool on reset.
            self.kv._victim = partial(trace_choice, proxy(self.kv))

    v2_workers.V2Prefill = CheckedPrefill
    if __name__ == "__main__":
        from pd_server import main
        main()
