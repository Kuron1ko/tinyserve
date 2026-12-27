"""Diagnostic server entry point. Never use its timings for paired comparisons.

The parent and spawned workers run this module. Only the diagnostic worker
imports the instrumented class. Re-evaluate both rankings at one timestamp
on the exact live candidate set, including virtual leaves of a host plan.
"""
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.v2_cache import RadixKV


def revisit(node, sessions, now, eps):
    # Recompute from raw counters instead of reading cached coefficients.
    age = eps + max(0., now - node.used)
    scores = []
    for sid in node.sessions:
        s = sessions.get(sid)
        if s is None:
            continue
        if not s.computed:
            scores.append(age)
        elif not s.reused:
            scores.append(math.inf)
        else:
            elapsed = max(0., now - s.last)
            var = max(0., s.m2 / s.intervals) if s.intervals else 0.
            k = s.mean**2 / (s.mean**2 + var + eps**2)
            weight = eps + k * abs(s.mean - elapsed) + (1 - k) * elapsed
            scores.append(weight * s.computed / s.reused)
    return min(scores, default=age)


class CheckedCache(RadixKV):
    def _victim(self, candidates, level=1):
        if not self.l2_lru:
            return super()._victim(candidates, level)
        if not self.weighted or self.l2_recency:
            raise RuntimeError("Unexpected D policy")
        nodes = list(candidates)
        clock = self._clock
        now = clock()
        # This private worker-side cache has a single controller.
        self._clock = lambda: now
        try:
            picked = super()._victim(nodes, level)
        finally:
            self._clock = clock
        lru = min(nodes, key=lambda n: (n.used, n.key))
        weighted = min(nodes, key=lambda n: (-revisit(n, self._sessions, now, self.epsilon),
                                             n.used, n.key))
        if picked is not (weighted if level == 1 else lru):
            raise RuntimeError(f"Unexpected L{level} eviction choice")
        self._log("victim_check", level=level, candidates=len(nodes),
                  different=lru is not weighted, picked=picked.key)
        return picked


if __name__ in ("__main__", "__mp_main__"):
    from pd import v2_workers
    v2_workers.RadixKV = CheckedCache
    if __name__ == "__main__":
        from pd_server import main
        main()
