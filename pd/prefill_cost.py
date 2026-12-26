"""CPU-only estimate of one P runner forward, calibrated for one serving configuration."""
import json
import math
from pathlib import Path


def shape(slices):
    """Return the batch class, geometry and regression features available before launch."""
    total = sum(count for _, count, _ in slices)
    end = max(start + count for start, count, _ in slices)
    work = sum(count * (start + (count + 1) / 2) for start, count, _ in slices)
    group = f"{len(slices)}/{sum(bool(completes) for _, _, completes in slices)}"
    return group, total, end, (min(total, 512) / 512, max(total - 512, 0) / 512, work / 1e6)


class PrefillCostModel:
    def __init__(self, data):
        if data.get("version") != 1:
            raise ValueError("Unknown prefill cost model version")
        self.scope = data["scope"]
        self.groups = data["groups"]
        self.weights = tuple(data["weights"])
        if len(self.weights) != 3 or not all(math.isfinite(w) for w in self.weights):
            raise ValueError("Invalid prefill cost coefficients")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_bytes()))

    def estimate_ms(self, slices):
        if not slices or any(start < 0 or count <= 0 for start, count, _ in slices):
            return None
        group, tokens, end, features = shape(slices)
        support = self.groups.get(group)
        if support is None:
            return None
        bounds = (support["tokens"], support["end"], support["attention_million_pairs"])
        if any(not lo <= x <= hi for x, (lo, hi) in zip((tokens, end, features[2]), bounds)):
            return None
        value = support["intercept_ms"] + sum(a * b for a, b in zip(features, self.weights))
        return value if value > 0 and math.isfinite(value) else None
