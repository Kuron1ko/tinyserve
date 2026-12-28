"""Synthetic P-only event streams. No GPU, runtime, or model is required."""
import unittest

from scripts.analyze_v2_recheck_lineage import Lineage


def trace(*, republished=False, missing=False, prefetched=False):
    audit = Lineage(256)

    def emit(kind, rid=None, **fields):
        audit.event(dict(role="P", kind=kind, rid=rid, **fields))

    def ref(rid, action, page, version, **fields):
        emit("cache_ref", rid, action=action, page=page, version=version, **fields)

    def move(p, key, reason="watermark", direction="L2->L1"):
        emit("cache_move", page=p, key=key, direction=direction, reason=reason)

    # A writes two pages. Both reach L2 and release their original GPU slots.
    emit("cache_lookup", "A", keys=["prefix", "suffix"], levels=[])
    for p in (1, 2):
        ref("A", "allocate", p, 1)
    if not missing:
        emit("prefill_step", "A", start=0, tokens=512)
    for p, key in ((2, "suffix"), (1, "prefix")):
        ref("A", "release", p, 1)
        emit("location", level=2, key=key, present=True, replica_version=10+p)
        move(p, key, direction="L1->L2")
        emit("cache_evict", page=p, key=key, level=1)

    # B can republish the first page while A's older suffix stays in L2.
    # Same physical page, same digest, *different* allocation generation.
    if republished:
        emit("cache_lookup", "B", keys=["prefix"], levels=[])
        ref("B", "allocate", 1, 2)
        emit("prefill_step", "B", start=0, tokens=256)
        ref("B", "release", 1, 2)
    elif prefetched:
        move(1, "prefix", "prefetch")
    if republished or prefetched:
        ref("C", "hit", 1, 2)
        emit("cache_lookup", "C", keys=["prefix", "suffix"], levels=[1])
    else:
        emit("cache_lookup", "C", keys=["prefix", "suffix"], levels=[])
        ref("C", "hit", 1, 2, recheck=True)
        move(1, "prefix", "chunk_recheck")
    ref("C", "hit", 2, 2, recheck=True)
    move(2, "suffix", "chunk_recheck")
    start = 256 if republished or prefetched else 0
    emit("prefill_reuse", "C", start=start, tokens=512-start)
    return audit.result()


class LineageTests(unittest.TestCase):
    def test_same_chunk_prefix_is_checked(self):
        row = trace()
        self.assertEqual(row["counts"]["pages"]["proven"], 2)
        self.assertEqual(row["chunks"][0]["pages"][1]["source"]["rid"], "A")

    def test_prefetch_preserves_source_generation(self):
        row = trace(prefetched=True)
        self.assertEqual(row["counts"]["chunks"]["proven"], 1)
        self.assertEqual(row["unresolved_copies"], 0)

    def test_matching_digest_and_slot_do_not_prove_same_origin(self):
        row = trace(republished=True)
        self.assertEqual(row["counts"]["chunks"]["mismatch"], 1)
        page = row["chunks"][0]["pages"][0]
        self.assertEqual(page["reason"], "different_prefix_origin")
        self.assertEqual(page["original_prefix"]["rid"], "A")
        self.assertEqual(page["current_prefix"]["rid"], "B")
        self.assertEqual(page["current_prefix"]["version"], 2)

    def test_missing_forward_cannot_prove_equal_bytes(self):
        row = trace(missing=True)
        self.assertEqual(row["counts"]["pages"]["unproven"], 2)
        self.assertEqual(row["counts"]["chunks"]["unproven"], 1)
