"""Regenerate the paired evaluation design. All inputs stay in local artifacts/."""
import argparse
import json
from pathlib import Path

VARIANTS = ["A", "B0", "B", "C1", "C", "D"]
SEEDS = list(range(5))


def plans(model, frozen, slo):
    common = dict(model=model, url="http://127.0.0.1:8000", timeout=120,
                  workload_file=str(frozen/"evaluation.jsonl"),
                  roots_file=str(frozen/"evaluation.roots"), slo_file=slo)
    first = dict(name="first", rate=.35, seeds=SEEDS, first_turn_only=True)
    policy = dict(pressure_factor=1.2, cpu_pages=192)
    # A matched pair always runs on the very same physical GPUs. Variants
    # within a seed are rotated in run_v2_matrix.jobs().
    def suite(name, rate=None, **kwargs):
        result = dict(name=name, variants=VARIANTS, seeds=SEEDS, **kwargs)
        if rate is not None:
            result["rate"] = rate
        return result

    return {
        "v1": dict(common, suites=[dict(first, variants=["V1"])]),
        "main": dict(common, settings=policy, suites=[
            dict(first, variants=["A"]),
            suite("original", roots_file=str(frozen/"original.roots")),
            suite("low", .35), suite("near", 1.5), suite("burst", 30)]),
        "limited": dict(common, url="http://127.0.0.1:8001",
                        settings=dict(policy, gpu_pages_p=192, gpu_pages_d=96), suites=[
            suite("unrestricted", 30, settings=dict(gpu_pages_p=0, gpu_pages_d=0)),
            suite("gpu", 30), suite("cpu", 30, settings=dict(cpu_pages=72)),
            suite("headroom", 30, settings=dict(headroom_tokens=0))])
    }


def optimization_plans(expansion, limited):
    """Isolate one runtime setting per pair, alternating order between seeds."""
    def paired(name, variant, settings, **kwargs):
        return [dict(name=f"{name}{seed}{'on' if flag else 'off'}", seeds=[seed],
                     variants=[variant], rate=30, settings=settings(flag), **kwargs)
                for seed in SEEDS for flag in (seed % 2, 1 - seed % 2)]

    sizes = dict(gpu_pages_d=89, headroom_tokens=0, efloor_blocks=0)
    def warm(port, seeds, order):
        return dict(limited, url=f"http://127.0.0.1:{port}", save_token_ids=True,
                    settings=dict(limited["settings"], history_warmup_pages=192),
                    decode_execution="graph", attention_backend="triton_split_decode", cache_event_batch=1,
                    suites=[dict(name="gpu", rate=30, seeds=seeds, variants=order.split())])

    def history(port, seeds, order, **settings):
        plan = warm(port, seeds, order)
        plan["cache_event_batch"] = 32
        plan["settings"].update(settings)
        return plan

    def demand(port, seeds, order):
        # Use the same variant rotation as the primary pressure group. Run
        # the two arms back to back, reversing their order for odd seeds.
        variants = order.split()
        plan = history(port, seeds, order, async_history=0, retain_warm_pages=1, prefetch_k=0)
        plan["suites"] = [
            dict(name=f"demand{seed}{'on' if flag else 'off'}", rate=30, seeds=[seed],
                 variants=variants[i:] + variants[:i], settings=dict(reuse_evicted_pages=flag))
            for i, seed in enumerate(seeds) for flag in (seed % 2, 1 - seed % 2)
        ]
        return plan

    def decode_controls(port, seeds):
        # Every arm appears first, second and third once on each GPU pair.
        # b = baseline, o = one-step lookahead, p = four-page submission.
        orders = ("bop", "opb", "pbo", "bpo", "pob", "obp")
        plan = history(port, seeds, "B0", async_history=0, retain_warm_pages=1, reuse_evicted_pages=0)
        plan["suites"] = [
            dict(name=f"{mode}{seed}", variants=["B0"], seeds=[seed], rate=30,
                 settings=dict(overlap_schedule=int(mode == "o"), history_batch_pages=4 if mode == "p" else 1))
            for seed in seeds for mode in orders[seed]
        ]
        return plan

    def overlap(port, seeds, order):
        return history(port, seeds, order, async_history=0, retain_warm_pages=1,
                       reuse_evicted_pages=0, overlap_schedule=1)

    def retry_overlap(port, seeds, order):
        plan = overlap(port, seeds, order)
        plan["settings"]["reuse_staging_refusal"] = 1
        return plan

    def stage_inputs(port, seeds):
        # Williams order on four modes. Each mode occupies each position once
        # over the first four seeds, with all adjacent ordered pairs represented.
        modes = ("legacy", "prefill", "decode", "both")
        plan = retry_overlap(port, seeds, "B")
        plan["suites"] = [
            dict(name=f"inputs{seed}{mode}", seeds=[seed], rate=30, variants=["B"],
                 settings=dict(input_staging=mode))
            for seed in seeds for offset in (0, 1, 3, 2)
            for mode in (modes[(seed + offset) % 4],)
        ]
        return plan

    def staged(port, seeds, order):
        plan = retry_overlap(port, seeds, order)
        plan["settings"]["input_staging"] = "prefill"
        return plan

    def capped(port, seeds):
        order = ["A", "B0", "B", "C", "D"]
        plan = staged(port, seeds, " ".join(order))
        plan["suites"] = [
            dict(name=f"cap{seed}{'on' if flag else 'off'}", rate=30, seeds=[seed],
                 variants=order[seed:] + order[:seed], settings=dict(cap_headroom=flag))
            for seed in seeds for flag in (seed % 2, 1 - seed % 2)
        ]
        return plan

    def recency(port, *, lru=False):
        plan = staged(port, SEEDS, "C D")
        name = "lru" if lru else "recency"
        if lru:
            plan["fused_rope"] = 1
            plan["settings"]["l2_recency"] = 0
        labels = {"c": "control", "d": "off", "r": "on"}
        plan["suites"] = [
            dict(name=f"{name}{seed}{labels[t]}", rate=30, seeds=[seed],
                 variants=["C" if t == "c" else "D"], settings={"l2_" + name: int(t == "r")})
            for seed, order in enumerate(("cdr", "drc", "rcd", "crd", "dcr")) for t in order
        ]
        return plan

    rope = {}
    for suffix, port, seeds, order in (("01", 20201, [0, 1, 2], "A B0 B C D"),
                                        ("23", 20223, [3, 4], "C D A B0 B")):
        for value, tag in enumerate(("Off", "On")):
            # Static kernels are captured at launch. Restart the server for
            # each arm and alternate arm order between the two card pairs.
            rope[f"rope{tag}{suffix}"] = dict(staged(port, seeds, order), fused_rope=value)
            rope[f"rms{tag}{suffix}"] = dict(staged(port + 600, seeds, order), fused_rope=1, fused_rms=value)
        # Restart the same card pair for each hysteresis threshold. Neither
        # arm changes the high threshold, the FIFO order or recovery reserve.
        for tag, mib in (("Low", 128), ("High", 224)):
            rope[f"resume{tag}{suffix}"] = dict(
                staged(port + 900, seeds, order), fused_rope=1, fused_rms=1,
                resume_kv_bytes=mib << 20)
        # Reuse the production history page layout and default backpressure.
        for tag, mode in (("Off", "triton"), ("On", "triton_cached")):
            rope[f"launch{tag}{suffix}"] = dict(
                staged(port + 1000, seeds, order), fused_rope=1, fused_rms=1,
                kv_page_copy=mode)
        # Run the smaller seed shard on the cards with more primary rounds.
        revisit_seeds = [0, 1] if suffix == "01" else [2, 3, 4]
        revisit_order = "A B0 B C D" if suffix == "01" else "B C D A B0"
        rope[f"rmsReturn{suffix}"] = dict(
            staged(port + 700, revisit_seeds, revisit_order), fused_rope=1, fused_rms=1,
            roots_file="artifacts/plans/revisit_holdout.roots")
        for value, tag in enumerate(("Off", "On")):
            rope[f"tiles{tag}{suffix}"] = dict(
                staged(port + 1100, seeds, order), fused_rope=1, fused_rms=1,
                prefill_tiles=value)
            rope[f"tilesReturn{tag}{suffix}"] = dict(
                staged(port + 1200, revisit_seeds, revisit_order), fused_rope=1, fused_rms=1,
                roots_file="artifacts/plans/revisit_holdout.roots", prefill_tiles=value)
        # Diagnostic only. Two 16K contexts worth of D pages, keeping the
        # existing floor and all other limits identical for A and B0.
        capacity = staged(port + 300, seeds, "A B0" if suffix == "01" else "B0 A")
        capacity["settings"]["gpu_pages_d"] = 128
        rope[f"ropeCapacity{suffix}"] = dict(capacity, fused_rope=1)
    # Separate diagnostic: one seed per cohort with an independent selector
    # check. These timings must never be folded into the paired measurements.
    audit = recency(20701, lru=True)
    audit["audit_lru_selection"] = True
    audit["suites"] = [
        dict(name=name, variants=["D"], rate=30, seeds=[0], roots_file=roots, settings={"l2_lru": 1})
        for name, roots in (("auditMain", limited.get("roots_file")),
                            ("auditReturn", "artifacts/plans/revisit_holdout.roots"))]
    return {
        "lruAudit01": audit,
        **rope,
        "ropeReturn23": dict(staged(20323, SEEDS, "C D"), fused_rope=1,
                             roots_file="artifacts/plans/revisit_holdout.roots"),
        "lru01": recency(20601, lru=True),
        "lru23": dict(recency(20623, lru=True), roots_file="artifacts/plans/revisit_holdout.roots"),
        "recency01": recency(20101),
        "recency23": dict(recency(20123), roots_file="artifacts/plans/revisit_holdout.roots"),
        "cap01": capped(19901, [0, 1, 2]),
        "cap23": capped(19923, [3, 4]),
        "stageChain01": staged(19701, [0, 1, 2], "A B0 B C D"),
        "stageChain23": staged(19723, [3, 4], "C D A B0 B"),
        "stageReturn23": dict(staged(19823, SEEDS, "C D"),
                              roots_file="artifacts/plans/revisit_holdout.roots"),
        "inputs01": stage_inputs(19601, [0, 1, 2]),
        "inputs23": stage_inputs(19623, [3, 4]),
        "auditBudget01": dict(retry_overlap(19501, SEEDS, "C"),
                              suites=paired("budget", "C", lambda f: dict(prefetch_guard=f))),
        "retryChain01": retry_overlap(19301, [0, 1, 2], "A B0 B C D"),
        "retryChain23": retry_overlap(19323, [3, 4], "C D A B0 B"),
        "olchain01": overlap(18801, [0, 1, 2], "A B0 B C D"),
        "olstage01": overlap(19201, SEEDS, "B0 B"),
        "olchain23": overlap(18823, [3, 4], "C D A B0 B"),
        "olreturn23": dict(overlap(18923, SEEDS, "C D"),
                           roots_file="artifacts/plans/revisit_holdout.roots"),
        "dual01": decode_controls(18701, [0, 1, 2]),
        "dual23": decode_controls(18723, [3, 4, 5]),
        "demand01": demand(8110, [0, 1, 2], "A B0 B C D"),
        "demand23": demand(8111, [3, 4], "C D A B0 B"),
        "warm01": warm(8110, [0, 1, 2], "A B0 B C D"),
        "warm23": warm(8111, [3, 4], "C D A B0 B"),
        "inline01": history(8110, [0, 1, 2], "A B0 B C D", async_history=0),
        "inline23": history(8111, [3, 4], "C D A B0 B", async_history=0),
        "fifo01": history(8110, [0, 1, 2], "A B0 B C D", async_history=1),
        "fifo23": history(8111, [3, 4], "C D A B0 B", async_history=1),
        "pool01": history(8110, [0, 1, 2], "A B0 B C D", async_history=0, retain_warm_pages=1),
        "pool23": history(8111, [3, 4], "C D A B0 B", async_history=0, retain_warm_pages=1),
        "reuse01": history(8110, [0, 1, 2], "A B0 B C D", async_history=0, retain_warm_pages=1,
                           reuse_evicted_pages=1),
        "reuse23": history(8111, [3, 4], "C D A B0 B", async_history=0, retain_warm_pages=1,
                           reuse_evicted_pages=1),
        "reuseoff01": history(8110, [0, 1, 2], "A B0 B C D", async_history=0, retain_warm_pages=1,
                              reuse_evicted_pages=0),
        "reuseoff23": history(8111, [3, 4], "C D A B0 B", async_history=0, retain_warm_pages=1,
                              reuse_evicted_pages=0),
        "return23": dict(history(8111, SEEDS, "C D", async_history=0),
                         roots_file="artifacts/plans/revisit_holdout.roots"),
        "wait01": dict(expansion, url="http://127.0.0.1:8110", save_token_ids=True,
                       suites=paired("expand", "C", lambda f: dict(sizes, recovery_wait_weight=float(f)),
                                     first_turn_only=True)),
        "guard23": dict(expansion, url="http://127.0.0.1:8111", save_token_ids=True,
                        suites=paired("protect", "C", lambda f: dict(
                            sizes, recovery_wait_weight=1., recovery_slots=f), first_turn_only=True)),
        "budget01": dict(limited, url="http://127.0.0.1:8110", save_token_ids=True,
                         decode_execution="graph", attention_backend="triton_split_decode", cache_event_batch=1,
                         suites=paired("budget", "B", lambda f: dict(prefetch_guard=f))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen2.5-1.5B")
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/frozen"))
    parser.add_argument("--slo", default="artifacts/lab/thresholds.json")
    parser.add_argument("--out", type=Path, default=Path("artifacts/plans"))
    parser.add_argument("--optimization", action="store_true",
                        help="Generate paired controls from existing expansion.json and limited.json")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.optimization:
        designs = optimization_plans(*(json.loads((args.out / file).read_bytes())
                                       for file in ("expansion.json", "limited.json")))
    else:
        designs = plans(args.model, args.frozen, args.slo)
    for name, plan in designs.items():
        path = args.out/(name+".json")
        if path.exists() and json.loads(path.read_bytes()) != plan:
            raise ValueError(f"Refusing to replace an existing design at {path}")
        path.write_text(json.dumps(plan, indent=2)+"\n")
        print(path)


if __name__ == "__main__":
    main()
