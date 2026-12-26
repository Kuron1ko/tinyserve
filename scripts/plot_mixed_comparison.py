"""Plot the prespecified graph-mode comparison from a verified study audit."""
import argparse
import json
from pathlib import Path
import statistics


POLICIES = {"fifo": ("PD FIFO", "#007766"), "fifo_wait_cost": ("PD wait-cost", "#4268a0"),
            "most_free_kv": ("Two replicas", "#ab4b28")}
METRICS = (("short", "ttft_p99_ms", "Short-input TTFT"), ("long", "ttft_p99_ms", "Long-input TTFT"),
           ("all", "ttft_p99_ms", "All-request TTFT"), ("all", "itl_p99_ms", "Inter-token latency"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    audit = json.loads(args.audit.read_text(encoding="utf8"))
    if audit["invalid"] or audit["missing"]:
        parser.error("Provide a complete audit with no invalid runs")
    groups = {}
    for run in audit["by_run"]:
        config = run["settings"]
        if config["decode_execution"] != "graph" or config["attention_backend"] != "triton":
            continue
        policy, rate, seed = config["policy"], run["rate"], run["seed"]
        if policy in POLICIES:
            key = rate, policy
            series = groups.setdefault(key, {})
            if seed in series:
                parser.error(f"Duplicate seed {seed} for {key}. Provide only one formal suite.")
            series[seed] = run["metrics"]
    rates = sorted({rate for rate, _ in groups})
    if not rates:
        parser.error("No matching graph-mode runs")
    for rate in rates:
        seeds = [set(groups.get((rate, name), {})) for name in POLICIES]
        if not seeds[0] or any(s != seeds[0] for s in seeds):
            parser.error(f"Unpaired seeds or missing policies at {rate} req/s")
    figure, axes = plt.subplots(2, 2, figsize=(9.6, 6.2), layout="constrained")
    for ax, (group, metric, title) in zip(axes.flat, METRICS):
        for i, rate in enumerate(rates):
            for j, (name, (_, color)) in enumerate(POLICIES.items()):
                values = [m[group][metric] for _, m in sorted(groups[rate, name].items())]
                x = i + (j - 1) * .23
                ax.vlines(x, min(values), max(values), color=color, alpha=.42)
                ax.scatter([x] * len(values), values, s=20, color=color, alpha=.65)
                ax.plot([x-.06, x+.06], [statistics.median(values)] * 2, lw=3, color=color)
        ax.set(title=title, ylabel="P99 (ms)", xticks=range(len(rates)),
               xticklabels=[f"{rate:g} req/s" for rate in rates], xlim=(-.5, len(rates)-.5), ylim=(0,None))
        ax.grid(axis="y", alpha=.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    markers = [Line2D([0], [0], color=c, marker="o", label=n) for n,c in POLICIES.values()]
    figure.legend(handles=markers, loc="outside lower center", ncols=3, frameon=False)
    figure.suptitle("Mixed XSum on two RTX 4090s\nEach dot is an arrival seed; bars mark medians", fontsize=14)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=175)
    plt.close(figure)


if __name__ == "__main__":
    main()
