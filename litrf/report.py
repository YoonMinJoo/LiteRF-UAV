"""Summarise results/*/metrics.json into results/README.md and a robustness plot."""
import argparse, glob, json, os

NAMES = {"baseline": "Baseline (raw, no shift aug)", "shiftaug": "Raw + shift aug", "litrf": "LiteRF (row-norm + shift aug)"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); a = ap.parse_args()
    runs = {}
    for f in sorted(glob.glob(os.path.join(a.results, "*", "metrics.json"))):
        runs[os.path.basename(os.path.dirname(f))] = json.load(open(f))
    order = [k for k in ["baseline", "shiftaug", "litrf"] if k in runs] + [k for k in runs if k not in NAMES]
    shifts = list(next(iter(runs.values()))["test"].keys())
    lines = ["# Results", "", "UAV model identification (14 classes), test split. Frequency shift = circular shift of the frequency axis by the given fraction of the band (simulated centre-frequency change).", "",
             "| Model | Params | Size (KB) | " + " | ".join(s.replace("shift_", "acc @ ").replace("pct", "%") for s in shifts) + " | macro-F1 @ 0% | latency (ms, bs=1) |",
             "|---|---|---|" + "---|" * len(shifts) + "---|---|"]
    for k in order:
        r = runs[k]
        accs = " | ".join(f"{r['test'][s]['acc']*100:.1f}" for s in shifts)
        lines.append(f"| {NAMES.get(k,k)} | {r['n_params']/1e3:.0f}K | {r['model_kb']} | {accs} | {r['test'][shifts[0]]['macro_f1']*100:.1f} | {r['latency_ms_batch1']} |")
    lines += ["", "## Accuracy by location (no shift)", "", "| Model | " + " | ".join(sorted(next(iter(runs.values()))["test_acc_by_location"])) + " |",
              "|---|" + "---|" * len(next(iter(runs.values()))["test_acc_by_location"])]
    for k in order:
        bl = runs[k]["test_acc_by_location"]
        lines.append(f"| {NAMES.get(k,k)} | " + " | ".join(f"{bl[l]*100:.1f}" for l in sorted(bl)) + " |")
    open(os.path.join(a.results, "README.md"), "w").write("\n".join(lines) + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = [int(s.split("_")[1].replace("pct", "")) for s in shifts]
        for k in order:
            ax.plot(xs, [runs[k]["test"][s]["acc"] * 100 for s in shifts], marker="o", label=NAMES.get(k, k))
        ax.set_xlabel("Simulated centre-frequency shift (% of band)"); ax.set_ylabel("Test accuracy (%)")
        ax.grid(alpha=0.3); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(a.results, "robustness.png"), dpi=150)
    except ImportError:
        pass
    print("\n".join(lines))


if __name__ == "__main__":
    main()
