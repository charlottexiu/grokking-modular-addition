"""Extra analysis for the extension: is the Fourier progress measure an early
warning signal for grokking?

    python -m grokking.analysis --run_dir results/runs
Writes figures/fourier_trajectories.png, results/fourier_lead.md (Fourier thresholds) and
results/signal_comparison.md (Fourier measure against validation accuracy and a Gini statistic).

All thresholds were chosen after looking at the same 19 runs, so these are retrospective
comparisons and not a validated predictor.
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from . import plotstyle

plotstyle.apply()


def crossing(h, key, t):
    for s, v in zip(h["step"], h[key]):
        if v >= t:
            return s
    return None


# (history key, threshold, label) of each early-warning signal that is compared
SIGNALS = [
    ("fourier_topk_frac", 0.3, "Top-5 Fourier energy >= 0.3"),
    ("val_acc", 0.1, "Validation accuracy >= 10%"),
    ("val_acc", 0.2, "Validation accuracy >= 20%"),
    ("val_acc", 0.3, "Validation accuracy >= 30%"),
    ("fourier_gini", 0.35, "Gini of frequency energies >= 0.35"),
]


def compare_signals(runs):
    """Markdown report: lead time and false alarms of each signal, then the Fourier measure
    against 10% validation accuracy run by run."""
    grokked = [r for r in runs if r["summary"]["step_val95"] is not None]
    failed = [r for r in runs if r["summary"]["step_val95"] is None]
    lines = ["| signal | crossed before grokking | median lead (steps) | median lead / grokking step | false alarms |",
             "|---|---|---|---|---|"]
    for key, t, label in SIGNALS:
        pairs = [(crossing(r["history"], key, t), r["summary"]["step_val95"]) for r in grokked]
        pairs = [(f, g) for f, g in pairs if f is not None]
        early = sum(f < g for f, g in pairs)
        alarms = sum(crossing(r["history"], key, t) is not None for r in failed)
        lines.append(f"| {label} | {early}/{len(grokked)} | {np.median([g - f for f, g in pairs]):.0f} | "
                     f"{np.median([(g - f) / g for f, g in pairs]):.2f} | {alarms}/{len(failed)} |")

    lines += ["", "Paired comparison. A positive difference means the Fourier measure crossed 0.3 before "
              "validation accuracy reached 10%.", "",
              "| weight decay | init scale | train fraction | seed | Fourier >= 0.3 | val acc >= 10% | difference |",
              "|---|---|---|---|---|---|---|"]
    diffs = []
    for r in grokked:
        c = r["config"]
        f, v = crossing(r["history"], "fourier_topk_frac", 0.3), crossing(r["history"], "val_acc", 0.1)
        diffs.append(v - f)
        lines.append(f"| {c['weight_decay']:g} | {c['init_scale']:g} | {c['frac_train']:g} | {c['seed']} | {f} | {v} | {v - f} |")
    d = np.array(diffs)
    lines += ["", f"Fourier measure earlier in {(d > 0).sum()} runs, later in {(d < 0).sum()}, tied in {(d == 0).sum()}; "
              f"median difference {np.median(d):.0f} steps."]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="results/runs")
    args = ap.parse_args()
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.run_dir, "*.json")))]
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # (a) measure trajectories, grokked vs not; (b) lead time as a fraction of grokking time
    fig, axes = plt.subplots(1, 2, figsize=plotstyle.HALF)
    for r in runs:
        h, g = r["history"], r["summary"]["step_val95"]
        axes[0].plot(np.maximum(h["step"], 1), h["fourier_topk_frac"],
                     color="C1" if g is not None else "C7", alpha=.7, lw=1.2)
    axes[0].plot([], [], color="C1", label="reached 95% val acc")
    axes[0].plot([], [], color="C7", label="not within 20k steps")
    axes[0].set(xscale="log", xlabel="step", ylabel="top-5 Fourier energy fraction",
                title="Fourier progress measure, all runs")
    axes[0].legend()

    lines = ["| threshold | n | measure first (%) | median lead (steps) | median lead / grokking step |",
             "|---|---|---|---|---|"]
    for i, t in enumerate([0.2, 0.3, 0.5]):
        f, g = [], []
        for r in runs:
            gs = r["summary"]["step_val95"]
            fs = crossing(r["history"], "fourier_topk_frac", t)
            if gs is not None and fs is not None:
                f.append(fs); g.append(gs)
        f, g = np.array(f), np.array(g)
        lead = g - f
        lines.append(f"| {t} | {len(f)} | {100 * np.mean(f < g):.0f} | {np.median(lead):.0f} | "
                     f"{np.median(lead / g):.2f} |")
        axes[1].scatter(g, lead / g, label=f"threshold {t}", color=f"C{i}")
    # false alarms: non-grokked runs that still cross the threshold
    ng = [r for r in runs if r["summary"]["step_val95"] is None]
    lines.append("")
    for t in [0.2, 0.3, 0.5]:
        fa = sum(crossing(r["history"], "fourier_topk_frac", t) is not None for r in ng)
        lines.append(f"Runs without grokking that crossed threshold {t}: {fa}/{len(ng)}")
    axes[1].axhline(0, color="k", lw=.8)
    axes[1].set(xscale="log", xlabel="grokking step (val acc 95%)",
                ylabel="lead time / grokking step", title="Lead time by threshold")
    axes[1].set_ylim(-0.7, 1.05)
    axes[1].legend(loc="lower center", ncol=3, columnspacing=1, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig("figures/fourier_trajectories.png", dpi=200)
    with open("results/fourier_lead.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    comparison = compare_signals(runs)
    with open("results/signal_comparison.md", "w") as fh:
        fh.write("\n".join(comparison) + "\n")
    print("\n".join(lines + [""] + comparison))


if __name__ == "__main__":
    main()
