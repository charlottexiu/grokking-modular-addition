"""Make every figure and the summary table from saved runs in results/runs.

    python -m grokking.plots
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from . import plotstyle
from .train import Config

plotstyle.apply()

RUN_DIR, FIG_DIR = "results/runs", "figures"
BASE = Config()
FOURIER_THRESH = 0.5  # top-5 frequency energy fraction used as the "early signal"


def load_runs():
    runs = []
    for path in sorted(glob.glob(os.path.join(RUN_DIR, "*.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def matches(run, **kv):
    """True if run differs from the baseline only in the given keys."""
    c = run["config"]
    for k in ["p", "frac_train", "d_model", "n_layers", "optimizer", "lr", "weight_decay", "layernorm", "init_scale"]:
        want = kv.get(k, getattr(BASE, k))
        if c[k] != want:
            return False
    return True


def group(runs, key, **fixed):
    out = defaultdict(list)
    for r in runs:
        val = r["config"][key]
        if matches(r, **{key: val}, **fixed):
            out[val].append(r)
    return dict(sorted(out.items()))


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(FIG_DIR, name))


def fig_baseline(runs):
    base = [r for r in runs if matches(r)]
    if not base:
        return
    fig, axes = plt.subplots(1, 3, figsize=plotstyle.THIRD)
    for i, r in enumerate(base):
        h = r["history"]
        st = np.maximum(h["step"], 1)
        lab = i == 0
        axes[0].plot(st, h["train_acc"], "C0", alpha=.8, label="train" if lab else None)
        axes[0].plot(st, h["val_acc"], "C1", alpha=.8, label="validation" if lab else None)
        axes[1].plot(st, h["train_loss"], "C0", alpha=.8, label="train" if lab else None)
        axes[1].plot(st, h["val_loss"], "C1", alpha=.8, label="validation" if lab else None)
        axes[2].plot(st, h["fourier_topk_frac"], "C2", alpha=.8, label="top-5 energy" if lab else None)
        ax2 = axes[2].twinx() if i == 0 else ax2
        ax2.plot(st, h["weight_norm"], "C3", alpha=.6, label="weight norm" if lab else None)
    axes[0].set(xscale="log", xlabel="step", ylabel="accuracy", title=f"Baseline ({len(base)} seed{'s' if len(base) > 1 else ''})")
    axes[1].set(xscale="log", yscale="log", xlabel="step", ylabel="cross-entropy", title="Loss")
    axes[2].set(xscale="log", xlabel="step", ylabel="top-5 energy fraction",
                title="Progress measures")
    ax2.set_ylabel("total weight norm")
    axes[0].legend(); axes[1].legend()
    h1, l1 = axes[2].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="upper left")
    save(fig, "baseline_curves.png")

    # Embedding Fourier spectrum after training (seed 0)
    spec = np.array(base[0]["final_fourier_spectrum"])
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.bar(np.arange(len(spec)), spec)
    ax.set(xlabel="frequency k", ylabel="energy fraction",
           title="Embedding Fourier spectrum after training (baseline, seed 0)")
    save(fig, "baseline_fourier_spectrum.png")


def sweep_plot(runs, key, label, fname, xlog=False):
    g = group(runs, key)
    if len(g) < 2:
        return
    xs = list(g)
    fig, axes = plt.subplots(1, 2, figsize=plotstyle.HALF)
    cmap = plt.cm.viridis(np.linspace(0, .9, len(xs)))
    for c, x in zip(cmap, xs):
        for j, r in enumerate(g[x]):
            h = r["history"]
            axes[0].plot(np.maximum(h["step"], 1), h["val_acc"], color=c, alpha=.7,
                         label=f"{label}={x}" if j == 0 else None)
    axes[0].set(xscale="log", xlabel="step", ylabel="validation accuracy", title="Validation accuracy")
    axes[0].legend()

    seen = set()

    def lab(name):
        if name in seen:
            return None
        seen.add(name)
        return name

    for i, x in enumerate(xs):
        mem = [r["summary"]["step_train99"] for r in g[x] if r["summary"]["step_train99"] is not None]
        grok = [r["summary"]["step_val95"] for r in g[x]]
        ok = [s for s in grok if s is not None]
        if mem:
            axes[1].scatter([i] * len(mem), mem, marker="o", facecolors="none", edgecolors="C0",
                            label=lab("train acc 99%"))
        if ok:
            axes[1].scatter([i] * len(ok), ok, color="C1", label=lab("val acc 95%"))
        n_fail = len(grok) - len(ok)
        if n_fail:
            steps = max(r["summary"]["steps_run"] for r in g[x])
            axes[1].scatter([i], [steps], marker="x", color="red", s=60, label=lab("did not generalize"))
            axes[1].annotate(f"{n_fail}/{len(grok)} failed", (i, steps), textcoords="offset points",
                             xytext=(6, -3), fontsize=8)
    axes[1].set_xticks(range(len(xs)), [str(x) for x in xs])
    axes[1].set(yscale="log", xlabel=label, ylabel="step", title="Memorization and grokking step")
    axes[1].legend()
    save(fig, fname)


def fig_optimizers(runs):
    groups = defaultdict(list)
    for r in runs:
        c = r["config"]
        if matches(r, optimizer=c["optimizer"], lr=c["lr"], weight_decay=c["weight_decay"]):
            groups[f"{c['optimizer']} lr={c['lr']:g} wd={c['weight_decay']:g}"].append(r)
    if len({rs[0]["config"]["optimizer"] for rs in groups.values()}) < 2:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (name, rs) in enumerate(sorted(groups.items())):
        for j, r in enumerate(rs):
            h = r["history"]
            ax.plot(np.maximum(h["step"], 1), h["val_acc"], color=f"C{i}", alpha=.7,
                    label=name if j == 0 else None)
    ax.set(xscale="log", xlabel="step", ylabel="validation accuracy", title="Optimizer comparison")
    ax.legend()
    save(fig, "optimizer_comparison.png")


def crossing(h, key, thresh):
    for s, v in zip(h["step"], h[key]):
        if v >= thresh:
            return s
    return None


def fig_prediction(runs):
    """Extension: does the Fourier progress measure rise *before* validation accuracy?"""
    pts = []
    for r in runs:
        g = r["summary"]["step_val95"]
        f = crossing(r["history"], "fourier_topk_frac", FOURIER_THRESH)
        if g is not None and f is not None:
            pts.append((f, g))
    if len(pts) < 3:
        return None
    f, g = map(np.array, zip(*pts))
    r_log = np.corrcoef(np.log(f), np.log(g))[0, 1]
    lead = np.median(g - f)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(f, g, alpha=.7)
    lim = [min(f.min(), g.min()) * .8, max(f.max(), g.max()) * 1.2]
    ax.plot(lim, lim, "k--", lw=1, label="y = x")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
           xlabel=f"step top-5 Fourier energy > {FOURIER_THRESH}", ylabel="step val acc > 95%",
           title=f"n = {len(f)}, r = {r_log:.3f} (log scale)")
    ax.legend()
    save(fig, "fourier_predicts_grokking.png")
    return dict(n=len(f), corr_log=float(r_log), median_lead_steps=float(lead),
                frac_measure_first=float(np.mean(f < g)))


def summary_table(runs, pred):
    rows = defaultdict(list)
    for r in runs:
        c = r["config"]
        key = (c["frac_train"], c["d_model"], c["optimizer"], c["lr"], c["weight_decay"], c["init_scale"])
        rows[key].append(r["summary"])

    def sd(v):
        """Sample standard deviation (n - 1); not defined for a single run."""
        return np.std(v, ddof=1) if len(v) > 1 else float("nan")

    def ms(v):
        v = [x for x in v if x is not None]
        return f"{np.mean(v):.0f} ± {sd(v):.0f}" if v else "never"

    lines = ["| frac | d_model | optimizer | lr | wd | init | seeds | memorize step | val 95% step | grokked | test acc |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, ss in sorted(rows.items()):
        grokked = sum(s["step_val95"] is not None for s in ss)
        accs = [s["test_acc"] for s in ss]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]:g} | {k[4]:g} | {k[5]:g} | {len(ss)} | "
                     f"{ms([s['step_train99'] for s in ss])} | {ms([s['step_val95'] for s in ss])} | "
                     f"{grokked}/{len(ss)} | {np.mean(accs):.3f} ± {sd(accs):.3f} |")
    lines += ["", "Values are mean ± sample standard deviation (n - 1) over seeds."]
    if pred:
        lines += ["", f"Fourier measure vs grokking: {pred}"]
    os.makedirs("results", exist_ok=True)
    with open("results/summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    import argparse
    global RUN_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=RUN_DIR)
    RUN_DIR = ap.parse_args().run_dir
    runs = load_runs()
    print(f"loaded {len(runs)} runs")
    fig_baseline(runs)
    sweep_plot(runs, "weight_decay", "weight decay", "sweep_weight_decay.png")
    sweep_plot(runs, "frac_train", "training fraction", "sweep_frac_train.png")
    sweep_plot(runs, "d_model", "d_model", "sweep_model_size.png")
    sweep_plot(runs, "init_scale", "embedding init scale", "sweep_init_scale.png")
    fig_optimizers(runs)
    pred = fig_prediction(runs)
    summary_table(runs, pred)


if __name__ == "__main__":
    main()
