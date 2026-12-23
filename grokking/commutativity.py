"""Test of the commutativity hypothesis for the ~27% validation plateau seen with
large embedding initialization.

Hypothesis: during memorization, a network whose representation is (nearly)
order-invariant answers a validation pair (a, b) correctly when the swapped pair
(b, a) is in the training set. We therefore split the validation set into
  * "swap in train":     (b, a) is a training pair
  * "swap not in train": (b, a) is not a training pair (includes a == b)
and also measure how often pred(a, b) == pred(b, a) on validation pairs.

    python -m grokking.commutativity --init_scales 1 11.3 --seeds 0 1 --steps 3000
Writes results/commutativity.json, results/commutativity.md, figures/commutativity.png.
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from . import plotstyle
from .data import make_splits
from .model import Transformer
from .optim import make_optimizer
from .train import Config

plotstyle.apply()


@torch.no_grad()
def probe(model, splits, p):
    (xtr, ytr), (xva, yva) = splits["train"], splits["val"]
    train_ids = set((xtr[:, 0] * p + xtr[:, 1]).tolist())
    swap_ids = (xva[:, 1] * p + xva[:, 0]).tolist()
    in_train = torch.tensor([i in train_ids for i in swap_ids], device=xva.device)
    pred = model(xva).argmax(-1)
    correct = pred == yva
    swapped = xva[:, [1, 0, 2]]
    sym = (model(swapped).argmax(-1) == pred).float().mean()
    return {
        "train_acc": float((model(xtr).argmax(-1) == ytr).float().mean()),
        "val_acc": float(correct.float().mean()),
        "val_acc_swap_in_train": float(correct[in_train].float().mean()),
        "val_acc_swap_not_in_train": float(correct[~in_train].float().mean()),
        "frac_val_swap_in_train": float(in_train.float().mean()),
        "pred_symmetry": float(sym),
    }


def run(init_scale, seed, steps, every):
    cfg = Config(init_scale=init_scale, seed=seed)
    torch.manual_seed(seed)
    splits = make_splits(cfg.p, cfg.frac_train, data_seed=seed, device=cfg.device)
    model = Transformer(cfg.p, cfg.d_model, cfg.n_heads, cfg.d_mlp, cfg.n_layers,
                        layernorm=cfg.layernorm, init_scale=init_scale).to(cfg.device)
    opt = make_optimizer(cfg.optimizer, model.parameters(), cfg.lr, cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup))
    xtr, ytr = splits["train"]
    hist = []
    for step in range(steps + 1):
        if step % every == 0:
            model.eval()
            hist.append({"step": step, **probe(model, splits, cfg.p)})
            model.train()
        if step == steps:
            break
        loss = F.cross_entropy(model(xtr).double(), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_scales", type=float, nargs="+", default=[1.0, 11.3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--every", type=int, default=100)
    args = ap.parse_args()
    out = {}
    for a in args.init_scales:
        for s in args.seeds:
            h = run(a, s, args.steps, args.every)
            out[f"init{a:g}_s{s}"] = {"init_scale": a, "seed": s, "history": h}
            print(f"init {a:g} seed {s}: final {h[-1]}", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/commutativity.json", "w"))
    report(out)


def report(out):
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    init_scales = sorted({r["init_scale"] for r in out.values()})

    fig, axes = plt.subplots(1, 2, figsize=plotstyle.HALF)
    for i, a in enumerate(init_scales):
        for j, (k, r) in enumerate([(k, r) for k, r in out.items() if r["init_scale"] == a]):
            st = [max(e["step"], 1) for e in r["history"]]
            lab = j == 0
            axes[0].plot(st, [e["val_acc_swap_in_train"] for e in r["history"]], color=f"C{i}",
                         label=f"init {a:g}: swap in train" if lab else None)
            axes[0].plot(st, [e["val_acc_swap_not_in_train"] for e in r["history"]], color=f"C{i}", ls="--",
                         label=f"init {a:g}: swap not in train" if lab else None)
            axes[1].plot(st, [e["pred_symmetry"] for e in r["history"]], color=f"C{i}",
                         label=f"init {a:g}" if lab else None)
    axes[0].set(xscale="log", xlabel="step", ylabel="validation accuracy",
                title="Validation accuracy by swap in training set")
    axes[1].set(xscale="log", xlabel="step", ylabel="fraction pred(a,b) = pred(b,a)",
                title="Order symmetry of predictions")
    axes[0].legend(); axes[1].legend()
    fig.tight_layout()
    fig.savefig("figures/commutativity.png", dpi=200)

    lines = ["| init scale | seed | step | val acc | val acc, swap in train | val acc, swap not in train | prediction symmetry |",
             "|---|---|---|---|---|---|---|"]
    for k, r in out.items():
        e = r["history"][-1]
        lines.append(f"| {r['init_scale']:g} | {r['seed']} | {e['step']} | {e['val_acc']:.3f} | "
                     f"{e['val_acc_swap_in_train']:.3f} | {e['val_acc_swap_not_in_train']:.3f} | {e['pred_symmetry']:.3f} |")
    lines.append(f"\nFraction of validation pairs whose swap is in train: "
                 f"{out[next(iter(out))]['history'][0]['frac_val_swap_in_train']:.3f}")
    open("results/commutativity.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--merge":  # merge result files from parallel invocations
        merged = {}
        for f in sys.argv[2:]:
            merged.update(json.load(open(f)))
        json.dump(merged, open("results/commutativity.json", "w"))
        report(merged)
    else:
        main()
