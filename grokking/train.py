"""Train one model on modular addition and log the training dynamics.

Example:
    python -m grokking.train --weight_decay 1.0 --frac_train 0.3 --seed 0 --out results/demo.json
"""
import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .data import make_splits
from .measures import fourier_spectrum, progress_measures
from .model import Transformer
from .optim import make_optimizer


@dataclass
class Config:
    p: int = 113
    frac_train: float = 0.3
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    n_layers: int = 1
    layernorm: bool = False
    init_scale: float = 1.0  # embedding init std = init_scale / sqrt(d_model)
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1.0
    steps: int = 30000
    warmup: int = 10
    eval_every: int = 100
    seed: int = 0
    early_stop: bool = True  # stop once val acc stays >= 99% for `patience` evals
    patience: int = 20
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x)
    loss = F.cross_entropy(logits.double(), y)
    acc = (logits.argmax(-1) == y).float().mean()
    return float(loss), float(acc)


def first_step(history, key, thresh):
    for s, v in zip(history["step"], history[key]):
        if v >= thresh:
            return s
    return None


def train(cfg: Config, verbose=True):
    torch.manual_seed(cfg.seed)
    splits = make_splits(cfg.p, cfg.frac_train, data_seed=cfg.seed, device=cfg.device)
    (xtr, ytr), (xva, yva), (xte, yte) = splits["train"], splits["val"], splits["test"]

    model = Transformer(cfg.p, cfg.d_model, cfg.n_heads, cfg.d_mlp, cfg.n_layers,
                        layernorm=cfg.layernorm, init_scale=cfg.init_scale).to(cfg.device)
    opt = make_optimizer(cfg.optimizer, model.parameters(), cfg.lr, cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup))

    keys = ["step", "train_loss", "train_acc", "val_loss", "val_acc",
            "weight_norm", "fourier_topk_frac", "fourier_gini"]
    hist = {k: [] for k in keys}
    streak, t0 = 0, time.time()
    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0 or step == cfg.steps:
            model.eval()
            tl, ta = evaluate(model, xtr, ytr)
            vl, va = evaluate(model, xva, yva)
            m = progress_measures(model)
            for k, v in zip(keys, [step, tl, ta, vl, va, m["weight_norm"],
                                   m["fourier_topk_frac"], m["fourier_gini"]]):
                hist[k].append(v)
            if verbose and step % (cfg.eval_every * 20) == 0:
                print(f"step {step:6d} | train {tl:.3f}/{ta:.3f} | val {vl:.3f}/{va:.3f} "
                      f"| |w| {m['weight_norm']:.1f} | top5 {m['fourier_topk_frac']:.2f} "
                      f"| {time.time() - t0:.0f}s", flush=True)
            streak = streak + 1 if va >= 0.99 else 0
            if cfg.early_stop and streak >= cfg.patience:
                break
            model.train()
        if step == cfg.steps:
            break
        # Loss in float64, as in Nanda et al.'s code: in float32 the loss underflows once train
        # loss reaches ~1e-7, which causes periodic loss spikes ("slingshots") that slow grokking.
        loss = F.cross_entropy(model(xtr).double(), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    test_loss, test_acc = evaluate(model, xte, yte)
    s_mem = first_step(hist, "train_acc", 0.99)
    s_gen = first_step(hist, "val_acc", 0.95)
    summary = {
        "step_train99": s_mem,          # memorization time
        "step_val95": s_gen,            # grokking time (None = never grokked)
        "grok_delay": (s_gen - s_mem) if (s_gen is not None and s_mem is not None) else None,
        "final_train_acc": hist["train_acc"][-1],
        "final_val_acc": hist["val_acc"][-1],
        "test_acc": test_acc,
        "test_loss": test_loss,
        "steps_run": hist["step"][-1],
        "wall_time_s": time.time() - t0,
        "n_params": sum(q.numel() for q in model.parameters()),
        "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte),
    }
    return {
        "config": asdict(cfg),
        "summary": summary,
        "history": hist,
        "final_fourier_spectrum": fourier_spectrum(model).cpu().tolist(),
    }, model


def main():
    ap = argparse.ArgumentParser()
    for f, v in Config.__dataclass_fields__.items():
        default = v.default
        if isinstance(default, bool):
            ap.add_argument(f"--{f}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            ap.add_argument(f"--{f}", type=type(default), default=default)
    ap.add_argument("--out", type=str, default=None)
    args = vars(ap.parse_args())
    out = args.pop("out")
    result, _ = train(Config(**args))
    print(json.dumps(result["summary"], indent=2))
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
