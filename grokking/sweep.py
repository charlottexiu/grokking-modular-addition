"""Run the experiment grids used in the report. Finished runs are skipped, so the
script can be interrupted and restarted (useful when Colab disconnects).

    # Fast plan used for the report: ~19 runs, several in parallel on one GPU,
    # each run saved to Google Drive as soon as it finishes.
    python -m grokking.sweep --exp quick --jobs 6 --run_dir /content/drive/MyDrive/grokking_runs

    python -m grokking.sweep --exp all            # full grid (slow, includes optimizers and widths)
    python -m grokking.sweep --exp weight_decay --seeds 0 1 2
"""
import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

from .train import Config, train

RUN_DIR = "results/runs"

# Each experiment changes one factor relative to the baseline (controlled sweeps).
EXPERIMENTS = {
    "baseline": [dict()],
    "weight_decay": [dict(weight_decay=w) for w in [0.0, 0.1, 0.3, 1.0, 3.0]],
    "frac_train": [dict(frac_train=f) for f in [0.1, 0.2, 0.3, 0.5, 0.7]],
    # Embedding init scale; 11.3 = sqrt(128) reproduces PyTorch's default N(0, 1) embedding init.
    "init_scale": [dict(init_scale=a) for a in [0.3, 1.0, 3.0, 11.3]],
    # Optimizer hyperparameters are matched on the per-step shrinkage lr*wd where it
    # makes sense (AdamW 1e-3*1.0, Lion 1e-4*10). Not tuned per optimizer.
    "optimizer": [
        dict(optimizer="adamw", lr=1e-3, weight_decay=1.0),
        dict(optimizer="adam_l2", lr=1e-3, weight_decay=1e-2),  # coupled L2
        dict(optimizer="lion", lr=1e-4, weight_decay=10.0),
        dict(optimizer="sgd", lr=1e-1, weight_decay=1e-2),
    ],
    "model_size": [dict(d_model=d, d_mlp=4 * d) for d in [32, 64, 128, 256]],
}

# Reduced plan that fits in about an hour: baseline with 3 seeds, three controlled
# sweeps with 2 seeds each (the baseline value of each factor is shared with the baseline runs).
QUICK = [
    ("baseline", dict(), [0, 1, 2]),
    *[("weight_decay", dict(weight_decay=w), [0, 1]) for w in [0.0, 0.3, 3.0]],
    *[("init_scale", dict(init_scale=a), [0, 1]) for a in [0.3, 3.0, 11.3]],
    *[("frac_train", dict(frac_train=f), [0, 1]) for f in [0.2, 0.5]],
]


def run_name(cfg: Config):
    return (f"p{cfg.p}_f{cfg.frac_train}_d{cfg.d_model}_L{cfg.n_layers}_{cfg.optimizer}"
            f"_lr{cfg.lr:g}_wd{cfg.weight_decay:g}_init{cfg.init_scale:g}_s{cfg.seed}")


def run_one(cfg: Config, path: str):
    result, _ = train(cfg, verbose=False)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, path)  # atomic: a disconnect never leaves a half-written file
    return run_name(cfg), result["summary"]


def build_jobs(args):
    if args.exp == "quick":
        plan = QUICK
    else:
        exps = list(EXPERIMENTS) if args.exp == "all" else [args.exp]
        plan = [(e, o, args.seeds) for e in exps for o in EXPERIMENTS[e]]
    jobs, seen = [], set()
    for exp, overrides, seeds in plan:
        for seed in (args.seeds if args.seeds_override else seeds):
            cfg = replace(Config(), steps=args.steps, seed=seed, **overrides)
            name = run_name(cfg)
            path = os.path.join(args.run_dir, name + ".json")
            if name in seen:
                continue
            seen.add(name)
            if os.path.exists(path):
                print(f"[skip, done] {name}")
                continue
            jobs.append((exp, cfg, path))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="quick", choices=["quick", "all"] + list(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=Config.steps)
    ap.add_argument("--jobs", type=int, default=1, help="runs trained in parallel on the same GPU")
    ap.add_argument("--run_dir", default=RUN_DIR)
    args = ap.parse_args()
    args.seeds_override = args.exp != "quick" or "--seeds" in os.sys.argv

    os.makedirs(args.run_dir, exist_ok=True)
    jobs = build_jobs(args)
    print(f"{len(jobs)} runs to do, {args.jobs} at a time, saving to {args.run_dir}", flush=True)
    if not jobs:
        return
    ctx = mp.get_context("spawn")  # required for CUDA in worker processes
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as pool:
        futures = {pool.submit(run_one, cfg, path): exp for exp, cfg, path in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            name, s = fut.result()
            print(f"[{i}/{len(jobs)}] [{futures[fut]}] {name}: memorized@{s['step_train99']} "
                  f"generalized@{s['step_val95']} test_acc={s['test_acc']:.3f} "
                  f"({s['wall_time_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
