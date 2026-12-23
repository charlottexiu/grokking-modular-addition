# What controls grokking? Weight decay, initialization and data on modular addition

Deep Learning Project 3 (Fall 2026).

**Research question.** A small transformer trained on modular addition first memorizes its training set and only much later generalizes ("grokking"). Which training choices control *whether* and *when* this happens, and can a mechanistic progress measure (the Fourier structure of the learned embedding) predict grokking before validation accuracy moves?

**Baseline.** Reproduces grokking on `a + b mod 113` with the 1-layer transformer setup and hyperparameters of Nanda et al. (ICLR 2023).

**Extension.** (1) Track a cheap Fourier progress measure, the fraction of embedding energy in the top-5 frequencies, and test whether it rises before validation accuracy across all runs, compared with simple validation-accuracy thresholds. (2) Study how the embedding initialization scale (PyTorch default vs. the small init used by Nanda et al.) changes grokking time. An optimizer comparison is implemented (`--exp optimizer`) but was not part of the reported runs.

**Controlled experiments** (one factor changed at a time): weight decay, embedding initialization scale, training-set fraction (baseline 3 seeds, sweeps 2 seeds).

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the versions used to check the code and draw the figures (Python 3.13). The 19 training runs used the PyTorch version preinstalled on Colab, which was not recorded.

## Reproducing the results

`run_experiments.ipynb` is saved with its outputs. It redraws every figure and table from the saved runs in under a minute, and can retrain everything on a Colab T4 GPU by setting `RUN_TRAINING = True`. From the command line:

```bash
python -m grokking.sweep --exp quick --jobs 6 --steps 20000 --run_dir results/new_runs   # 19 runs in the report
python -m grokking.plots                                       # figures/ and results/summary.md, from results/runs
python -m grokking.analysis                                    # Fourier early-warning analysis
python -m pytest tests                                         # checks of the data split and the Fourier measure (needs pytest)
python -m grokking.commutativity --steps 3000                  # tests the 27% plateau (swap-split validation accuracy)
```

`sweep` skips runs that already exist in `--run_dir`, so use a new directory to retrain. Pass the same `--run_dir` to `plots` and `analysis` to use the new runs.

`--exp all` runs the full grid (also optimizers and model width; slow). Single experiments: `--exp baseline | weight_decay | frac_train | optimizer | init_scale | model_size`. Single run:

```bash
python -m grokking.train --weight_decay 1.0 --frac_train 0.3 --seed 0 --out results/demo.json
```

## Data and evaluation protocol

All `113 x 113 = 12769` pairs `(a, b)` are encoded as the token sequence `[a, b, =]` with label `(a + b) mod 113`. For each seed, the pairs are shuffled; a fraction `frac_train` (default 0.3) is used for training, and the rest is split evenly into a **validation** set (used to log curves and define "grokking time") and a held-out **test** set (evaluated once, at the end). Training is full-batch.

- *Memorization time:* first step with train accuracy >= 99%.
- *Grokking time:* first step with validation accuracy >= 95%. Runs that never reach it within the step budget are reported as "did not generalize".
- *Early stopping:* a run stops once validation accuracy stays >= 99% for 20 consecutive evaluations (2,000 steps), to save compute. Runs that never generalize use the full budget.

## Model and hyperparameters (baseline)

| | |
|---|---|
| Model | 1-layer transformer, d_model 128, 4 heads, MLP 512 (ReLU), no LayerNorm, learned positional embeddings, token embeddings initialized with std 1/sqrt(d_model), 227k parameters (227,200). Attention is `nn.MultiheadAttention` with its default initialization and biases, so the model is not an exact copy of Nanda et al.'s |
| Loss | cross-entropy computed in float64 (as in Nanda et al.'s code; avoids float32 loss spikes near zero loss) |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.98), weight decay 1.0, 10-step linear warmup |
| Training | full batch, up to 20,000 steps, eval every 100 steps |
| Data | p = 113, 30% train / 35% val / 35% test (3,831 / 4,469 / 4,469 pairs). With f = 0.2: 2,554 / 5,107 / 5,108. With f = 0.5: 6,384 / 3,192 / 3,193 |
| Seeds | 0, 1, 2 (seed sets both the split and the initialization) |

**Sweeps in the report** (`--exp quick`, 19 runs): weight decay {0, 0.3, 1, 3}; embedding init scale {0.3, 1, 3, 11.3} (11.3 = PyTorch's default std-1 init); training fraction {0.2, 0.3, 0.5}.

**Implemented but not run for the report:** weight decay 0.1; training fractions 0.1 and 0.7; width d_model {32, 64, 128, 256} with MLP 4x; the optimizers in `EXPERIMENTS["optimizer"]`. Optimizer hyperparameters are matched on the per-step weight shrinkage `lr * wd` rather than tuned per optimizer; this is a stated limitation.

## Repository layout

```
grokking/data.py       dataset and train/val/test split
grokking/model.py      transformer
grokking/optim.py      optimizers (incl. a small Lion implementation)
grokking/measures.py   Fourier progress measure, weight norm
grokking/train.py      one training run -> JSON (config, curves, summary)
grokking/sweep.py      experiment grids
grokking/plotstyle.py  shared figure settings
grokking/plots.py      figures + results/summary.md
grokking/analysis.py   Fourier early-warning analysis
grokking/commutativity.py  test of the commutativity explanation for the 27% plateau
tests/                 small checks of the data split and the Fourier measure
notebooks/training_colab.ipynb  original executed Colab notebook with the training log
results/runs/          one JSON per finished run
figures/               generated figures
run_experiments.ipynb  notebook with saved outputs (figures and tables from the saved runs)
```

## Compute

The 19 training runs were trained on one Google Colab NVIDIA T4 GPU, 6 runs in parallel (`--jobs 6`). Single runs took 8 to 43 minutes of wall-clock time under this sharing (8.8 run-hours in total; see `wall_time_s` in each run JSON). The swap test (`commutativity.py`) was run on a CPU.

## Results included

`results/runs/` holds the 19 run JSONs used in the report, `results/summary.md` the summary table (mean ± sample standard deviation over seeds), `results/fourier_lead.md` the Fourier threshold analysis, `results/signal_comparison.md` the comparison with validation accuracy and Gini thresholds, `results/commutativity.md/.json` the swap-split test, and `figures/` every figure.

`notebooks/training_colab.ipynb` is the original executed Colab notebook, kept unchanged as evidence of the training runs. Its log matches the JSONs in `results/runs/`. Its figures and summary table come from an earlier version of the plotting code (for example, ± there is the population standard deviation), so use `run_experiments.ipynb`, `results/` and `figures/` for the final versions.

All early-warning thresholds were chosen after looking at the same 19 runs, so the comparison is retrospective.

## References

- A. Power, Y. Burda, H. Edwards, I. Babuschkin, V. Misra. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177, 2022.
- N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt. *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR 2023.
- Z. Liu, E. J. Michaud, M. Tegmark. *Omnigrok: Grokking Beyond Algorithmic Data.* ICLR 2023.
- I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019.
- X. Chen et al. *Symbolic Discovery of Optimization Algorithms* (Lion). NeurIPS 2023.

## Acknowledgments

The code was written with the help of an AI coding assistant (Claude). All code was reviewed, and all results were produced and checked by the author.
