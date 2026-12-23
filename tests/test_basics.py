"""Checks of the data split and the Fourier measure. Run from the repository root:

    python -m pytest tests
"""
import math

import torch

from grokking.data import make_splits
from grokking.measures import fourier_spectrum, progress_measures
from grokking.model import Transformer


def test_splits_are_disjoint_and_cover_all_pairs():
    p = 113
    splits = make_splits(p, 0.3, data_seed=0)
    ids = {k: set((x[:, 0] * p + x[:, 1]).tolist()) for k, (x, _) in splits.items()}
    assert [len(ids[k]) for k in ("train", "val", "test")] == [3831, 4469, 4469]
    assert len(ids["train"] | ids["val"] | ids["test"]) == p * p


def test_labels_are_modular_sums():
    p = 113
    for x, y in make_splits(p, 0.3, data_seed=0).values():
        assert torch.equal((x[:, 0] + x[:, 1]) % p, y)


def test_fourier_measure_finds_a_single_frequency():
    p, k = 113, 7
    model = Transformer(p)
    angle = 2 * math.pi * k * torch.arange(p) / p
    with torch.no_grad():
        model.embed.weight[:p] = 0
        model.embed.weight[:p, 0] = torch.cos(angle)
        model.embed.weight[:p, 1] = torch.sin(angle)
    spec = fourier_spectrum(model)
    assert int(spec.argmax()) == k and float(spec[k]) > 0.999


def test_fourier_measure_is_low_for_a_random_embedding():
    torch.manual_seed(0)
    assert progress_measures(Transformer(113))["fourier_topk_frac"] < 0.15
