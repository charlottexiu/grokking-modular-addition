"""Modular addition dataset with train / validation / test splits.

Every pair (a, b) with 0 <= a, b < p becomes the sequence [a, b, =] and the
label (a + b) mod p. A fraction `frac_train` of all p^2 pairs is used for
training; the remaining pairs are split evenly into validation (used to detect
grokking) and test (reported once at the end).
"""
import torch


def make_splits(p: int, frac_train: float, data_seed: int, device="cpu"):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)  # token id p is the "=" token
    x = torch.stack([a, b, eq], dim=1)
    y = (a + b) % p

    g = torch.Generator().manual_seed(data_seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(round(frac_train * p * p))
    n_val = (p * p - n_train) // 2
    idx = {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:],
    }
    return {k: (x[v].to(device), y[v].to(device)) for k, v in idx.items()}
