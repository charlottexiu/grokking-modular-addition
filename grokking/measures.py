"""Progress measures computed during training.

Nanda et al. show the grokked network represents numbers with a few Fourier
frequencies. A cheap proxy for this is how concentrated the token embedding's
energy is across Fourier frequencies: a memorizing network spreads energy over
many frequencies, a generalizing one puts most of it in a handful.
"""
import torch


@torch.no_grad()
def fourier_spectrum(model):
    """Energy of the number-token embedding at each frequency k = 0..(p-1)//2,
    with frequencies k and p-k merged (they encode the same cos/sin pair)."""
    p = model.p
    W = model.embed.weight[:p].float()  # (p, d)
    F = torch.fft.fft(W, dim=0)  # (p, d) complex
    e = (F.abs() ** 2).sum(dim=1)  # energy per frequency
    half = (p - 1) // 2
    spec = torch.empty(half + 1, device=W.device)
    spec[0] = e[0]
    spec[1:] = e[1:half + 1] + e[p - half:].flip(0)
    return spec / spec.sum()


def gini(x):
    x = torch.sort(x).values
    n = x.numel()
    idx = torch.arange(1, n + 1, device=x.device, dtype=x.dtype)
    return float(((2 * idx - n - 1) * x).sum() / (n * x.sum()))


@torch.no_grad()
def progress_measures(model, top_k=5):
    spec = fourier_spectrum(model)
    weight_norm = torch.sqrt(sum((q.float() ** 2).sum() for q in model.parameters()))
    return {
        "fourier_topk_frac": float(torch.topk(spec[1:], top_k).values.sum()),
        "fourier_gini": gini(spec[1:]),
        "weight_norm": float(weight_norm),
    }
