"""Input representations and acquisition-shift simulation.

Image convention: rows (dim -2) = frequency, columns (dim -1) = time.
"""
import torch


def to_float(x_uint8):
    return x_uint8.float().div_(255.0)


def row_normalize(x):
    """Acquisition-robust normalisation.

    Subtracts the per-frequency-row median over time (removes the receiver /
    channel frequency response and background level), then scales each image
    by its robust spread. Input/Output: (B,1,H,W) float.
    """
    med = x.median(dim=-1, keepdim=True).values
    y = x - med
    flat = y.flatten(1)
    scale = flat.abs().quantile(0.99, dim=1).clamp_min(1e-3).view(-1, 1, 1, 1)
    return (y / scale).clamp_(-1.0, 4.0)


def freq_shift(x, frac):
    """Simulate a centre-frequency retune by circularly shifting the frequency axis."""
    k = int(round(frac * x.shape[-2]))
    return torch.roll(x, shifts=k, dims=-2) if k else x


def random_shifts(x, max_freq_frac=0.5):
    """Training augmentation: independent random frequency and time shifts per sample."""
    B, _, H, W = x.shape
    out = torch.empty_like(x)
    fs = torch.randint(-int(H * max_freq_frac), int(H * max_freq_frac) + 1, (B,))
    ts = torch.randint(0, W, (B,))
    for i in range(B):
        out[i] = torch.roll(x[i], shifts=(int(fs[i]), int(ts[i])), dims=(-2, -1))
    return out
