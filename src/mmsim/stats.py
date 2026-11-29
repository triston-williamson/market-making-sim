"""Resampling statistics for short, autocorrelated PnL series."""
from __future__ import annotations

import numpy as np


def block_indices(n: int, block: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """Circular block bootstrap: ``(n_boot, n)`` resampled index matrix.

    Hourly market-making PnL is autocorrelated (inventory carries over, volatility
    clusters), so resampling single hours would understate the uncertainty.
    Blocks of ``block`` consecutive buckets keep that structure.
    """
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.nanquantile(samples, [a, 1 - a])
    return float(lo), float(hi)


def bootstrap_total(pnl, block: int, n_boot: int = 10_000, seed: int = 0):
    """Total PnL and its bootstrap CI, plus P(total > 0) under the bootstrap."""
    x = np.asarray(pnl, dtype=float)
    tot = x[block_indices(len(x), block, n_boot, seed)].sum(1)
    return float(x.sum()), ci(tot), float(np.mean(tot > 0))


def bootstrap_ratio_bps(pnl, notional, block: int, n_boot: int = 10_000, seed: int = 0):
    """PnL per dollar traded (bps) with a CI from jointly resampled buckets."""
    p, q = np.asarray(pnl, float), np.asarray(notional, float)
    if q.sum() <= 0:
        return None, (None, None)
    idx = block_indices(len(p), block, n_boot, seed)
    den = q[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, p[idx].sum(1) / den * 1e4, np.nan)
    return float(p.sum() / q.sum() * 1e4), ci(r)
