"""Offline research on training data: alpha signal fit and A-S calibration."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import FEATURES, FeatureTracker
from .replay import BookEvent, KrakenReplay, TradeEvent


@dataclass
class Dataset:
    t: np.ndarray        # sample times, ns
    X: np.ndarray        # features at t
    mid: np.ndarray      # mid at t (ticks)
    spread: np.ndarray   # spread at t (ticks)
    trade_dist: np.ndarray  # |trade px - mid| in ticks, per trade
    duration_s: float
    tick: float
    lot: float
    mean_top_lots: float


class DatasetBuilder:
    """Streaming feature sampler: call ``step`` per event, then ``result``."""

    def __init__(self, sample_ms: float = 100.0):
        self.sample_ns = int(sample_ms * 1e6)
        self.ft = FeatureTracker()
        self.ts, self.xs, self.mids, self.spreads, self.dists, self.tops = [], [], [], [], [], []
        self.next_t = None
        self.t0 = self.t1 = None

    def step(self, ev, book) -> None:
        if self.t0 is None:
            self.t0 = ev.t
        self.t1 = ev.t
        if isinstance(ev, TradeEvent):
            self.dists.append(abs(ev.px - book.mid()))
        self.ft.update(ev, book)
        if isinstance(ev, BookEvent):
            if self.next_t is None:
                self.next_t = ev.t
            if ev.t >= self.next_t:
                self.ts.append(ev.t)
                self.xs.append(self.ft.vector(book))
                self.mids.append(book.mid())
                self.spreads.append(book.best_ask - book.best_bid)
                self.tops.append((book.bids[book.best_bid] + book.asks[book.best_ask]) / 2)
                self.next_t = ev.t + self.sample_ns

    def result(self, inst) -> Dataset:
        return Dataset(np.array(self.ts), np.array(self.xs), np.array(self.mids),
                       np.array(self.spreads), np.array(self.dists),
                       (self.t1 - self.t0) / 1e9, 10 ** -inst.price_precision,
                       10 ** -inst.qty_precision, float(np.median(self.tops)))


def build_dataset(replay: KrakenReplay, sample_ms: float = 100.0) -> Dataset:
    b = DatasetBuilder(sample_ms)
    for ev in replay:
        b.step(ev, replay.book)
    return b.result(replay.inst)


def future_change(ds: Dataset, horizon_s: float, max_lag_s: float | None = None) -> np.ndarray:
    """Mid change from each sample to the first sample >= t + horizon (NaN at end)."""
    idx = np.searchsorted(ds.t, ds.t + int(horizon_s * 1e9))
    y = np.full(len(ds.t), np.nan)
    ok = idx < len(ds.t)
    if max_lag_s is not None:   # don't label across feed outages
        ok[ok] = ds.t[idx[ok]] - ds.t[ok] <= int((horizon_s + max_lag_s) * 1e9)
    y[ok] = ds.mid[idx[ok]] - ds.mid[ok]
    return y


@dataclass
class AlphaFit:
    horizon_s: float
    coef: np.ndarray
    intercept: float
    r2_train: float
    r2_test: float | None = None
    corr_test: float | None = None
    hit_rate_test: float | None = None

    def table(self) -> dict:
        return {"horizon_s": self.horizon_s,
                "coef": dict(zip(FEATURES, np.round(self.coef, 4).tolist())),
                "intercept": round(self.intercept, 5),
                "r2_train": round(self.r2_train, 4),
                "r2_test": None if self.r2_test is None else round(self.r2_test, 4),
                "corr_test": None if self.corr_test is None else round(self.corr_test, 4),
                "hit_rate_test": None if self.hit_rate_test is None else round(self.hit_rate_test, 4)}


def _r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def fit_alpha(train: Dataset, horizon_s: float, ridge: float = 0.5,
              max_lag_s: float | None = None) -> AlphaFit:
    """Ridge regression of the future mid change on the features.

    * Features are scaled by their train std so the ridge penalty treats them
      equally (imbalance and microprice deviation are nearly collinear in
      one-tick markets; ridge splits the weight instead of blowing up).
    * No intercept: an intercept would just learn the training window's drift,
      which is not a forecast anyone should trade.
    """
    y = future_change(train, horizon_s, max_lag_s)
    m = ~np.isnan(y)
    X, y = train.X[m], y[m]
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = X / sd
    lam = ridge * len(Z) * np.eye(Z.shape[1])
    b = np.linalg.solve(Z.T @ Z + lam, Z.T @ y)
    coef = b / sd
    return AlphaFit(horizon_s, coef, 0.0, float(_r2(y, X @ coef)))


def evaluate_alpha(fit: AlphaFit, test: Dataset,
                   max_lag_s: float | None = None) -> AlphaFit:
    y = future_change(test, fit.horizon_s, max_lag_s)
    m = ~np.isnan(y)
    yhat = test.X[m] @ fit.coef + fit.intercept
    y = y[m]
    fit.r2_test = float(_r2(y, yhat))
    fit.corr_test = float(np.corrcoef(y, yhat)[0, 1])
    nz = y != 0
    fit.hit_rate_test = float(np.mean(np.sign(y[nz]) == np.sign(yhat[nz])))
    return fit
