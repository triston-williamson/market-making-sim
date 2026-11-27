"""Market-making strategies. All prices are in ticks, sizes in lots."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .book import OrderBook
from .features import FeatureTracker
from .replay import BookEvent, TradeEvent
from .sim import Quote


def _finalize(bid: int | None, ask: int | None, book: OrderBook, inv: int,
              order_lots: int, max_inv: int) -> Quote:
    """Keep quotes passive (post-only) and respect the inventory limit."""
    bb, ba = book.best_bid, book.best_ask
    if bid is not None:
        bid = min(bid, ba - 1)
    if ask is not None:
        ask = max(ask, bb + 1)
    if bid is not None and ask is not None and bid >= ask:
        ask = bid + 1
    if inv + order_lots > max_inv:
        bid = None
    if inv - order_lots < -max_inv:
        ask = None
    return Quote(bid, ask)


@dataclass
class TouchQuoter:
    """Baseline: always join the best bid and best ask."""
    order_lots: int
    max_inv: int
    name: str = "touch"

    def observe(self, ev, book):  # no state
        pass

    def quote(self, t, book, inv):
        return _finalize(book.best_bid, book.best_ask, book, inv, self.order_lots, self.max_inv)


@dataclass
class AvellanedaStoikov:
    """Avellaneda & Stoikov (2008) with a rolling horizon.

    reservation price  r = s - q * gamma * sigma^2 * tau
    optimal spread     d = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)

    ``q`` is inventory in units of the quote size, ``sigma^2`` is the online mid
    variance in ticks^2/s, ``k`` (1/ticks) is the decay of fill intensity with
    distance from mid, calibrated on training data by ``calibrate_k``.
    """
    order_lots: int
    max_inv: int
    gamma: float
    k: float
    tau_s: float = 30.0
    name: str = "avellaneda_stoikov"
    feats: FeatureTracker = field(default_factory=FeatureTracker)

    def observe(self, ev, book):
        self.feats.update(ev, book)

    def fair_value(self, book: OrderBook) -> float:
        return book.mid()

    def quote(self, t, book, inv):
        var = self.feats.var_per_s
        if var is None:
            return None
        q = inv / self.order_lots
        s = self.fair_value(book)
        r = s - q * self.gamma * var * self.tau_s
        half = 0.5 * (self.gamma * var * self.tau_s + (2 / self.gamma) * math.log(1 + self.gamma / self.k))
        bid = math.floor(r - half)
        ask = math.ceil(r + half)
        return _finalize(bid, ask, book, inv, self.order_lots, self.max_inv)


@dataclass
class AlphaAS(AvellanedaStoikov):
    """A-S quoting around a model fair value: mid + predicted short-term move."""
    coef: np.ndarray | None = None
    intercept: float = 0.0
    alpha_scale: float = 1.0
    name: str = "alpha_as"

    def fair_value(self, book):
        x = np.asarray(self.feats.vector(book))
        return book.mid() + self.alpha_scale * (float(x @ self.coef) + self.intercept)


@dataclass
class AlphaTouch:
    """Join the touch, but pull the side the signal says is about to be run over.

    In one-tick markets (spread = 1 tick) there is no room to widen, so the only
    lever is *whether* to quote each side. If the predicted move exceeds
    ``threshold`` ticks against a side, that side is cancelled. Inventory is
    managed by also pulling the side that would grow an already-large position.
    """
    order_lots: int
    max_inv: int
    coef: np.ndarray
    intercept: float
    threshold: float
    inv_skew_frac: float = 0.5
    name: str = "alpha_touch"
    feats: FeatureTracker = field(default_factory=FeatureTracker)

    def observe(self, ev, book):
        self.feats.update(ev, book)

    def quote(self, t, book, inv):
        pred = float(np.asarray(self.feats.vector(book)) @ self.coef) + self.intercept
        bid, ask = book.best_bid, book.best_ask
        if pred < -self.threshold:
            bid = None          # price about to fall: don't buy
        if pred > self.threshold:
            ask = None          # price about to rise: don't sell
        soft = self.inv_skew_frac * self.max_inv
        if inv > soft and pred < 0:
            bid = None
        if inv < -soft and pred > 0:
            ask = None
        return _finalize(bid, ask, book, inv, self.order_lots, self.max_inv)


# Calibration
def calibrate_k(trade_dist_ticks: np.ndarray, duration_s: float,
                max_dist: int = 20) -> tuple[float, float]:
    """Fit lambda(d) = A * exp(-k d): rate of trades printing >= d ticks from mid.

    Returns (A per second, k per tick). Uses a log-linear least-squares fit on
    the empirical exceedance rates for d = 0.5, 1.0, ... ticks.
    """
    ds = np.arange(0.5, max_dist, 0.5)
    lam = np.array([(trade_dist_ticks >= d).sum() / duration_s for d in ds])
    m = lam > 0
    if m.sum() < 3:
        return float(lam[0]) if len(lam) else 0.0, 1.0
    slope, icpt = np.polyfit(ds[m], np.log(lam[m]), 1)
    return float(math.exp(icpt)), float(max(-slope, 1e-3))
