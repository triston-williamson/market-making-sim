"""Online microstructure features, updated event by event.

All features are causal: they use only information available at time ``t``.
"""
from __future__ import annotations

import math

from .book import OrderBook
from .replay import BookEvent, TradeEvent

FEATURES = ["imb1", "imb5", "micro_dev", "ofi", "tflow"]


class FeatureTracker:
    def __init__(self, halflife_s: float = 1.0, vol_halflife_s: float = 60.0):
        self.hl = halflife_s * 1e9
        self.vol_hl = vol_halflife_s
        self.t = None
        self.ofi = 0.0          # EWMA of order flow imbalance (lots)
        self.tflow = 0.0        # EWMA of signed taker volume (lots)
        self.depth = None       # EWMA of top-of-book size, for normalisation
        self._prev = None       # (bb, qb, ba, qa)
        # Volatility: EWMA of squared 1s mid changes, ticks^2 per second.
        self.var_per_s = None
        self._vol_t = None
        self._vol_mid = None

    def _decay(self, t: int) -> None:
        if self.t is not None and t > self.t:
            f = math.exp(-(t - self.t) / self.hl * math.log(2))
            self.ofi *= f
            self.tflow *= f
        self.t = t

    def update(self, ev: BookEvent | TradeEvent, book: OrderBook) -> None:
        self._decay(ev.t)
        if isinstance(ev, TradeEvent):
            self.tflow += ev.qty if ev.side == "buy" else -ev.qty
            return
        bb, ba = book.best_bid, book.best_ask
        qb, qa = book.bids[bb], book.asks[ba]
        if self._prev is not None and not ev.snapshot:
            pbb, pqb, pba, pqa = self._prev
            # Cont, Kukanov & Stoikov (2014) order flow imbalance.
            e = 0.0
            if bb >= pbb:
                e += qb
            if bb <= pbb:
                e -= pqb
            if ba <= pba:
                e -= qa
            if ba >= pba:
                e += pqa
            self.ofi += e
        self._prev = (bb, qb, ba, qa)
        top = (qb + qa) / 2
        self.depth = top if self.depth is None else 0.999 * self.depth + 0.001 * top
        # 1-second sampled volatility
        mid = book.mid()
        if self._vol_t is None:
            self._vol_t, self._vol_mid = ev.t, mid
        elif ev.t - self._vol_t >= 1e9:
            dt = (ev.t - self._vol_t) / 1e9
            r2 = (mid - self._vol_mid) ** 2 / dt
            a = 1 - math.exp(-dt / self.vol_hl * math.log(2))
            self.var_per_s = r2 if self.var_per_s is None else (1 - a) * self.var_per_s + a * r2
            self._vol_t, self._vol_mid = ev.t, mid

    def vector(self, book: OrderBook) -> list[float]:
        d = self.depth or 1.0
        spread = max(1, book.best_ask - book.best_bid)
        return [
            book.imbalance(1),
            book.imbalance(5),
            (book.microprice() - book.mid()) / spread,
            self.ofi / d,
            self.tflow / d,
        ]
