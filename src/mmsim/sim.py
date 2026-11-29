"""Event-driven market-making simulator on top of a replayed L2 book.

Modelling choices (all deliberately conservative, all configurable):

* **Latency.** Strategy decisions reach the exchange ``latency_ms`` later.
  Cancels also take ``latency_ms``; the old order can still fill meanwhile.
* **Queue position.** A new order joins the *back* of the displayed queue at
  its price. Volume ahead of us shrinks when (a) trades print at our price, or
  (b) the displayed size drops for reasons other than a trade (cancels). Cancels
  are assumed spread uniformly through the queue, so only the fraction that
  sits ahead of us advances us (probabilistic queue model).
* **Fills.** We fill only from volume that trades *through* our queue position,
  or when the market trades/quotes through our price.
* **Post-only.** An order that would cross on arrival is rejected (no taker fills).
* **No market impact.** Our orders do not change the replayed market. Keep the
  order size small relative to displayed depth for this to be reasonable.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from typing import Iterable, Protocol

from .book import OrderBook
from .replay import BookEvent, TradeEvent


@dataclass
class SimConfig:
    order_lots: int                 # quote size, in lots
    max_inventory_lots: int         # hard inventory limit, in lots
    latency_ms: float = 50.0
    min_requote_ms: float = 100.0   # throttle on order amendments
    mark_every_ms: float = 1000.0   # PnL sampling interval
    cross_fills: bool = True        # fill when the opposite side moves onto our quote
    cancel_on_gap: bool = False     # drop resting orders when the feed resyncs after a gap
    record_mids: bool = True        # keep the mid series (for markouts); off in run_many


@dataclass(slots=True)
class Order:
    side: str        # "bid" / "ask"
    px: int
    qty: int         # remaining lots
    live_at: int     # ns when it reaches the exchange
    queue_ahead: float = 0.0
    live: bool = False
    cancel_at: int | None = None


@dataclass(slots=True)
class Fill:
    t: int
    side: str        # our side: "bid" = we bought
    px: int
    qty: int
    mid: float       # mid (ticks) at fill time
    inv_after: int
    reason: str      # "queue" | "through" | "cross"


@dataclass
class Quote:
    bid_px: int | None
    ask_px: int | None


class Strategy(Protocol):
    def observe(self, ev: BookEvent | TradeEvent, book: OrderBook) -> None:
        """Called on every market event (update features here)."""

    def quote(self, t: int, book: OrderBook, inventory: int) -> Quote | None:
        """Desired quotes; called at most every ``min_requote_ms``."""


@dataclass
class SimResult:
    fills: list[Fill] = field(default_factory=list)
    marks: list[tuple[int, float, int, float]] = field(default_factory=list)  # t, mid, inv, pnl
    orders_sent: int = 0
    cancels_sent: int = 0
    rejects: int = 0
    mid_t: array = field(default_factory=lambda: array("q"))
    mid_v: array = field(default_factory=lambda: array("d"))
    final_inv: int = 0
    tick_size: float = 1.0
    lot_size: float = 1.0


class Simulator:
    def __init__(self, cfg: SimConfig, strategy: Strategy):
        self.cfg = cfg
        self.strategy = strategy
        self.lat = int(cfg.latency_ms * 1e6)
        self.orders: list[Order] = []
        self.inv = 0                 # lots
        self.cash = 0.0              # ticks*lots
        self.res = SimResult()
        self._last_quote_t = -10**18
        self._next_mark = None
        # Trade volume printed at (side, px) not yet reflected in the book.
        self._pending_trade: dict[tuple[str, int], int] = {}

    # Core simulation loop
    def run(self, events: Iterable[BookEvent | TradeEvent], book_ref) -> SimResult:
        """``book_ref`` is a callable returning the replay's current book."""
        for ev in events:
            book = book_ref()
            if book.is_valid():
                self.step(ev, book)
        return self.finish(book_ref().inst)

    def step(self, ev: BookEvent | TradeEvent, book: OrderBook) -> None:
        """Process one market event (the book already reflects it)."""
        t = ev.t
        if self.cfg.cancel_on_gap and isinstance(ev, BookEvent) and ev.snapshot:
            # Cancel-on-disconnect: never fill orders left resting through an outage.
            self.orders.clear()
            self._pending_trade.clear()
        self._activate_and_cancel(t, book)
        if isinstance(ev, TradeEvent):
            self._on_trade(ev)
        else:
            self._on_book(ev, book)
        self._cross_check(t, book)
        self.strategy.observe(ev, book)
        if self.cfg.record_mids and isinstance(ev, BookEvent):
            self.res.mid_t.append(t)
            self.res.mid_v.append(book.mid())
        if t - self._last_quote_t >= self.cfg.min_requote_ms * 1e6:
            q = self.strategy.quote(t, book, self.inv)
            if q is not None:
                self._requote(t, q)
        self._mark(t, book)

    def finish(self, inst) -> SimResult:
        self.res.final_inv = self.inv
        self.res.tick_size = 10 ** -inst.price_precision
        self.res.lot_size = 10 ** -inst.qty_precision
        return self.res

    def _activate_and_cancel(self, t: int, book: OrderBook) -> None:
        keep = []
        for o in self.orders:
            if o.cancel_at is not None and t >= o.cancel_at:
                continue  # cancel acknowledged
            if not o.live and t >= o.live_at:
                # Post-only check against the book at arrival.
                if (o.side == "bid" and book.best_ask is not None and o.px >= book.best_ask) or \
                   (o.side == "ask" and book.best_bid is not None and o.px <= book.best_bid):
                    self.res.rejects += 1
                    continue
                o.live = True
                o.queue_ahead = float(book.size_at(o.side, o.px))
            keep.append(o)
        self.orders = keep

    def _on_trade(self, ev: TradeEvent) -> None:
        # Taker buy consumes asks; taker sell consumes bids.
        hit = "ask" if ev.side == "buy" else "bid"
        self._pending_trade[(hit, ev.px)] = self._pending_trade.get((hit, ev.px), 0) + ev.qty
        for o in self.orders:
            if not o.live or o.side != hit or o.qty == 0:
                continue
            through = (hit == "bid" and ev.px < o.px) or (hit == "ask" and ev.px > o.px)
            if through:
                # Market traded through our price: we would have been filled first.
                self._fill(ev.t, o, o.qty, "through")
            elif ev.px == o.px:
                vol = ev.qty - o.queue_ahead
                o.queue_ahead = max(0.0, o.queue_ahead - ev.qty)
                if vol > 0:
                    self._fill(ev.t, o, min(o.qty, int(vol)), "queue")

    def _on_book(self, ev: BookEvent, book: OrderBook) -> None:
        for side, px, old, new in ev.changes:
            if new >= old:
                continue
            dec = old - new
            key = (side, px)
            traded = min(dec, self._pending_trade.pop(key, 0))
            cancelled = dec - traded
            if cancelled <= 0:
                continue
            for o in self.orders:
                if o.live and o.side == side and o.px == px and old > 0:
                    # Uniform-cancel model: share of cancels that were ahead of us.
                    o.queue_ahead = max(0.0, o.queue_ahead - cancelled * (o.queue_ahead / old))
                    o.queue_ahead = min(o.queue_ahead, float(new))
        if ev.snapshot:
            self._pending_trade.clear()

    def _cross_check(self, t: int, book: OrderBook) -> None:
        """If the opposite side now sits at/through our price, we were taken."""
        for o in self.orders:
            if not self.cfg.cross_fills or not o.live or o.qty == 0:
                continue
            if o.side == "bid" and book.best_ask is not None and book.best_ask <= o.px:
                self._fill(t, o, o.qty, "cross")
            elif o.side == "ask" and book.best_bid is not None and book.best_bid >= o.px:
                self._fill(t, o, o.qty, "cross")
        self.orders = [o for o in self.orders if o.qty > 0]

    def _fill(self, t: int, o: Order, qty: int, reason: str) -> None:
        # Respect the inventory limit even for in-flight orders.
        lim = self.cfg.max_inventory_lots
        if o.side == "bid":
            qty = min(qty, max(0, lim - self.inv))
        else:
            qty = min(qty, max(0, lim + self.inv))
        if qty <= 0:
            o.qty = 0
            return
        o.qty -= qty
        sign = 1 if o.side == "bid" else -1
        self.inv += sign * qty
        self.cash -= sign * o.px * qty
        self.res.fills.append(Fill(t, o.side, o.px, qty, self._mid, self.inv, reason))

    def _requote(self, t: int, q: Quote) -> None:
        changed = False
        for side, px in (("bid", q.bid_px), ("ask", q.ask_px)):
            mine = [o for o in self.orders if o.side == side and o.cancel_at is None]
            if mine and px is not None and all(o.px == px for o in mine):
                continue
            for o in mine:
                o.cancel_at = t + self.lat
                self.res.cancels_sent += 1
                changed = True
            if px is not None:
                self.orders.append(Order(side, px, self.cfg.order_lots, t + self.lat))
                self.res.orders_sent += 1
                changed = True
        if changed:
            self._last_quote_t = t

    _mid: float = 0.0

    def _mark(self, t: int, book: OrderBook) -> None:
        self._mid = book.mid()
        if self._next_mark is None:
            self._next_mark = t
        if t >= self._next_mark:
            pnl = self.cash + self.inv * self._mid  # fee-free; see metrics.py
            self.res.marks.append((t, self._mid, self.inv, pnl))
            self._next_mark = t + int(self.cfg.mark_every_ms * 1e6)


def run_many(sims: list[Simulator], events: Iterable[BookEvent | TradeEvent],
             book_ref, t_start: int | None = None, t_end: int | None = None,
             observers: Iterable = ()) -> list[SimResult]:
    """Feed one event stream to many simulators (one parse, many strategies).

    Events outside ``[t_start, t_end)`` still update the replay's book but are
    not traded on. The mid series is recorded once and shared by every result.
    ``observers`` (objects with ``step(ev, book)``) see the same events.
    """
    observers = list(observers)
    for s in sims:
        s.cfg.record_mids = False
    mid_t, mid_v = array("q"), array("d")
    for ev in events:
        if t_start is not None and ev.t < t_start:
            continue
        if t_end is not None and ev.t >= t_end:
            break
        book = book_ref()
        if not book.is_valid():
            continue
        if isinstance(ev, BookEvent):
            mid_t.append(ev.t)
            mid_v.append(book.mid())
        for s in sims:
            s.step(ev, book)
        for o in observers:
            o.step(ev, book)
    inst = book_ref().inst
    out = []
    for s in sims:
        r = s.finish(inst)
        r.mid_t, r.mid_v = mid_t, mid_v
        out.append(r)
    return out
