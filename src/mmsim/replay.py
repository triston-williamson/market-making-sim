"""Replay recorded Kraken v2 files into a validated order book event stream.

The replay rebuilds the L2 book from snapshot + incremental updates and checks
every update against the exchange's CRC32 checksum. A mismatch means our book
differs from Kraken's; the book is then marked invalid until the next snapshot.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Iterable, Iterator

from .book import Instrument, OrderBook


@dataclass(slots=True)
class BookEvent:
    t: int                                   # local receive time, ns
    changes: list[tuple[str, int, int, int]]  # (side, px, old_sz, new_sz)
    snapshot: bool = False


@dataclass(slots=True)
class TradeEvent:
    t: int
    side: str   # taker side: "buy" lifts the ask, "sell" hits the bid
    px: int     # ticks
    qty: int    # lots


@dataclass
class ReplayStats:
    updates: int = 0
    snapshots: int = 0
    checksum_ok: int = 0
    checksum_fail: int = 0
    trades: int = 0
    gaps: int = 0


def _lines(files: Iterable[Path]) -> Iterator[tuple[int, str]]:
    for f in files:
        opener = gzip.open if str(f).endswith(".gz") else open
        with opener(f, "rt") as fh:
            try:
                for line in fh:
                    t, _, raw = line.partition("\t")
                    if raw:
                        yield int(t), raw
            except EOFError:  # file still being written / truncated gzip
                pass


class KrakenReplay:
    """Iterate ``BookEvent``/``TradeEvent`` for one symbol.

    ``self.book`` always reflects the state *after* the last yielded BookEvent.
    Events are only yielded while the book is valid (checksum agrees).
    """

    def __init__(self, files: Iterable[Path], symbol: str, depth: int = 25,
                 verify: bool = True):
        self.files = [Path(f) for f in files]
        self.symbol = symbol
        self.depth = depth
        self.verify = verify
        self.inst: Instrument | None = None
        self.book: OrderBook | None = None
        self.valid = False
        self._resync = True
        self.stats = ReplayStats()

    def __iter__(self) -> Iterator[BookEvent | TradeEvent]:
        sym = self.symbol
        for t, raw in _lines(self.files):
            if sym not in raw and '"instrument"' not in raw[:30] and "mmsim_gap" not in raw:
                continue
            msg = json.loads(raw, parse_float=Decimal)
            ch = msg.get("channel")
            if ch == "instrument":
                for p in msg.get("data", {}).get("pairs", []):
                    if p["symbol"] == sym and self.inst is None:
                        self.inst = Instrument(sym, int(p["price_precision"]),
                                               int(p["qty_precision"]))
                        self.book = OrderBook(self.inst, self.depth)
                continue
            if ch == "mmsim_gap":
                self.stats.gaps += 1
                self.valid = False
                self._resync = True
                continue
            if self.book is None:
                continue
            if ch == "book":
                yield from self._on_book(t, msg)
            elif ch == "trade" and msg.get("type") == "update":
                if not self.valid:
                    continue
                for d in msg["data"]:
                    if d["symbol"] != sym:
                        continue
                    self.stats.trades += 1
                    yield TradeEvent(t, d["side"], self.inst.to_ticks(d["price"]),
                                     self.inst.to_lots(d["qty"]))

    def _on_book(self, t: int, msg: dict) -> Iterator[BookEvent]:
        book, inst = self.book, self.inst
        for d in msg["data"]:
            if d["symbol"] != self.symbol:
                continue
            snap = msg["type"] == "snapshot"
            changes: list[tuple[str, int, int, int]] = []
            if snap:
                self.stats.snapshots += 1
                book.clear()
            for side, key in (("bid", "bids"), ("ask", "asks")):
                for lvl in d.get(key, []):
                    px, sz = inst.to_ticks(lvl["price"]), inst.to_lots(lvl["qty"])
                    old = book.size_at(side, px)
                    book.set_level(side, px, sz)
                    changes.append((side, px, old, sz))
            # Levels pushed out of the subscribed depth are dropped silently;
            # record them as changes so consumers see the true book diff.
            if len(book.bids) > self.depth or len(book.asks) > self.depth:
                before_b, before_a = dict(book.bids), dict(book.asks)
                book.truncate()
                for p in before_b.keys() - book.bids.keys():
                    changes.append(("bid", p, before_b[p], 0))
                for p in before_a.keys() - book.asks.keys():
                    changes.append(("ask", p, before_a[p], 0))
            if not snap:
                self.stats.updates += 1
            if self.verify and "checksum" in d:
                if book.checksum() == int(d["checksum"]):
                    self.stats.checksum_ok += 1
                    self.valid = True
                else:
                    self.stats.checksum_fail += 1
                    self.valid = False
            elif snap:
                self.valid = True
            if self.valid and book.is_valid():
                if self._resync:
                    # First valid book after a gap: emit full state so cached
                    # replays can rebuild without the skipped updates.
                    snap = True
                    changes = [("bid", p, 0, q) for p, q in book.bids.items()] + \
                              [("ask", p, 0, q) for p, q in book.asks.items()]
                    self._resync = False
                yield BookEvent(t, changes, snap)
            else:
                self._resync = True


class CachedReplay:
    """Parse once, replay many times (for parameter sweeps).

    Re-applies each event's level changes to a fresh book, so the book state is
    identical to the validated ``KrakenReplay`` without re-parsing JSON.
    """

    def __init__(self, replay: KrakenReplay):
        self.events = list(replay)
        self.inst = replay.inst
        self.depth = replay.depth
        self.stats = replay.stats
        self.book = OrderBook(self.inst, self.depth)

    def __iter__(self):
        self.book = OrderBook(self.inst, self.depth)
        book = self.book
        for ev in self.events:
            if isinstance(ev, BookEvent):
                if ev.snapshot:
                    book.clear()
                for side, px, _old, new in ev.changes:
                    book.set_level(side, px, new)
            yield ev

    def slice(self, t_start: int, t_end: int) -> "CachedReplay":
        """Events in [t_start, t_end), prefixed by a full-book snapshot."""
        out = object.__new__(CachedReplay)
        out.inst, out.depth, out.stats = self.inst, self.depth, self.stats
        out.book = OrderBook(self.inst, self.depth)
        evs, started = [], False
        state = OrderBook(self.inst, self.depth)
        for ev in self.events:
            if isinstance(ev, BookEvent):
                if ev.snapshot:
                    state.clear()
                for side, px, _o, new in ev.changes:
                    state.set_level(side, px, new)
            if ev.t < t_start:
                continue
            if ev.t >= t_end:
                break
            if not started:
                if not isinstance(ev, BookEvent):
                    continue
                full = [("bid", p, 0, q) for p, q in state.bids.items()] + \
                       [("ask", p, 0, q) for p, q in state.asks.items()]
                evs.append(BookEvent(ev.t, full, True))
                started = True
                continue
            evs.append(ev)
        out.events = evs
        return out

    @property
    def t_range(self) -> tuple[int, int]:
        return self.events[0].t, self.events[-1].t
