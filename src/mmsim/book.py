"""Price-level (L2) limit order book with Kraken CRC32 checksum validation.

Prices and sizes are stored as integers in ticks / lots so that the book is
exact (no float drift) and the checksum can be reproduced bit-for-bit.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(frozen=True)
class Instrument:
    symbol: str
    price_precision: int  # decimals in price
    qty_precision: int    # decimals in qty

    def to_ticks(self, price: Decimal) -> int:
        return int(price.scaleb(self.price_precision).to_integral_value())

    def to_lots(self, qty: Decimal) -> int:
        return int(qty.scaleb(self.qty_precision).to_integral_value())

    def px(self, ticks: int) -> float:
        return ticks / 10 ** self.price_precision

    def qty(self, lots: int) -> float:
        return lots / 10 ** self.qty_precision


@dataclass
class OrderBook:
    """Two-sided L2 book. ``bids``/``asks`` map price ticks -> size lots."""

    inst: Instrument
    depth: int = 25
    bids: dict[int, int] = field(default_factory=dict)
    asks: dict[int, int] = field(default_factory=dict)
    # Cached sorted price lists; rebuilt lazily when dirty.
    _bid_px: list[int] = field(default_factory=list)
    _ask_px: list[int] = field(default_factory=list)
    _dirty: bool = True

    # Mutation methods
    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self._dirty = True

    def set_level(self, side: str, px: int, sz: int) -> None:
        book = self.bids if side == "bid" else self.asks
        if sz == 0:
            book.pop(px, None)
        else:
            book[px] = sz
        self._dirty = True

    def truncate(self) -> None:
        """Drop levels beyond the subscribed depth (Kraken requires this)."""
        self._refresh()
        if len(self._bid_px) > self.depth:
            for p in self._bid_px[self.depth:]:
                del self.bids[p]
            self._bid_px = self._bid_px[: self.depth]
        if len(self._ask_px) > self.depth:
            for p in self._ask_px[self.depth:]:
                del self.asks[p]
            self._ask_px = self._ask_px[: self.depth]

    # Query methods
    def _refresh(self) -> None:
        if self._dirty:
            self._bid_px = sorted(self.bids, reverse=True)
            self._ask_px = sorted(self.asks)
            self._dirty = False

    def bid_levels(self, n: int | None = None) -> list[tuple[int, int]]:
        self._refresh()
        ps = self._bid_px if n is None else self._bid_px[:n]
        return [(p, self.bids[p]) for p in ps]

    def ask_levels(self, n: int | None = None) -> list[tuple[int, int]]:
        self._refresh()
        ps = self._ask_px if n is None else self._ask_px[:n]
        return [(p, self.asks[p]) for p in ps]

    @property
    def best_bid(self) -> int | None:
        self._refresh()
        return self._bid_px[0] if self._bid_px else None

    @property
    def best_ask(self) -> int | None:
        self._refresh()
        return self._ask_px[0] if self._ask_px else None

    def is_valid(self) -> bool:
        bb, ba = self.best_bid, self.best_ask
        return bb is not None and ba is not None and bb < ba

    def mid(self) -> float:
        return (self.best_bid + self.best_ask) / 2  # in ticks

    def microprice(self) -> float:
        """Size-weighted mid (Stoikov 2018 'weighted mid'), in ticks."""
        bb, ba = self.best_bid, self.best_ask
        qb, qa = self.bids[bb], self.asks[ba]
        return (bb * qa + ba * qb) / (qa + qb)

    def imbalance(self, levels: int = 1) -> float:
        """Order book imbalance in [-1, 1] over the top ``levels`` levels."""
        qb = sum(s for _, s in self.bid_levels(levels))
        qa = sum(s for _, s in self.ask_levels(levels))
        return (qb - qa) / (qb + qa) if qb + qa else 0.0

    def size_at(self, side: str, px: int) -> int:
        return (self.bids if side == "bid" else self.asks).get(px, 0)

    # Checksum methods
    def checksum(self) -> int:
        """Kraken v2 CRC32 over the top 10 asks (ascending) then top 10 bids.

        Each price and qty is printed at instrument precision, the decimal
        point removed and leading zeros stripped, then everything concatenated.
        Working in integer ticks/lots makes that simply ``str(int)``.
        """
        parts = []
        for p, q in self.ask_levels(10):
            parts.append(str(p))
            parts.append(str(q))
        for p, q in self.bid_levels(10):
            parts.append(str(p))
            parts.append(str(q))
        return zlib.crc32("".join(parts).encode())
