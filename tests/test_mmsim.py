import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from mmsim.book import Instrument, OrderBook
from mmsim.metrics import summarize
from mmsim.replay import BookEvent, CachedReplay, KrakenReplay, TradeEvent
from mmsim.sim import Quote, SimConfig, Simulator
from mmsim.strategies import calibrate_k

FIXTURE = Path(__file__).parent / "fixtures" / "kraken_sample.jsonl.gz"
MS = 1_000_000
INST = Instrument("TEST", 2, 0)


# Book
def test_book_basics():
    b = OrderBook(INST, depth=3)
    for px, sz in [(100, 5), (99, 2), (98, 1), (97, 9)]:
        b.set_level("bid", px, sz)
    for px, sz in [(101, 1), (102, 4)]:
        b.set_level("ask", px, sz)
    b.truncate()
    assert b.best_bid == 100 and b.best_ask == 101
    assert 97 not in b.bids  # beyond depth 3
    assert b.mid() == 100.5
    assert b.microprice() == pytest.approx((100 * 1 + 101 * 5) / 6)
    assert b.imbalance(1) == pytest.approx((5 - 1) / 6)
    b.set_level("bid", 100, 0)
    assert b.best_bid == 99


def test_instrument_exact_decimal():
    inst = Instrument("X", 1, 8)
    assert inst.to_ticks(Decimal("60652.7")) == 606527
    assert inst.to_lots(Decimal("0.00081828")) == 81828


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
@pytest.mark.parametrize("sym", ["BTC/USD", "ETH/USD"])
def test_replay_matches_exchange_checksum(sym):
    r = KrakenReplay([FIXTURE], sym)
    n = sum(1 for _ in r)
    assert n > 100
    assert r.stats.checksum_fail == 0
    assert r.stats.checksum_ok > 100


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_cached_replay_reproduces_validated_book():
    live = KrakenReplay([FIXTURE], "BTC/USD")
    sums_live = [live.book.checksum() for ev in live if isinstance(ev, BookEvent)]
    cached = CachedReplay(KrakenReplay([FIXTURE], "BTC/USD"))
    sums_cached = [cached.book.checksum() for ev in cached if isinstance(ev, BookEvent)]
    assert sums_live == sums_cached
    t0, t1 = cached.t_range
    half = cached.slice((t0 + t1) // 2, t1 + 1)
    sl = [half.book.checksum() for ev in half if isinstance(ev, BookEvent)]
    assert sl[-1] == sums_cached[-1]


# Simulator
class Scripted:
    """Strategy that posts a fixed quote once."""
    def __init__(self, bid=None, ask=None):
        self.q = Quote(bid, ask)
        self.sent = False

    def observe(self, ev, book):
        pass

    def quote(self, t, book, inv):
        if self.sent:
            return None
        self.sent = True
        return self.q


class FakeFeed:
    """Drive the simulator with hand-written book changes and trades."""
    def __init__(self):
        self.book = OrderBook(INST, depth=10)
        self.events = []

    def level(self, t, side, px, sz, snapshot=False):
        def apply(b=self.book):
            old = b.size_at(side, px)
            b.set_level(side, px, sz)
            return BookEvent(t * MS, [(side, px, old, sz)], snapshot)
        self.events.append(apply)

    def trade(self, t, side, px, qty):
        self.events.append(lambda: TradeEvent(t * MS, side, px, qty))

    def __iter__(self):
        for f in self.events:
            yield f()


def run(feed, strat, latency_ms=10, order=1, max_inv=10):
    cfg = SimConfig(order_lots=order, max_inventory_lots=max_inv,
                    latency_ms=latency_ms, min_requote_ms=0, mark_every_ms=1)
    sim = Simulator(cfg, strat)
    return sim, sim.run(iter(feed), lambda: feed.book)


def base_feed():
    f = FakeFeed()
    f.level(0, "bid", 100, 5, snapshot=True)
    f.level(0, "ask", 101, 5)
    return f


def test_joins_back_of_queue_and_fills_only_after_queue_ahead_trades():
    f = base_feed()
    f.level(20, "ask", 101, 5)            # tick to let order go live (t=10ms)
    f.trade(30, "sell", 100, 3)           # 3 of 5 ahead consumed
    f.level(30, "bid", 100, 2)
    f.trade(40, "sell", 100, 2)           # remaining 2 ahead consumed, none for us
    f.level(40, "bid", 100, 0)
    f.level(41, "bid", 100, 3)            # refill so book stays valid
    sim, res = run(f, Scripted(bid=100))
    assert res.fills == []
    f2 = base_feed()
    f2.level(20, "ask", 101, 5)
    f2.trade(30, "sell", 100, 6)          # 5 ahead + 1 for us
    sim, res = run(f2, Scripted(bid=100))
    assert len(res.fills) == 1 and res.fills[0].reason == "queue"
    assert sim.inv == 1


def test_cancels_ahead_advance_queue_proportionally():
    f = base_feed()
    f.level(20, "bid", 100, 1)            # 4 of 5 cancelled (not traded)
    f.trade(30, "sell", 100, 2)           # 1 ahead + 1 for us
    sim, res = run(f, Scripted(bid=100))
    # queue_ahead after cancel = 5 - 4*(5/5) = 1 -> fill 1
    assert len(res.fills) == 1


def test_trade_volume_is_not_double_counted_as_cancel():
    f = base_feed()
    f.level(20, "ask", 101, 5)
    f.trade(30, "sell", 100, 2)           # trade prints first...
    f.level(30, "bid", 100, 3)            # ...then the book reflects it
    f.trade(40, "sell", 100, 3)           # exactly the rest of the queue ahead
    sim, res = run(f, Scripted(bid=100))
    assert res.fills == []


def test_trade_through_fills_fully():
    f = base_feed()
    f.level(20, "ask", 101, 5)
    f.trade(30, "sell", 99, 1)            # printed below our bid
    sim, res = run(f, Scripted(bid=100))
    assert [x.reason for x in res.fills] == ["through"]


def test_latency_order_not_live_before_arrival():
    f = base_feed()
    f.trade(5, "sell", 99, 1)             # before order arrives (latency 10ms)
    f.level(20, "ask", 101, 5)
    sim, res = run(f, Scripted(bid=100), latency_ms=10)
    assert res.fills == []


def test_post_only_reject_when_crossing():
    f = base_feed()
    f.level(20, "ask", 101, 5)
    sim, res = run(f, Scripted(bid=101))  # would cross the ask
    assert res.rejects == 1 and res.fills == []


def test_cross_fill_when_book_moves_through_our_quote():
    f = base_feed()
    f.level(20, "ask", 101, 5)
    f.level(30, "bid", 99, 4)
    f.level(30, "bid", 100, 0)            # bids ahead of us leave
    f.level(30, "ask", 100, 1)            # someone offers at our bid
    sim, res = run(f, Scripted(bid=100))
    assert res.fills and res.fills[0].reason == "cross"


def test_inventory_limit_respected():
    f = base_feed()
    f.level(20, "ask", 101, 5)
    f.trade(30, "sell", 99, 1)
    sim, res = run(f, Scripted(bid=100), order=5, max_inv=2)
    assert sim.inv == 2


def test_pnl_identity_spread_plus_inventory():
    f = base_feed()
    f.level(20, "ask", 101, 5)
    f.trade(30, "sell", 99, 1)            # we buy 1 @ 100, mid was 100.5
    f.level(40, "bid", 103, 1)            # mid moves up
    f.level(40, "ask", 104, 1)
    f.level(50, "ask", 101, 0)
    sim, res = run(f, Scripted(bid=100))
    s = summarize(res)
    assert s["spread_capture"] == pytest.approx(0.5 * 0.01)
    assert s["total_pnl"] == pytest.approx(s["spread_capture"] + s["inventory_pnl"])
    # final mid = (103+104)/2 = 103.5 -> pnl = 3.5 ticks * 0.01
    assert s["total_pnl"] == pytest.approx(0.035)


def test_fees_are_applied_in_metrics():
    f = base_feed()
    f.level(20, "ask", 101, 5)
    f.trade(30, "sell", 99, 1)
    f.level(40, "ask", 101, 5)
    sim, res = run(f, Scripted(bid=100))
    s0, s1 = summarize(res, 0.0), summarize(res, 10.0)
    assert s0["total_pnl"] - s1["total_pnl"] == pytest.approx(1.00 * 10e-4)


def test_calibrate_k_recovers_exponential_decay():
    rng = np.random.default_rng(0)
    d = rng.exponential(1 / 0.8, size=200_000)
    A, k = calibrate_k(d, duration_s=1000.0)
    assert k == pytest.approx(0.8, rel=0.05)


# Walk-forward
from mmsim.sim import run_many  # noqa: E402
from mmsim.stats import block_indices, bootstrap_total  # noqa: E402
from mmsim.strategies import TouchQuoter  # noqa: E402
from mmsim.walkforward import bucket_series, files_for, make_folds  # noqa: E402

H = 3_600 * 10**9


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_run_many_matches_separate_runs():
    rep = CachedReplay(KrakenReplay([FIXTURE], "BTC/USD"))
    cfg = lambda: SimConfig(order_lots=1, max_inventory_lots=5)
    solo = Simulator(cfg(), TouchQuoter(1, 5)).run(iter(rep), lambda: rep.book)
    many = run_many([Simulator(cfg(), TouchQuoter(1, 5)), Simulator(cfg(), TouchQuoter(2, 6))],
                    iter(rep), lambda: rep.book)
    assert [(f.t, f.px, f.qty) for f in many[0].fills] == [(f.t, f.px, f.qty) for f in solo.fills]
    assert many[0].marks == solo.marks
    assert list(many[0].mid_v) == list(solo.mid_v)
    a, b = summarize(many[0]), summarize(solo)
    assert json.dumps(a) == json.dumps(b)  # NaN-safe equality


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_bucket_series_adds_up():
    rep = CachedReplay(KrakenReplay([FIXTURE], "BTC/USD"))
    res = Simulator(SimConfig(order_lots=1, max_inventory_lots=5), TouchQuoter(1, 5)).run(
        iter(rep), lambda: rep.book)
    t0, t1 = rep.t_range
    pnl, notional = bucket_series(res, t0, t1 + 1, (t1 - t0) // 7 + 1)
    s = summarize(res)
    assert len(pnl) == len(notional) >= 7
    assert sum(pnl) == pytest.approx(s["total_pnl"], abs=1e-6)
    assert sum(notional) == pytest.approx(s["notional_traded"], abs=0.01)


def test_make_folds_are_disjoint_and_in_range():
    folds = make_folds(0, 100 * H, train_h=4, test_h=24)
    assert len(folds) == 4
    for tr, te, end in folds:
        assert te - tr == 4 * H and end - te == 24 * H and end <= 100 * H
    assert all(folds[i][2] == folds[i + 1][1] for i in range(len(folds) - 1))  # tests tile time
    assert make_folds(0, 10 * H, 4, 24) == []


def test_files_for_window():
    files = [(i * H // 2, Path(f"f{i}")) for i in range(6)]  # 30-minute files
    assert [p.name for p in files_for(files, H, 2 * H)] == ["f2", "f3"]
    assert [p.name for p in files_for(files, int(1.2 * H), int(1.3 * H))] == ["f2"]
    assert [p.name for p in files_for(files, 10 * H, 11 * H)] == ["f5"]  # last is open-ended


def test_block_bootstrap():
    idx = block_indices(10, 3, 200, seed=0)
    assert idx.shape == (200, 10) and idx.min() >= 0 and idx.max() <= 9
    assert np.all((np.diff(idx[:, :3], axis=1) % 10) == 1)  # first block is consecutive
    x = np.random.default_rng(1).normal(1.0, 1.0, 400)
    tot, (lo, hi), p_pos = bootstrap_total(x, block=5, n_boot=2000)
    assert lo < tot < hi and p_pos > 0.99
    assert 50 < hi - lo < 110  # iid theory: 2 * 1.96 * sqrt(400) = 78


@pytest.mark.parametrize("cancel,fills", [(False, 1), (True, 0)])
def test_orders_do_not_survive_a_feed_gap(cancel, fills):
    b = OrderBook(INST, depth=5)
    b.set_level("bid", 100, 5)
    b.set_level("ask", 102, 5)
    sim = Simulator(SimConfig(1, 5, latency_ms=1, cancel_on_gap=cancel), Scripted(bid=100))
    sim.step(BookEvent(0, [], True), b)
    sim.step(BookEvent(10 * MS, [], False), b)   # order goes live
    b.clear()                                    # feed drops; market is lower on resync
    b.set_level("bid", 90, 5)
    b.set_level("ask", 92, 5)
    sim.step(BookEvent(3_600_000 * MS, [], True), b)
    assert len(sim.res.fills) == fills


def test_alpha_labels_do_not_span_outage():
    from mmsim.research import Dataset, future_change
    t = np.array([0, 1, 2, 3600, 3601]) * 10**9
    ds = Dataset(t, np.zeros((5, 5)), np.array([1., 2, 3, 50, 51]), np.ones(5),
                 np.array([]), 1.0, 1.0, 1.0, 1.0)
    y = future_change(ds, 1.0, max_lag_s=5)
    assert np.isnan(y[[2, 4]]).all() and y[[0, 1, 3]].tolist() == [1, 1, 1]
    assert future_change(ds, 1.0)[2] == 47
