"""Walk-forward evaluation over a multi-day recording.

    python -m mmsim.walkforward --data data/long --train-hours 4 --test-hours 24

Each fold re-fits everything on a training window and then trades the next,
unseen window with those parameters frozen:

    fold 0: |-train 4h-|------------ test 24h ------------|
    fold 1:                                    |-train 4h-|------------ test 24h ------------|

(fold 1 trains on the last 4 hours of fold 0's test window, all in its past).

For every fold the same pipeline as ``experiment.py`` runs (same grids, same
quoting obligation, same pick rule), but streaming: each window is parsed once
and all strategies trade it side by side (``sim.run_many``), so a full day of
data never has to sit in memory.

Per fold and strategy we store PnL and notional in fixed time buckets (hourly
by default). Fees are linear in notional, so any fee level can be applied
afterwards. ``python -m mmsim.walkforward_report`` turns the fold files into
bootstrap confidence intervals and charts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .experiment import GAMMAS, K_MULTS, THRESHOLD_MULTS, make_strategies, pick
from .features import FeatureTracker
from .metrics import markout_curve, summarize
from .replay import KrakenReplay
from .research import DatasetBuilder, evaluate_alpha, fit_alpha
from .sim import SimConfig, Simulator, run_many
from .strategies import AlphaAS, AlphaTouch, AvellanedaStoikov, TouchQuoter, calibrate_k

MAX_LABEL_LAG_S = 5.0   # drop alpha labels that would span a feed outage
HOUR_NS = 3_600 * 10**9
_STAMP = re.compile(r"kraken_(\d{8}T\d{6}Z)\.jsonl\.gz$")


# ---------------------------------------------------------------- files & folds

def list_files(data_dir: str | Path) -> list[tuple[int, Path]]:
    """Recording files with their start time (ns, from the file name), sorted."""
    out = []
    for p in Path(data_dir).glob("kraken_*.jsonl.gz"):
        m = _STAMP.search(p.name)
        if m:
            dt = datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            out.append((int(dt.timestamp()) * 10**9, p))
    return sorted(out)


def files_for(files: list[tuple[int, Path]], t_start: int, t_end: int) -> list[Path]:
    """Files that can contain events in [t_start, t_end).

    A file runs from its start stamp to the next file's start stamp (the last
    one is open-ended). Every file begins with fresh snapshots, so any
    contiguous subset replays on its own.
    """
    picked = []
    for i, (s, p) in enumerate(files):
        end = files[i + 1][0] if i + 1 < len(files) else float("inf")
        if s < t_end and end > t_start:
            picked.append(p)
    return picked


def make_folds(t_first: int, t_last: int, train_h: float, test_h: float,
               step_h: float | None = None) -> list[tuple[int, int, int]]:
    """(train_start, test_start, test_end) for every full fold inside the data."""
    step = int((step_h or test_h) * HOUR_NS)
    tr, te = int(train_h * HOUR_NS), int(test_h * HOUR_NS)
    folds, a = [], t_first
    while a + tr + te <= t_last:
        folds.append((a, a + tr, a + tr + te))
        a += step
    return folds


# ---------------------------------------------------------------- one fold

def _stream(files, symbol, sims, t0, t1, observers=()):
    rep = KrakenReplay(files, symbol)
    res = run_many(sims, iter(rep), lambda: rep.book, t0, t1, observers)
    return res, rep


def _dataset(files, symbol, t0, t1):
    b = DatasetBuilder()
    _, rep = _stream(files, symbol, [], t0, t1, [b])
    return b.result(rep.inst), rep


def bucket_series(res, t_start: int, t_end: int, bucket_ns: int):
    """Gross PnL and notional traded (USD) per time bucket of the window."""
    usd = res.tick_size * res.lot_size
    edges = np.arange(t_start, t_end + 1, bucket_ns)
    if edges[-1] < t_end:
        edges = np.append(edges, t_end)
    if res.marks:
        m = np.asarray(res.marks)
        i = np.searchsorted(m[:, 0], edges[1:], side="right") - 1
        cum = np.where(i >= 0, m[np.maximum(i, 0), 3] * usd, 0.0)
        cum[-1] = m[-1, 3] * usd   # last bucket closes on the final mark
    else:
        cum = np.zeros(len(edges) - 1)
    pnl = np.diff(np.concatenate([[0.0], cum]))
    notional = np.zeros(len(edges) - 1)
    for f in res.fills:
        k = min(max(np.searchsorted(edges, f.t, side="right") - 1, 0), len(notional) - 1)
        notional[k] += f.px * f.qty * usd
    return pnl.tolist(), notional.tolist()


def _sim(strat, lots, max_inv):
    return Simulator(SimConfig(order_lots=lots, max_inventory_lots=max_inv,
                               cancel_on_gap=True), strat)


def run_fold(symbol: str, data_dir: str, fold: tuple[int, int, int], idx: int,
             notional: float = 100.0, max_inv_orders: int = 5, horizon_s: float = 1.0,
             tau_s: float = 30.0, min_fill_frac: float = 0.1,
             bucket_min: float = 60.0) -> dict:
    t_tr, t_te, t_end = fold
    files = list_files(data_dir)
    clock = time.time()

    # 1. Train: features, alpha, k, sizing.
    tr_files = files_for(files, t_tr, t_te)
    ds_tr, rep = _dataset(tr_files, symbol, t_tr, t_te)
    tick = 10 ** -rep.inst.price_precision
    mid_px = float(np.median(ds_tr.mid)) * tick
    lots = max(1, round(notional / mid_px / ds_tr.lot))
    max_inv = lots * max_inv_orders
    alpha = fit_alpha(ds_tr, horizon_s, max_lag_s=MAX_LABEL_LAG_S)
    _, k = calibrate_k(ds_tr.trade_dist, ds_tr.duration_s)

    # 2. Train grid: every candidate trades the train window in one pass.
    pred_sd = float(np.std(ds_tr.X @ alpha.coef))
    cands = {("touch",): TouchQuoter(lots, max_inv)}
    for g in GAMMAS:
        cands[("theory", g)] = AvellanedaStoikov(lots, max_inv, gamma=g, k=k, tau_s=tau_s,
                                                 feats=FeatureTracker())
        for km in K_MULTS:
            kw = dict(gamma=g, k=k * km, tau_s=tau_s, feats=FeatureTracker())
            cands[("as", g, km)] = AvellanedaStoikov(lots, max_inv, **kw)
            kw = dict(gamma=g, k=k * km, tau_s=tau_s, feats=FeatureTracker())
            cands[("alpha_as", g, km)] = AlphaAS(lots, max_inv, coef=alpha.coef,
                                                 intercept=alpha.intercept, **kw)
    for m in THRESHOLD_MULTS:
        thr = round(m * pred_sd, 5)
        cands[("thr", thr)] = AlphaTouch(lots, max_inv, coef=alpha.coef,
                                         intercept=alpha.intercept, threshold=thr,
                                         feats=FeatureTracker())
    keys = list(cands)
    results, _ = _stream(tr_files, symbol, [_sim(cands[k_], lots, max_inv) for k_ in keys],
                         t_tr, t_te)
    scores = {}
    for k_, r in zip(keys, results):
        s = summarize(r)
        scores[k_] = (s.get("total_pnl", 0.0), s["fills"])
    min_fills = max(5, int(min_fill_frac * scores[("touch",)][1]))
    sub = lambda tag: {k_[1:]: v for k_, v in scores.items() if k_[0] == tag}
    params = {"k": k, "tau_s": tau_s,
              "alpha": {"coef": alpha.coef.tolist(), "intercept": alpha.intercept,
                        "horizon_s": horizon_s},
              "gamma_theory": pick(sub("theory"), min_fills, False)[0]}
    params["gamma"], params["k_mult"] = pick(sub("as"), min_fills, True)
    params["gamma_alpha"], params["k_mult_alpha"] = pick(sub("alpha_as"), min_fills, True)
    params["threshold"] = pick(sub("thr"), min_fills, True)[0]
    params["min_fills_train"] = min_fills

    # 3. Test: frozen parameters, all strategies + alpha scoring in one pass.
    te_files = files_for(files, t_te, t_end)
    makers = make_strategies(params, lots, max_inv)
    names = list(makers)
    b = DatasetBuilder()
    test_res, rep = _stream(te_files, symbol, [_sim(makers[n](), lots, max_inv) for n in names],
                            t_te, t_end, [b])
    alpha_test = evaluate_alpha(alpha, b.result(rep.inst), MAX_LABEL_LAG_S).table()
    bucket_ns = int(bucket_min * 60 * 10**9)
    ts = np.concatenate([[t_te], np.asarray(test_res[0].mid_t), [t_end]])
    dt = np.diff(ts) / 1e9
    missing_min = float(dt[dt > 60].sum() / 60)
    strategies = {}
    for n, r in zip(names, test_res):
        s = summarize(r)
        pnl_b, not_b = bucket_series(r, t_te, t_end, bucket_ns)
        reasons = {}
        for f in r.fills:
            reasons[f.reason] = reasons.get(f.reason, 0) + 1
        strategies[n] = {"summary": s, "bucket_pnl": pnl_b, "bucket_notional": not_b,
                         "markout_ticks": markout_curve(r), "fill_reasons": reasons}

    st = rep.stats
    return {"symbol": symbol, "fold": idx,
            "train": [t_tr, t_te], "test": [t_te, t_end],
            "train_utc": [_utc(t_tr), _utc(t_te)], "test_utc": [_utc(t_te), _utc(t_end)],
            "bucket_min": bucket_min,
            "sizing": {"order_qty": lots * ds_tr.lot, "max_inventory": max_inv * ds_tr.lot,
                       "mid": mid_px, "notional_usd": notional},
            "test_data": {"checksum_ok": st.checksum_ok, "checksum_fail": st.checksum_fail,
                          "gaps": st.gaps, "missing_min": round(missing_min, 1), "files": [p.name for p in te_files]},
            "params": params, "alpha_test": alpha_test,
            "strategies": strategies, "seconds": round(time.time() - clock, 1)}


def _utc(t_ns: int) -> str:
    return datetime.fromtimestamp(t_ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _job(args):
    symbol, data, fold, i, kw, out = args
    os.nice(10)  # the live recorder timestamps on receipt: don't starve it
    r = run_fold(symbol, data, fold, i, **kw)
    path = Path(out) / symbol.replace("/", "_") / f"fold_{i:02d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r))
    return symbol, i, r["seconds"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/long")
    ap.add_argument("--symbols", nargs="+",
                    default=["BTC/USD", "ETH/USD", "SOL/USD", "LINK/USD", "XRP/USD"])
    ap.add_argument("--train-hours", type=float, default=4.0)
    ap.add_argument("--test-hours", type=float, default=24.0)
    ap.add_argument("--step-hours", type=float, default=None, help="default: test-hours")
    ap.add_argument("--bucket-min", type=float, default=60.0)
    ap.add_argument("--notional", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/walkforward")
    ap.add_argument("--skip-done", action="store_true", help="keep fold files that exist")
    a = ap.parse_args()

    files = list_files(a.data)
    if len(files) < 2:
        raise SystemExit(f"need at least 2 recording files in {a.data}")
    # The last file's end is its last line; approximate with one rotation period.
    period = int(np.median(np.diff([s for s, _ in files])))
    # Don't run into a file that is still being written.
    t_first, t_last = files[0][0], min(files[-1][0] + period, time.time_ns())
    folds = make_folds(t_first, t_last, a.train_hours, a.test_hours, a.step_hours)
    if not folds:
        raise SystemExit(f"{(t_last - t_first) / HOUR_NS:.1f} h of data: too short for "
                         f"{a.train_hours} h train + {a.test_hours} h test")
    print(f"{len(files)} files, {(t_last - t_first) / HOUR_NS:.1f} h -> {len(folds)} folds "
          f"x {len(a.symbols)} symbols", flush=True)
    kw = {"notional": a.notional, "bucket_min": a.bucket_min}
    jobs = []
    for sym in a.symbols:
        for i, f in enumerate(folds):
            path = Path(a.out) / sym.replace("/", "_") / f"fold_{i:02d}.json"
            if a.skip_done and path.exists():
                continue
            path.unlink(missing_ok=True)
            jobs.append((sym, a.data, f, i, kw, a.out))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for fut in as_completed([ex.submit(_job, j) for j in jobs]):
            sym, i, sec = fut.result()
            print(f"  done {sym} fold {i} ({sec:.0f}s)", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "config.json").write_text(json.dumps(
        {"data": a.data, "train_hours": a.train_hours, "test_hours": a.test_hours,
         "step_hours": a.step_hours or a.test_hours, "bucket_min": a.bucket_min,
         "notional": a.notional, "folds": len(folds), "symbols": a.symbols}, indent=1))


if __name__ == "__main__":
    main()
