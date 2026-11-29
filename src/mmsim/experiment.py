"""End-to-end experiment: calibrate on train, evaluate out of sample.

    python -m mmsim.experiment --symbol SOL/USD --data data/raw_alt --notional 100

Pipeline
1. Replay + checksum-validate the recording, split by time (train | test).
2. Train: fit the short-horizon alpha model, calibrate A-S ``k`` from trade
   distances, grid-search ``gamma`` and the alpha-touch threshold.
3. Test: run every strategy once with the chosen parameters (no re-fitting).
4. Sensitivities on test: maker fee and latency.
5. Write ``results/<symbol>/summary.json`` and charts.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from .features import FEATURES, FeatureTracker
from .metrics import markout_curve, pnl_series, summarize
from .replay import CachedReplay, KrakenReplay
from .research import build_dataset, evaluate_alpha, fit_alpha
from .sim import SimConfig, Simulator
from .strategies import AlphaAS, AlphaTouch, AvellanedaStoikov, TouchQuoter, calibrate_k

FEE_GRID_BPS = [-1.0, 0.0, 0.5, 1.0, 2.5, 25.0]   # 25 bps = Kraken entry-tier maker
LATENCY_GRID_MS = [1, 10, 50, 200, 500]
GAMMAS = [0.01, 0.05, 0.1, 0.5, 1.0]
K_MULTS = [1, 3, 10, 30, 100]
THRESHOLD_MULTS = [0.25, 0.5, 1.0, 2.0, 4.0]   # x std of the train prediction


def pick(scores: dict, min_fills: int, obligation: bool):
    """Best train PnL among configs meeting the quoting obligation.

    ``scores`` maps config -> (pnl, fills). If nobody meets the obligation,
    take the most active configuration.
    """
    ok = {p: v for p, v in scores.items() if not obligation or v[1] >= min_fills}
    if not ok:
        return max(scores, key=lambda p: scores[p][1])
    return max(ok, key=lambda p: ok[p][0])


def run_strategy(replay: CachedReplay, strat, lots: int, max_inv: int,
                 latency_ms: float = 50.0, cross_fills: bool = True):
    cfg = SimConfig(order_lots=lots, max_inventory_lots=max_inv, latency_ms=latency_ms,
                    cross_fills=cross_fills)
    sim = Simulator(cfg, strat)
    return sim.run(iter(replay), lambda: replay.book)


def make_strategies(params: dict, lots: int, max_inv: int) -> dict:
    coef = np.array(params["alpha"]["coef"])
    icpt = params["alpha"]["intercept"]
    return {
        "touch": lambda: TouchQuoter(lots, max_inv),
        "as_theory": lambda: AvellanedaStoikov(
            lots, max_inv, gamma=params["gamma_theory"], k=params["k"], tau_s=params["tau_s"],
            feats=FeatureTracker(), name="as_theory"),
        "avellaneda_stoikov": lambda: AvellanedaStoikov(
            lots, max_inv, gamma=params["gamma"], k=params["k"] * params["k_mult"],
            tau_s=params["tau_s"], feats=FeatureTracker()),
        "alpha_as": lambda: AlphaAS(
            lots, max_inv, gamma=params["gamma_alpha"],
            k=params["k"] * params["k_mult_alpha"], tau_s=params["tau_s"],
            coef=coef, intercept=icpt, feats=FeatureTracker()),
        "alpha_touch": lambda: AlphaTouch(
            lots, max_inv, coef=coef, intercept=icpt, threshold=params["threshold"],
            feats=FeatureTracker()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--notional", type=float, default=100.0, help="quote size in USD")
    ap.add_argument("--max-inv-orders", type=int, default=5)
    ap.add_argument("--train-frac", type=float, default=0.35)
    ap.add_argument("--horizon-s", type=float, default=1.0)
    ap.add_argument("--tau-s", type=float, default=30.0)
    ap.add_argument("--min-fill-frac", type=float, default=0.1,
                    help="quoting obligation: min fills vs touch baseline on train")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    files = sorted(glob.glob(f"{a.data}/*.jsonl.gz"))
    print(f"[{a.symbol}] parsing {len(files)} files ...", flush=True)
    full = CachedReplay(KrakenReplay(files, a.symbol))
    st = full.stats
    t0, t1 = full.t_range
    split = t0 + int((t1 - t0) * a.train_frac)
    train, test = full.slice(t0, split), full.slice(split, t1 + 1)
    inst = full.inst
    tick = 10 ** -inst.price_precision
    out_dir = Path(a.out) / a.symbol.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Research dataset preparation
    ds_train = build_dataset(train)
    ds_test = build_dataset(test)
    mid_px = float(np.median(ds_train.mid)) * tick
    lots = max(1, round(a.notional / mid_px / ds_train.lot))
    max_inv = lots * a.max_inv_orders
    print(f"  mid~{mid_px:.4f} tick={tick} order={lots * ds_train.lot:g} "
          f"median spread={np.median(ds_train.spread):.0f} ticks", flush=True)

    alpha_fits = {}
    for h in [1.0, 2.0, 5.0, 10.0, 30.0]:
        alpha_fits[h] = evaluate_alpha(fit_alpha(ds_train, h), ds_test).table()
    alpha = fit_alpha(ds_train, a.horizon_s)
    A, k = calibrate_k(ds_train.trade_dist, ds_train.duration_s)
    print(f"  alpha R2 oos by horizon: "
          f"{ {h: v['r2_test'] for h, v in alpha_fits.items()} }", flush=True)
    print(f"  A-S intensity fit: A={A:.3f}/s k={k:.3f}/tick", flush=True)

    params = {"k": k, "A": A, "tau_s": a.tau_s,
              "alpha": {"coef": alpha.coef.tolist(), "intercept": alpha.intercept,
                        "horizon_s": a.horizon_s},
              "gamma": None, "gamma_alpha": None, "threshold": None}

    # Train grid search.
    # A market maker that never fills isn't making a market, so tuned
    # strategies must meet a quoting obligation: at least ``min_fill_frac`` of
    # the touch baseline's fill count on train. ``as_theory`` keeps the
    # calibrated k and is chosen without the obligation, as a reference.
    def train_run(strat) -> tuple[float, int]:
        s = summarize(run_strategy(train, strat, lots, max_inv))
        return s.get("total_pnl", 0.0), s["fills"]

    _, touch_fills = train_run(TouchQuoter(lots, max_inv))
    min_fills = max(5, int(a.min_fill_frac * touch_fills))

    grid = {}
    gammas, k_mults = GAMMAS, K_MULTS
    theory = {g: train_run(AvellanedaStoikov(lots, max_inv, gamma=g, k=k, tau_s=a.tau_s,
                                             feats=FeatureTracker())) for g in gammas}
    params["gamma_theory"] = pick(theory, min_fills, obligation=False)
    grid["as_theory"] = {str(g): v for g, v in theory.items()}
    for key, use_alpha in [("", False), ("_alpha", True)]:
        scores = {}
        for g in gammas:
            for km in k_mults:
                kw = dict(gamma=g, k=k * km, tau_s=a.tau_s, feats=FeatureTracker())
                s = (AlphaAS(lots, max_inv, coef=alpha.coef, intercept=alpha.intercept, **kw)
                     if use_alpha else AvellanedaStoikov(lots, max_inv, **kw))
                scores[(g, km)] = train_run(s)
        g, km = pick(scores, min_fills, obligation=True)
        params["gamma" + key], params["k_mult" + key] = g, km
        grid["as" + key] = {f"{g_},{m_}": v for (g_, m_), v in scores.items()}
    thr_scores = {}
    pred_sd = float(np.std(ds_train.X @ alpha.coef))
    for m in THRESHOLD_MULTS:
        thr = m * pred_sd
        thr_scores[round(thr, 5)] = train_run(AlphaTouch(
            lots, max_inv, coef=alpha.coef, intercept=alpha.intercept, threshold=thr,
            feats=FeatureTracker()))
    params["threshold"] = pick(thr_scores, min_fills, obligation=True)
    grid["threshold"] = {str(t): v for t, v in thr_scores.items()}
    params["min_fills_train"] = min_fills
    print(f"  chosen on train (min fills {min_fills}): theory gamma={params['gamma_theory']} "
          f"| A-S gamma={params['gamma']} k x{params['k_mult']} "
          f"| alpha A-S gamma={params['gamma_alpha']} k x{params['k_mult_alpha']} "
          f"| threshold={params['threshold']}", flush=True)

    # Out-of-sample test
    strategies = make_strategies(params, lots, max_inv)
    results, series, markouts, fill_reasons = {}, {}, {}, {}
    for name, mk in strategies.items():
        res = run_strategy(test, mk(), lots, max_inv)
        results[name] = {"fee_0bps": summarize(res, 0.0),
                         "by_fee": {f: summarize(res, f)["total_pnl"] for f in FEE_GRID_BPS}}
        hrs, pnl, inv = pnl_series(res)
        series[name] = {"hours": hrs[::10].tolist(), "pnl": pnl[::10].tolist(),
                        "inv": inv[::10].tolist()}
        markouts[name] = markout_curve(res)
        reasons = {}
        for f in res.fills:
            reasons[f.reason] = reasons.get(f.reason, 0) + 1
        fill_reasons[name] = reasons
        s = results[name]["fee_0bps"]
        print(f"  TEST {name:20s} pnl={s.get('total_pnl')} fills={s['fills']} "
              f"spread={s.get('spread_capture')} inv={s.get('inventory_pnl')} "
              f"sharpe={s.get('sharpe_annualized_1min')}", flush=True)

    # Latency sensitivity
    latency = {}
    for name in ["touch", "alpha_touch", "alpha_as"]:
        latency[name] = {}
        for lat in LATENCY_GRID_MS:
            res = run_strategy(test, strategies[name](), lots, max_inv, latency_ms=lat)
            s = summarize(res)
            latency[name][lat] = {"pnl": s.get("total_pnl"), "fills": s["fills"],
                                  "markout_5s_ticks": s.get("markout_ticks", {}).get("5s")}

    # Cross-fill sensitivity: fills only from printed trades.
    no_cross = {}
    for name in strategies:
        s_ = summarize(run_strategy(test, strategies[name](), lots, max_inv, cross_fills=False))
        no_cross[name] = {"pnl": s_.get("total_pnl"), "fills": s_["fills"],
                          "spread_capture": s_.get("spread_capture"),
                          "inventory_pnl": s_.get("inventory_pnl")}

    summary = {
        "symbol": a.symbol,
        "data": {"files": [Path(f).name for f in files], "book_updates": st.updates,
                 "trades": st.trades, "checksum_ok": st.checksum_ok,
                 "checksum_fail": st.checksum_fail, "gaps": st.gaps,
                 "hours_total": round((t1 - t0) / 3.6e12, 3),
                 "hours_train": round((split - t0) / 3.6e12, 3),
                 "hours_test": round((t1 - split) / 3.6e12, 3)},
        "market": {"mid": mid_px, "tick": tick,
                   "median_spread_ticks": float(np.median(ds_test.spread)),
                   "mean_spread_ticks": float(np.mean(ds_test.spread)),
                   "median_spread_bps": float(np.median(ds_test.spread) * tick / mid_px * 1e4),
                   "one_tick_share": float(np.mean(ds_test.spread == 1)),
                   "trades_per_hour_test": round(len(ds_test.trade_dist) / ds_test.duration_s * 3600, 1),
                   "median_top_size": ds_train.mean_top_lots * ds_train.lot},
        "sizing": {"order_qty": lots * ds_train.lot, "max_inventory": max_inv * ds_train.lot,
                   "notional_usd": a.notional},
        "params": params, "train_grid": grid,
        "alpha_by_horizon": {str(h): v for h, v in alpha_fits.items()},
        "features": FEATURES,
        "test": results, "markouts_ticks": markouts, "fill_reasons": fill_reasons,
        "no_cross_fills": no_cross,
        "latency_ms": {n: {str(k_): v for k_, v in d.items()} for n, d in latency.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "series.json").write_text(json.dumps(series))
    print(f"  wrote {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
