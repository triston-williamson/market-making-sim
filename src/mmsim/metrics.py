"""PnL attribution and risk metrics for a simulation run.

The simulator is run fee-free; fees are applied here so one run can be
evaluated under any fee schedule. Identity used for attribution (all marked
to mid, in quote currency):

    total = spread_capture + inventory_pnl - fees

* spread_capture: for each fill, how far inside mid we traded,
  ``sign * (mid_at_fill - fill_px) * qty``. Always >= 0 for passive fills.
* inventory_pnl: everything from holding the position while mid moves.
  Its short-horizon part right after fills is the *adverse selection*,
  measured with markouts; the rest is directional inventory risk.
"""
from __future__ import annotations

import math

import numpy as np

from .sim import SimResult

MARKOUT_S = [0.1, 1, 5, 30, 60]
MIN_PER_YEAR = 365 * 24 * 60  # crypto trades 24/7


def pnl_series(res: SimResult, maker_fee_bps: float = 0.0):
    """(hours since start, pnl net of fees in quote ccy, inventory in base units)."""
    usd = res.tick_size * res.lot_size
    m = np.array(res.marks)
    t = m[:, 0]
    pnl = m[:, 3] * usd
    if res.fills and maker_fee_bps:
        ft = np.array([f.t for f in res.fills])
        fee = np.cumsum([f.px * f.qty * usd * maker_fee_bps * 1e-4 for f in res.fills])
        i = np.searchsorted(ft, t, side="right") - 1
        pnl = pnl - np.where(i >= 0, fee[np.maximum(i, 0)], 0.0)
    return (t - t[0]) / 3.6e12, pnl, m[:, 2] * res.lot_size


def markout_curve(res: SimResult, horizons_s=MARKOUT_S) -> dict[str, float]:
    """Average mid move after our fills, in ticks, signed so negative = adverse."""
    if not res.fills:
        return {}
    mid_t, mid_v = np.asarray(res.mid_t), np.asarray(res.mid_v)
    ft = np.array([f.t for f in res.fills])
    sign = np.array([1 if f.side == "bid" else -1 for f in res.fills])
    fmid = np.array([f.mid for f in res.fills])
    fpx = np.array([f.px for f in res.fills])
    out = {"0s_vs_fill_px": float(np.mean(sign * (fmid - fpx)))}  # = half-spread captured
    for h in horizons_s:
        idx = np.minimum(np.searchsorted(mid_t, ft + int(h * 1e9)), len(mid_v) - 1)
        out[f"{h:g}s"] = float(np.mean(sign * (mid_v[idx] - fmid)))
    return out


def summarize(res: SimResult, maker_fee_bps: float = 0.0) -> dict:
    out: dict = {"fills": len(res.fills), "orders_sent": res.orders_sent,
                 "cancels_sent": res.cancels_sent, "post_only_rejects": res.rejects}
    if len(res.marks) < 2:
        return out
    usd = res.tick_size * res.lot_size
    hrs, pnl, inv = pnl_series(res, maker_fee_bps)
    gross_total = res.marks[-1][3] * usd

    f = res.fills
    q = np.array([x.qty for x in f], dtype=float)
    sign = np.array([1 if x.side == "bid" else -1 for x in f], dtype=float)
    px = np.array([x.px for x in f], dtype=float)
    fmid = np.array([x.mid for x in f], dtype=float)
    notional = float((px * q).sum() * usd)
    spread_cap = float((sign * (fmid - px) * q).sum() * usd)
    fees = notional * maker_fee_bps * 1e-4

    # Adverse selection in quote currency at each markout horizon.
    adverse = {}
    if f:
        mid_t, mid_v = np.asarray(res.mid_t), np.asarray(res.mid_v)
        ft = np.array([x.t for x in f])
        for h in MARKOUT_S:
            idx = np.minimum(np.searchsorted(mid_t, ft + int(h * 1e9)), len(mid_v) - 1)
            adverse[f"{h:g}s"] = round(float((sign * (mid_v[idx] - fmid) * q).sum() * usd), 4)

    # Risk stats on 1-minute PnL changes.
    minute = (hrs * 60).astype(int)
    last = np.array([pnl[minute == m][-1] for m in np.unique(minute)])
    d = np.diff(np.concatenate([[0.0], last]))
    sharpe = float(d.mean() / d.std() * math.sqrt(MIN_PER_YEAR)) if d.std() > 0 else float("nan")
    dd = float((np.maximum.accumulate(pnl) - pnl).max())
    hours = float(hrs[-1])

    bps = (lambda x: round(x / notional * 1e4, 3)) if notional else (lambda x: None)
    out.update({
        "hours": round(hours, 3),
        "total_pnl": round(gross_total - fees, 4),
        "spread_capture": round(spread_cap, 4),
        "inventory_pnl": round(gross_total - spread_cap, 4),
        "fees": round(fees, 4),
        "adverse_selection_markout": adverse,
        "notional_traded": round(notional, 2),
        "pnl_bps_of_notional": bps(gross_total - fees),
        "spread_capture_bps": bps(spread_cap),
        "breakeven_maker_fee_bps": bps(gross_total),
        "sharpe_annualized_1min": round(sharpe, 2),
        "max_drawdown": round(dd, 4),
        "mean_abs_inventory": round(float(np.abs(inv).mean()), 6),
        "max_abs_inventory": round(float(np.abs(inv).max()), 6),
        "fills_per_hour": round(len(f) / hours, 1) if hours else None,
        "markout_ticks": {k: round(v, 4) for k, v in markout_curve(res).items()},
    })
    return out
