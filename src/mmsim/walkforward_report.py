"""Aggregate walk-forward folds into confidence intervals, charts and a report.

    python -m mmsim.walkforward_report --results results/walkforward

Every test bucket (hour, by default) of every fold is out of sample. Test
buckets are concatenated in time order per symbol and strategy, and
uncertainty comes from a circular block bootstrap over those buckets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .report import COLOR, INK2, LABEL, STRATS, _fig, _style, plt
from .stats import block_indices, bootstrap_ratio_bps, bootstrap_total, ci

MIN_FILLS = 30   # below this, per-dollar numbers are not reported
FEES_BPS = [0.0, 1.0, 2.5]


def load(results: Path) -> dict[str, list[dict]]:
    out = {}
    for d in sorted(p for p in results.iterdir() if p.is_dir()):
        folds = [json.loads(f.read_text()) for f in sorted(d.glob("fold_*.json"))]
        if folds:
            out[folds[0]["symbol"]] = sorted(folds, key=lambda f: f["fold"])
    return out


def series(folds: list[dict], strat: str, fee_bps: float = 0.0):
    pnl = np.concatenate([f["strategies"][strat]["bucket_pnl"] for f in folds])
    notional = np.concatenate([f["strategies"][strat]["bucket_notional"] for f in folds])
    return pnl - notional * fee_bps * 1e-4, notional


def analyse(folds: list[dict], block: int, n_boot: int) -> dict:
    out = {}
    base, _ = series(folds, "touch")
    idx = block_indices(len(base), block, n_boot, seed=1)
    for s in STRATS:
        row = {}
        pnl, notional = series(folds, s)
        tot, tot_ci, p_pos = bootstrap_total(pnl, block, n_boot)
        bps, bps_ci = bootstrap_ratio_bps(pnl, notional, block, n_boot)
        fills = int(sum(f["strategies"][s]["summary"]["fills"] for f in folds))
        d_bps, d_ci = None, (None, None)
        if fills < MIN_FILLS:
            bps, bps_ci = None, (None, None)
        elif s != "touch":
            # Per-dollar edge over touch: dollars alone reward simply not trading.
            bn = series(folds, "touch")[1]
            if bn.sum() > 0:
                d_bps = float(pnl.sum() / notional.sum() - base.sum() / bn.sum()) * 1e4
                with np.errstate(invalid="ignore", divide="ignore"):
                    d_ci = ci((pnl[idx].sum(1) / notional[idx].sum(1)
                               - base[idx].sum(1) / bn[idx].sum(1)) * 1e4)
        fold_pnl = [float(np.sum(f["strategies"][s]["bucket_pnl"])) for f in folds]
        fold_touch = [float(np.sum(f["strategies"]["touch"]["bucket_pnl"])) for f in folds]
        diff = pnl - base
        row.update({
            "total_pnl": tot, "total_ci": tot_ci, "p_positive": p_pos,
            "bps": bps, "bps_ci": bps_ci, "notional": float(notional.sum()),
            "fills": fills, "bps_vs_touch": d_bps, "bps_vs_touch_ci": d_ci,
            "folds_positive": sum(p > 0 for p in fold_pnl),
            "folds_beat_touch": sum(p > t for p, t in zip(fold_pnl, fold_touch)),
            "fold_pnl": fold_pnl,
            "vs_touch": float(diff.sum()), "vs_touch_ci": ci(diff[idx].sum(1)),
            "by_fee": {f: float(series(folds, s, f)[0].sum()) for f in FEES_BPS},
        })
        out[s] = row
    return out


def _money(x):
    return f"{'−' if x < 0 else '+'}${abs(x):,.2f}"


def _ci(lo_hi, fmt):
    lo, hi = lo_hi
    return "n/a" if lo is None else f"[{fmt(lo)}, {fmt(hi)}]"


def chart_cumulative(data: dict, out: Path):
    syms = list(data)
    fig, axes = plt.subplots(1, len(syms), figsize=(4.2 * len(syms), 3.4), dpi=150,
                             squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, sym in zip(axes[0], syms):
        folds = data[sym]
        bucket_h = folds[0]["bucket_min"] / 60
        for s in STRATS:
            pnl, _ = series(folds, s)
            x = np.arange(1, len(pnl) + 1) * bucket_h
            ax.plot(np.r_[0, x], np.r_[0, np.cumsum(pnl)], color=COLOR[s], lw=1.4,
                    label=LABEL[s])
        edge = 0.0
        for f in folds[:-1]:
            edge += len(f["strategies"]["touch"]["bucket_pnl"]) * bucket_h
            ax.axvline(edge, color="#c9c8c3", lw=0.8, ls="--")
        _style(ax, sym, "hours of out-of-sample trading", "cumulative PnL (USD)")
    axes[0][0].legend(frameon=False, fontsize=7, labelcolor=INK2, loc="lower left")
    fig.suptitle("Walk-forward PnL, 0 bps maker fee (dashed lines = re-fit)", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_bps(stats: dict, out: Path):
    syms = list(stats)
    fig, ax = _fig(7.5, 0.5 + 0.55 * len(syms) * len(STRATS) / 2.2)
    y, ticks, labels = 0, [], []
    for sym in syms:
        for s in STRATS:
            r = stats[sym][s]
            if r["bps"] is not None:
                lo, hi = r["bps_ci"]
                ax.plot([lo, hi], [y, y], color=COLOR[s], lw=2.2, solid_capstyle="round")
                ax.plot(r["bps"], y, "o", color=COLOR[s], ms=4.5)
            ticks.append(y)
            labels.append(f"{sym}  {LABEL[s]}")
            y -= 1
        y -= 0.6
    ax.set_yticks(ticks, labels, fontsize=7)
    _style(ax, "PnL per dollar traded, 95% block-bootstrap CI (0 bps fee)",
           "bps of notional", "")
    ax.lines[-1].remove()  # _style's horizontal zero line means nothing here
    ax.axvline(0, color=INK2, lw=0.8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def write_md(data: dict, stats: dict, cfg: dict, block: int, out: Path):
    L = ["# Walk-forward results", "",
         "Auto-generated by `python -m mmsim.walkforward_report`. Each fold fits the alpha "
         "model, A–S `k` and every grid-searched parameter on its training window only, then "
         "trades the following test window with those parameters frozen. Every number below "
         "is from test windows.", ""]
    any_f = next(iter(data.values()))
    bucket = any_f[0]["bucket_min"]
    L += [f"* **Folds:** {len(any_f)} per symbol, {cfg.get('train_hours')} h train → "
          f"{cfg.get('test_hours')} h test, stepping {cfg.get('step_hours')} h.",
          f"* **Test span:** {any_f[0]['test_utc'][0]} → {any_f[-1]['test_utc'][1]} UTC.",
          f"* **Uncertainty:** circular block bootstrap over {bucket:g}-minute test buckets, "
          f"blocks of {block} buckets, 10,000 resamples. 95% intervals.",
          "* **Fees:** 0 bps unless stated. Quotes ≈ $100 per side, inventory limit ±5 quotes, "
          "50 ms latency.", ""]
    L += ["**Read the dollar comparison with care:** a strategy that barely trades loses less "
          "than one that trades constantly. 'bps vs touch' compares per dollar traded. Rows "
          f"with under {MIN_FILLS} fills show n/a there.", ""]
    L += ["## Data quality", "", "| Symbol | Checksum OK | Checksum fail | Gaps | Minutes missing |",
          "|---|---|---|---|---|"]
    for sym, folds in data.items():
        ok = sum(f["test_data"]["checksum_ok"] for f in folds)
        bad = sum(f["test_data"]["checksum_fail"] for f in folds)
        gaps = sum(f["test_data"]["gaps"] for f in folds)
        L.append(f"| {sym} | {ok:,} | {bad:,} | {gaps} | "
                 f"{sum(f['test_data'].get('missing_min', 0) for f in folds):.1f} |")
    L.append("")
    L += ["## Results", "", "![cumulative](walkforward_pnl.png)", "",
          "![bps](walkforward_bps.png)", ""]
    for sym, st in stats.items():
        n = len(data[sym])
        L += [f"### {sym}", "",
              "| Strategy | Total PnL | 95% CI | P(>0) | bps of notional | 95% CI | Fills | "
              f"Folds > 0 (of {n}) | bps vs touch | 95% CI | $ vs touch |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in STRATS:
            r = st[s]
            bps = "n/a" if r["bps"] is None else f"{r['bps']:+.2f}"
            L.append(
                f"| {LABEL[s]} | {_money(r['total_pnl'])} | {_ci(r['total_ci'], _money)} | "
                f"{r['p_positive']:.0%} | {bps} | {_ci(r['bps_ci'], lambda v: f'{v:+.2f}')} | "
                f"{r['fills']:,} | {r['folds_positive']} | "
                f"{'n/a' if r['bps_vs_touch'] is None else format(r['bps_vs_touch'], '+.2f')} | "
                f"{_ci(r['bps_vs_touch_ci'], lambda v: f'{v:+.2f}')} | "
                f"{'–' if s == 'touch' else _money(r['vs_touch'])} |")
        L += ["", "**Total PnL vs. maker fee:** " + "; ".join(
            f"{LABEL[s]} " + " / ".join(f"{_money(st[s]['by_fee'][f])}" for f in FEES_BPS)
            for s in STRATS) + f" (at {', '.join(f'{f:g}' for f in FEES_BPS)} bps).", ""]
    L += ["## Alpha model, out of sample per fold", "",
          "| Symbol | R² mean | R² min | R² max | Corr mean | Hit rate mean |",
          "|---|---|---|---|---|---|"]
    for sym, folds in data.items():
        r2 = [f["alpha_test"]["r2_test"] for f in folds]
        co = [f["alpha_test"]["corr_test"] for f in folds]
        hr = [f["alpha_test"]["hit_rate_test"] for f in folds]
        L.append(f"| {sym} | {np.mean(r2):.3f} | {min(r2):.3f} | {max(r2):.3f} | "
                 f"{np.mean(co):.3f} | {np.mean(hr):.1%} |")
    L += ["", "## Parameter stability", "",
          "Parameters chosen on each fold's training window. Large swings between folds mean "
          "the grid search is fitting noise.", "",
          "| Symbol | Fold | A–S γ, k× | A–S + alpha γ, k× | Filter threshold | Min fills |",
          "|---|---|---|---|---|---|"]
    for sym, folds in data.items():
        for f in folds:
            p = f["params"]
            L.append(f"| {sym} | {f['fold']} | {p['gamma']:g}, {p['k_mult']:g} | "
                     f"{p['gamma_alpha']:g}, {p['k_mult_alpha']:g} | {p['threshold']:.4g} | "
                     f"{p['min_fills_train']} |")
    out.write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/walkforward")
    ap.add_argument("--block", type=int, default=6, help="bootstrap block length, in buckets")
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    root = Path(a.results)
    data = load(root)
    if not data:
        raise SystemExit(f"no fold files under {root}")
    cfg_p = root / "config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    stats = {sym: analyse(folds, a.block, a.n_boot) for sym, folds in data.items()}
    (root / "walkforward_stats.json").write_text(json.dumps(stats, indent=1))
    chart_cumulative(data, root / "walkforward_pnl.png")
    chart_bps(stats, root / "walkforward_bps.png")
    write_md(data, stats, cfg, a.block, root / "WALKFORWARD.md")
    print(f"wrote {root}/WALKFORWARD.md", flush=True)


if __name__ == "__main__":
    main()
