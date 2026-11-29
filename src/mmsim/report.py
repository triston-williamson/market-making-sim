"""Turn results/<symbol>/summary.json files into charts and RESULTS.md.

    python -m mmsim.report --results results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

STRATS = ["touch", "as_theory", "avellaneda_stoikov", "alpha_as", "alpha_touch"]
LABEL = {"touch": "Touch (baseline)", "as_theory": "A–S (calibrated k)",
         "avellaneda_stoikov": "A–S (tuned)",
         "alpha_as": "A–S + alpha", "alpha_touch": "Touch + alpha filter"}
COLOR = {"touch": "#2a78d6", "avellaneda_stoikov": "#eb6834",
         "alpha_as": "#1baf7a", "alpha_touch": "#6250d6", "as_theory": "#e87ba4"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURF)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(0, color=INK2, linewidth=0.8)


def _fig(w=7.5, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURF)
    return fig, ax


def chart_pnl(sym, series, out):
    fig, ax = _fig()
    for s in STRATS:
        d = series[s]
        ax.plot(d["hours"], d["pnl"], color=COLOR[s], linewidth=1.6, label=LABEL[s])
        ax.annotate(f"{d['pnl'][-1]:+.2f}", (d["hours"][-1], d["pnl"][-1]),
                    xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                    color=INK2, va="center")
    _style(ax, f"{sym}: cumulative PnL, out of sample (0 bps maker fee)",
           "hours into test window", "PnL (USD)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_markouts(sym, mk, out, fills):
    fig, ax = _fig()
    for s in STRATS:
        m = mk.get(s) or {}
        if not m or fills.get(s, 0) < 30:  # too few fills to be more than noise
            continue
        xs = [0.0] + [float(k[:-1]) for k in m if k.endswith("s") and k[:-1].replace(".", "").isdigit()]
        ys = [m["0s_vs_fill_px"]] + [m["0s_vs_fill_px"] + v for k, v in m.items()
                                     if k.endswith("s") and k[:-1].replace(".", "").isdigit()]
        ax.plot(xs, ys, color=COLOR[s], linewidth=1.6, marker="o", markersize=4, label=LABEL[s])
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xticks([0, 0.1, 1, 5, 30, 60])
    ax.set_xticklabels(["fill", "0.1s", "1s", "5s", "30s", "60s"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    _style(ax, f"{sym}: markout after our fills (strategies with 30+ fills)",
           "time after fill", "ticks per fill (+ = good for us)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_attribution(all_sum, out):
    syms = list(all_sum)
    fig, axes = plt.subplots(1, len(syms), figsize=(3.2 * len(syms), 3.6), dpi=150, sharey=False)
    fig.patch.set_facecolor(SURF)
    if len(syms) == 1:
        axes = [axes]
    for ax, sym in zip(axes, syms):
        t = all_sum[sym]["test"]
        comps = ["spread_capture", "inventory_pnl", "total_pnl"]
        w = 0.16
        for i, s in enumerate(STRATS):
            vals = [t[s]["fee_0bps"].get(c, 0) or 0 for c in comps]
            notional = t[s]["fee_0bps"].get("notional_traded") or 0
            vals = [v / notional * 1e4 if notional else 0 for v in vals]
            ax.bar([j + (i - 2) * w for j in range(3)], vals, width=w * 0.9,
                   color=COLOR[s], label=LABEL[s])
        ax.set_xticks(range(3))
        ax.set_xticklabels(["spread\ncapture", "inventory /\nadverse sel.", "total"])
        _style(ax, sym, "", "bps of notional traded")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, labelcolor=INK2, loc="lower center", ncol=5)
    fig.suptitle("PnL attribution (out of sample, 0 bps fee)", color=INK, fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def chart_latency(all_sum, out):
    syms = list(all_sum)
    fig, axes = plt.subplots(1, len(syms), figsize=(3.2 * len(syms), 3.2), dpi=150)
    fig.patch.set_facecolor(SURF)
    if len(syms) == 1:
        axes = [axes]
    for ax, sym in zip(axes, syms):
        lat = all_sum[sym]["latency_ms"]
        for s in ["touch", "alpha_as", "alpha_touch"]:
            xs = [int(k) for k in lat[s]]
            ys = [lat[s][k]["pnl"] or 0 for k in lat[s]]
            ax.plot(xs, ys, color=COLOR[s], linewidth=1.6, marker="o", markersize=4, label=LABEL[s])
        ax.set_xscale("log")
        _style(ax, sym, "order latency (ms)", "test PnL (USD)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, labelcolor=INK2, loc="lower center", ncol=3)
    fig.suptitle("Latency sensitivity", color=INK, fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def fmt(x, nd=2):
    return "–" if x is None else f"{x:,.{nd}f}"


def write_markdown(all_sum, out: Path):
    L = ["# Results", "",
         "Auto-generated by `python -m mmsim.report`. All numbers are **out of sample**: "
         "parameters were fit on the first part of each recording and frozen before the test window.", ""]
    L += ["## Data", "", "| Symbol | Hours (train / test) | Book updates | Trades | Checksum OK | Checksum fail | Median spread | 1-tick share | Quote size |",
          "|---|---|---|---|---|---|---|---|---|"]
    for sym, s in all_sum.items():
        d, m, z = s["data"], s["market"], s["sizing"]
        L.append(f"| {sym} | {d['hours_train']:.2f} / {d['hours_test']:.2f} | {d['book_updates']:,} | {d['trades']:,} | "
                 f"{d['checksum_ok']:,} | {d['checksum_fail']} | {m['median_spread_ticks']:.0f} tick "
                 f"({m['median_spread_bps']:.2f} bps) | {m['one_tick_share']:.0%} | {z['order_qty']:g} (~${z['notional_usd']:.0f}) |")
    L += ["", "## Strategy results (test window, 0 bps maker fee)", ""]
    for sym, s in all_sum.items():
        L += [f"### {sym}", "", f"![pnl](pnl_{sym.replace('/', '_')}.png)", "",
              "| Strategy | PnL $ | Spread capture $ | Inventory/adverse $ | Fills | Notional $ | PnL bps | Break-even fee bps | Sharpe* | Max DD $ | Mean abs inv |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for st in STRATS:
            r = s["test"][st]["fee_0bps"]
            L.append(f"| {LABEL[st]} | {fmt(r.get('total_pnl'))} | {fmt(r.get('spread_capture'))} | "
                     f"{fmt(r.get('inventory_pnl'))} | {r['fills']} | {fmt(r.get('notional_traded'), 0)} | "
                     f"{fmt(r.get('pnl_bps_of_notional'))} | {fmt(r.get('breakeven_maker_fee_bps'))} | "
                     f"{fmt(r.get('sharpe_annualized_1min'), 1)} | {fmt(r.get('max_drawdown'))} | "
                     f"{fmt(r.get('mean_abs_inventory'), 4)} |")
        L += ["", f"![markouts](markouts_{sym.replace('/', '_')}.png)", ""]
        L += ["**PnL vs. maker fee (USD)**", "", "| Strategy | " + " | ".join(f"{float(f):g} bps" for f in s["test"]["touch"]["by_fee"]) + " |",
              "|---|" + "---|" * len(s["test"]["touch"]["by_fee"])]
        for st in STRATS:
            L.append(f"| {LABEL[st]} | " + " | ".join(fmt(v) for v in s["test"][st]["by_fee"].values()) + " |")
        L += ["", "**Alpha model (fit on train, scored on test)**", "",
              "| Horizon | R² train | R² test | Corr test | Direction hit rate |", "|---|---|---|---|---|"]
        for h, a in s["alpha_by_horizon"].items():
            L.append(f"| {float(h):g}s | {fmt(a['r2_train'], 4)} | {fmt(a['r2_test'], 4)} | {fmt(a['corr_test'], 3)} | {fmt(a['hit_rate_test'], 3)} |")
        p = s["params"]
        L += ["", f"Chosen on train: calibrated k = {p['k']:.4f}/tick; A–S (calibrated) γ = {p['gamma_theory']}; "
              f"A–S (tuned) γ = {p['gamma']}, k ×{p['k_mult']}; A–S + alpha γ = {p['gamma_alpha']}, k ×{p['k_mult_alpha']}; "
              f"alpha-filter threshold = {p['threshold']} ticks; quoting obligation = {p['min_fills_train']} train fills.", ""]
        L += ["**Fill mix and the cross-fill assumption** (test PnL with fills only from printed trades)", "",
              "| Strategy | queue | through | cross | PnL $ (all fills) | PnL $ (no cross fills) | Fills (no cross) |",
              "|---|---|---|---|---|---|---|"]
        for st in STRATS:
            fr = s["fill_reasons"].get(st, {})
            nc = s["no_cross_fills"][st]
            L.append(f"| {LABEL[st]} | {fr.get('queue', 0)} | {fr.get('through', 0)} | {fr.get('cross', 0)} | "
                     f"{fmt(s['test'][st]['fee_0bps'].get('total_pnl'))} | {fmt(nc['pnl'])} | {nc['fills']} |")
        L.append("")
    L += ["## Attribution and latency", "", "![attribution](attribution.png)", "", "![latency](latency.png)", "",
          "\\* Sharpe is annualised from 1-minute PnL changes over a short window. Treat it as a "
          "sign and rough magnitude, not an estimate you would allocate capital on.", ""]
    out.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    root = Path(a.results)
    all_sum = {}
    for d in sorted(p for p in root.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        series = json.loads((d / "series.json").read_text())
        sym = s["symbol"]
        all_sum[sym] = s
        tag = sym.replace("/", "_")
        chart_pnl(sym, series, root / f"pnl_{tag}.png")
        fills = {k: v["fee_0bps"]["fills"] for k, v in s["test"].items()}
        chart_markouts(sym, s["markouts_ticks"], root / f"markouts_{tag}.png", fills)
    chart_attribution(all_sum, root / "attribution.png")
    chart_latency(all_sum, root / "latency.png")
    write_markdown(all_sum, root / "RESULTS.md")
    print(f"wrote {root}/RESULTS.md and charts for {list(all_sum)}")


if __name__ == "__main__":
    main()
