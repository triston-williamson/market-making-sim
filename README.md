# mmsim: market making on a real limit order book

[![tests](https://github.com/triston-williamson/market-making-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/triston-williamson/market-making-sim/actions/workflows/tests.yml)

A research-grade market-making backtester built on **live Kraken order book data**
that I recorded myself. The book is rebuilt from the raw feed and **verified against
the exchange's CRC32 checksum on every update**. Four market-making strategies run
on top of it, from a naive baseline to Avellaneda–Stoikov with a short-horizon alpha
signal. All are evaluated **out of sample**, with the PnL broken into spread capture,
adverse selection and inventory risk.

## Headline results

![PnL attribution by strategy and pair](results/attribution.png)

> **In short:** in this sample, always quoting the best bid and ask lost about 1–1.5 bps per dollar traded
> in four of the five pairs, mostly because prices moved against the fills. Filtering quotes with an order book
> imbalance signal cut dollar losses in those four by 58–91%, on 51–80% less volume. Much of that cut comes from
> trading less: per dollar traded, the filter helped in BTC, ETH and XRP but hurt in SOL. LINK, with a 5 bps spread, was the only
> pair with positive touch PnL, on too few fills to rule out luck.

Two hours of live Kraken data across five pairs (BTC, ETH, SOL, LINK, XRP),
about 5.8 million book updates. Parameters were fit on the first 35% and tested
once on the remaining ~1.3 hours per pair. Quotes are ~$100 per side, with 50 ms latency
and a 0 bps maker fee unless stated. Full tables are in [results/RESULTS.md](results/RESULTS.md).

| | BTC | ETH | SOL | LINK | XRP |
|---|---|---|---|---|---|
| Median spread | 1 tick (0.02 bps) | 1 tick (0.06 bps) | 1 tick (1.4 bps) | 477 ticks (5.1 bps) | 8 ticks (0.8 bps) |
| Touch baseline PnL | −$26.09 (−1.43 bps) | −$33.16 (−0.96 bps) | −$21.90 (−1.18 bps) | **+$2.50 (+1.76 bps)** | −$26.12 (−1.47 bps) |
| Touch + alpha filter PnL | −$2.31 (−0.62 bps) | −$11.54 (−0.73 bps) | −$9.10 (−1.65 bps) | **+$5.61 (+10.8 bps)** | −$7.27 (−0.84 bps) |
| A–S (tuned) PnL | −$0.18 | −$0.46 | −$4.26 | $0 (no fills) | −$1.82 |
| Alpha, 1 s ahead: out-of-sample R² / correlation | 0.094 / 0.34 | 0.011 / 0.13 | 0.025 / 0.19 | 0.057 / 0.24 | 0.016 / 0.13 |
| Checksum failures | 0 / 1.21M | 0 / 2.14M | 0 / 0.62M | 0 / 0.96M | 0 / 0.91M |

**What the data says:**

1. **Naive market making loses money in one-tick markets, and adverse selection is why.**
   Joining the touch captures roughly zero spread, because in BTC the spread is 0.02 bps.
   It then loses 1–1.5 bps per dollar traded as the price moves against the fill. The BTC
   markout is about −67 ticks one second after a fill. You get filled exactly when you
   don't want to be.
2. **The only pair where quoting the touch made money is the one with a real spread.**
   LINK's 5 bps spread pays for the adverse selection; the one-tick books don't.
   Spread in **bps**, not in ticks, decides whether there's an edge.
3. **An order book imbalance signal helps, mostly by deciding when *not* to quote.**
   Pulling the side the model says is about to be run over cut absolute losses by
   58–91% in the four losing markets. It also cut volume traded by 51–80%. Per dollar traded
   it improved BTC, ETH and XRP but not SOL, so much of the gain comes from trading less.
4. **Textbook Avellaneda–Stoikov, calibrated honestly, says not to trade.** With `k`
   fitted to real trade data and σ from real volatility, the optimal spread is
   tens of ticks wide in BTC and ETH. It filled 0–9 times in the test window. Forcing it
   to quote (a fill-rate obligation, with `k` tuned on train) brings back the losses.
5. **Fees dominate everything.** Kraken's entry-tier maker fee is 25 bps. The best
   strategy here earns well under 1 bp per dollar in one-tick markets. Only top-tier
   fees (~0 bps) or rebates make this a business.
6. **The conclusions depend on one fill assumption, and the results show by how much.** Most losses come from
   *cross* fills, where the opposite side of the book moves onto a stale quote.
   With those turned off (fills only from printed trades), the alpha-filtered strategy
   turns slightly positive in BTC (+$0.84) and ETH (+$2.84). Real behaviour sits
   between the two. Pinning it down needs L3 data or live trading.

**Caveats:** this is about 1.3 hours of test data per pair. LINK's positive result rests on
51–142 fills and is mostly inventory PnL, i.e. luck in direction. Annualized Sharpe
ratios from a window this short are reported in the tables but shouldn't be trusted.

![SOL cumulative PnL](results/pnl_SOL_USD.png)

![BTC markouts](results/markouts_BTC_USD.png)

![Latency sensitivity](results/latency.png)

---

## Why this project

Most backtests answer "would this have made money?" with assumptions that guarantee yes:
fills at the mid, no queue, no latency, no fees. For a market maker those assumptions
*are* the strategy. Real market making is a fight between the **spread you earn** and the
**adverse selection you suffer** from traders who know more than you. This simulator is
built to measure that fight honestly.

## Architecture

```
Kraken WS v2 ──► recorder.py ──► data/raw/*.jsonl.gz   (raw text, exact decimals)
                                     │
                                     ▼
                     replay.py  KrakenReplay  ── rebuild L2 book, CRC32 check every update
                                     │            (book.py: integer ticks/lots, no float drift)
                                     ▼
                     CachedReplay  ── parse once, replay many times; time slicing for train/test
                                     │
             ┌───────────────────────┼───────────────────────────┐
             ▼                       ▼                           ▼
   research.py                 sim.py Simulator             features.py
   alpha fit (ridge),          latency, queue position,     imbalance, microprice,
   A–S k calibration           post-only, fills             OFI, trade flow, volatility
             └──────────► strategies.py ◄──────────────────────┘
                                     │
                                     ▼
                     metrics.py  ── PnL attribution, markouts, Sharpe, drawdown, fee & latency sweeps
                     report.py   ── charts + results/RESULTS.md
```

| Module | What it does |
|---|---|
| `recorder.py` | Async WebSocket recorder: book (depth 25) + trades + instrument metadata, gzip, configurable rotation, disk-space guard, gap markers on reconnect |
| `book.py` | L2 book in integer ticks/lots; best bid/ask, microprice, imbalance; Kraken CRC32 checksum |
| `replay.py` | Snapshot + incremental rebuild with depth truncation; checksum validation; resync after gaps; cached/sliced replay |
| `sim.py` | Event-driven simulator: latency, queue position, post-only, three fill mechanisms, inventory limits |
| `features.py` | Causal online features: L1/L5 imbalance, microprice deviation, order flow imbalance (Cont–Kukanov–Stoikov 2014), signed trade flow, EWMA volatility |
| `research.py` | Train-set dataset builder, ridge alpha fit with out-of-sample scoring, horizon sweep |
| `strategies.py` | Touch baseline, Avellaneda–Stoikov, A–S around an alpha fair value, touch with alpha filter; `k` calibration |
| `metrics.py` | PnL = spread capture + inventory PnL − fees; markout curves; per-minute Sharpe; drawdown; break-even fee |
| `experiment.py` | Full pipeline: split → fit on train → grid search on train → frozen test run → fee and latency sweeps |
| `walkforward.py` | Rolling re-fit over a multi-day recording; streaming, all strategies in one pass, folds in parallel |
| `walkforward_report.py`, `stats.py` | Block-bootstrap confidence intervals, per-fold stability tables, charts → `WALKFORWARD.md` |

## Order book correctness

Kraken publishes a CRC32 of the top 10 levels with every book update. The replay
recomputes it from its own book after every message. Prices and sizes are kept as
exact integers (ticks and lots) parsed from the raw decimal text, so the checksum
string can be reproduced bit for bit. A mismatch marks the book invalid and the
simulator stops trading until it resyncs. The checksum counts for every symbol are
in the results table. A unit test also checks that the fast cached replay produces the
identical checksum sequence.

## Simulator: modelling choices

Each of these is a place where a naive backtest flatters itself.

| Effect | Model | Why it matters |
|---|---|---|
| **Latency** | Every new order and every cancel takes `latency_ms` (default 50 ms) to reach the exchange. A cancelled order can still fill while the cancel is in flight. | Fast markets move before you can get out of the way. |
| **Queue position** | A new order joins the **back** of the displayed queue at its price. Queue ahead shrinks with trades at that price, and with cancels, of which only the share ahead of us counts (uniform-cancel model). | Joining the best bid ≠ getting filled. You trade only after everyone ahead of you. |
| **Trade/book netting** | Kraken sends the trade *before* the book update that reflects it. Printed volume is held as "pending" and netted against the next decrease at that level, so a trade is not double counted as a cancel. | Otherwise queue position advances twice as fast as it should. |
| **Fills** | Three ways: (1) *queue*: trade volume at our price beyond our queue position; (2) *through*: a trade prints through our price; (3) *cross*: the opposite side of the book moves to or through our price. | Each fill is tagged so the mix can be audited. |
| **Cross-fill toggle** | `cross_fills=False` keeps only fills backed by a printed trade. Every test run is repeated this way to bound the assumption. | Cross fills are the single biggest source of losses; see the results. |
| **Post-only** | An order that would cross on arrival is rejected (no accidental taker fills). | Matches how real market makers protect themselves. |
| **Fees** | Applied after simulation, so a single run is evaluated at every fee level (−1 to 25 bps). | Kraken's entry-tier maker fee is 25 bps. That alone decides profitability. |
| **Inventory** | Hard limit of ±5 quote sizes. Strategies stop quoting the side that would breach it. | Keeps risk bounded and comparable across strategies. |

**What is not modelled (known limitations):**

* **No market impact.** Our orders don't change what other traders do. Quote sizes
  are about $100, small next to typical top-of-book depth, but the effect is not zero.
* **L2, not L3.** Queue position is inferred from aggregate level sizes. With
  order-by-order data it could be tracked exactly.
* **Hidden orders** can absorb trades at our price without being visible in the queue.
* **Exchange rate limits** are approximated with a 100 ms minimum between amendments.

## Strategies

1. **Touch (baseline).** Always join the best bid and the best ask.
2. **Avellaneda–Stoikov (2008)** with a rolling horizon τ.
   Reservation price `r = s − q·γ·σ²·τ`, spread `δ = γσ²τ + (2/γ)·ln(1 + γ/k)`.
   σ² is an online EWMA of 1-second mid variance. `k` is fitted on training trades:
   λ(d) = A·e^(−k·d) for the rate at which trades print at least d ticks from mid.
   Run two ways: **A–S (calibrated k)** uses the fitted `k` and picks γ on train with no
   constraint, i.e. pure theory. **A–S (tuned)** grid-searches γ and a multiplier on `k`
   under a *quoting obligation*: it must fill at least 10% as often as the touch
   baseline on train. A market maker that never trades isn't making a market.
3. **A–S + alpha.** The same quoting, but around a model fair value `s = mid + α̂`
   instead of the mid, where α̂ is the predicted 1-second mid change.
4. **Touch + alpha filter.** In a one-tick market there is no room to widen the
   spread, so the only lever is *whether* to quote each side. Pull the bid when the
   model predicts a drop, pull the ask when it predicts a rise. Also pull the side
   that would grow an already-large inventory.

### The alpha model

A ridge regression of the future mid change (1 s) on five causal features:
L1 and L5 imbalance, microprice deviation, order flow imbalance and signed trade flow.
The features are standardized on train. There is **no intercept**, because an intercept
just learns the training window's drift. R², correlation and direction hit rate are
reported out of sample at 1, 2, 5, 10 and 30 s.

## Methodology and guarding against fooling myself

* **Time split.** The first 35% of each recording is training data; the remaining 65% is
  test data. Everything fitted (alpha coefficients, `k`, γ, `k` multiplier, filter
  threshold) uses training data only. The test window is run once with frozen parameters.
* **One design change after a full run.** The first full run showed tuned A–S
  choosing parameters that never fill, because every quoting configuration lost on train.
  I added the quoting obligation and the cross-fill sensitivity, then reran everything.
  Strategy parameters are still chosen only on train, but this was a methodology change
  made after seeing test results, so it's disclosed here.
* **Design decisions made on train data.** While developing, I looked at the first
  ~15 minutes of recording. That data falls inside the training window, so the
  test window was untouched when the design was frozen (1 s horizon, ridge, no intercept).
* **Attribution, not just PnL.** Every result is split into spread capture vs.
  inventory/adverse selection, and markout curves show *when* after a fill the
  money is lost.
* **Small samples.** This is a couple of hours of data per symbol. The Sharpe ratios
  are noisy, and the results show what can be measured, not a deployable strategy.

## Walk-forward evaluation

One train/test split of a 2-hour recording gives one number per strategy, and no
way to tell skill from luck. `mmsim.walkforward` repeats the whole pipeline over
a multi-day recording:

```
fold 0: |-train 4h-|------------ test 24h ------------|
fold 1:                                    |-train 4h-|------------ test 24h ------------|
```

* **Everything is re-fit per fold** on its training window: the alpha model, A–S `k`,
  and the γ / `k` multiplier / filter-threshold grid searches, with the same quoting
  obligation as the single-split experiment. Test windows tile time, so every test
  hour is traded exactly once.
* **Streaming, not cached.** Each window is parsed once, and all ~60 grid candidates
  (or all 5 test strategies) trade it side by side (`sim.run_many`). A full day never
  sits in memory, and folds run in parallel across processes.
* **Uncertainty.** Test PnL and notional are stored per hour. A circular block bootstrap
  (6-hour blocks, because inventory and volatility make hourly PnL autocorrelated)
  gives 95% intervals for total PnL, PnL per dollar traded, and each strategy's
  difference from the touch baseline. Fees are linear in notional, so they are
  applied afterwards at any level.
* **Outages.** Resting orders are cancelled when the feed drops (cancel-on-disconnect),
  alpha labels never span an outage, and missing minutes are reported.
* **Stability checks.** The report also lists the alpha model's out-of-sample R² per fold
  and the parameters chosen on every fold. Parameters that jump around between folds
  mean the grid search is fitting noise.

```bash
python -m mmsim.walkforward --data data/long --train-hours 4 --test-hours 24
python -m mmsim.walkforward_report --results results/walkforward   # WALKFORWARD.md + charts
```

## Running it

```bash
pip install -e ".[dev]"
python -m pytest                                   # 24 tests: book, checksum, queue, latency, fills, PnL identity, walk-forward
python -m mmsim.recorder --symbols BTC/USD ETH/USD --hours 2 --out data/raw
# multi-day run: stops by itself if free disk drops below --min-free-gb
caffeinate -i python -m mmsim.recorder --symbols BTC/USD ETH/USD SOL/USD LINK/USD XRP/USD \
    --hours 168 --rotate-minutes 30 --min-free-gb 3 --out data/long
python -m mmsim.experiment --symbol BTC/USD --data data/raw
python -m mmsim.report --results results           # charts + results/RESULTS.md
./scripts/run_all.sh                               # everything above, for all symbols
```

## Where to take it next

* L3 data (e.g. Coinbase `full` channel or LOBSTER equities) for exact queue position.
* Rewrite the matching engine in C++/Rust and benchmark it (events/sec, latency percentiles).
* Multi-venue: quote on one exchange and hedge on another; lead–lag between venues.
* Learn quote placement directly (e.g. a fill-probability model × markout model).
* Weeks of data instead of hours, to get Sharpe confidence intervals that mean something.
  *In progress:* a 7-day, five-pair recording for the walk-forward evaluation above.

## References

* Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance, 8*(3), 217–224.
* Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics, 12*(1), 47–88. https://doi.org/10.1093/jjfinec/nbt003
* Guéant, O., Lehalle, C.-A., & Fernandez-Tapia, J. (2013). Dealing with the inventory risk: A solution to the market making problem. *Mathematics and Financial Economics, 7*(4), 477–507. https://doi.org/10.1007/s11579-012-0087-0
* Stoikov, S. (2018). The micro-price: A high-frequency estimator of future prices. *Quantitative Finance, 18*(12), 1959–1966.
