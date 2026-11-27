# mmsim: market making on a real limit order book

A research-grade market-making backtester built on **live Kraken order book data**
that I recorded myself. The book is rebuilt from the raw feed and **verified against
the exchange's CRC32 checksum on every update**. Four market-making strategies run
on top of it, from a naive baseline to Avellaneda–Stoikov with a short-horizon alpha
signal. All are evaluated **out of sample**, with the PnL broken into spread capture,
adverse selection and inventory risk.

<!-- RESULTS_SUMMARY -->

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
| `recorder.py` | Async WebSocket recorder: book (depth 25) + trades + instrument metadata, gzip, hourly rotation, gap markers on reconnect |
| `book.py` | L2 book in integer ticks/lots; best bid/ask, microprice, imbalance; Kraken CRC32 checksum |
| `replay.py` | Snapshot + incremental rebuild with depth truncation; checksum validation; resync after gaps; cached/sliced replay |
| `sim.py` | Event-driven simulator: latency, queue position, post-only, three fill mechanisms, inventory limits |
| `features.py` | Causal online features: L1/L5 imbalance, microprice deviation, order flow imbalance (Cont–Kukanov–Stoikov 2014), signed trade flow, EWMA volatility |
| `research.py` | Train-set dataset builder, ridge alpha fit with out-of-sample scoring, horizon sweep |
| `strategies.py` | Touch baseline, Avellaneda–Stoikov, A–S around an alpha fair value, touch with alpha filter; `k` calibration |
| `metrics.py` | PnL = spread capture + inventory PnL − fees; markout curves; per-minute Sharpe; drawdown; break-even fee |
| `experiment.py` | Full pipeline: split → fit on train → grid search on train → frozen test run → fee and latency sweeps |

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
   γ is chosen by grid search **on the training window only**.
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
  test data. Everything fitted (alpha coefficients, `k`, γ, filter threshold) uses
  training data only. The test window is run once with frozen parameters.
* **Design decisions made on train data.** While developing, I looked at the first
  ~15 minutes of recording. That data falls inside the training window, so the
  test window was untouched when the design was frozen (1 s horizon, ridge, no intercept).
* **Attribution, not just PnL.** Every result is split into spread capture vs.
  inventory/adverse selection, and markout curves show *when* after a fill the
  money is lost.
* **Small samples.** This is a couple of hours of data per symbol. The Sharpe ratios
  are noisy, and the results show what can be measured, not a deployable strategy.

## Running it

```bash
pip install -e ".[dev]"
python -m pytest                                   # 16 tests: book, checksum, queue, latency, fills, PnL identity
python -m mmsim.recorder --symbols BTC/USD ETH/USD --hours 2 --out data/raw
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

## References

* Avellaneda, M. & Stoikov, S. (2008). *High-frequency trading in a limit order book.*
* Cont, R., Kukanov, A. & Stoikov, S. (2014). *The price impact of order book events.*
* Stoikov, S. (2018). *The micro-price: a high-frequency estimator of future prices.*
* Guéant, O., Lehalle, C.-A. & Fernandez-Tapia, J. (2013). *Dealing with the inventory risk.*
