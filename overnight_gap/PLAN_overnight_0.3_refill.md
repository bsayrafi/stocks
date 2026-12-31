# Overnight plan: top S&P 500 names, 0.3% above the open, refill from ranks 4-5

Bassem's overnight stock plan, as decided on 13 Dec 2026 after a full 10-year test.
Buy up to 3 heavily traded S&P 500 stocks at the close, sell them at the next morning's open.
This document has the exact rules, how to run it, every test result and what was tried and rejected.
Status (20 Dec 2026): ready to paper-trade next to the older "current plan". SPY is below its
200-day average, so neither plan buys anything until it recovers.

---

## 1. The rules

Run at about **15:30-15:45 New York time** (22:30-22:45 Palestine time; New York is 7 hours behind
for most of the year).

0. **Market filter**: trade only if SPY is above its 200-day average (using today's price).
   Otherwise no trades tonight.
1. **Ranking**: leave out stocks whose 1-year beta vs SPY is above 3. Keep one share class per company
   (GOOG/GOOGL, FOX/FOXA, NWS/NWSA). Rank the remaining S&P 500 stocks by **today's dollar volume**
   (shares traded so far x last price).
2. **Checks**: a stock passes if all of these hold:
   - it is above its own 200-day average (using today's price)
   - no earnings today or on the next trading day (Finnhub calendar + Yahoo as a second opinion)
   - its price is **at least 0.3% above today's open** at the time of the run
3. **Pick (with refill)**: go down ranks 1, 2, 3, 4, 5 and **buy the first 3 that pass**.
   Ranks 4-5 are used only to fill slots that ranks 1-3 leave empty. Ranks 6+ are never used.
   Fewer than 3 pass -> the empty slots stay in cash.
4. **Buy**: market-on-close (MOC) order, before **15:50 New York** (22:50 Palestine).
   Each position = capital / 3, whole shares.
5. **Sell**: everything at the next open: market order, time-in-force **OPG**, entered the same evening
   or before **9:28 New York** (16:28 Palestine).
6. **Safety stop**: right after each MOC fill, a sell STOP at fill price x 0.92 (8% below), with
   "allow outside regular trading hours" ON, in the same OCA group as the OPG sell
   (one fills -> the other is cancelled).

Example (10 Aug 2026): NVDA (rank 1) red -> skip; MSFT +1.21% -> buy; AAPL +0.47% -> buy;
PLTR (rank 4) +2.47% -> buy, filling NVDA's slot; AMZN (rank 5) passes but 3 slots are full.

The **"current plan"** it is compared with is the same, except: ranks 1-3 only (no refill) and
"green" (price above the open by any amount) instead of 0.3%.

---

## 2. How to run it

Repo: `pworkspace/stocks` (Windows PC; the Mac at `~/Documents/pworkspace/stocks` syncs via GitHub).

```
python oldplans/run_overnight_5stocks_percentAbove.py --notify          # tonight's picks, pushed to the phone (ntfy)
python oldplans/run_overnight_5stocks_percentAbove.py --review          # paper-trading results so far
python oldplans/run_overnight_top_green_picks.py --notify               # the current plan, for comparison
python oldplans/run_overnight_top_green_picks.py --review
```

Settings at the top of `oldplans/run_overnight_5stocks_percentAbove.py` (flags override them for one run):

```python
MIN_UP = 0.3       # % above today's open (0 = just green)
MAX_RANK = 5       # refill from ranks 4..MAX_RANK (3 = no refill)
CAPITAL = 180000   # None = OVERNIGHT_CAPITAL in .env, else 25,000
```

- Code: `overnight_gap/live_picker_g2refill.py` (reuses `overnight_gap/live_picker.py` for data,
  earnings, HTML report and ntfy).
- Live data: Alpaca (keys in `.env`), Yahoo as fallback. Earnings: `FINNHUB_API_KEY` in `.env`.
- Log: `overnight_gap/live_picks_g2refill.csv` (other settings get their own log, e.g.
  `live_picks_g2refill_r5_up0.25.csv`). HTML: `reports/overnight_g2refill_picks_<date>_<time>.html`
  (+ `_lite` phone version).
- `--review` compares logged picks with the real close -> next open; the full test's expectation is
  about **23 bps per trade before costs**.

---

## 3. How it was tested (full test)

Script: `candidate_plans/run_overnight_g2_refill_full_test.py` (report in
`candidate_plans/overnight_tweaks/results/g2_refill_full_test_2026-12-13.txt`). Nights
12 Dec 2016 -> 10 Dec 2026.

- **Universe**: the S&P 500 as it was on each date (point-in-time membership, fja05680/sp500),
  renamed companies mapped (FB->META, ANTM->ELV, ...). 119 past members have no Yahoo prices
  (mostly delisted/acquired; none are typical top-5 dollar-volume names).
- **Earnings**: full Yahoo earnings history (about 20 years per stock).
- **Decision at 15:45**: checks use Alpaca 15:45 prices, as the live picker sees them; fills at
  the official close (MOC) and official open (OPG).
- **Stop**: the 8% stop replayed on Alpaca extended-hours minute bars (after-hours 16:00-20:00,
  pre-market 04:00-09:30) for every trade.
- **Costs**: IBKR Pro Tiered fees on the real share count (unadjusted prices, whole shares, account
  growing): USD 0.0035/share (min 0.35, max 1%), MOC 0.0016 / OPG 0.0015 per share (Nasdaq rates),
  clearing 0.0002/share, pass-through, SEC 0.0000206 x value sold, FINRA TAF 0.000195/share sold,
  CAT. Model: `candidate_plans/overnight_tweaks/ibkr_fees.py`.
- **Dividends**: included in the close -> open return on ex-dates.

---

## 4. Results

### 4.1 Main result (starting capital 180,000, IBKR fees)

| | Current plan | **0.3% + refill** | SPY buy & hold |
|---|---|---|---|
| CAGR | 21.1% | **27.6%** | 13.8% |
| Worst drawdown | -9.7% | **-9.2%** | -33.7% |
| Sharpe | 2.17 | **2.39** | 0.80 |
| Ending value of 180,000 | 1.21 M | **2.05 M** | |
| First half (Dec 2016 - Dec 2021) CAGR | 23.5% | 29.4% | |
| Second half (Dec 2021 - Dec 2026) CAGR | 18.7% | 25.8% | |
| Trades (stock buys) | 2,779 (~278/yr) | 3,409 (~341/yr) | |
| Nights with at least one buy | 1,537 | 1,613 | |
| Average buys per traded night | 1.8 | 2.1 | |
| Capital in use (average) | 37% | 45% | |
| Win rate per trade | 57.4% | 56.9% | |
| Average / median trade (net) | 0.21% / 0.13% | 0.22% / 0.13% | |
| Best / worst trade | +13.2% / -8.4% | +13.2% / -8.4% | |
| Stops triggered (10 years) | 3 | 4 | |
| Total IBKR fees (10 years) | 32,064 | 58,070 | |
| Average fee per trade | 0.70 bps | 0.78 bps | |

With 25,000 starting capital: 0.3% + refill 27.1% CAGR (ends at 273,598), current plan 20.5%
(160,795). Fees are a bigger share of small trades (USD 0.35 minimum commission), costing
about 0.5% a year.

Refill: 1,051 of the 3,409 buys (31%) came from ranks 4-5. They averaged 0.17% net per trade,
vs 0.24% for ranks 1-3: weaker, but still clearly positive.

Worst trades (the 4 stops, then the worst normal night): MRNA 19 Aug 2026 -8.4%, NVDA and AAPL 2 Aug 2024 -8.2% each, INTC 22 Jun 2026
-8.2%, MU 3 Jun 2026 -6.7%.

Most traded: AAPL 731, NVDA 556, AMZN 439, MSFT 364, TSLA 360, META 285, AMD 200, NFLX 72, MU 65.

On the 2,101 nights with SPY above its 200-day average: 0 buys on 491 nights, 1 on 489, 2 on 449,
3 on 672. SPY was below its 200-day average (no trading) on 412 nights.

### 4.2 Return by year (180,000 start)

| Year | Current plan | 0.3% + refill | SPY |
|---|---|---|---|
| 2016 (Dec) | 2.1 | 2.5 | -0.7 |
| 2017 | 17.8 | 24.8 | 21.7 |
| 2018 | 20.3 | 27.1 | -4.6 |
| 2019 | 7.1 | 10.4 | 31.2 |
| 2020 | 44.7 | 48.4 | 18.3 |
| 2021 | 31.7 | 40.5 | 28.7 |
| 2022 | -3.2 | -3.3 | -18.2 |
| 2023 | 11.5 | 18.7 | 26.2 |
| 2024 | 57.9 | 68.0 | 24.9 |
| 2025 | 22.9 | 33.3 | 17.7 |
| 2026 (to 10 Dec) | 8.9 | 18.4 | 4.0 |

Ahead of the current plan in 10 of 11 years (2022 within 0.1%).

### 4.3 Threshold sweep (refill ranks 4-5, 25,000 start, IBKR fees)

| Up from open by | Trades | CAGR | Worst DD | Sharpe | vs current | 1st half | 2nd half | Years ahead |
|---|---|---|---|---|---|---|---|---|
| 0% (just green) | 3,921 | 26.8% | -11.5% | 2.23 | +5.2%/yr | +4.4% | +6.1% | 10/11 |
| 0.1% | 3,760 | 27.2% | -10.1% | 2.29 | +5.6%/yr | +4.0% | +7.2% | 10/11 |
| 0.2% | 3,578 | 26.5% | -9.1% | 2.27 | +5.0%/yr | +3.5% | +6.4% | 10/11 |
| 0.25% | 3,481 | 26.1% | -9.1% | 2.25 | +4.7%/yr | +3.3% | +6.1% | 10/11 |
| **0.3%** | **3,409** | **27.1%** | **-9.2%** | **2.37** | **+5.5%/yr** | **+4.9%** | **+6.1%** | **10/11** |
| 0.4% | 3,238 | 25.3% | -10.1% | 2.25 | +4.0%/yr | +3.1% | +4.9% | 11/11 |
| 0.5% | 3,062 | 24.0% | -11.3% | 2.20 | +2.9%/yr | +2.3% | +3.6% | 8/11 |
| 0.75% | 2,657 | 21.6% | -12.3% | 2.11 | +1.0%/yr | +0.2% | +1.8% | 8/11 |
| 1% | 2,302 | 21.3% | -10.4% | 2.19 | +0.7%/yr | -0.2% | +1.6% | 8/11 |
| Current plan (no refill) | 2,779 | 20.5% | -9.7% | 2.14 | - | | | |

Reading it: **the refill is the source of the gain** (+4-5.6% a year for every threshold from 0% to
0.4%). The threshold is fine-tuning: 0.2-0.3% gives the smallest drawdowns. Differences between
neighbouring thresholds are noise (0.1% vs 0.25%: t = 1.4; 0.1% vs 0.3%: t = 0.1). 0.3% was chosen
for return plus small drawdowns; it sits near the upper edge of the good region (0.5%+ is worse).

### 4.4 Other robustness results (full test)

- **Refill depth** (0.5% threshold): rank 4 only +1.3%/yr, ranks 4-5 +2.9%/yr, ranks 4-6 +4.6%/yr
  vs the current plan.
- **Without the 8% stop** (0.5% + refill): CAGR 23.4% vs 24.0% with it, worst trade -14.2% vs -8.4%.
- **15:45 checks vs final-close checks**: the 15:45 decision does not hurt (current plan 20.5% vs
  18.8% when judged on the close).
- **Flat costs** (0.25% + refill, close to 0.3%): CAGR 27.8% at 0 bps, 24.9% at 2 bps, 20.6% at
  5 bps, 13.8% at 10 bps per round trip. IBKR Tiered works out to about 0.8-0.9 bps.
- **Capital**: 25,000 -> 180,000 adds about +0.5% a year (the USD 0.35 minimum commission stops
  mattering). Market impact is not modelled; MOC/OPG orders of USD 60k-700k are small next to
  mega-cap auction volumes.

---

## 5. Tested and rejected

Quick tests (`candidate_plans/run_overnight_tweak_*.py`) and follow-ups:

- **Close in the top third of the day's range** (instead of green): worse. Stocks closing near the
  high did worse overnight.
- **0.5% threshold without refill (G2)**: better trades but more cash; ~1.6% a year behind the
  current plan in the full test.
- **Ranking by relative volume** (today's volume vs 20-day average), alone or as a filter: clearly
  worse; adds nothing once the 0.3-0.5% check is applied.
- **Skipping or half-sizing Friday/holiday nights**: worse; Friday nights were among the best.
- **Exits**: holding to the next close, holding on gap-ups or gap-downs, and a 1-2% trailing stop
  into the next day (30-minute bars, 2025-2026): all worse than selling at the open.
- **Inverse-volatility sizing**: worse. **Spreading capital over fewer picks** (max 1/2 each): more
  return only by using more capital; no better Sharpe.
- **Trading when SPY is below its 200-day average**: those trades averaged about -0.1% each; worse
  return and much deeper drawdowns (-17% to -21%).
- **Faster market filters** (`candidate_plans/run_overnight_market_filter.py`: SPY velocity /
  acceleration, 50/100-day averages, 20-day change): switch off 1-5 weeks earlier but sit out good
  nights and whipsaw; none beat the 200-day filter. Closest: "SMA200, or a fresh recovery above the
  50-day" (+0.25%/yr, noise). These were run on offline data; rerun the script for full-test data.

---

## 6. Risks and limits

- **In-sample choice**: the threshold and refill depth were chosen on this same 10-year history.
  The refill's gain is consistent (both halves, 10/11 years, every threshold 0-0.4%), but expect live
  results to be somewhat lower than the backtest.
- **Gaps through the stop**: a big overnight gap can blow past the 8% stop (-13.4% happened once at
  0.25%). The stop cannot act in the 20:00-04:00 overnight session.
- **Concentration**: mostly AAPL, NVDA, AMZN, MSFT, TSLA, META, AMD. A bad night for mega-cap tech
  hits several positions at once (e.g. 2 Aug 2024: NVDA and AAPL both stopped).
- **Regime**: the edge needs a rising market (hence the SPY filter). Flat/choppy years were modest
  (2019 +10%, 2022 -3%).
- **Data gaps**: 119 past members without prices; current SEC fee rate applied to all years;
  Nasdaq auction fees used for every stock.
- **Real fills**: MOC/OPG fill at the official auction prices, as modelled; the main live risk is a
  missed deadline (15:50 MOC, 9:28 OPG).

---

## 7. Next steps

1. Paper-trade both pickers each evening once SPY is back above its 200-day average.
2. After 1-2 months, compare `--review` of both with the backtest (~23 bps/trade before costs for
   0.3% + refill, ~22 for the current plan). Do not switch thresholds on a few weeks of results.
3. Switch to 0.3% + refill if live results look like the backtest.
4. Optional: rerun `candidate_plans/run_overnight_market_filter.py` on the full-test data.

## 8. Files

| File | What |
|---|---|
| `oldplans/run_overnight_5stocks_percentAbove.py` | runner for this plan (settings at the top) |
| `overnight_gap/live_picker_g2refill.py` | picking logic for this plan |
| `oldplans/run_overnight_top_green_picks.py`, `overnight_gap/live_picker.py` | the current plan |
| `candidate_plans/run_overnight_g2_refill_full_test.py` | the full 10-year test (caches in `cache/overnight_full_test/`) |
| `candidate_plans/overnight_tweaks/ibkr_fees.py` | IBKR Tiered fee model |
| `candidate_plans/overnight_tweaks/results/` | all reports and trade CSVs |
| `candidate_plans/run_overnight_tweak_*.py`, `run_overnight_tweaks_compare.py` | quick tweak tests |
| `candidate_plans/run_overnight_market_filter.py` | market-filter test |
| `overnight_gap/ah_exit.py` | extended-hours stop replay (Alpaca) |
