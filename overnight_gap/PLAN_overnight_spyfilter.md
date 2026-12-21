# Overnight plan: 0.3% + refill, with the 4-value SPY filter (1% hysteresis + bounce rule, beta ≤ 2 when below)

Bassem's overnight stock plan as agreed on 20 Dec 2026. It is the "0.3% + refill" plan
(see `overnight_gap/PLAN_overnight_0.3_refill.md`) with a relaxed SPY market filter:
1. **1% hysteresis**: once on, keep trading through dips of up to 1% below SPY's 200-day average (beta ≤ 2).
2. **Bounce rule**: while off, trade on nights SPY is rebounding (at least 2% above its 10-day low) and no more
   than 1.5% below its 200-day average (beta ≤ 2).

Buy up to 3 heavily traded S&P 500 stocks at the close, sell them at the next morning's open.

This file is a copy of the Bassem_finance project doc `claude/overnight-plan-0.3-refill-spy-hysteresis.md`
(20 Dec 2026). If they differ, the project doc is the newer one.

**Status (20 Dec 2026):** rules agreed, backtested, and **coded in the live picker** as a separate paper-trading
track: `python run_overnight_5stocks_spyfilter.py` (own log `overnight_gap/live_picks_g2refill_spyfilter.csv`),
next to the current plan and plain 0.3% + refill. See section 5.
On Fri 18 Dec 2026 SPY closed at 727.39 after a ~5.9% three-day rally off Tue 15 Dec's low. `--spy-status`
(dividend-adjusted, as the plan uses): SMA200 731.55, SPY -0.57%, 10-day low 686.33 (+5.98%), switch OFF ->
filter **3 (bounce night)** on Friday's close. (News sites quote 1.15% below an unadjusted average of 735.88.)
For Mon 21 Dec at 15:45 New York: above 731.88 -> value 1 (switch turns ON); 720.85-731.88 -> value 3 (bounce,
beta ≤ 2); below 720.85 -> value 0. The older trackers (unadjusted SMA200, about 736) most likely sit out.

---

## 1. The rules

Run at about **15:30-15:45 New York time** (22:30-22:45 Palestine time; New York is 7 hours behind
for most of the year). All SPY checks use SPY's price at the time of the run ("tonight's price").

### Step 0: SPY filter

**0a. Inputs**
- **Distance** = SPY price / SMA200 - 1, where SMA200 includes tonight's price.
- **10-day low** = SPY's lowest **close** of the previous 10 trading days (not including today).
- **Bounce** = SPY price / 10-day low - 1.

**0b. The switch (the only thing remembered from night to night): ON or OFF**

| SPY tonight | Switch |
|---|---|
| Above its average (distance > 0) | **ON** |
| 0 to 1% below (-1% < distance ≤ 0) | **unchanged** (same as last night) |
| 1% or more below (distance ≤ -1%) | **OFF** |

The bounce rule never changes the switch.

**0c. Tonight's filter value**

| Value | When | Trading tonight |
|---|---|---|
| **1** | switch ON and SPY above its average | Normal plan, beta ≤ 3 |
| **2** | switch ON and SPY 0-1% below its average | Trade, beta ≤ 2 |
| **3** (bounce) | switch OFF, SPY 0-1.5% below its average (-1.5% < distance ≤ 0) **and** bounce ≥ 2% | Trade, beta ≤ 2 |
| **0** | anything else (switch OFF and no bounce) | No trades |

- **Off -> on only above the average.** The switch turns ON only when SPY is above its average again. A bounce
  night (value 3) trades for that night only; the next night is judged again from switch OFF.
- Values 1 and 2 depend on where SPY is tonight; value 3 is checked fresh every night (no memory).
- Edges: distance exactly 0 counts as below (value 2 if ON, possible value 3 if OFF). Exactly -1% turns the switch
  OFF. Exactly -1.5% is outside the bounce range. Bounce exactly 2% passes.

Transitions at a glance (S = switch, V = value):

| Last night | SPY above avg | 0 to 1% below | 1 to 1.5% below | 1.5%+ below |
|---|---|---|---|---|
| S = ON | S ON, V 1 | S ON, V 2 | S OFF, V 3 if bounce ≥ 2% else 0 | S OFF, V 0 |
| S = OFF | S ON, V 1 | S OFF, V 3 if bounce ≥ 2% else 0 | S OFF, V 3 if bounce ≥ 2% else 0 | S OFF, V 0 |

### Step 1: Ranking (every night, unchanged)

- Leave out stocks whose 1-year beta vs SPY is above 3.
- Keep one share class per company (GOOG/GOOGL, FOX/FOXA, NWS/NWSA).
- Rank the remaining S&P 500 stocks by **today's dollar volume** (shares traded so far x last price).

### Step 2: Checks (every trading night, unchanged)

A stock passes the checks if all of these hold:
1. It is above its own 200-day average (using today's price).
2. No earnings today or on the next trading day (Finnhub calendar + Yahoo as a second opinion).
3. Its price is **at least 0.3% above today's open** at the time of the run.

### Step 3: Beta limit and picking (with refill)

**3a. Tonight's beta limit, from the Step 0 value:**

| Filter value | Beta limit |
|---|---|
| 1 | **≤ 3**: the normal rule, already applied in the Step 1 ranking (no extra check) |
| 2 or 3 | **≤ 2**: an extra check on each candidate |

**3b. Pick:** go down ranks 1, 2, 3, 4, 5. A stock is **bought** if it passes the Step 2 checks **and** is
within tonight's beta limit. Stop at 3 buys.

- Ranks 4-5 are used only to fill slots that ranks 1-3 leave empty. Ranks 6+ are never used.
- On value-2/3 nights, a stock with beta above 2 is skipped like any stock that fails a check; the next rank
  fills its slot.
- The ranking does **not** change on value-2/3 nights: a beta 2-3 stock keeps its rank number and is skipped;
  stocks below it do not move up. So rank 6 is never used, however many are skipped.
- Fewer than 3 pass within ranks 1-5 -> the empty slots stay in cash.
- Beta = the same 1-year beta vs SPY the picker uses for the beta-3 rule. Beta exactly 2 passes.
- Position size is the same on every trading night (value 1, 2 or 3).

### Step 4: Buy (unchanged)

Market-on-close (MOC) order, before **15:50 New York** (22:50 Palestine). Each position = capital / 3,
whole shares.

### Step 5: Sell (unchanged)

Everything at the next open: market order, time-in-force **OPG**, entered the same evening or before
**9:28 New York** (16:28 Palestine).

### Step 6: Safety stop (unchanged)

Right after each MOC fill, a sell STOP at fill price x 0.92 (8% below), with "allow outside regular trading
hours" ON, in the same OCA group as the OPG sell (one fills -> the other is cancelled).

---

## 2. Examples (made up)

**A sequence of nights:**

| Night | SPY vs SMA200 | Bounce (vs 10-day low) | Switch | Value | Trading |
|---|---|---|---|---|---|
| Mon | +0.4% | - | ON | 1 | normal, beta ≤ 3 |
| Tue | -0.6% | - | ON | 2 | beta ≤ 2 |
| Wed | -1.3% | +0.5% | OFF | 0 | none |
| Thu | -2.4% | +0.2% | OFF | 0 | none (more than 1.5% below) |
| Fri | -1.2% | +2.6% | OFF | 3 | bounce night, beta ≤ 2 |
| Mon | -0.7% | +1.8% | OFF | 0 | none (bounce below 2%) |
| Tue | -0.3% | +3.1% | OFF | 3 | bounce night, beta ≤ 2 |
| Wed | +0.2% | - | ON | 1 | normal, beta ≤ 3 |

**Picking on a value-2 or value-3 night (beta ≤ 2):**

| Rank | Stock | Beta | vs open | Result |
|---|---|---|---|---|
| 1 | NVDA | 2.1 | +0.8% | skip (beta above 2) |
| 2 | MSFT | 1.1 | +0.5% | **buy** |
| 3 | AAPL | 1.2 | +0.1% | skip (below 0.3%) |
| 4 | AMZN | 1.4 | +0.9% | **buy** (refill) |
| 5 | TSLA | 2.3 | - | skip (beta above 2) |

2 buys, 1 slot in cash. On a value-1 night NVDA and TSLA would have counted (beta ≤ 3).

---

## 3. Backtest

Same data and machinery as the 13 Dec 2026 full test: point-in-time S&P 500, full Yahoo earnings history,
checks at 15:45 New York (Alpaca prices), MOC/OPG fills at official close/open, 8% stop replayed on Alpaca
extended-hours minute bars, IBKR Pro Tiered fees on real share counts. Nights 12 Dec 2016 -> 10 Dec 2026,
starting capital 180,000.

### 3.1 vs the current plan

The "current plan" = ranks 1-3 only (no refill), "green" (above the open by any amount), SPY above SMA200.

| | Current plan | 0.3% + refill (SMA200) | + 1% hysteresis | **This plan (+ bounce rule)** |
|---|---|---|---|---|
| CAGR | 21.1% | 27.6% | 28.5% | **29.3%** |
| Worst drawdown | -9.7% | -9.2% | -9.2% | **-9.2%** |
| Sharpe | 2.17 | 2.39 | 2.44 | **2.49** |
| Ending value of 180,000 | 1.21 M | 2.05 M | 2.19 M | **2.33 M** |
| Trades | 2,779 | 3,409 | 3,431 | **3,469** |
| Average trade (net) | 21.1 bps | 21.9 bps | 22.4 bps | **22.7 bps** |
| Win rate | 57.4% | 57.0% | 57.0% | **57.1%** |
| Extra return vs current plan | - | +5.4%/yr (t = 3.8) | +6.1%/yr (t = 4.1) | **+6.7%/yr (t = 4.4)** |
| 1st / 2nd half vs current plan | - | +4.8 / +6.1%/yr | +5.4 / +6.7%/yr | **+6.3 / +7.1%/yr** |
| Years ahead of current plan | - | 10/11 | 11/11 | **11/11** |
| Total IBKR fees (10 yrs) | 32,064 | 58,070 | 61,451 | **64,870** |

Best / worst trade +13.2% / -8.4%. Capital in use about 46% on average; 2.1 positions per traded night.
SPY buy and hold over the same period: 13.8% CAGR, worst drawdown -33.7%, Sharpe 0.80.

### 3.2 Return by year (%)

| Year | Current plan | 0.3% + refill | + 1% hysteresis | This plan |
|---|---|---|---|---|
| 2016 (Dec) | 2.1 | 2.5 | 2.5 | 2.5 |
| 2017 | 17.8 | 24.9 | 24.9 | 24.9 |
| 2018 | 20.3 | 27.1 | 29.8 | 31.5 |
| 2019 | 7.1 | 10.4 | 10.8 | 11.3 |
| 2020 | 44.7 | 48.4 | 49.6 | 53.4 |
| 2021 | 31.7 | 40.5 | 40.5 | 40.5 |
| 2022 | -3.2 | -3.3 | -0.4 | -0.4 |
| 2023 | 11.5 | 18.7 | 18.7 | 18.7 |
| 2024 | 57.9 | 68.0 | 68.0 | 68.0 |
| 2025 | 22.9 | 33.3 | 33.1 | 33.5 |
| 2026 (to 10 Dec) | 8.9 | 18.4 | 18.8 | 20.8 |

### 3.3 Where the gain comes from (be honest about it)

Of the +6.7%/yr over the current plan:
- **~+5.4%/yr: 0.3% + refill** (solid: t = 3.8, both halves, 10/11 years).
- **~+0.65%/yr: 1% hysteresis with beta ≤ 2.** Only 22 trades on 32 nights in 10 years (+89 bps each). The beta ≤ 2
  part's gain comes from removing 3 losers (NVDA 27 Feb 2020, NVDA 24 Jan 2022, SNDK 25 Mar 2026); the limit of
  2 was chosen after seeing them.
- **~+0.63%/yr: bounce rule** (vs the hysteresis plan, t = 1.8).
  43 bounce nights in 23 episodes, 38 trades averaging +49 bps. Most of it is 3-4 V-rebounds: early Nov 2018,
  18-19 May 2020, 1-7 Apr 2026, Mar 2025; without the best 3 / 4 episodes it adds only +11 / +3 bps/yr. When it
  fails the cost is small (worst bounce trade about -2%; drawdown unchanged).
- Over 30 SPY-filter variants were tested on this one history. Treat the SPY-filter parts (~+1.3%/yr together) as
  **unproven**; expect live results below the backtest (a realistic planning range is roughly 15-25% a year).

### 3.4 SPY-filter variants tested (0.3% + refill, vs the SMA200 rule)

| Rule | CAGR | Worst DD | Extra vs SMA200 | Extra trades (avg net) |
|---|---|---|---|---|
| SMA200 (old rule) | 27.6% | -9.2% | - | - |
| Trade up to 0.5% below (no hysteresis) | 27.4% | -12.8% | -0.14%/yr | 43 (-10 bps) |
| Trade up to 1% below (no hysteresis) | 27.8% | -11.9% | +0.17%/yr | 76 (+7 bps) |
| Trade up to 2% below (no hysteresis) | 28.4% | -11.0% | +0.60%/yr | 112 (+16 bps) |
| 1% hysteresis | 28.0% | -9.2% | +0.27%/yr | 25 (+33 bps) |
| 2% hysteresis | 28.0% | -9.2% | +0.32%/yr | 45 (+22 bps) |
| 1% hyst, beta ≤ 1.5 below | 28.2% | -9.2% | +0.43%/yr | 17 (+76 bps) |
| 1% hyst, beta ≤ 2 below | 28.5% | -9.2% | +0.65%/yr | 22 (+89 bps) |
| 2% hyst, beta ≤ 2 below | 28.5% | -9.2% | +0.67%/yr | 39 (+51 bps) |
| No market filter | 28.4% | -13.4% | +0.66%/yr | 246 (+8 bps) |
| **1% hyst, beta ≤ 2 + bounce 2% / 10 days / 1.5% (this plan)** | **29.3%** | **-9.2%** | **+1.28%/yr** | |

Plain bands (no hysteresis) deepen the drawdown; every hysteresis version keeps it at -9.2%.

### 3.5 Tested and rejected: re-entry from 0 to "on" with momentum (20 Dec 2026)

While off, allow re-entry when SPY is back within 1% below its average AND momentum turns up (velocity = 10-day
% change of SPY's 20-day EMA; acceleration = velocity now - 10 days ago). Script
`run_overnight_spy_reentry_test.py`, report `spy_reentry_test_2026-12-20.txt`.

| Re-entry allowed when | Re-entries | Added trades (avg net) | vs hysteresis plan |
|---|---|---|---|
| velocity > 0 | 9 | 15 (-14 bps) | -0.07%/yr |
| acceleration > 0 | 11 | 18 (+54 bps) | +0.33%/yr (t = 1.4) |
| velocity > 0 & accel > 0 | 6 | 11 (-1 bps) | -0.01%/yr |
| SPY > SMA50 | 11 | 16 (-8 bps) | -0.05%/yr |
| always (no condition) | 23 | 38 (+23 bps) | +0.30%/yr (t = 1.1) |

Rejected: momentum averages lag (velocity and SMA50 lose money); "acceleration" rests on two episodes. This led to
the bounce rule, which reacts to the rebound itself.

### 3.6 The bounce rule: how it was chosen (20 Dec 2026)

Scripts `run_overnight_spy_bounce_test.py` and `run_overnight_spy_bounce_detail.py`; reports
`spy_bounce_test_2026-12-20.txt`, `spy_bounce_detail_2026-12-20.txt` (X=2, N=10, D=3) and
`spy_bounce_detail_2026-12-20_X2_N10_D1.5.txt` (the chosen setting).

First comparison (SPY at most 3% below its average, 0.3% + refill, vs the hysteresis plan):

| Rule | Bounce trades (avg net) | vs hysteresis plan | 1st / 2nd half | Same rule, current plan |
|---|---|---|---|---|
| bounce 2% off 10-day low | 50 (+34 bps) | +0.56%/yr (t = 1.5) | +0.67 / +0.46 | +0.07%/yr |
| bounce 3% | 43 (+33 bps) | +0.48%/yr | +0.66 / +0.30 | +0.13%/yr |
| bounce 4% | 19 (+31 bps) | +0.20%/yr | +0.39 / +0.01 | +0.19%/yr |
| bounce 5% | 11 (-2 bps) | -0.01%/yr | | +0.03%/yr |
| SPY above a rising 10-day average | 30 (+49 bps) | +0.49%/yr | +0.73 / +0.25 | +0.22%/yr |
| 3 up days in a row | 9 (+98 bps) | +0.29%/yr | +0.43 / +0.16 | +0.17%/yr |

Grid (bounce X 1-4%, low window N 5-20 days, max distance D 1.5-5%):
- D = 1.5-3%: every cell positive (+15 to +63 bps/yr), smooth, best at N = 10 and X = 1.5-2%; drawdown unchanged.
- D = 4-5%: second half negative and drawdown up to -10.5% -> the distance limit matters.
- **Chosen: X = 2%, N = 10, D = 1.5%**: +0.63%/yr (t = 1.8), halves +0.85 / +0.41, 38 trades at +49 bps.
  Neighbours (X 1.5-2.5%, N 5-15) +35 to +63 bps/yr. Current plan with the same rule: +0.21%/yr.

Splits of the bounce trades (small samples; hints, not rules): SPY 1-1.5% below +79 bps (13 trades) vs 0-1% below
+34; first night of an episode about 0 vs later nights clearly positive; SPY down on the day at 15:45 +176 bps
(8 trades) vs up 1%+ -4; bounce of 6%+ negative (2 trades). Not turned into extra rules (overfitting).

"Max 2 positions" on bounce nights only scaled the result down; not adopted.

**Beta ≤ 3 on bounce nights (value 3) instead of ≤ 2 - tested and rejected** (value-2 nights kept at ≤ 2; reports
`spy_bounce_test_2026-12-20_D1.5_bbeta2.txt` / `_bbeta3.txt`; `--bounce-beta 3`):

| Bounce 2% / 10 days / 1.5% | Beta ≤ 2 (chosen) | Beta ≤ 3 |
|---|---|---|
| CAGR | 29.3% | 29.3% |
| Worst drawdown | -9.2% | -9.9% |
| Sharpe | 2.49 | 2.45 |
| vs hysteresis plan | +0.63%/yr (t = 1.8) | +0.68%/yr (t = 1.0) |
| Bounce trades (avg net, worst) | 38 (+49 bps, -1.1%) | 53 (+38 bps, -7.3%) |

The 17 extra high-beta trades (MU, SNDK, PLTR, TSLA, NVDA, AMD) summed only +1.4%, 10 of 17 lost, and the result
rests on TSLA 9 May 2025 (+8.0%) against MU and SNDK on 1 Apr 2026 (-7.2%, -7.3% the same night). Same return,
more risk. With bounce 3% it is clearly worse (2nd half negative, drawdown -10.9%). Keep beta ≤ 2 on bounce nights.
(SMA10-up with beta ≤ 3 looked better, +0.81%/yr, but it was not the chosen rule; not pursued.)

### 3.7 Caveat on the test data

Run in the cloud on the Windows PC's cached full-test data (13 Dec 2026). A few dozen trades on nights never traded
by the full test had no Alpaca extended-hours bars, so their stop used the next open. Rerunning on the Windows PC
downloads those bars and makes them exact (stops fired 4 times in 10 years, so the effect should be tiny).

---

## 4. Files and commands

Repo: `pworkspace/stocks` (Windows: Desktop\pworkspace\stocks; the Mac syncs via GitHub).

```
python candidate_plans/run_overnight_spy_band_test.py                                   # plain bands + hysteresis
python candidate_plans/run_overnight_spy_band_test.py --bands 0 --hyst 1,2 --below-beta 1,1.25,1.5,2
python candidate_plans/run_overnight_spy_reentry_test.py                                # momentum re-entry (rejected)
python candidate_plans/run_overnight_spy_bounce_test.py --max-dist 1.5 --bounces 2      # this plan vs alternatives
python candidate_plans/run_overnight_spy_bounce_detail.py --main 2,10,1.5               # grid, leave-out, splits
```

| File | What |
|---|---|
| `candidate_plans/run_overnight_spy_band_test.py` | SPY band / hysteresis / below-SMA beta test (reuses the full test's code and caches) |
| `candidate_plans/run_overnight_spy_reentry_test.py` | momentum re-entry test |
| `candidate_plans/run_overnight_spy_bounce_test.py` | bounce rules (bounce %, SMA10 up, 3 up days), full / max-2 size |
| `candidate_plans/run_overnight_spy_bounce_detail.py` | bounce grid, leave-out episodes, trade splits, trade list |
| `candidate_plans/overnight_tweaks/results/spy_*_2026-12-20*.txt` | all reports |
| `candidate_plans/run_overnight_g2_refill_full_test.py` | the 13 Dec full test (data, panel, stop replay, IBKR fees) |
| `run_overnight_5stocks_spyfilter.py` | **runner for this plan** (settings at the top) |
| `run_overnight_5stocks_percentAbove.py` | runner for plain 0.3% + refill (old SPY rule, unchanged) |
| `overnight_gap/live_picker_g2refill.py` | picking logic for both (SPY filter options off by default) |
| `overnight_gap/PLAN_overnight_spyfilter.md` | this file |

---

## 5. Live picker (built 20 Dec 2026)

```
python run_overnight_5stocks_spyfilter.py --notify        # tonight's picks (15:30-15:45 New York), pushed to the phone
python run_overnight_5stocks_spyfilter.py                 # same, without the phone push (console + log + HTML report)
python run_overnight_5stocks_spyfilter.py --spy-status    # SPY filter state only - any time, weekends too
python run_overnight_5stocks_spyfilter.py --review        # paper-trading results so far
```

- Settings at the top of `run_overnight_5stocks_spyfilter.py`: `MIN_UP = 0.3`, `MAX_RANK = 5`, `CAPITAL = 180000`,
  `SPY_BAND = 1`, `BELOW_BETA_MAX = 2`, `BOUNCE_PCT = 2`, `BOUNCE_DAYS = 10`, `BOUNCE_MAX_BELOW = 1.5`
  (`SPY_BAND = 0` + `BOUNCE_PCT = 0` = old rule). Flags override them for one run (`--spy-band`, `--below-beta`,
  `--bounce-pct`, `--bounce-days`, `--bounce-max-below`).
- Logs: the agreed settings log to `overnight_gap/live_picks_g2refill_spyfilter.csv` (HTML
  `reports/overnight_g2refill_picks_spyfilter_<date>_<time>.html` + `_lite` phone version); any other setting gets
  its own tagged log. The log adds `spy_filter`, `spy_switch`, `spy_vs_sma200_pct`, `spy_vs_low_pct`, `beta_limit`.
- Code: `overnight_gap/live_picker_g2refill.py` (`spy_filter()`, `make_picks_g2(..., sf, spy_adj)`); the SPY options
  are off by default, so `run_overnight_5stocks_percentAbove.py` and its log are unchanged (tested identical).
  `overnight_gap/live_picker.py` only got backward-compatible additions (filter line in the console / HTML / phone
  reports, optional extra log columns).
- The switch is worked out each run from SPY's **dividend-adjusted** daily closes (Yahoo "Adj Close", as in the
  backtest; falls back to unadjusted with a warning); tonight's value uses the live price. Tested: recomputed day by
  day over 2,513 nights it matches the backtest's state machine exactly.
- Report and phone alert show: filter value (0-3) and name, NO TRADES / beta limit, SPY's distance from its average,
  switch yesterday -> tonight, % above the 10-day low; skipped stocks say e.g. "beta 2.12 > 2 (SPY filter 3)".
- Note: the older trackers' plain SPY > SMA200 check uses closes that are **not** dividend-adjusted, unlike the
  backtest (left unchanged; over 10 years it is stricter on 39 nights).

## 6. Next steps

1. ~~Build the live-picker settings~~ done 20 Dec 2026.
2. Paper-trade three tracks side by side: current plan, 0.3% + refill, and this plan. This plan can trade during
   rebounds (value 3) while the other two are off.
3. Compare `--review` results with the backtest after 1-2 months (~23 bps/trade before costs). The SPY-filter parts
   need many value-2/3 nights before they can be judged (a handful a year), so judge them slowly.
4. Optional: rerun the SPY tests on the Windows PC to make the last stops exact.
