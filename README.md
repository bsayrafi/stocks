# stocks

Screeners, strategy research and live signals.

## Run things from this folder

The scripts you start live right here in the project root:

| Script | What it runs | Also started by |
|---|---|---|
| `run_pullbacks.py` | v2 pullback setup screener (`enrich_html_v2`); writes `reports/pullbacks_<list>_<time>_up.html` / `_down.html` / `.csv` | workflow `run_pullbacks`, the local report server |
| `run_screener.py` | v1 screener + intraday VWAP levels; `--jumps` = only the big jumps report, a few minutes (`screener_v1/big_jumps.py`), `--hhhl` = the same report for stocks with 2+ days in a row of higher highs and higher lows, `--hhskip` = the same with one missed day allowed (3+ days), `--notify` = send it to the phone; full guide: `screener_v1/BIG_JUMPS.md` | workflow `run_screener` |
| `run_overnight_spy.py` | evening picks for the S&P 500 overnight plan with the SPY filter (~15:30-15:45 New York); settings at the top of the file, rules in `overnight_gap/PLAN_overnight_spyfilter.md` | workflow `run_overnight_spy` |
| `run_overnight_russell2000.py` | evening picks for the overnight Russell 2000 side plan (~15:30-15:45 New York); rules in `overnight_gap/live_picker_r2000.py` | workflow `run_overnight_russell2000` |
| `run_macro_scan.py` | sector rotation + macro regime scan | workflow `run_macro_scan` |
| `shellscripts/run_local.sh` | any script with the API keys from `.env` | by hand |
| `shellscripts/run_tsm_live_signal.sh` | launchd wrapper | launchd on the Mac |

Candidate plans, being tested before they become plans, in `candidate_plans/` (run them from the project root):

| Script | What it runs | Also started by |
|---|---|---|
| `candidate_plans/run_alt_below50_backtest.py` | multi-year backtest: 4 alternating green/red candles while below the 50-day average (S&P 500 point-in-time universe, by year) | by hand |
| `candidate_plans/run_overnight_tweaks_compare.py` | all overnight top-green tweaks vs the current plan in one table (engine: `candidate_plans/overnight_tweaks/`, results in its `results/`) | by hand |
| `candidate_plans/run_overnight_tweak_strong_green.py` | overnight tweak 1: stronger green candle (top third of range / up 0.5%+ from open / also up on the day) | by hand |
| `candidate_plans/run_overnight_tweak_backfill.py` | overnight tweak 2: refill dropped slots from ranks 4-5 or 4-10 | by hand |
| `candidate_plans/run_overnight_tweak_relvol.py` | overnight tweak 3: rank by relative volume instead of dollar volume | by hand |
| `candidate_plans/run_overnight_tweak_weekend.py` | overnight tweak 4: skip or half-size weekend/holiday nights | by hand |
| `candidate_plans/run_overnight_tweak_exit.py` | overnight tweak 5: exits testable on daily bars (next close, hold on gap up / gap down) | by hand |
| `candidate_plans/run_overnight_tweak_sizing.py` | overnight tweak 6: inverse-volatility sizing, capital spread over the night's picks | by hand |
| `candidate_plans/run_overnight_g2_refill_full_test.py` | full 10-year test of CURRENT vs G2 vs G2 + refill 4-5: point-in-time S&P 500, full earnings history, 15:45 decision prices and the 8% stop replayed on Alpaca extended-hours bars (first run ~1 h, then cached) | by hand |
| `candidate_plans/run_overnight_market_filter.py` | faster market filters for the overnight plans (SPY velocity / acceleration, 50/100-day averages) vs the 200-day filter, with switch timing per decline | by hand |
| `candidate_plans/run_overnight_tweak_g2_combos.py` | overnight tweak 7: G2 (up 0.5%+ from open) with refill from ranks 4-5, relative volume, and a trailing-stop exit on 30-min bars (`cache/bt_bars.pkl`) | by hand |

Older plans, kept in `oldplans/` (run them from the project root):

| Script | What it runs | Also started by |
|---|---|---|
| `oldplans/run_v1_screener.py` | v1 daily screener (Excel + HTML report) | workflow `run_v1_screener` |
| `oldplans/run_v1_buy_entry.py` | v1 screener + buy-zone / dip / trend confirmation | workflow `run_v1_buy_entry` |
| `oldplans/run_confirm_backtest.py` | backtest of the dip/trend accumulation scores | by hand |
| `oldplans/run_overnight_3ll_backtest.py` | 3-lower-lows overnight backtest | by hand |
| `oldplans/run_overnight_hhr_backtest.py` | "two higher highs, then a red candle" overnight backtest | by hand |
| `oldplans/run_streak_alert.py` | daily 3-4 day streak alert (`leaders/`), no edge in the backtests | launchd `com.bassem.streak-alert` via `shellscripts/run_streak_alert.sh`, if still loaded |
| `oldplans/run_overnight_top_green_picks.py` | evening picks for the overnight top-green plan (~15:30-15:45 New York) | by hand |
| `oldplans/run_overnight_5stocks_percentAbove.py` | evening picks for the overnight G2 + refill plan: first 3 of ranks 1-`MAX_RANK` that are `MIN_UP`% above the open - both set at the top of the file (`overnight_gap/live_picker_g2refill.py`; each setting has its own log and report) | by hand |
| `oldplans/run_v2_backtest.py` | walk-forward backtest of the v2 setups | by hand |

    python run_pullbacks.py refresh
    ./shellscripts/run_local.sh run_v1_buy_entry.py                # with keys from .env
    ./shellscripts/run_local.sh fvg_live_signal.py             # any other script, found in its folder by name

Scripts inside the folders run from here too, either way:

    python -m fvg.fvg_live_signal --sector Technology
    python fvg/fvg_live_signal.py --sector Technology

Data folders stay at the root and are created on demand: `data/`, `cache/`, `models/`, `reports/`, `results/`,
`live/`, `logs/` (most are git-ignored).

## The code

| Folder | What it is |
|---|---|
| `common/` | Shared helpers: config (`constants`), indicators, the shared cache (`cache_store`), ticker lists (`tickers`, `tickers_v2`), benchmarks, earnings/event catalysts, macro calendar, survivorship-free universe |
| `screener_v1/` | v1 daily multi-timeframe screener (`enrich_html`, `core_screener`, `buy_entry`) and its v1-only helpers (`disk_cache`, `cached_ticker`, `boxindicators`, `intraday_strategy`) |
| `setups_v2/` | v2 setup screener: `enrich_html_v2` (run / refresh / CSV / ntfy) on top of `engine` (the setup strategy), `indicators`, `data`, `report_html`, `report_mobile`, `config` (all settings); walk-forward backtest, portfolio simulator, local report server (`shellscripts/install_report_server.sh` on the Mac) |
| `confirm/` | Accumulation confirmation on Alpaca 30-min bars (`dip_confirm`, `trend_confirm`) and its backtest |
| `fvg/` | Hourly Fair Value Gap ML pipeline: dataset, model, live signal (workflow `run_fvg_signal`), fill analyses. `rule_backtest/` = older rule-based FVG backtester |
| `trend_tsm/` | Hourly trend model and live signal (launchd `com.bassem.tsm-live-signal`, 07:00) |
| `macro/` | Sector rotation and macro regime |
| `overnight_gap/` | Overnight plan: buy at the close after 3 lower lows, sell at the open; backtest, live picker, event calendar, after-hours exit replay (`ah_exit`) |
| `overnight_hhr/` | Overnight backtest: two higher highs, then a red candle (uses `overnight_gap/`) |
| `leaders/` | 3-4 day streak alert (launchd `com.bassem.streak-alert`) |
| `candidate_plans/` | Ideas under test, not yet plans (see above) |
| `oldplans/` | Runners of older plans (see above) |
| `tools/` | One-off checks (`check_sip_access`: Alpaca SIP access); `build_reports_page`: the GitHub Pages site with the published reports of the last 7 days (workflow `publish_page`) |
