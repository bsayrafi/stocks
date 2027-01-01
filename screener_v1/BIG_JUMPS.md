# Big jumps and HH+HL screener

Guide for new chats and for changing the code. Written 31 Dec 2026 (`--hhskip` and the $20M limit added the same day) from the code as it was then. **If this file and the code disagree, the code is
right: read it first, and update this file after every change.**

The script `run_screener.py` was called `run_v1_intraday_vwap.py` until 31 Dec 2026. On GitHub: workflow `run_screener.yml` (Run Screener), with a menu for full / jumps / hhhl / hhskip.

It answers three questions, on about 1,400 US stocks:

| Report | Shows |
|---|---|
| `--jumps` | **Jumped:** unusually big moves up on the latest day. **Running:** strong 21-day moves. |
| `--hhhl` | Stocks with 2+ days in a row of higher highs AND higher lows, up to the last close. |
| `--hhskip` | The same, but one missed day is allowed: 3+ such days with at most one other day among them. |

It is a **watchlist, not a buy signal**. The rules were tested and showed no edge (see Test results). `--hhskip` has not been tested.

## Commands (from the repo root)

```
python run_screener.py --jumps              # Jumped + Running
python run_screener.py --hhhl               # higher highs + higher lows
python run_screener.py --hhskip             # higher highs + higher lows, one missed day allowed
python run_screener.py --jumps --hhhl       # both, prices downloaded once (any mix of the three works)
python run_screener.py --jumps --notify     # also send the phone version (ntfy); works with --hhhl and --hhskip too
python run_screener.py                      # full v1 screener; writes all three reports at the end (its own ticker list)
```

Takes about 3-5 minutes: a price download of 1-2 minutes, then the cards. News for many cards is slowed by Finnhub's limit.

## Output

| File | What |
|---|---|
| `reports/big_jumps_<date>_<time>.html` | desktop report |
| `reports/big_jumps_<date>_<time>_lite.html` | phone version; this is the one `--notify` sends |
| `data/big_jumps_<date>.xlsx` | all rows: sheets `Jumped` and `Running` |

- HHHL files end in `_hhhl` (`..._hhhl.html`, `..._hhhl_lite.html`, `..._hhhl.xlsx`, sheet `HHHL`); `--hhskip` files end in `_hhskip` (sheet `HHSKIP`).
- `--hhskip` also writes `..._hhskip_charts.html`: only the daily charts of the stocks with a card, all open, in the order of the table (added 1 Jan 2027).
  On the reports index page it is the "Daily charts" link under its report; it is deleted together with the report.
- `<date>` is the day of the latest price bar. `<time>` is New York time when the report was made, so after midnight in New York a report still carries
  the previous trading day's date.
- `reports/` and `data/` are not in Git.

## Rules

**Ticker list** (`JUMP_FILTERS`, from Finviz, one fetch a day): USA, market cap over $300M, average volume over 1M shares. It is `my_filters` without beta
and short interest, because those would hide jumpers such as NVDA. The full run uses `my_filters` as it is.

**Then for every report:** price $5+, average dollar volume of the previous 20 days $20M+, at least 25 days of history, and a price bar for the latest day.

**Why a dollar limit on top of Finviz:** Finviz limits the number of shares, so 1M shares of a $6 stock passes with only $6M a day. $20M is a judgment call,
not a tested number; it was $50M until 31 Dec 2026, which left about 910-925 of the 1,400.

| Term | Definition |
|---|---|
| Normal daily move | average true range as % of the previous close, previous 20 days, latest day left out |
| **Jumped** | up 8%+ on the day, OR up 4%+ and at least 2x the normal daily move |
| **Running** | up 25%+ over 21 trading days AND above the 20-day EMA |
| **HH+HL day** | high above the previous day's high AND low above the previous day's low |
| **HHHL report** | 2+ HH+HL days in a row, counted back from the last close |
| **HHSKIP report** | 3+ HH+HL days counted back from the last close, with at most one missed day among them. The missed day is not counted and can be the last day. Stocks with no missed day are listed too |

A missed day is any day without both a higher high and a higher low: a quiet pause, but also a sharp drop. The "Missed day" column shows how much it moved.

**Today's unfinished bar:** in the jumps report the HH+HL count starts from today, even while the market is open, so it can still change. In the HHHL and
HHSKIP reports today is left out until 16:00 New York. The v2 cards also leave it out.

## Columns

| Column | Meaning | Excel name |
|---|---|---|
| Stock | ticker, price, "1-year high" tag, name, industry, headline | `Ticker`, `Price`, `NewHigh`, `Name`, `Sector`, `Industry`, `News` |
| Day | against the previous close | `Day%` |
| vs open | price against that day's open; before the market opens, the last trading day's close against its open | `VsOpen%`, `Open` |
| x normal | Day / normal daily move | `xNormal` |
| Volume | volume / average of the previous 20 days (not complete while the market is open) | `VolX` |
| 5 days, 21 days | change over that many trading days | `5d%`, `Run%` |
| HH+HL days | days in a row, see above | `HHHLdays` |
| Missed day | `--hhskip` only: date and price change of the missed day; blank = none. Sorts and filters on the change | `MissedDay`, `Missed%` |
| AH %, ON %, Pre % | after-hours, overnight, pre-market price, each against the last regular close; blank = no trade found | `AH%`, `ON%`, `Pre%` |

Excel also has `Gap%` (open against the previous close) and `AvgDollarVol$M`.

## The page

Top to bottom: note, sector / industry buttons, industries with 3+ stocks, table(s), cards.

- **Sort:** click a heading = biggest first (names A-Z); again = flip; another heading = next level (arrows get numbers). "Reset sort" restores the first
  order. That first order is not a level, so the first click replaces it. A second level only matters where the first has equal values (HH+HL days is good).
- **Filter boxes:** `>5`, `<-2`, `>1 <5` (between), `3` = 3 or more. Text under Stock searches ticker, name and industry. All boxes must match. Blank cells
  never match. A red box was not understood and is ignored.
- **Sector / industry buttons:** the v2 bar. They hide table rows AND cards. The choice survives a page refresh in the same tab; the boxes do not.
- **Hover on a ticker:** company, sector, industry, price now, open / high / low / close (or now) of today and of the day before, v2 signal and reason. Hover on "vs open": the two prices behind it.
- **Cards:** the same as in the v2 report. Click a ticker to jump to its card. Their BUY / WATCH / WAIT is the v2 pullback signal, so big jumpers are
  usually WAIT (too far above their average).
- **Phone version:** a list instead of tables; no sorting, filters, buttons or hover.
- Card prices are fetched a little after the table's, so they can differ by some cents during trading.

## Settings

`JUMPS` at the top of `run_screener.py`. It overrides `DEFAULTS` in `screener_v1/big_jumps.py`; add a key to `JUMPS` to change one that is only there.

| Setting | Now | |
|---|---|---|
| `ENABLED` | 1 | 0 = none of the three reports in the full run |
| `FULL_RUN` | jumps, hhhl, hhskip | which reports the full run writes at the end |
| `DAY_PCT`, `DAY_PCT_CALM`, `TIMES_NORMAL` | 8, 4, 2 | the Jumped rule |
| `RUN_DAYS`, `RUN_PCT` | 21, 25 | the Running rule |
| `MIN_PRICE`, `MIN_DOLLAR_VOL` | 5, 20e6 | they apply to all three reports |
| `CARDS`, `MAX_CARDS` | 1, 80 | 0 = tables only, faster; jumpers get cards first |
| `HHHL_MIN`, `HHSKIP_MIN` | 2, 3 | days needed for `--hhhl` and `--hhskip` |
| `HHHL_MAX_CARDS` | 150 | for both; their tables always list all; stocks without a card have no link or hover |
| `CHARTS_PAGE` | 1 | the daily charts page of `--hhskip`; 0 = off |
| `GROUP_MIN`, `MAX_ROWS`, `NEWS_ROWS` | 3, 60, 25 | only in `DEFAULTS`; `MAX_ROWS` does not apply to HHHL and HHSKIP |

## Data sources and keys

Keys come from `.env`. A missing key only leaves its part blank.

| Source | For | Key |
|---|---|---|
| Finviz | ticker list | - |
| Yahoo (yfinance) | daily and hourly prices, company info, analysts | - |
| Alpaca | after-hours, overnight, pre-market | `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` |
| Finnhub | news, free plan 60 calls a minute | `FINNHUB_API_KEY` |
| ntfy | phone | `NTFY_TOPIC` |

## Code map

| Where | What |
|---|---|
| `run_screener.py` | settings; `runJumpsOnly()` (list + prices), `jumpsReport(data, mode)` (connects the data sources) |
| `screener_v1/big_jumps.py` | everything else |
| - `measure()` | one row per stock with all numbers and the `is_jump` / `is_run` flags |
| - `_hhhl_run()` | the HH+HL count (`HHHLdays` includes today, `HHHLclose` stops at the last close) |
| - `_hhskip_run()` | the count with one missed day allowed, always up to the last close (`HHSKIPdays`, `MissedDay`, `Missed%`) |
| - `add_details()`, `add_headlines()` | name, sector, industry, AH / ON / Pre; headlines |
| - `_table()`, `_list()` | desktop table, phone list. **A new column goes in `measure()`, `_table()` (heading AND cell, same order) and `_list()`** |
| - `_TABLE_SCRIPT`, `_CSS` | sorting and filters (JavaScript inside a Python string: `\\` = one backslash) |
| - `_tables()`, `_body()` | which tables a report has; the page above the cards |
| - `v2_cards()`, `_hover()`, `_phone_wait_card()` | cards, hover box, phone card for WAIT stocks (the v2 phone card needs a stop, so it only works for BUY / WATCH) |
| - `_chart_section()`, `write_charts_html()` | the daily charts page (`--hhskip` only), with the card's own chart from `render_daily_chart_svg` |
| - `write_html()`, `run()` | the files; the whole run, `mode="jumps"`, `"hhhl"` or `"hhskip"`. HHSKIP shares the HHHL page: `c["_hhhl"]` is on for both, `c["_skip"]` only for HHSKIP |
| `setups_v2/` | shared with the v2 and overnight reports: `run_screen`, `render_ticker_html`, `_ticker_tip`, `_sector_filter_bar`, `fetch_company_news`. Changes there affect those reports too |

**Keep it this way**
- One Finnhub call per stock. Headlines reuse the news the card fetched, and all calls go through `setups_v2.data.fetch_company_news`, which has the only
  limiter (55 a minute) and retries a 429 after 20, 40 and 60 seconds. A second limiter caused 429 errors before.
- Table rows need `data-tk` = the card id, or the sector buttons skip them. Cells need `data-v` = the raw number, or sorting and filters skip them.
- Phone card ids are `m-<ticker>`, desktop card ids `card-<ticker>`.

## Checked and not checked

- Checked (30 Dec 2026): replayed on 3 Dec 2026, it lists PANW, FTNT, OKTA and CRWD as jumpers; the HH+HL count equals the v2 rule on all 924 stocks;
  sorting, filters, buttons, links and hover tested in a browser.
- Checked (31 Dec 2026, saved prices of 23 Dec): the HHSKIP count equals a separate calculation on all 970 stocks; HHHL is unchanged by the new code;
  "Missed day" sorts and filters in a browser. That day, after a strong week, HHSKIP listed 407 stocks and HHHL 239, so raise `HHSKIP_MIN` if it is too long.
- Checked (1 Jan 2027): a live `--hhskip` run (without Alpaca and Finnhub keys): 49 stocks, 49 cards, and the 49 charts on the charts page are
  identical to those in the report.
- Not checked: `--notify` for these reports, and the three reports at the end of a live full run.
- Known and open: the overnight picker's phone report probably shows an unreadable desktop card for WAIT stocks. `_phone_wait_card()` would fix it.

## Test results (30 Dec 2026): why this is only a watchlist

| Idea | Result |
|---|---|
| HHHL day trade: 2+ HH+HL days, green yesterday, pre-market up; buy the open, sell at +2% / -2% / close | **Loses:** -0.15% a trade after costs, 45% win (1,963 trades on 120 random days, 2017-2026). About -0.05% before costs. All 36 target / stop combinations lose. A sample; the full test was not run. |
| Whole group strong (stock + 5 closest peers beat SPY) | **Failed** in 2005-2015 and 2016-2026; the best account version trailed SPY in both |
| Breakouts, big up days, 3 up days beating SPY | no follow-through over 1-20 days |
| Strong earnings gap, held about 3 weeks | a small edge, dropped as not worth it |

Why the day trade fails: these stocks opened 0.62% above the previous close on average, so the good news was already in the price.

Test scripts: `candidate_plans/run_hhhl_daytrade_test.py`, `run_group_strength_test.py`, `run_trend_earnings_gap_test.py`.
Details are in the Bassem_finance project docs: `hhhl-daytrade-sample-test.md`, `group-strength-test.md`, `trend-plan-earnings-gap.md`.
