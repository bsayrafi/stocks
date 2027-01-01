import os
import sys
import time
from datetime import datetime, timedelta, timezone
import pandas as pd

from common import tickers_v2

# 1. Setup Working Directory for GitHub Actions
WORK_DIR = os.getcwd() 
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

# Import local modules (Ensure these files are uploaded to your GitHub repo!)
from common import constants
from common import indicators
from common import tickers
from common import excel_writer
from common import result_filters
import finvizfinance.screener.overview 
from screener_v1 import enrich_html
from common import event_catalysts
from screener_v1 import buy_entry
from screener_v1 import core_screener as screener
from common import data_loader
from common.profiling import reset_profile, print_profile_summary, profile_step
from screener_v1 import external_data
import requests
from screener_v1.sector_valuation import *
from screener_v1.strategy import *
from screener_v1 import core_screener as screener #type:ignore
from requests.adapters import HTTPAdapter
from screener_v1.buy_entry import *
from common.event_catalysts import *

# 2. Securely load API Token
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")


MAX_WORKERS = 4   # parallel ticker workers (was 6; watch the summary for Yahoo rate-limit outliers)

# Same-day disk caches (see cached_ticker.py). The first run each day fetches fresh
# data; later runs that day reuse it. Skipped for tickers within 2 days of earnings.
#   CACHE_INFO_DAILY:    .info -> price-based ratios (market cap, P/E, EV/EBITDA, FCF yield)
#                        reflect the first run of the day. Set to 0 to always fetch fresh.
#   CACHE_ANALYST_DAILY: recommendations, EPS revisions / trend / estimates.
constants.CONFIG["CACHE_INFO_DAILY"] = 1
constants.CONFIG["CACHE_ANALYST_DAILY"] = 1
constants.CONFIG["EARNINGS_FRESH_WINDOW_DAYS"] = 2

lowTickers, midTickers, highTickers = [], [], []     # filled by tickers_v2.fetch_tickers() in run()
my_filters = {
          #'Index': 'S&P 500',      # other options: 'NASDAQ 100', 'DJIA', 'RUSSELL 2000', 'Any'
          'Country': 'USA',
          'Market Cap.': '+Small (over $300mln)',
          'Float Short': 'Under 30%',
          #'Sector': 'Technology',
          #'Analyst Recom.': 'Buy or better',
          'Average Volume': 'Over 1M',
          #'P/E': 'Under 60',
          #'Forward P/E': 'Under 30',
          #'Beta': 'Under 2',
          #'InstitutionalTransactions': 'Positive (>0%)',
          #'Price': 'Under $2',
          
    }


# ---------------------------------------------------------------------------
# Excel output filters (applied to the results before the .xlsx is written)
# ---------------------------------------------------------------------------
#   Each bucket's full results are still written to s/m/lmarket_data_<day>.xlsx as before.
#   ENABLED        1 = also write ONE file, data/market_data_<day>_filtered.xlsx, with the
#                  rows from all buckets (small, medium, large) that pass FILTER_RULES
#   SORT_BY        column to sort the filtered file by ("" = keep screener order)
#   SORT_DESC      True = highest first
#   MAX_ROWS       keep only the top N rows after sorting (0 = no limit)
EXCEL_FILTER = {
    "ENABLED": 1,
    "SORT_BY": "QualityScore",
    "SORT_DESC": True,
    "MAX_ROWS": 0,
}

# Rules: (column, op, value). All active rules must pass (AND).
# Comment a line out to switch that rule off.
# ops: > >= < <= == !=  |  "between" (lo, hi)  |  "in" / "not in" [list]  |  "contains" / "not contains"
# Column names ignore surrounding spaces ("G1" matches "G1 ").
# Rows with a missing value fail the rule (except for !=, not in, not contains).
FILTER_RULES = [
    # --- trend / technicals ---
   # ("AboveSMA",        "==", 1),             # price above the 50 SMA
    #("RSI1",            "between", (35, 70)), # not oversold, not overbought
    #("ADX",            ">=", 20),            # some trend strength
    #("BuyScore",       ">=", 1.5),
    #("SellScore",       "==", 0),
    #("ExhaustionSell",  "==", 0),
    #("%FromHigh",      "<=", 15),            # within 15% of the 52-week high

    # --- fundamentals / quality ---
    #("FCFYield",       ">=", 3),
    #("PEG",            "between", (0, 2.5)),
    #("CashToDebt",     ">=", 0.2),

    # --- analysts ---
    #("TargetUpsidePct", ">=", 5),
    #("AnalystBias",    "in", ["BULLISH"]),
    #("BuyPCT",         ">=", 0.6),

    # --- liquidity / risk ---
    #("DAvgVol",        ">=", 1_000_000),
    #("Beta",           "<=", 1.5),
    #("MarketCap",      ">=", 2_000_000_000),

    # --- sectors ---
    #("Sector",         "not in", ["Utilities", "Real_Estate"]),
    #("Sector",         "in", ["Technology", "Healthcare"]),
    #("RecMean", "<=", 2.0),     # analyst consensus Buy or better (1 = Strong Buy, 5 = Strong Sell)
    #("Ext%", ">=", 1),             # gapping up at least 1%
    ("NearEarnings",    "==", 0),             # skip names close to earnings
    ("QualityScore",    ">=", 60),
    ("G1",             "==", 1),             # most recent day was green
    ("G2",             "==", 1),             # most recent day was green
    ("G3",             "==", 1),             # most recent day was green

    #("PEG", "between", (0, 4)),
    #("ForwardPE", "between", (0, 30)),
    #("TrailingPE", "between", (0, 60)),

]


# ---------------------------------------------------------------------------
# Big jumps report (screener_v1/big_jumps.py): reports/big_jumps_*.html + data/big_jumps_*.xlsx
# ---------------------------------------------------------------------------
#   python run_screener.py --jumps            only the jumps report (a few minutes, no fundamentals)
#   python run_screener.py --jumps --notify   ... and send it to the phone (NTFY_TOPIC)
#   python run_screener.py --hhhl             instead: stocks with HHHL_MIN+ days in a row of higher highs AND higher
#                                                     lows up to the last close (reports/big_jumps_*_hhhl.html); --jumps --hhhl = both
#   python run_screener.py --hhskip           like --hhhl, but one missed day is allowed: HHSKIP_MIN+ such days with at most
#                                                     one other day among them (reports/big_jumps_*_hhskip.html, and _hhskip_charts.html = its daily charts only)
#   The full run writes the reports in FULL_RUN too, for its own (narrower) ticker list. ENABLED 0 = none of them in the full run.
JUMPS = {
    "ENABLED": 1,
    "FULL_RUN": ["jumps", "hhhl", "hhskip"],   # reports written at the end of the full run
    "DAY_PCT": 8,            # jump = up this % on the day ...
    "DAY_PCT_CALM": 4,       # ... or up this % and at least
    "TIMES_NORMAL": 2,       #     this many times the stock's normal daily move
    "RUN_DAYS": 21,          # running = up RUN_PCT % in this many trading days, above the 20-day EMA
    "RUN_PCT": 25,
    "MIN_PRICE": 5,
    "MIN_DOLLAR_VOL": 20e6,  # average dollars traded per day (price x shares); Finviz only limits the number of shares
    "CARDS": 1,              # below the tables: a v2 setup card for each stock (0 = tables only, faster)
    "MAX_CARDS": 80,
    "HHHL_MIN": 2,           # --hhhl: at least this many days in a row, from the last close going back
    "HHSKIP_MIN": 3,         # --hhskip: at least this many such days, with at most one missed day among them
    "HHHL_MAX_CARDS": 150,   # --hhhl / --hhskip: cards for the first ones; the table always has all
    "CHARTS_PAGE": 1,        # --hhskip: also a page with only the daily charts of those cards, all open (0 = off)
}
# Ticker list for --jumps: my_filters WITHOUT the beta and short-interest limits, which would hide many jumpers (e.g. NVDA, MU)
JUMP_FILTERS = {k: v for k, v in my_filters.items() if k not in ("Beta", "Float Short")}


SIZE_LABELS = {0: "Small", 1: "Medium", 2: "Large"}   # "Size" column in the filtered file

EXPORT_STYLE = dict(
    target_col="G1 ",
    sheet_name="Sheet1",
    color_map={
        "1": "E2EFDA",  # Soft Green
        "0": "FFF2F2",  # Soft Red
    },
    header_bg="1F4E78",   # Dark Blue Header (Change to e.g. "2F5597", "333333", etc.)
    header_text="FFFFFF", # White text
)


debugTickers = [
    "S", "CCC","WLTH",
    "LDOS","DOCN","NOW","INTU","AVT","CRM","FICO","AAPL","MSFT","IBM","DDOG","WDAY",

        ]
  # 2 Large
  # 1 Medium
  # 0 small



def getTickers(num):

  with profile_step("main: finviz ticker list"):
    if num!=3:
        #filteredTickers = tickers.get_tickers(my_filters)
        lowTickers, midTickers, highTickers = tickers_v2.fetch_tickers(my_filters)

    else:
        filteredTickers = debugTickers

    print(f"Ticker counts: Small={len(lowTickers)}, Medium={len(midTickers)}, Large={len(highTickers)}")
    return lowTickers, midTickers, highTickers


def loadData(num, filteredTickers, force_redownload=False):

  constants.set_pkl_path(num)

  with profile_step("main: daily price download"):
     _, data = data_loader.load_or_download_market_data(filteredTickers,force_redownload)
     return data


def     setEnable(num):
    constants.CONFIG["ENABLE_INTRADAY"] = num
    constants.CONFIG["SHOW_PREMARKET_PRICE"] = num
    constants.CONFIG["ENABLE_ANALYST_DATA"] = num
    constants.CONFIG["ENABLE_FINVIZ"] = 0          # always off (see top of file)
    constants.CONFIG["ENABLE_RAW_STATEMENTS"] = num
    constants.CONFIG["ENABLE_ALTMAN_ZSCORE"] = 0   # always off: saves 2 statement requests per ticker
    constants.CONFIG["ENABLE_CMF"] = num
    constants.CONFIG["ENABLE_INTRADAY"] = 0
    constants.CONFIG["ENABLE_DIP_STRATEGY"] = num
    constants.CONFIG["ENABLE_VALUATION"] = num
    constants.CONFIG["ENABLE_SHORT_INTEREST"] = 0
    constants.CONFIG["ENABLE_EPS_DATA"] = num
    constants.CONFIG["ENABLE_EARNINGS_DATES"] = num
    constants.CONFIG["ENABLE_CASH_METRICS"] = num

def runCoreScreener(num=2, filteredTickers=None, force_redownload=True) :
        

    if not filteredTickers:
        print(f"[bucket {num}] No tickers - skipping.")
        return

    start = time.time()
    reset_profile()   # timings are per run (small caps and large caps reported separately)

    data = loadData(num, filteredTickers, force_redownload)
    if data is None or len(data) == 0:
        print(f"[bucket {num}] No price data downloaded - skipping.")
        return
    extra_data_store = {}

    print(f"Loaded {len(data)} tickers of {len(filteredTickers)} requested. ")
          
    # 1. Check the macro regime first
    with profile_step("main: SPY trend check"):
        market_bullish = screener.is_market_in_uptrend("SPY", 200)

    # 2. Halt or warn based on the regime
    if not market_bullish:
        print("WARNING: Broad market is in a downtrend. 80% of stocks follow the market.")
        print("Action: Suspending new fundamental dip-buys until SPY recovers.")
        # Option A: sys.exit("Stopping script execution to protect capital.")
        # Option B: Let it run, but append a global "MacroRisk" flag to your Excel output.

    #results2 = screener.evaluate_tickers(filteredTickers, data, extra_data_store=extra_data_store)
    results2 = screener.evaluate_tickers_parallel(
        filteredTickers, data,
        max_workers=MAX_WORKERS,
        extra_data_store=extra_data_store,
    )

    results_df2 = pd.DataFrame(results2)

    # ---> START OF REPLACEMENT BLOCK <---
    if not results_df2.empty:

        # 1. Sector Valuation
        if constants.CONFIG["ENABLE_COMPANY_INFO"] == 1 and constants.CONFIG["ENABLE_VALUATION"] == 1:
            with profile_step("main: sector valuation"):
                results_df2, sector_medians = add_sector_relative_valuation(results_df2)
            print("\nSector median valuations (this batch):")
            print(sector_medians)

        # 2. Final Quality Scoring
        if constants.CONFIG["ENABLE_DIP_STRATEGY"] == 1:
            with profile_step("main: quality scores"):
                results_df2 = combine_final_quality_scores(results_df2)

    else:
        print("No tickers passed the technical screening criteria. DataFrame is empty.")
    # ---> END OF REPLACEMENT BLOCK <---


    if not results_df2.empty:
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        #print(results_df2.to_string(index=False))
        csv_filename = constants.CONFIG["PKL_PATH"].replace(".pkl","")
        csv_filename = csv_filename + "_" + constants.get_dayprefix() + ".xlsx"
        #results_df2.to_excel(csv_filename, index=False, sheet_name="Results",engine="openpyxl")
        status_colors = {
            "1": "E2EFDA",  # Soft Green
            "0": "FFF2F2",     # Soft Red
            #"Pending": "FFF2CC"     # Soft Yellow
        }
        with profile_step("main: excel export"):
          excel_writer.export_df_with_row_colors(
            df=results_df2,
            file_path=csv_filename,
            **EXPORT_STYLE,
        )
    else:
        print("Error!")

    elapsed = time.time() - start

    print(f"Run took {elapsed:.1f}s for {len(filteredTickers)} ticker(s) "
                        f"({elapsed/max(len(filteredTickers),1):.2f}s/ticker)")
    print_profile_summary(elapsed, len(filteredTickers), max_workers=MAX_WORKERS)

    return results_df2 if not results_df2.empty else None


def writeFilteredFile(bucket_results):
    """Combine all buckets, apply FILTER_RULES, write data/market_data_<day>_filtered.xlsx."""
    frames = []
    for num, df in bucket_results.items():
        if df is None or df.empty:
            continue
        df = df.copy()
        df.insert(1, "Size", SIZE_LABELS.get(num, str(num)))
        frames.append(df)
    if not frames:
        print("[filters] No results from any bucket - filtered file not written.")
        return

    combined = pd.concat(frames, ignore_index=True)
    filtered_df, report = result_filters.apply_filters(
        combined, FILTER_RULES,
        sort_by=EXCEL_FILTER["SORT_BY"],
        sort_desc=EXCEL_FILTER["SORT_DESC"],
        max_rows=EXCEL_FILTER["MAX_ROWS"],
        label="all buckets",
    )
    print("\n".join(report))
    print("[filters] per size: " + ", ".join(
        f"{label}={int((filtered_df['Size'] == label).sum())}" for label in SIZE_LABELS.values()))

    data_dir = os.path.dirname(constants.CONFIG["PKL_PATH"])
    file_path = os.path.join(data_dir, "market_data_" + constants.get_dayprefix() + "_filtered.xlsx")
    excel_writer.export_df_with_row_colors(df=filtered_df, file_path=file_path, **EXPORT_STYLE)
    print(f"[filters] {len(filtered_df)} rows -> {file_path}")


   



    
    


def jumpsReport(data, mode="jumps"):
    """Write the big jumps report from daily prices; --notify also sends it to the phone.
    mode "hhhl" = the higher highs + higher lows report; "hhskip" = the same with one missed day allowed."""
    from screener_v1 import big_jumps
    from screener_v1.cached_ticker import CachedTicker
    from screener_v1.pre_market import prefetch_extended_hours
    from setups_v2.data import fetch_company_news      # the cards' own version, so both share one Finnhub limit

    def ext(names):          # {ticker: {"ah" / "on" / "pm": % vs the last regular close}} (needs the Alpaca keys)
        batch = prefetch_extended_hours(names, constants.CONFIG, data.dropna(how="all").index)
        out = {}
        for t in names:
            d = screener.extended_hours_for_ticker(batch, t, data.xs(t, level=1, axis=1).dropna(), constants.CONFIG)
            out[t] = {k: x["pct"] for k, x in ((d or {}).get("sessions") or {}).items() if x.get("pct") is not None}
        return out

    return big_jumps.run(
        data, JUMPS,
        info=lambda t: external_data.get_company_info(t, CachedTicker(t)),
        ext=ext,
        news=lambda t: fetch_company_news(t, days=1, max_items=1),
        notify=enrich_html.send_ntfy_file if "--notify" in sys.argv else None,
        root=WORK_DIR, mode=mode)


def runJumpsOnly(modes):
    """--jumps / --hhhl / --hhskip: own ticker list and prices; the screener's saved price files are not touched."""
    import yfinance as yf
    names = sorted(set().union(*tickers_v2.fetch_tickers(JUMP_FILTERS)))
    if not names:
        print("[jumps] no tickers from Finviz - stopping.")
        return
    parts = []
    for i in range(0, len(names), 400):
        print(f"[jumps] prices {i + 1}-{min(i + 400, len(names))} of {len(names)}")
        d = yf.download(names[i:i + 400], period="1y", auto_adjust=False, progress=False)
        if d is not None and len(d):
            parts.append(d)
    if not parts:
        print("[jumps] no prices downloaded - stopping.")
        return
    data = pd.concat(parts, axis=1).sort_index()
    for mode in modes:
        jumpsReport(data, mode)


jumpModes = [m for m in ("jumps", "hhhl", "hhskip") if f"--{m}" in sys.argv]
if jumpModes:
    runJumpsOnly(jumpModes)
    sys.exit(0)

lowTickers, midTickers, highTickers = getTickers(0)


setEnable(1)
force_redownload=True
#runCoreScreener(num=3, force_redownload=False)
bucket_results = {
    0: runCoreScreener(0, lowTickers,force_redownload),
    1: runCoreScreener(1, midTickers,force_redownload),
    2: runCoreScreener(2, highTickers,force_redownload),
}
if EXCEL_FILTER["ENABLED"]:
    writeFilteredFile(bucket_results)
setEnable(0)
if JUMPS["ENABLED"]:
    try:
        # the prices the three buckets just downloaded
        saved = []
        for path in (constants.SPKL_PATH, constants.MPKL_PATH, constants.LPKL_PATH):
            if os.path.exists(path):
                saved.append(pd.read_pickle(path)["data"])
        saved = pd.concat(saved, axis=1).sort_index() if saved else None
    except Exception as e:      # never let the extra reports break the screener run
        saved = None
        print(f"[jumps] saved prices not usable: {type(e).__name__}: {e}")
    if saved is not None:
        for mode in JUMPS["FULL_RUN"]:
            try:                # one failed report does not stop the others
                jumpsReport(saved, mode)
            except Exception as e:
                print(f"[{mode}] report failed: {type(e).__name__}: {e}")


