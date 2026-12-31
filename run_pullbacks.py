import os
import sys
import time
from datetime import datetime, timedelta, timezone
import pandas as pd

# 1. Setup Working Directory for GitHub Actions
WORK_DIR = os.getcwd() 
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

# Import local modules (Ensure these files are uploaded to your GitHub repo!)
from common.benchmarks import benchmark_symbols, get_benchmark_map
from common import constants
from common import indicators
from common import tickers
from common import excel_writer
import finvizfinance.screener.overview 
from setups_v2 import enrich_html_v2
from common import event_catalysts
from screener_v1 import buy_entry
from screener_v1.buy_entry import *
from common.event_catalysts import *
from confirm.flow_common import fetch_intraday_bars
from confirm.dip_confirm import score_dips
from confirm.trend_confirm import score_trends
from common import tickers_v2



# 2. Securely load API Token
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")

debug_enrichment_tickers = [

        "S", "CCC","WLTH",
        "LDOS","DOCN","NOW","INTU","AVT","CRM","FICO","AAPL","MSFT","IBM","DDOG","WDAY",

    ]

my_filters = {
          'Index': 'S&P 500',      # other options: 'NASDAQ 100', 'DJIA', 'RUSSELL 2000', 'Any'
          #'Index': 'RUSSELL 2000',      # other options: 'NASDAQ 100', 'DJIA', 'RUSSELL 2000', 'Any'

          'Float Short': 'Under 30%',
          #'Analyst Recom.': 'Hold or better',
          #'P/E': 'Under 50',
          #'Forward P/E': 'Under 50',
          # 'Forward P/E': 'Under 30',
          #  'Beta': 'Under 3',
            'Average Volume': 'Over 1M',      # 3-month average daily volume
           # 'Price': 'Over $3',

    }


# Output: reports/pullbacks_<list>_<time>_up.html, _down.html, _up_lite.html (phone) and .csv (opens in Excel);
# until 31 Dec 2026 this script was run_v2_setups.py and the files were <list>_signal_report_<time>...
#
# Mode: "full" (default) = Finviz list + every ticker -> new _up / _down reports.
#       "refresh-setups"   = like refresh, but only the setup tickers (WATCH / forming / turning up) - faster
#       "refresh"          = re-screen only the tickers of each list's LAST _up report and write over that same file
#                            (no Finviz call; seconds instead of minutes with today's cache). A list whose last full
#                            scan is not from today (or that has none) gets a FULL scan instead.
# Set it with   python run_pullbacks.py refresh [Large|Small,Med]   or the HTMLV2_MODE / HTMLV2_LISTS environment
# variables (the GitHub workflow's "mode"). report_server.py's worker imports this file and calls run() directly.
FILEAPPS = {0: "Small", 1: "Med", 2: "Large"}
lowTickers, midTickers, highTickers = [], [], []     # filled by tickers_v2.fetch_tickers() in run()


def run_enrichment(num ):
    enrichment_tickers = []
    if num==0:
        enrichment_tickers = lowTickers
    elif num==1:
        enrichment_tickers = midTickers
    elif num==2:
        enrichment_tickers = highTickers
    elif num==3:
        enrichment_tickers = debug_enrichment_tickers
    
    
    
    fileapp = FILEAPPS.get(num, "Debug")
    
    
    if not enrichment_tickers:
        print("No tickers")
    else:
        start = time.time()
        constants.set_pkl_path(num)
        enrich_html_v2.main(enrichment_tickers, fileapp)          
        elapsed = time.time() - start

        print(f"Entry run took {elapsed:.1f}s for {len(enrichment_tickers)} ticker(s) "
                f"({elapsed/max(len(enrichment_tickers),1):.2f}s/ticker)")


def run_refresh(num, scope="all"):
    """Update the last _up report of this list in place (see enrich_html_v2.refresh). scope "setups" = only the
    setup tickers (WATCH / forming / turning up), "all" = every ticker in the report."""
    fileapp = FILEAPPS.get(num, "Debug")
    start = time.time()
    constants.set_pkl_path(num)
    enrich_html_v2.refresh(fileapp, scope=scope)
    print(f"Refresh of {fileapp} took {time.time() - start:.1f}s")


def run(mode="full", only=None):
    """mode "full" or "refresh"; only = list names (e.g. ["Large"]) or None for all."""
    global lowTickers, midTickers, highTickers
    MODE = (mode or "full").strip().lower()
    ONLY = [x.strip() for x in (only or []) if x and x.strip()]
    num = 0 #small
    #num=4;

    groups = [3] if num == 4 else [0, 1, 2]
    if ONLY:
        by_name = {v.lower(): k for k, v in {**FILEAPPS, 3: "Debug"}.items()}
        unknown = [x for x in ONLY if x.lower() not in by_name]
        if unknown:
            raise SystemExit(f"unknown list(s) {unknown}: use {sorted(set(FILEAPPS.values()) | {'Debug'})}")
        groups = [by_name[x.lower()] for x in ONLY]
    if MODE not in ("full", "refresh", "refresh-setups"):
        raise SystemExit(f"unknown mode {MODE!r}: use 'full', 'refresh' or 'refresh-setups'")
    scope = "setups" if MODE == "refresh-setups" else "all"

    # A refresh only updates a report whose full scan ran TODAY. Any list without one gets a full scan instead,
    # so a full scan always happens at least once a day.
    full_groups, refresh_groups = list(groups), []
    if MODE.startswith("refresh"):
        full_groups = []
        for g in groups:
            why = enrich_html_v2.refresh_blocked_reason(FILEAPPS.get(g, "Debug"))
            if why:
                print(f"{FILEAPPS.get(g, 'Debug')}: refresh not possible ({why}) -> FULL scan instead")
                full_groups.append(g)
            else:
                refresh_groups.append(g)

    if full_groups:
        if any(g != 3 for g in full_groups):
            lowTickers, midTickers, highTickers = tickers_v2.fetch_tickers(my_filters)
        for g in full_groups:
            run_enrichment(g)
    for g in refresh_groups:
        run_refresh(g, scope)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HTMLV2_MODE", "full"),
        (sys.argv[2] if len(sys.argv) > 2 else os.environ.get("HTMLV2_LISTS", "")).split(","))
