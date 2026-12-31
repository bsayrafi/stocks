import os
import sys
import time
from datetime import datetime, timedelta, timezone
import pandas as pd

# 1. Setup Working Directory for GitHub Actions
WORK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (this file is in oldplans/)
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

# Import local modules (Ensure these files are uploaded to your GitHub repo!)
from common.benchmarks import benchmark_symbols, get_benchmark_map
from common import constants
from common import indicators
from common import tickers
from common import excel_writer
import finvizfinance.screener.overview 
from screener_v1 import enrich_html
from common import event_catalysts
from screener_v1 import buy_entry
from screener_v1.buy_entry import *
from common.event_catalysts import *
from confirm.flow_common import fetch_intraday_bars
from confirm.dip_confirm import score_dips
from confirm.trend_confirm import score_trends


# 2. Securely load API Token
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")


small_enrichment_tickers = [
   "AMN", "ARHS", "ARLO", "ASTH", "ATEN", "CARS", "DSP", "ETON", 
    "GCT", "GDYN", "GNK", "GOLD", "GPRE", "HCSG", "HIVE", "HOPE", 
    "HPE", "INVX", "IONQ", "IRWD", "KRP", "MG", "MGY", "MITK", 
    "MLKN", "MNTN", "NOK", "NX", "NXDR", "OMER", "OPRT", "PANL", 
    "PAYS", "PCRX", "PGNY", "PGY", "PRGS", "QBTS", "QNST", "QTWO", 
    "QUBT", "REPX", "RIGL", "SWBI", "SWIM", "THRM", "VFF", "WWW", 
    "XPRO", "ZVRA"
]

large_enrichment_tickers = [

    "A", "AAOI", "AAPL", "ABNB", "ACMR", "ADI", "AER", "AIR", "ALAB", "AMAT", 
    "AMD", "AME", "AMRX", "AMZN", "ANET", "APH", "ARMK", "ARQT", "ATI", "ATRO", 
    "AU", "AVGO", "AVNT", "AVPT", "AXTA", "BE", "BIIB", "BTSG", "BWA", "CART", 
    "CAT", "CDE", "CDNA", "CDNS", "CDW", "CGNX", "CHRD", "CIEN", "COHR", "COP", 
    "CORT", "CRDO", "CRM", "CRVW", "CRWD", "CSCO", "CTAS", "CTVA", "CVLT", "CVX", 
    "DASH", "DDOG", "DELL", "DGX", "DHR", "DOCN", "DT", "ECL", "EMR", "ENTG", 
    "EOG", "ESTC", "ETSY", "EXEL", "EXLS", "EXPE", "FCX", "FIGS", "FIVE", "FIVN", 
    "FLS", "FLYW", "FORM", "FRSH", "FTI", "GEV", "GLW", "GOOG", "GOOGL", "GTES", 
    "HALO", "HQY", "INGM", "INOD", "INSW", "INTC", "IOT", "IREN", "KEYS", "KLAC", 
    "KO", "LECO", "LITE", "LLY", "LRCX", "MANH", "MDB", "META", "MNST", "MPC", 
    "MRK", "MRVL", "MSFT", "MTCH", "MTSI", "MU", "NBIS", "NEM", "NESR", "NOW", 
    "NTAP", "NVDA", "NWS", "NWSA", "OKTA", "ONTO", "ORCL", "P", "PAA", "PANW", 
    "PARR", "PAY", "PCTY", "PDFS", "PH", "PLTR", "PR", "PSX", "Q", "QCOM", 
    "REGN", "RGLD", "RKLB", "ROK", "ROST", "SANM", "SCHW", "SHC", "SITM", "SKHY", 
    "SLB", "SMTC", "SNDK", "SNX", "SOFI", "SPCX", "SSRM", "TER", "TKR", "TMO", 
   "TOST", "TSLA", "TSM", "TTC", "TTEK", "TWLO", "TXN", "UBER", "VCYT", "VEEV", 
    "VSH", "VST", "WAT", "WAY", "WDAY", "WK", "WSM", "XYZ", "ZBRA", "ZM"

]


debug_enrichment_tickers = [

   "CTRI", "ARLO", "AMZN", "SOFI", "QBTS", "COHR", "ATEN", "ONTO", 
    "PONY", "TYL", "ATRO", "IREN", "VST", "KLAC", "HIVE",
    ]

def run_enrichment(num, runtype="all"):
    enrichment_tickers = []
    if num==0:
        enrichment_tickers = small_enrichment_tickers
    elif num==2:
        enrichment_tickers = large_enrichment_tickers
    elif num==3:
        enrichment_tickers = debug_enrichment_tickers
    
    
    
    fileapp = {
        0: "Small",
        1: "Med",
        2: "Large"
    }.get(num, "Debug")
    
    
    if not enrichment_tickers:
        print("No tickers")
    else:
        start = time.time()
        constants.set_pkl_path(num)
        if runtype == "html":
            enrich_html.main(enrichment_tickers, fileapp)
        else:
            enrich_html.main(enrichment_tickers, fileapp)

            buy_start = time.time()
            results2_entry = check_buy_zone_confirmation(enrichment_tickers)

            #bench_map = get_benchmark_map(enrichment_tickers)

            #bars = fetch_intraday_bars(enrichment_tickers + benchmark_symbols(bench_map))
            dips=[]
            trends=[]
            #dips = score_dips(enrichment_tickers, bars=bars, benchmarks=bench_map)
            #trends = score_trends(enrichment_tickers, bars=bars, benchmarks=bench_map)

            print(f"check_buy_zone_confirmation took {time.time() - buy_start:.1f}s")
            all_df = results2_entry["all"]
            elapsed = time.time() - start
        
            if not all_df.empty:
                pd.set_option('display.max_columns', None)
                pd.set_option('display.width', 1000)
                
                tz_gmt3 = timezone(timedelta(hours=3))
                timestamp = constants.get_dayprefix() + "_" + constants.get_timeprefix()
                txt = f"_buy_{timestamp}.xlsx"
                csv_filename = constants.CONFIG["PKL_PATH"].replace(".pkl", txt)
        
                print(csv_filename)
                status_colors = {
                    "1": "E2EFDA",  
                    "0": "FFF2F2",     
                }
                
                excel_writer.export_df_with_row_colors(
                    df=all_df,
                    file_path=csv_filename,
                    target_col="Ticker",
                    sheet_name="Sheet1",
                    color_map=status_colors,
                    header_bg="1F4E78",    
                    header_text="FFFFFF",   
                )

                if len(dips) > 0 and len(trends) > 0:
                    excel_writer.export_df_with_row_colors(
                        df=dips,
                        file_path=csv_filename.replace(".xlsx", "_dips.xlsx"),
                        target_col="rank",
                        sheet_name="Sheet1",
                        color_map=status_colors,
                        header_bg="1F4E78",    
                        header_text="FFFFFF",   
                    )
                    excel_writer.export_df_with_row_colors(
                        df=trends,
                        file_path=csv_filename.replace(".xlsx", "_trends.xlsx"),
                        target_col="rank",
                        sheet_name="Sheet1",
                        color_map=status_colors,
                        header_bg="1F4E78",    
                        header_text="FFFFFF",   
                    )
                # --- Intraday entry timing ---
                confirmed_df = results2_entry["confirmed"]
        
                if not confirmed_df.empty:
                    intraday_df = find_intraday_entries(confirmed_df)
        
                    print(intraday_df.to_string(index=False))
        
                    intraday_filename = csv_filename.replace(".xlsx", "_intraday.xlsx")
                    excel_writer.export_df_with_row_colors(
                        df=intraday_df,
                        file_path=intraday_filename,
                        target_col="Ticker",
                        sheet_name="Sheet1",
                        color_map=status_colors,
                        header_bg="1F4E78",
                        header_text="FFFFFF",
                    )
                else:
                    print("No confirmed setups — skipping intraday check.")
            else:
                print("Error!")
    
            print(f"BuyEntry run took {elapsed:.1f}s for {len(enrichment_tickers)} ticker(s) "
                  f"({elapsed/max(len(enrichment_tickers),1):.2f}s/ticker)")


#num = 0 small
runtype = "all"
#run_enrichment(3, runtype)

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from datetime import datetime
from zoneinfo import ZoneInfo

ny = ZoneInfo("America/New_York")
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(WORK_DIR, ".env"))      # keys come from .env, never from the code
except ImportError:
    pass
client = StockHistoricalDataClient(os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY"))
bars = client.get_stock_bars(StockBarsRequest(
    symbol_or_symbols="SPCX",
    timeframe=TimeFrame(15, TimeFrameUnit.Minute),
    start=datetime(2026, 6, 12, 11, 45, tzinfo=ny),
    end=datetime(2026, 6, 12, 16, 0, tzinfo=ny),
    feed="sip",
)).df
bars.to_csv("spcx_2026-06-12_15m.csv")

#run_enrichment(0, runtype)
#run_enrichment(2, runtype)
#run_enrichment(3, runtype)
