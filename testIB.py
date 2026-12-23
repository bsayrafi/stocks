from ib_async import IB, Stock

ib = IB()
ib.connect("127.0.0.1", 4001, clientId=1)

ib.reqMarketDataType(1)  # 1 = live; use 3 for delayed if not subscribed
aapl = Stock("AAPL", "SMART", "USD")
ib.qualifyContracts(aapl)
t = ib.reqMktData(aapl)
ib.sleep(2)
print(t.last, t.bid, t.ask, t.volume)

bars = ib.reqHistoricalData(aapl, "", "2 D", "15 mins", "TRADES", useRTH=True)
print(bars[-1])
ib.disconnect()
