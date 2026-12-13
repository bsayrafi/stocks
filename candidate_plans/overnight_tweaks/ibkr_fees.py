"""
ibkr_fees.py - IBKR Pro TIERED costs for one overnight round trip (US stocks):
buy at the close with a MOC order, sell at the next open with an OPG market order
(or, if the 8% safety stop fires outside regular hours, a market sell on an ECN).

Schedule (interactivebrokers.com, commissions-stocks and the NASDAQ / NYSE exchange-fee pages, Dec 2026)
  Commission     USD 0.0035 per share (monthly volume <= 300,000 shares), min USD 0.35 per order,
                 max 1% of trade value
  Pass-through   NYSE: commission x 0.000175 | FINRA: commission x 0.000565
  Clearing       NSCC/DTC: USD 0.00020 per share (max 0.5% of trade value)
  Exchange       Market-on-close: NASDAQ USD 0.0016, NYSE USD 0.0010 per share
                 Market-on-open:  NASDAQ USD 0.0015, NYSE USD 0.0010 per share
                 Stop filled outside regular hours (removes liquidity): USD 0.0030 per share
                 -> NASDAQ rates are used for every stock (most picks are NASDAQ-listed; slightly
                    conservative for NYSE names)
  Regulatory     SEC fee: USD 0.0000206 x value sold | FINRA TAF: USD 0.000195 x shares sold
                 (max USD 9.79 per trade; IBKR lists a fee holiday for Oct-Dec 2026, ignored here)
                 FINRA CAT: USD 0.000003 x shares (each side)
Update the constants if IBKR changes its schedule. The current SEC rate is applied to every year.
"""
COMMISSION = 0.0035
MIN_ORDER = 0.35
MAX_PCT = 0.01
PASS_NYSE = 0.000175
PASS_FINRA = 0.000565
CLEARING = 0.00020
CLEARING_MAX_PCT = 0.005
EXCH_MOC = 0.0016
EXCH_MOO = 0.0015
EXCH_STOP = 0.0030
SEC_RATE = 0.0000206
TAF = 0.000195
TAF_MAX = 9.79
CAT = 0.000003


def _commission(shares, value):
    c = max(MIN_ORDER, COMMISSION * shares)
    return min(c, MAX_PCT * value)


def _common(shares, value, exch):
    c = _commission(shares, value)
    return (c + c * (PASS_NYSE + PASS_FINRA) + min(CLEARING * shares, CLEARING_MAX_PCT * value)
            + exch * shares + CAT * shares)


def buy_cost(shares, price):
    """MOC buy at the close."""
    return _common(shares, shares * price, EXCH_MOC) if shares > 0 else 0.0


def sell_cost(shares, price, stopped=False):
    """OPG sell at the open (or the stop, outside regular hours)."""
    if shares <= 0:
        return 0.0
    value = shares * price
    return (_common(shares, value, EXCH_STOP if stopped else EXCH_MOO)
            + SEC_RATE * value + min(TAF * shares, TAF_MAX))


def round_trip(shares, buy_price, sell_price, stopped=False):
    return buy_cost(shares, buy_price) + sell_cost(shares, sell_price, stopped)


if __name__ == "__main__":
    for sh, px in [(28, 300), (416, 20), (100, 150), (1000, 150), (5, 900)]:
        rt = round_trip(sh, px, px)
        print(f"{sh:>5} shares @ ${px:<4}: ${rt:6.2f} round trip = {1e4 * rt / (sh * px):5.2f} bps of ${sh * px:,.0f}")
