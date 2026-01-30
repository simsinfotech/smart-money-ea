"""
Check available data range for XAUUSD.s
"""

import MetaTrader5 as mt5
from datetime import datetime
import config

def check_range():
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"Failed: {mt5.last_error()}")
        return

    symbol = "XAUUSD.s"

    print("=" * 60)
    print(f"DATA AVAILABILITY CHECK - {symbol}")
    print("=" * 60)

    timeframes = [
        (mt5.TIMEFRAME_M5, "M5"),
        (mt5.TIMEFRAME_M15, "M15"),
        (mt5.TIMEFRAME_H1, "H1"),
        (mt5.TIMEFRAME_H4, "H4"),
        (mt5.TIMEFRAME_D1, "D1"),
    ]

    for tf, name in timeframes:
        # Get all available bars
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, 99999)

        if rates is not None and len(rates) > 0:
            import pandas as pd
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')

            first_date = df['time'].min()
            last_date = df['time'].max()

            print(f"\n{name}:")
            print(f"  Bars available: {len(df)}")
            print(f"  From: {first_date}")
            print(f"  To:   {last_date}")
        else:
            print(f"\n{name}: No data")

    mt5.shutdown()

if __name__ == "__main__":
    check_range()
