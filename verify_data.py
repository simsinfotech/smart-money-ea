"""
Verify Backtest Data - Shows real MT5 data so you can cross-check
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime
import config
import os

def verify_data():
    # Connect to MT5
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"Failed to connect: {mt5.last_error()}")
        return

    print("=" * 70)
    print("DATA VERIFICATION - Real MT5 Historical Data")
    print("=" * 70)

    symbol = "XAUUSD.s"

    # Fetch January 2026 M15 data
    start = datetime(2026, 1, 1)
    end = datetime(2026, 1, 24, 23, 59)

    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M15, start, end)

    if rates is None or len(rates) == 0:
        print("No data fetched!")
        mt5.shutdown()
        return

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')

    print(f"\nSymbol: {symbol}")
    print(f"Period: {start.date()} to {end.date()}")
    print(f"Timeframe: M15")
    print(f"Total Bars: {len(df)}")

    # Show first 10 bars
    print("\n" + "=" * 70)
    print("FIRST 10 BARS (January 1-2, 2026)")
    print("=" * 70)
    print(f"{'Time':<20} {'Open':<12} {'High':<12} {'Low':<12} {'Close':<12}")
    print("-" * 70)
    for i, row in df.head(10).iterrows():
        print(f"{str(row['time']):<20} {row['open']:<12.2f} {row['high']:<12.2f} {row['low']:<12.2f} {row['close']:<12.2f}")

    # Show specific trade dates
    print("\n" + "=" * 70)
    print("DATA AT TRADE ENTRY TIMES (From Backtest)")
    print("=" * 70)

    trade_times = [
        "2026-01-02 16:00:00",  # Trade 1
        "2026-01-09 14:15:00",  # Trade 2
        "2026-01-14 08:30:00",  # Trade 3
        "2026-01-14 15:30:00",  # Trade 4
        "2026-01-23 15:15:00",  # Trade 5
    ]

    print(f"{'Time':<20} {'Open':<12} {'High':<12} {'Low':<12} {'Close':<12}")
    print("-" * 70)

    for t in trade_times:
        mask = df['time'] == t
        if mask.any():
            row = df[mask].iloc[0]
            print(f"{t:<20} {row['open']:<12.2f} {row['high']:<12.2f} {row['low']:<12.2f} {row['close']:<12.2f}")
        else:
            print(f"{t:<20} [Not found - market might be closed]")

    # Show daily high/low for verification
    print("\n" + "=" * 70)
    print("DAILY DATA (PDH/PDL Source)")
    print("=" * 70)

    daily = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_D1, start, end)
    daily_df = pd.DataFrame(daily)
    daily_df['time'] = pd.to_datetime(daily_df['time'], unit='s')

    print(f"{'Date':<15} {'High (PDH)':<15} {'Low (PDL)':<15}")
    print("-" * 50)
    for i, row in daily_df.iterrows():
        print(f"{str(row['time'].date()):<15} {row['high']:<15.2f} {row['low']:<15.2f}")

    # Export to CSV for manual verification
    csv_path = os.path.join(os.path.dirname(__file__), "xauusd_jan2026_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n" + "=" * 70)
    print(f"EXPORTED: Full data saved to:")
    print(f"  {csv_path}")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("HOW TO VERIFY IN MT5:")
    print("=" * 70)
    print("""
1. Open MT5 and go to XAUUSD.s chart
2. Change timeframe to M15
3. Press Ctrl+G to show grid
4. Navigate to January 2026 dates
5. Hover over candles to see OHLC values
6. Compare with the values shown above

The CSV file can be opened in Excel to see all 1400+ bars.
""")

    mt5.shutdown()
    print("Done!")


if __name__ == "__main__":
    verify_data()
