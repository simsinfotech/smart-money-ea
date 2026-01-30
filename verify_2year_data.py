"""
Verify 2-Year Backtest Data - Export for manual verification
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
    print("2-YEAR DATA VERIFICATION")
    print("=" * 70)
    print(f"Broker: PU Prime Demo")
    print(f"Account: {config.MT5_LOGIN}")
    print(f"Server: {config.MT5_SERVER}")
    print("=" * 70)

    symbol = "XAUUSD.s"

    # Check symbol info
    info = mt5.symbol_info(symbol)
    if info:
        print(f"\nSymbol: {symbol}")
        print(f"Description: {info.description}")
        print(f"Point: {info.point}")
        print(f"Digits: {info.digits}")

    # Fetch 2 years of M15 data
    start = datetime(2024, 1, 1)
    end = datetime(2026, 1, 24)

    print(f"\nFetching M15 data from {start.date()} to {end.date()}...")

    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M15, start, end)

    if rates is None or len(rates) == 0:
        print("ERROR: No data fetched!")
        mt5.shutdown()
        return

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')

    print(f"Total M15 bars fetched: {len(df)}")
    print(f"Date range: {df['time'].min()} to {df['time'].max()}")

    # Show data coverage by month
    print("\n" + "=" * 70)
    print("DATA COVERAGE BY MONTH")
    print("=" * 70)

    df['month'] = df['time'].dt.to_period('M')
    monthly_counts = df.groupby('month').size()

    print(f"{'Month':<15} {'Bars':<10} {'Status'}")
    print("-" * 40)

    for month, count in monthly_counts.items():
        # Expected bars: ~20 trading days * 24 hours * 4 bars/hour = ~1920 bars
        # But with weekends/holidays, typically 1400-1600 bars
        status = "OK" if count > 1000 else "LOW"
        print(f"{str(month):<15} {count:<10} {status}")

    # Show sample prices at key dates
    print("\n" + "=" * 70)
    print("SAMPLE PRICES (Verify in MT5 Chart)")
    print("=" * 70)

    key_dates = [
        "2024-01-02",  # Start of 2024
        "2024-06-01",  # Mid 2024
        "2024-12-01",  # End of 2024
        "2025-01-02",  # Start of 2025
        "2025-06-01",  # Mid 2025
        "2025-12-01",  # End of 2025
        "2026-01-02",  # Start of 2026
    ]

    print(f"{'Date':<12} {'Open':<12} {'High':<12} {'Low':<12} {'Close':<12}")
    print("-" * 60)

    for date_str in key_dates:
        mask = df['time'].dt.strftime('%Y-%m-%d') == date_str
        if mask.any():
            day_data = df[mask]
            first_bar = day_data.iloc[0]
            day_high = day_data['high'].max()
            day_low = day_data['low'].min()
            last_close = day_data.iloc[-1]['close']
            print(f"{date_str:<12} {first_bar['open']:<12.2f} {day_high:<12.2f} {day_low:<12.2f} {last_close:<12.2f}")
        else:
            print(f"{date_str:<12} [No data - weekend/holiday]")

    # Gold price progression
    print("\n" + "=" * 70)
    print("GOLD PRICE PROGRESSION (Verify trend)")
    print("=" * 70)

    yearly_data = []
    for year in [2024, 2025, 2026]:
        year_mask = df['time'].dt.year == year
        if year_mask.any():
            year_df = df[year_mask]
            yearly_data.append({
                'year': year,
                'start': year_df.iloc[0]['open'],
                'high': year_df['high'].max(),
                'low': year_df['low'].min(),
                'end': year_df.iloc[-1]['close']
            })

    print(f"{'Year':<8} {'Start':<12} {'High':<12} {'Low':<12} {'End':<12} {'Change'}")
    print("-" * 70)

    for yd in yearly_data:
        change = ((yd['end'] - yd['start']) / yd['start']) * 100
        print(f"{yd['year']:<8} ${yd['start']:<11.2f} ${yd['high']:<11.2f} ${yd['low']:<11.2f} ${yd['end']:<11.2f} {change:+.1f}%")

    # Export to CSV for manual verification
    output_dir = os.path.dirname(__file__)

    # Export daily summary
    daily_df = df.copy()
    daily_df['date'] = daily_df['time'].dt.date
    daily_summary = daily_df.groupby('date').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'tick_volume': 'sum'
    }).reset_index()

    daily_csv = os.path.join(output_dir, "xauusd_daily_2024_2026.csv")
    daily_summary.to_csv(daily_csv, index=False)

    # Export full M15 data
    m15_csv = os.path.join(output_dir, "xauusd_m15_2024_2026.csv")
    df.to_csv(m15_csv, index=False)

    print("\n" + "=" * 70)
    print("EXPORTED FILES FOR VERIFICATION")
    print("=" * 70)
    print(f"1. Daily OHLC: {daily_csv}")
    print(f"   ({len(daily_summary)} trading days)")
    print(f"\n2. Full M15:   {m15_csv}")
    print(f"   ({len(df)} bars)")

    print("\n" + "=" * 70)
    print("HOW TO VERIFY IN MT5:")
    print("=" * 70)
    print("""
1. Open MT5 and go to XAUUSD.s chart
2. Press F8 -> Common -> Show OHLC
3. Change timeframe to M15 or D1
4. Navigate to specific dates (e.g., Jan 2024)
5. Compare candle OHLC values with CSV data

You can also:
- Right-click chart -> Save As Picture
- Use View -> History Center to see raw data
- Export data from MT5: File -> Save History Data
""")

    mt5.shutdown()
    print("\nDone! Check the CSV files to verify data accuracy.")


if __name__ == "__main__":
    verify_data()
