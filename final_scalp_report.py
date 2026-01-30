"""
ICT London Killzone - SCALP Mode - Final Report
EUR/USD with H1 Trend Filter
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime
from dataclasses import dataclass
from typing import Optional, List, Dict
import config


@dataclass
class Trade:
    entry_time: datetime
    direction: str
    entry_price: float
    sl: float
    tp: float
    exit_price: float
    exit_time: datetime
    pnl: float
    rr: float
    result: str
    setup: str


class ICTScalpBacktest:
    def __init__(self):
        self.symbol = "EURUSD"
        self.pip_size = 0.0001
        self.risk_per_trade = 100
        self.sl_pips = 10
        self.tp_pips = 20
        self.max_trades = 5
        self.min_sweep_pips = 3

        self.asian_start = 0
        self.asian_end = 6
        self.london_kz_start = 7
        self.london_kz_end = 10
        self.ny_kz_start = 13
        self.ny_kz_end = 16
        self.trades = []

    def fetch_data(self):
        rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M5, 0, 50000)
        if rates is None:
            return pd.DataFrame(), pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        # Get H1 for trend filter
        h1_rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H1, 0, 5000)
        h1_df = pd.DataFrame()
        if h1_rates is not None:
            h1_df = pd.DataFrame(h1_rates)
            h1_df['time'] = pd.to_datetime(h1_df['time'], unit='s')
            h1_df.set_index('time', inplace=True)
            h1_df['ema20'] = h1_df['close'].ewm(span=20).mean()
            h1_df['trend'] = np.where(h1_df['close'] > h1_df['ema20'], 1, -1)

        return df, h1_df

    def get_trend(self, h1_df, current_time):
        if h1_df.empty:
            return 0
        mask = h1_df.index <= current_time
        if mask.sum() == 0:
            return 0
        return h1_df.loc[mask, 'trend'].iloc[-1]

    def get_asian_range(self, df, date):
        day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = date.replace(hour=self.asian_end, minute=0, second=0, microsecond=0)
        mask = (df.index >= day_start) & (df.index < asian_end)
        asian_bars = df[mask]
        if len(asian_bars) < 2:
            return None
        return asian_bars['high'].max(), asian_bars['low'].min()

    def is_in_killzone(self, dt):
        hour = dt.hour
        if self.london_kz_start <= hour < self.london_kz_end:
            return True, "LONDON"
        if self.ny_kz_start <= hour < self.ny_kz_end:
            return True, "NY"
        return False, ""

    def detect_sweep(self, bar, level, is_high):
        if level is None:
            return False
        min_pen = self.min_sweep_pips * self.pip_size
        if is_high:
            if bar['high'] > level and bar['close'] < level:
                return (bar['high'] - level) >= min_pen
        else:
            if bar['low'] < level and bar['close'] > level:
                return (level - bar['low']) >= min_pen
        return False

    def detect_mss(self, df, idx, direction):
        if idx < 5:
            return False
        current = df.iloc[idx]
        bars = df.iloc[idx-5:idx]

        if direction == "BULLISH":
            return current['close'] > bars['high'].max()
        else:
            return current['close'] < bars['low'].min()

    def simulate_trade(self, df, idx, direction, setup):
        entry_bar = df.iloc[idx]
        entry_time = entry_bar.name
        entry = entry_bar['close']

        if direction == "BUY":
            sl = entry - (self.sl_pips * self.pip_size)
            tp = entry + (self.tp_pips * self.pip_size)
        else:
            sl = entry + (self.sl_pips * self.pip_size)
            tp = entry - (self.tp_pips * self.pip_size)

        rr = self.tp_pips / self.sl_pips

        for j in range(idx + 1, min(idx + 200, len(df))):
            future = df.iloc[j]
            if direction == "BUY":
                if future['low'] <= sl:
                    return Trade(entry_time, direction, entry, sl, tp, sl, future.name, -self.risk_per_trade, -1.0, "LOSS", setup)
                if future['high'] >= tp:
                    return Trade(entry_time, direction, entry, sl, tp, tp, future.name, self.risk_per_trade * rr, rr, "WIN", setup)
            else:
                if future['high'] >= sl:
                    return Trade(entry_time, direction, entry, sl, tp, sl, future.name, -self.risk_per_trade, -1.0, "LOSS", setup)
                if future['low'] <= tp:
                    return Trade(entry_time, direction, entry, sl, tp, tp, future.name, self.risk_per_trade * rr, rr, "WIN", setup)
        return None

    def run(self, df, h1_df):
        self.trades = []
        in_trade = False
        trade_exit_idx = 0
        last_date = None
        daily_trades = 0
        sweep_today = {'high': False, 'low': False}
        asian_ranges = {}

        for i in range(50, len(df)):
            bar = df.iloc[i]
            current_time = bar.name
            current_date = current_time.date()

            if last_date != current_date:
                last_date = current_date
                daily_trades = 0
                sweep_today = {'high': False, 'low': False}

            if in_trade and i < trade_exit_idx:
                continue
            in_trade = False

            if daily_trades >= self.max_trades:
                continue

            in_kz, kz_name = self.is_in_killzone(current_time)
            if not in_kz:
                continue

            date_key = str(current_date)
            if date_key not in asian_ranges:
                ar = self.get_asian_range(df, current_time)
                if ar:
                    asian_ranges[date_key] = ar

            if date_key not in asian_ranges:
                continue

            asian_high, asian_low = asian_ranges[date_key]

            # H1 Trend Filter
            trend = self.get_trend(h1_df, current_time)

            trade = None

            # Sweep of Asian High -> SELL (only in downtrend or neutral)
            if not sweep_today['high'] and self.detect_sweep(bar, asian_high, True):
                sweep_today['high'] = True
                if trend <= 0 and self.detect_mss(df, i, "BEARISH"):
                    trade = self.simulate_trade(df, i, "SELL", f"{kz_name}_ASH")

            # Sweep of Asian Low -> BUY (only in uptrend or neutral)
            if trade is None and not sweep_today['low'] and self.detect_sweep(bar, asian_low, False):
                sweep_today['low'] = True
                if trend >= 0 and self.detect_mss(df, i, "BULLISH"):
                    trade = self.simulate_trade(df, i, "BUY", f"{kz_name}_ASL")

            if trade:
                self.trades.append(trade)
                in_trade = True
                if trade.exit_time in df.index:
                    trade_exit_idx = df.index.get_loc(trade.exit_time) + 1
                else:
                    trade_exit_idx = i + 1
                daily_trades += 1


def main():
    mt5.initialize(login=config.MT5_LOGIN, password=config.MT5_PASSWORD, server=config.MT5_SERVER)

    bt = ICTScalpBacktest()
    df, h1_df = bt.fetch_data()

    print("=" * 80)
    print("ICT LONDON KILLZONE - SCALP MODE - EUR/USD")
    print("WITH H1 TREND FILTER (EMA20)")
    print("=" * 80)
    print(f"\nData Period: {df.index.min().date()} to {df.index.max().date()}")
    print(f"Total Bars: {len(df):,} M5 bars (~{(df.index.max() - df.index.min()).days} days)")

    bt.run(df, h1_df)
    trades = bt.trades

    if not trades:
        print("\nNo trades executed")
        mt5.shutdown()
        return

    wins = [t for t in trades if t.result == "WIN"]
    losses = [t for t in trades if t.result == "LOSS"]
    total_pnl = sum(t.pnl for t in trades)
    win_rate = len(wins) / len(trades) * 100

    # Equity curve & drawdown
    equity = 10000
    peak = equity
    max_dd = 0
    max_dd_amount = 0
    equity_curve = [equity]

    for t in trades:
        equity += t.pnl
        equity_curve.append(equity)
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak * 100
        if dd > max_dd:
            max_dd = dd
            max_dd_amount = peak - equity

    total_wins = sum(t.pnl for t in wins)
    total_losses = abs(sum(t.pnl for t in losses))
    pf = total_wins / total_losses if total_losses > 0 else 0

    # Streaks
    max_win_streak = 0
    max_loss_streak = 0
    current_win = 0
    current_loss = 0
    for t in trades:
        if t.result == "WIN":
            current_win += 1
            current_loss = 0
            max_win_streak = max(max_win_streak, current_win)
        else:
            current_loss += 1
            current_win = 0
            max_loss_streak = max(max_loss_streak, current_loss)

    # Expectancy
    avg_win = total_wins / len(wins) if wins else 0
    avg_loss = total_losses / len(losses) if losses else 0
    expectancy = (win_rate/100 * avg_win) - ((100-win_rate)/100 * avg_loss)

    print("\n" + "=" * 80)
    print("PERFORMANCE SUMMARY")
    print("=" * 80)

    print(f"""
  TRADE STATISTICS
  ----------------
  Total Trades:           {len(trades)}
  Winning Trades:         {len(wins)}
  Losing Trades:          {len(losses)}
  Win Rate:               {win_rate:.1f}%

  PROFIT & LOSS
  -------------
  Starting Balance:       $10,000.00
  Ending Balance:         ${equity:,.2f}
  Net Profit:             ${total_pnl:+,.2f}
  Return:                 {total_pnl/100:+.1f}%

  RISK METRICS
  ------------
  Max Drawdown:           {max_dd:.2f}% (${max_dd_amount:,.0f})
  Profit Factor:          {pf:.2f}
  Average Win:            ${avg_win:+,.2f}
  Average Loss:           ${-avg_loss:+,.2f}
  Expectancy:             ${expectancy:+,.2f} per trade

  STREAK ANALYSIS
  ---------------
  Max Winning Streak:     {max_win_streak} trades
  Max Losing Streak:      {max_loss_streak} trades
""")

    # Setup breakdown
    print("\nSETUP BREAKDOWN")
    print("-" * 60)
    print(f"{'Setup':<15} {'Trades':<10} {'Wins':<10} {'WR%':<10} {'P&L':<15}")
    print("-" * 60)

    setups = {}
    for t in trades:
        if t.setup not in setups:
            setups[t.setup] = {"trades": 0, "wins": 0, "pnl": 0}
        setups[t.setup]["trades"] += 1
        setups[t.setup]["pnl"] += t.pnl
        if t.result == "WIN":
            setups[t.setup]["wins"] += 1

    for setup, data in sorted(setups.items()):
        wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
        print(f"{setup:<15} {data['trades']:<10} {data['wins']:<10} {wr:<10.0f} ${data['pnl']:>+,}")

    # Monthly breakdown
    print("\n\nMONTHLY BREAKDOWN")
    print("-" * 70)
    print(f"{'Month':<12} {'Trades':<10} {'Wins':<8} {'Losses':<8} {'WR%':<10} {'P&L':<15}")
    print("-" * 70)

    monthly = {}
    for t in trades:
        month = t.entry_time.strftime("%Y-%m")
        if month not in monthly:
            monthly[month] = {"trades": 0, "pnl": 0, "wins": 0, "losses": 0}
        monthly[month]["trades"] += 1
        monthly[month]["pnl"] += t.pnl
        if t.result == "WIN":
            monthly[month]["wins"] += 1
        else:
            monthly[month]["losses"] += 1

    for month, data in sorted(monthly.items()):
        wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
        print(f"{month:<12} {data['trades']:<10} {data['wins']:<8} {data['losses']:<8} {wr:<10.0f} ${data['pnl']:>+,}")

    # Trade log
    print("\n\nCOMPLETE TRADE LOG")
    print("-" * 120)
    print(f"{'#':<4} {'Date':<20} {'Dir':<6} {'Setup':<12} {'Entry':<10} {'SL':<10} {'TP':<10} {'Exit':<10} {'Result':<8} {'P&L':<10}")
    print("-" * 120)

    for i, t in enumerate(trades, 1):
        print(f"{i:<4} {str(t.entry_time)[:19]:<20} {t.direction:<6} {t.setup:<12} {t.entry_price:.5f} {t.sl:.5f} {t.tp:.5f} {t.exit_price:.5f} {t.result:<8} ${t.pnl:>+,.0f}")

    print("\n" + "=" * 80)
    print("STRATEGY PARAMETERS")
    print("=" * 80)
    print(f"""
  Timeframe:          M5 (5-minute)
  Stop Loss:          10 pips
  Take Profit:        20 pips (2:1 R:R)
  Asian Session:      00:00 - 06:00 UTC
  London Killzone:    07:00 - 10:00 UTC
  NY Killzone:        13:00 - 16:00 UTC

  FILTERS:
  - H1 Trend Filter:  EMA(20)
    - BUY only when H1 close > EMA20 (uptrend)
    - SELL only when H1 close < EMA20 (downtrend)

  ENTRY RULES:
  1. Wait for Asian session range to form
  2. During Killzone, detect sweep of Asian High or Low
  3. Confirm with H1 trend direction
  4. Enter on Market Structure Shift (MSS)
  5. SL: 10 pips | TP: 20 pips
""")
    print("=" * 80)

    mt5.shutdown()


if __name__ == "__main__":
    main()
