"""
ICT London Killzone - SCALP Mode Backtest
EUR/USD - M5 Timeframe
Uses all available historical data from PU Prime
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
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

        # SCALP parameters
        self.sl_pips = 10
        self.tp_pips = 20
        self.max_trades = 5
        self.min_sweep_pips = 3

        # Session times (UTC)
        self.asian_start = 0
        self.asian_end = 6
        self.london_kz_start = 7
        self.london_kz_end = 10
        self.ny_kz_start = 13
        self.ny_kz_end = 16

        self.trades: List[Trade] = []

    def connect(self) -> bool:
        if not mt5.initialize(
            login=config.MT5_LOGIN,
            password=config.MT5_PASSWORD,
            server=config.MT5_SERVER
        ):
            print(f"Failed to connect: {mt5.last_error()}")
            return False
        print("Connected to MT5")
        return True

    def fetch_data(self) -> pd.DataFrame:
        print("Fetching maximum available M5 data...")
        rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M5, 0, 50000)

        if rates is None or len(rates) == 0:
            print("ERROR: No data available")
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        print(f"Fetched {len(df):,} bars from {df.index.min()} to {df.index.max()}")
        duration = (df.index.max() - df.index.min()).days
        print(f"Data covers {duration} days (~{duration/30:.1f} months)")
        return df

    def get_asian_range(self, df: pd.DataFrame, date: datetime) -> Optional[tuple]:
        day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = date.replace(hour=self.asian_end, minute=0, second=0, microsecond=0)

        mask = (df.index >= day_start) & (df.index < asian_end)
        asian_bars = df[mask]

        if len(asian_bars) < 2:
            return None

        return asian_bars['high'].max(), asian_bars['low'].min()

    def is_in_killzone(self, dt: datetime) -> tuple:
        hour = dt.hour
        if self.london_kz_start <= hour < self.london_kz_end:
            return True, "LONDON"
        if self.ny_kz_start <= hour < self.ny_kz_end:
            return True, "NY"
        return False, ""

    def detect_sweep(self, bar: pd.Series, level: float, is_high: bool) -> bool:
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

    def detect_mss(self, df: pd.DataFrame, idx: int, direction: str) -> bool:
        if idx < 5:
            return False
        current = df.iloc[idx]
        lookback = df.iloc[idx-5:idx]

        if direction == "BULLISH":
            return current['close'] > lookback['high'].max()
        else:
            return current['close'] < lookback['low'].min()

    def simulate_trade(self, df: pd.DataFrame, idx: int, direction: str, setup: str) -> Optional[Trade]:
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
                    return Trade(entry_time, direction, entry, sl, tp, sl, future.name,
                                -self.risk_per_trade, -1.0, "LOSS", setup)
                if future['high'] >= tp:
                    return Trade(entry_time, direction, entry, sl, tp, tp, future.name,
                                self.risk_per_trade * rr, rr, "WIN", setup)
            else:
                if future['high'] >= sl:
                    return Trade(entry_time, direction, entry, sl, tp, sl, future.name,
                                -self.risk_per_trade, -1.0, "LOSS", setup)
                if future['low'] <= tp:
                    return Trade(entry_time, direction, entry, sl, tp, tp, future.name,
                                self.risk_per_trade * rr, rr, "WIN", setup)
        return None

    def run(self):
        print("=" * 80)
        print("ICT LONDON KILLZONE - SCALP MODE - EUR/USD BACKTEST")
        print("=" * 80)

        df = self.fetch_data()
        if df.empty:
            return

        self.trades = []
        in_trade = False
        trade_exit_idx = 0
        last_date = None
        daily_trades = 0
        sweep_today = {'high': False, 'low': False}
        asian_ranges: Dict[str, tuple] = {}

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
            trade = None

            # Sweep of Asian High -> SELL
            if not sweep_today['high'] and self.detect_sweep(bar, asian_high, True):
                sweep_today['high'] = True
                if self.detect_mss(df, i, "BEARISH"):
                    trade = self.simulate_trade(df, i, "SELL", f"{kz_name}_ASH")

            # Sweep of Asian Low -> BUY
            if trade is None and not sweep_today['low'] and self.detect_sweep(bar, asian_low, False):
                sweep_today['low'] = True
                if self.detect_mss(df, i, "BULLISH"):
                    trade = self.simulate_trade(df, i, "BUY", f"{kz_name}_ASL")

            if trade:
                self.trades.append(trade)
                in_trade = True
                if trade.exit_time in df.index:
                    trade_exit_idx = df.index.get_loc(trade.exit_time) + 1
                else:
                    trade_exit_idx = i + 1
                daily_trades += 1

        self.print_results()

    def print_results(self):
        print()
        print("=" * 100)
        print("BACKTEST RESULTS - ICT SCALP (M5) - EUR/USD")
        print("=" * 100)

        if not self.trades:
            print("\nNo trades executed")
            return

        wins = [t for t in self.trades if t.result == "WIN"]
        losses = [t for t in self.trades if t.result == "LOSS"]
        total_pnl = sum(t.pnl for t in self.trades)
        win_rate = len(wins) / len(self.trades) * 100

        # Equity curve & drawdown
        equity = 10000
        peak = equity
        max_dd = 0
        equity_curve = [equity]

        for t in self.trades:
            equity += t.pnl
            equity_curve.append(equity)
            peak = max(peak, equity)
            dd = (peak - equity) / peak * 100
            max_dd = max(max_dd, dd)

        total_wins = sum(t.pnl for t in wins)
        total_losses = abs(sum(t.pnl for t in losses))
        pf = total_wins / total_losses if total_losses > 0 else 0

        print(f"""
  PERFORMANCE METRICS
  -------------------
  Total Trades:       {len(self.trades)}
  Winning Trades:     {len(wins)}
  Losing Trades:      {len(losses)}
  Win Rate:           {win_rate:.1f}%

  PROFIT & LOSS
  -------------
  Starting Balance:   $10,000.00
  Ending Balance:     ${equity:,.2f}
  Net Profit:         ${total_pnl:+,.2f}
  Return:             {total_pnl/100:.1f}%

  RISK METRICS
  ------------
  Max Drawdown:       {max_dd:.2f}%
  Profit Factor:      {pf:.2f}""")

        if wins:
            print(f"  Average Win:        ${sum(t.pnl for t in wins)/len(wins):+,.2f}")
        if losses:
            print(f"  Average Loss:       ${sum(t.pnl for t in losses)/len(losses):+,.2f}")

        # Setup breakdown
        print(f"""
  SETUP BREAKDOWN
  ---------------""")
        setups = {}
        for t in self.trades:
            if t.setup not in setups:
                setups[t.setup] = {"trades": 0, "wins": 0, "pnl": 0}
            setups[t.setup]["trades"] += 1
            setups[t.setup]["pnl"] += t.pnl
            if t.result == "WIN":
                setups[t.setup]["wins"] += 1

        for setup, data in sorted(setups.items()):
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {setup}: {data['trades']} trades, {wr:.0f}% WR, ${data['pnl']:+,.0f}")

        # Monthly breakdown
        print(f"""
  MONTHLY BREAKDOWN
  -----------------""")
        monthly = {}
        for t in self.trades:
            month = t.entry_time.strftime("%Y-%m")
            if month not in monthly:
                monthly[month] = {"trades": 0, "pnl": 0, "wins": 0}
            monthly[month]["trades"] += 1
            monthly[month]["pnl"] += t.pnl
            if t.result == "WIN":
                monthly[month]["wins"] += 1

        for month, data in sorted(monthly.items()):
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {month}: {data['trades']} trades, {wr:.0f}% WR, ${data['pnl']:+,.0f}")

        print()
        print("=" * 100)

        # Trade log
        print()
        print("TRADE LOG (All trades)")
        print("-" * 120)
        print(f"{'#':<4} {'Date':<20} {'Dir':<5} {'Setup':<12} {'Entry':<10} {'SL':<10} {'TP':<10} {'Exit':<10} {'Result':<8} {'P&L':<10}")
        print("-" * 120)
        for i, t in enumerate(self.trades, 1):
            print(f"{i:<4} {str(t.entry_time)[:19]:<20} {t.direction:<5} {t.setup:<12} {t.entry_price:.5f} {t.sl:.5f} {t.tp:.5f} {t.exit_price:.5f} {t.result:<8} ${t.pnl:+,.0f}")

        # Win/Loss streaks
        print()
        print("-" * 120)
        current_streak = 0
        max_win_streak = 0
        max_loss_streak = 0

        for t in self.trades:
            if t.result == "WIN":
                if current_streak > 0:
                    current_streak += 1
                else:
                    current_streak = 1
                max_win_streak = max(max_win_streak, current_streak)
            else:
                if current_streak < 0:
                    current_streak -= 1
                else:
                    current_streak = -1
                max_loss_streak = max(max_loss_streak, abs(current_streak))

        print(f"Max Winning Streak: {max_win_streak}")
        print(f"Max Losing Streak:  {max_loss_streak}")
        print("=" * 100)


def main():
    bt = ICTScalpBacktest()
    if bt.connect():
        bt.run()
        mt5.shutdown()


if __name__ == "__main__":
    main()
