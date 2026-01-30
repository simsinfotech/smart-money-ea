"""
ICT Scalp Strategy - Gold Forward Test
January 2025
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime
from dataclasses import dataclass
from typing import Optional, List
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
    result: str
    setup: str


class GoldScalp:
    def __init__(self):
        self.symbol = "XAUUSD.s"
        self.pip_size = 0.1  # Gold pip size
        self.risk_per_trade = 100
        self.sl_pips = 25  # Wider for gold
        self.tp_pips = 50  # 2R
        self.max_trades_per_day = 5
        self.min_sweep_pips = 10  # Larger for gold volatility

        self.asian_start = 0
        self.asian_end = 6
        self.london_kz_start = 7
        self.london_kz_end = 10
        self.ny_kz_start = 13
        self.ny_kz_end = 16

        self.trades: List[Trade] = []

    def fetch_data(self):
        # M5 data
        m5 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M5, 0, 10000)
        h1 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H1, 0, 1000)

        dfs = {}
        if m5 is not None:
            df = pd.DataFrame(m5)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            dfs['m5'] = df
            print(f"M5 data: {len(df)} bars from {df.index.min()} to {df.index.max()}")
        else:
            dfs['m5'] = pd.DataFrame()
            print("No M5 data")

        if h1 is not None:
            df = pd.DataFrame(h1)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            df['ema20'] = df['close'].ewm(span=20).mean()
            df['trend'] = np.where(df['close'] > df['ema20'], 1, -1)
            dfs['h1'] = df
        else:
            dfs['h1'] = pd.DataFrame()

        return dfs

    def get_asian_range(self, df, date):
        day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = date.replace(hour=self.asian_end, minute=0, second=0, microsecond=0)
        mask = (df.index >= day_start) & (df.index < asian_end)
        asian = df[mask]
        if len(asian) < 2:
            return None
        return asian['high'].max(), asian['low'].min()

    def get_trend(self, h1_df, current_time):
        if h1_df.empty:
            return 0
        mask = h1_df.index <= current_time
        if mask.sum() == 0:
            return 0
        return h1_df.loc[mask, 'trend'].iloc[-1]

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
                    return Trade(entry_time, direction, entry, sl, tp, sl, future.name, -self.risk_per_trade, "LOSS", setup)
                if future['high'] >= tp:
                    return Trade(entry_time, direction, entry, sl, tp, tp, future.name, self.risk_per_trade * rr, "WIN", setup)
            else:
                if future['high'] >= sl:
                    return Trade(entry_time, direction, entry, sl, tp, sl, future.name, -self.risk_per_trade, "LOSS", setup)
                if future['low'] <= tp:
                    return Trade(entry_time, direction, entry, sl, tp, tp, future.name, self.risk_per_trade * rr, "WIN", setup)
        return None

    def run(self, dfs, start_date):
        m5 = dfs['m5']
        h1 = dfs['h1']

        # Filter to start date onwards
        m5_filtered = m5[m5.index >= start_date]

        if m5_filtered.empty:
            print("No data for specified period")
            return

        print(f"Testing {len(m5_filtered)} bars from {m5_filtered.index.min()} to {m5_filtered.index.max()}")

        self.trades = []
        in_trade = False
        trade_exit_idx = 0
        last_date = None
        daily_trades = 0
        sweep_today = {'high': False, 'low': False}
        asian_ranges = {}

        # Get start index in original dataframe
        start_idx = m5.index.get_loc(m5_filtered.index[0])

        for i in range(start_idx + 20, len(m5)):
            bar = m5.iloc[i]
            current_time = bar.name
            current_date = current_time.date()

            if last_date != current_date:
                last_date = current_date
                daily_trades = 0
                sweep_today = {'high': False, 'low': False}

            if in_trade and i < trade_exit_idx:
                continue
            in_trade = False

            if daily_trades >= self.max_trades_per_day:
                continue

            in_kz, kz_name = self.is_in_killzone(current_time)
            if not in_kz:
                continue

            date_key = str(current_date)
            if date_key not in asian_ranges:
                ar = self.get_asian_range(m5, current_time)
                if ar:
                    asian_ranges[date_key] = ar

            if date_key not in asian_ranges:
                continue

            asian_high, asian_low = asian_ranges[date_key]
            trend = self.get_trend(h1, current_time)

            trade = None

            # Sweep of Asian High -> SELL (only in downtrend)
            if not sweep_today['high'] and self.detect_sweep(bar, asian_high, True):
                sweep_today['high'] = True
                if trend <= 0 and self.detect_mss(m5, i, "BEARISH"):
                    trade = self.simulate_trade(m5, i, "SELL", f"{kz_name}_ASH")

            # Sweep of Asian Low -> BUY (only in uptrend)
            if trade is None and not sweep_today['low'] and self.detect_sweep(bar, asian_low, False):
                sweep_today['low'] = True
                if trend >= 0 and self.detect_mss(m5, i, "BULLISH"):
                    trade = self.simulate_trade(m5, i, "BUY", f"{kz_name}_ASL")

            if trade:
                self.trades.append(trade)
                in_trade = True
                trade_exit_idx = i + 10
                daily_trades += 1


def main():
    mt5.initialize(login=config.MT5_LOGIN, password=config.MT5_PASSWORD, server=config.MT5_SERVER)

    scalp = GoldScalp()
    dfs = scalp.fetch_data()

    print("=" * 90)
    print("ICT SCALP STRATEGY - GOLD (XAUUSD) - JANUARY 2025")
    print("M5 Timeframe | H1 Trend Filter | 25 pip SL | 50 pip TP (2R)")
    print("=" * 90)

    start = datetime(2025, 1, 1)
    scalp.run(dfs, start)

    trades = scalp.trades

    if not trades:
        print("\nNo trades executed in January 2025")
    else:
        wins = [t for t in trades if t.result == "WIN"]
        losses = [t for t in trades if t.result == "LOSS"]
        total_pnl = sum(t.pnl for t in trades)
        win_rate = len(wins) / len(trades) * 100

        equity = 10000
        peak = equity
        max_dd = 0
        for t in trades:
            equity += t.pnl
            peak = max(peak, equity)
            dd = (peak - equity) / peak * 100
            max_dd = max(max_dd, dd)

        total_wins = sum(t.pnl for t in wins)
        total_losses = abs(sum(t.pnl for t in losses))
        pf = total_wins / total_losses if total_losses > 0 else 0

        max_loss_streak = 0
        current_streak = 0
        for t in trades:
            if t.result == "LOSS":
                current_streak += 1
                max_loss_streak = max(max_loss_streak, current_streak)
            else:
                current_streak = 0

        print(f"""
  PERFORMANCE SUMMARY - JANUARY 2025
  -----------------------------------
  Total Trades:       {len(trades)}
  Winning Trades:     {len(wins)}
  Losing Trades:      {len(losses)}
  Win Rate:           {win_rate:.1f}%

  Starting Balance:   $10,000.00
  Ending Balance:     ${equity:,.2f}
  Net Profit:         ${total_pnl:+,.2f}
  Return:             {total_pnl/100:+.1f}%

  Profit Factor:      {pf:.2f}
  Max Drawdown:       {max_dd:.2f}%
  Max Loss Streak:    {max_loss_streak}
""")

        print("  TRADE LOG")
        print("  " + "-" * 100)
        print(f"  {'#':<3} {'Date':<20} {'Dir':<6} {'Setup':<12} {'Entry':<10} {'SL':<10} {'TP':<10} {'Exit':<10} {'Result':<8} {'P&L':<10}")
        print("  " + "-" * 100)
        for i, t in enumerate(trades, 1):
            print(f"  {i:<3} {str(t.entry_time)[:19]:<20} {t.direction:<6} {t.setup:<12} {t.entry_price:<10.2f} {t.sl:<10.2f} {t.tp:<10.2f} {t.exit_price:<10.2f} {t.result:<8} ${t.pnl:>+,.0f}")

        print()
        print("=" * 90)

    mt5.shutdown()


if __name__ == "__main__":
    main()
