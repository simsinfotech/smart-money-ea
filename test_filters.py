"""
Test different filters to reduce losing streaks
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
    def __init__(self, max_daily_losses=99, use_trend_filter=False, stricter_mss=False):
        self.symbol = "EURUSD"
        self.pip_size = 0.0001
        self.risk_per_trade = 100
        self.sl_pips = 10
        self.tp_pips = 20
        self.max_trades = 5
        self.min_sweep_pips = 3
        self.max_daily_losses = max_daily_losses
        self.use_trend_filter = use_trend_filter
        self.stricter_mss = stricter_mss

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
        if idx < 10:
            return False
        current = df.iloc[idx]
        lookback = 10 if self.stricter_mss else 5
        bars = df.iloc[idx-lookback:idx]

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
        daily_losses = 0
        sweep_today = {'high': False, 'low': False}
        asian_ranges = {}

        for i in range(50, len(df)):
            bar = df.iloc[i]
            current_time = bar.name
            current_date = current_time.date()

            if last_date != current_date:
                last_date = current_date
                daily_trades = 0
                daily_losses = 0
                sweep_today = {'high': False, 'low': False}

            if in_trade and i < trade_exit_idx:
                continue
            in_trade = False

            if daily_trades >= self.max_trades:
                continue

            # Daily loss limit
            if daily_losses >= self.max_daily_losses:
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

            # Get HTF trend
            trend = self.get_trend(h1_df, current_time) if self.use_trend_filter else 0

            trade = None

            # Sweep of Asian High -> SELL (only if trend <= 0 when filter active)
            if not sweep_today['high'] and self.detect_sweep(bar, asian_high, True):
                sweep_today['high'] = True
                if (not self.use_trend_filter or trend <= 0) and self.detect_mss(df, i, "BEARISH"):
                    trade = self.simulate_trade(df, i, "SELL", f"{kz_name}_ASH")

            # Sweep of Asian Low -> BUY (only if trend >= 0 when filter active)
            if trade is None and not sweep_today['low'] and self.detect_sweep(bar, asian_low, False):
                sweep_today['low'] = True
                if (not self.use_trend_filter or trend >= 0) and self.detect_mss(df, i, "BULLISH"):
                    trade = self.simulate_trade(df, i, "BUY", f"{kz_name}_ASL")

            if trade:
                self.trades.append(trade)
                in_trade = True
                if trade.exit_time in df.index:
                    trade_exit_idx = df.index.get_loc(trade.exit_time) + 1
                else:
                    trade_exit_idx = i + 1
                daily_trades += 1
                if trade.result == "LOSS":
                    daily_losses += 1

    def get_stats(self):
        if not self.trades:
            return None

        wins = [t for t in self.trades if t.result == "WIN"]
        losses = [t for t in self.trades if t.result == "LOSS"]
        total_pnl = sum(t.pnl for t in self.trades)
        win_rate = len(wins) / len(self.trades) * 100

        equity = 10000
        peak = equity
        max_dd = 0
        for t in self.trades:
            equity += t.pnl
            peak = max(peak, equity)
            dd = (peak - equity) / peak * 100
            max_dd = max(max_dd, dd)

        total_wins = sum(t.pnl for t in wins)
        total_losses = abs(sum(t.pnl for t in losses))
        pf = total_wins / total_losses if total_losses > 0 else 0

        # Max losing streak
        max_loss_streak = 0
        current_streak = 0
        for t in self.trades:
            if t.result == "LOSS":
                current_streak += 1
                max_loss_streak = max(max_loss_streak, current_streak)
            else:
                current_streak = 0

        return {
            'trades': len(self.trades),
            'wins': len(wins),
            'win_rate': win_rate,
            'pnl': total_pnl,
            'pf': pf,
            'max_dd': max_dd,
            'max_loss_streak': max_loss_streak
        }


def main():
    # Connect
    mt5.initialize(login=config.MT5_LOGIN, password=config.MT5_PASSWORD, server=config.MT5_SERVER)

    # Fetch data once
    bt = ICTScalpBacktest()
    df, h1_df = bt.fetch_data()
    print(f"Data: {len(df)} M5 bars, {len(h1_df)} H1 bars")
    print()

    # Test configurations
    configs = [
        {"name": "Original (no filter)", "max_daily_losses": 99, "use_trend_filter": False, "stricter_mss": False},
        {"name": "Max 2 losses/day", "max_daily_losses": 2, "use_trend_filter": False, "stricter_mss": False},
        {"name": "Max 1 loss/day", "max_daily_losses": 1, "use_trend_filter": False, "stricter_mss": False},
        {"name": "H1 Trend Filter", "max_daily_losses": 99, "use_trend_filter": True, "stricter_mss": False},
        {"name": "Stricter MSS (10 bars)", "max_daily_losses": 99, "use_trend_filter": False, "stricter_mss": True},
        {"name": "Trend + Max 2 losses", "max_daily_losses": 2, "use_trend_filter": True, "stricter_mss": False},
        {"name": "All filters combined", "max_daily_losses": 2, "use_trend_filter": True, "stricter_mss": True},
    ]

    print("=" * 95)
    print("FILTER COMPARISON - ICT SCALP EUR/USD")
    print("=" * 95)
    print(f"{'Configuration':<25} {'Trades':<8} {'WR%':<8} {'P&L':<12} {'PF':<8} {'MaxDD%':<10} {'LossStreak':<12}")
    print("-" * 95)

    for cfg in configs:
        bt = ICTScalpBacktest(
            max_daily_losses=cfg["max_daily_losses"],
            use_trend_filter=cfg["use_trend_filter"],
            stricter_mss=cfg["stricter_mss"]
        )
        bt.run(df, h1_df)
        stats = bt.get_stats()
        if stats:
            print(f"{cfg['name']:<25} {stats['trades']:<8} {stats['win_rate']:<8.1f} ${stats['pnl']:>+8,.0f}    {stats['pf']:<8.2f} {stats['max_dd']:<10.2f} {stats['max_loss_streak']:<12}")

    print("=" * 95)
    mt5.shutdown()


if __name__ == "__main__":
    main()
