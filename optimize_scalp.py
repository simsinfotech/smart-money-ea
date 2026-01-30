"""
Optimize ICT Scalp - Find balance between trades, profit, and losing streak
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
    pnl: float
    result: str
    setup: str


class ICTScalpOptimizer:
    def __init__(self, sl_pips=10, tp_pips=20, trend_tf='H1', trend_filter_mode='strict'):
        self.symbol = "EURUSD"
        self.pip_size = 0.0001
        self.risk_per_trade = 100
        self.sl_pips = sl_pips
        self.tp_pips = tp_pips
        self.max_trades = 5
        self.min_sweep_pips = 3
        self.trend_tf = trend_tf  # 'H1', 'H4', 'D1', 'NONE'
        self.trend_filter_mode = trend_filter_mode  # 'strict', 'relaxed', 'none'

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

        # Get trend timeframe data
        trend_df = pd.DataFrame()
        if self.trend_tf == 'H1':
            trend_rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H1, 0, 5000)
        elif self.trend_tf == 'H4':
            trend_rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H4, 0, 2000)
        elif self.trend_tf == 'D1':
            trend_rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_D1, 0, 500)
        else:
            trend_rates = None

        if trend_rates is not None:
            trend_df = pd.DataFrame(trend_rates)
            trend_df['time'] = pd.to_datetime(trend_df['time'], unit='s')
            trend_df.set_index('time', inplace=True)
            trend_df['ema20'] = trend_df['close'].ewm(span=20).mean()
            trend_df['ema50'] = trend_df['close'].ewm(span=50).mean()
            # Trend: 1 = up, -1 = down, 0 = neutral
            trend_df['trend'] = np.where(
                trend_df['close'] > trend_df['ema20'], 1,
                np.where(trend_df['close'] < trend_df['ema20'], -1, 0)
            )

        return df, trend_df

    def get_trend(self, trend_df, current_time):
        if trend_df.empty or self.trend_filter_mode == 'none':
            return 0
        mask = trend_df.index <= current_time
        if mask.sum() == 0:
            return 0
        return trend_df.loc[mask, 'trend'].iloc[-1]

    def should_take_trade(self, direction, trend):
        if self.trend_filter_mode == 'none':
            return True
        elif self.trend_filter_mode == 'strict':
            # Only trade with trend
            if direction == "BUY":
                return trend > 0
            else:
                return trend < 0
        elif self.trend_filter_mode == 'relaxed':
            # Trade with trend OR neutral
            if direction == "BUY":
                return trend >= 0
            else:
                return trend <= 0
        return True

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
                    return Trade(entry_time, direction, -self.risk_per_trade, "LOSS", setup)
                if future['high'] >= tp:
                    return Trade(entry_time, direction, self.risk_per_trade * rr, "WIN", setup)
            else:
                if future['high'] >= sl:
                    return Trade(entry_time, direction, -self.risk_per_trade, "LOSS", setup)
                if future['low'] <= tp:
                    return Trade(entry_time, direction, self.risk_per_trade * rr, "WIN", setup)
        return None

    def run(self, df, trend_df):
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
            trend = self.get_trend(trend_df, current_time)
            trade = None

            # Sweep of Asian High -> SELL
            if not sweep_today['high'] and self.detect_sweep(bar, asian_high, True):
                sweep_today['high'] = True
                if self.should_take_trade("SELL", trend) and self.detect_mss(df, i, "BEARISH"):
                    trade = self.simulate_trade(df, i, "SELL", f"{kz_name}_ASH")

            # Sweep of Asian Low -> BUY
            if trade is None and not sweep_today['low'] and self.detect_sweep(bar, asian_low, False):
                sweep_today['low'] = True
                if self.should_take_trade("BUY", trend) and self.detect_mss(df, i, "BULLISH"):
                    trade = self.simulate_trade(df, i, "BUY", f"{kz_name}_ASL")

            if trade:
                self.trades.append(trade)
                in_trade = True
                trade_exit_idx = i + 10
                daily_trades += 1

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
            'return_pct': total_pnl / 100,
            'pf': pf,
            'max_dd': max_dd,
            'max_loss_streak': max_loss_streak
        }


def main():
    mt5.initialize(login=config.MT5_LOGIN, password=config.MT5_PASSWORD, server=config.MT5_SERVER)

    # Fetch data once
    opt = ICTScalpOptimizer()
    df, _ = opt.fetch_data()
    print(f"Data: {len(df):,} M5 bars ({df.index.min().date()} to {df.index.max().date()})")
    print()

    # Test configurations
    configs = [
        # Original
        {"name": "No Filter", "sl": 10, "tp": 20, "trend_tf": "NONE", "trend_mode": "none"},

        # H1 Filter variations
        {"name": "H1 Strict", "sl": 10, "tp": 20, "trend_tf": "H1", "trend_mode": "strict"},
        {"name": "H1 Relaxed", "sl": 10, "tp": 20, "trend_tf": "H1", "trend_mode": "relaxed"},

        # H4 Filter (less restrictive)
        {"name": "H4 Strict", "sl": 10, "tp": 20, "trend_tf": "H4", "trend_mode": "strict"},
        {"name": "H4 Relaxed", "sl": 10, "tp": 20, "trend_tf": "H4", "trend_mode": "relaxed"},

        # Different R:R with H4 relaxed
        {"name": "H4 Relaxed 3R", "sl": 10, "tp": 30, "trend_tf": "H4", "trend_mode": "relaxed"},
        {"name": "H4 Relaxed 4R", "sl": 10, "tp": 40, "trend_tf": "H4", "trend_mode": "relaxed"},

        # Tighter SL with bigger TP
        {"name": "8SL/24TP H4 Rlx", "sl": 8, "tp": 24, "trend_tf": "H4", "trend_mode": "relaxed"},
        {"name": "8SL/32TP H4 Rlx", "sl": 8, "tp": 32, "trend_tf": "H4", "trend_mode": "relaxed"},

        # Daily trend
        {"name": "D1 Relaxed", "sl": 10, "tp": 20, "trend_tf": "D1", "trend_mode": "relaxed"},
        {"name": "D1 Relaxed 3R", "sl": 10, "tp": 30, "trend_tf": "D1", "trend_mode": "relaxed"},
    ]

    print("=" * 110)
    print("OPTIMIZATION RESULTS - ICT SCALP EUR/USD (8 MONTHS)")
    print("=" * 110)
    print(f"{'Configuration':<20} {'Trades':<8} {'WR%':<8} {'Return%':<10} {'P&L':<12} {'PF':<8} {'MaxDD%':<10} {'LossStrk':<10}")
    print("-" * 110)

    results = []
    for cfg in configs:
        # Fetch trend data for each config
        opt = ICTScalpOptimizer(
            sl_pips=cfg["sl"],
            tp_pips=cfg["tp"],
            trend_tf=cfg["trend_tf"],
            trend_filter_mode=cfg["trend_mode"]
        )
        _, trend_df = opt.fetch_data()
        opt.run(df, trend_df)
        stats = opt.get_stats()

        if stats:
            results.append({"name": cfg["name"], **stats})
            # Highlight good configs (loss streak <= 3)
            marker = "***" if stats['max_loss_streak'] <= 3 and stats['pnl'] > 1500 else ""
            print(f"{cfg['name']:<20} {stats['trades']:<8} {stats['win_rate']:<8.1f} {stats['return_pct']:<10.1f} ${stats['pnl']:>+8,.0f}    {stats['pf']:<8.2f} {stats['max_dd']:<10.2f} {stats['max_loss_streak']:<10} {marker}")

    print("=" * 110)
    print("\n*** = Good balance (Loss Streak <= 3 AND Return > 15%)")

    # Find best configs
    print("\n\nTOP CONFIGURATIONS (Sorted by Return with Loss Streak <= 4):")
    print("-" * 80)

    good_results = [r for r in results if r['max_loss_streak'] <= 4]
    good_results.sort(key=lambda x: x['pnl'], reverse=True)

    for i, r in enumerate(good_results[:5], 1):
        print(f"{i}. {r['name']}: {r['trades']} trades, {r['win_rate']:.0f}% WR, +${r['pnl']:,.0f} ({r['return_pct']:.0f}%), PF {r['pf']:.2f}, Max Loss Streak: {r['max_loss_streak']}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
