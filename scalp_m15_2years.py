"""
ICT Strategy on M15 - 2 Years of Data Available
More data = more reliable statistics
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Optional, List
import config


@dataclass
class Trade:
    entry_time: datetime
    direction: str
    entry_price: float
    pnl: float
    result: str
    setup: str


class M15Strategy:
    def __init__(self, sl_pips=15, tp_pips=30, use_trend_filter=True):
        self.symbol = "EURUSD"
        self.pip_size = 0.0001
        self.risk_per_trade = 100
        self.sl_pips = sl_pips
        self.tp_pips = tp_pips
        self.max_trades_per_day = 2
        self.min_sweep_pips = 5
        self.use_trend_filter = use_trend_filter

        self.asian_start = 0
        self.asian_end = 6
        self.london_start = 7
        self.london_end = 11
        self.ny_start = 13
        self.ny_end = 17

        self.trades = []

    def fetch_data(self):
        m15 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M15, 0, 50000)
        h1 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H1, 0, 5000)
        d1 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_D1, 0, 500)

        dfs = {}
        for name, rates in [('m15', m15), ('h1', h1), ('d1', d1)]:
            if rates is not None:
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                df.set_index('time', inplace=True)
                if name == 'h1':
                    df['ema20'] = df['close'].ewm(span=20).mean()
                    df['trend'] = np.where(df['close'] > df['ema20'], 1, -1)
                dfs[name] = df
            else:
                dfs[name] = pd.DataFrame()
        return dfs

    def get_levels(self, dfs, current_time):
        levels = {}
        m15 = dfs['m15']
        d1 = dfs['d1']
        current_date = current_time.date()

        # Asian Range
        asian_start = current_time.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = current_time.replace(hour=self.asian_end, minute=0, second=0, microsecond=0)
        mask = (m15.index >= asian_start) & (m15.index < asian_end)
        asian = m15[mask]
        if len(asian) >= 2:
            levels['ASH'] = asian['high'].max()
            levels['ASL'] = asian['low'].min()

        # PDH/PDL
        if not d1.empty:
            prev_days = d1[d1.index.date < current_date]
            if len(prev_days) >= 1:
                levels['PDH'] = prev_days.iloc[-1]['high']
                levels['PDL'] = prev_days.iloc[-1]['low']

        return levels

    def get_trend(self, h1_df, current_time):
        if h1_df.empty:
            return 0
        mask = h1_df.index <= current_time
        if mask.sum() == 0:
            return 0
        return h1_df.loc[mask, 'trend'].iloc[-1]

    def is_in_session(self, dt):
        hour = dt.hour
        if self.london_start <= hour < self.london_end:
            return True, "LONDON"
        if self.ny_start <= hour < self.ny_end:
            return True, "NY"
        return False, ""

    def detect_sweep(self, bar, level):
        if level is None:
            return False, None
        min_pen = self.min_sweep_pips * self.pip_size
        if bar['high'] > level and bar['close'] < level:
            if (bar['high'] - level) >= min_pen:
                return True, "HIGH"
        if bar['low'] < level and bar['close'] > level:
            if (level - bar['low']) >= min_pen:
                return True, "LOW"
        return False, None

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

        for j in range(idx + 1, min(idx + 100, len(df))):
            future = df.iloc[j]
            if direction == "BUY":
                if future['low'] <= sl:
                    return Trade(entry_time, direction, entry, -self.risk_per_trade, "LOSS", setup)
                if future['high'] >= tp:
                    return Trade(entry_time, direction, entry, self.risk_per_trade * rr, "WIN", setup)
            else:
                if future['high'] >= sl:
                    return Trade(entry_time, direction, entry, -self.risk_per_trade, "LOSS", setup)
                if future['low'] <= tp:
                    return Trade(entry_time, direction, entry, self.risk_per_trade * rr, "WIN", setup)
        return None

    def run(self, dfs):
        m15 = dfs['m15']
        h1 = dfs['h1']

        self.trades = []
        in_trade = False
        trade_exit_idx = 0
        last_date = None
        daily_trades = 0
        swept_today = set()

        for i in range(50, len(m15)):
            bar = m15.iloc[i]
            current_time = bar.name
            current_date = current_time.date()

            if last_date != current_date:
                last_date = current_date
                daily_trades = 0
                swept_today = set()

            if in_trade and i < trade_exit_idx:
                continue
            in_trade = False

            if daily_trades >= self.max_trades_per_day:
                continue

            in_session, session = self.is_in_session(current_time)
            if not in_session:
                continue

            levels = self.get_levels(dfs, current_time)
            trend = self.get_trend(h1, current_time) if self.use_trend_filter else 0

            trade = None

            # Asian High sweep -> SELL (downtrend only)
            if 'ASH' not in swept_today and 'ASH' in levels:
                swept, sweep_type = self.detect_sweep(bar, levels['ASH'])
                if swept and sweep_type == "HIGH":
                    swept_today.add('ASH')
                    if (not self.use_trend_filter or trend <= 0) and self.detect_mss(m15, i, "BEARISH"):
                        trade = self.simulate_trade(m15, i, "SELL", f"{session}_ASH")

            # Asian Low sweep -> BUY (uptrend only)
            if trade is None and 'ASL' not in swept_today and 'ASL' in levels:
                swept, sweep_type = self.detect_sweep(bar, levels['ASL'])
                if swept and sweep_type == "LOW":
                    swept_today.add('ASL')
                    if (not self.use_trend_filter or trend >= 0) and self.detect_mss(m15, i, "BULLISH"):
                        trade = self.simulate_trade(m15, i, "BUY", f"{session}_ASL")

            if trade:
                self.trades.append(trade)
                in_trade = True
                trade_exit_idx = i + 5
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

    strat = M15Strategy()
    dfs = strat.fetch_data()

    print("=" * 100)
    print("ICT STRATEGY - M15 TIMEFRAME - 2 YEARS DATA")
    print("=" * 100)
    print(f"Data: {len(dfs['m15']):,} M15 bars | {dfs['m15'].index.min().date()} to {dfs['m15'].index.max().date()}")
    duration = (dfs['m15'].index.max() - dfs['m15'].index.min()).days
    print(f"Duration: {duration} days (~{duration/365:.1f} years)")
    print()

    configs = [
        {"name": "No Filter 2R", "sl": 15, "tp": 30, "filter": False},
        {"name": "No Filter 3R", "sl": 15, "tp": 45, "filter": False},
        {"name": "H1 Filter 2R", "sl": 15, "tp": 30, "filter": True},
        {"name": "H1 Filter 3R", "sl": 15, "tp": 45, "filter": True},
        {"name": "H1 Filter 4R", "sl": 15, "tp": 60, "filter": True},
        {"name": "H1 10/30 3R", "sl": 10, "tp": 30, "filter": True},
        {"name": "H1 10/40 4R", "sl": 10, "tp": 40, "filter": True},
        {"name": "H1 12/36 3R", "sl": 12, "tp": 36, "filter": True},
    ]

    print(f"{'Config':<18} {'Trades':<8} {'WR%':<8} {'Return%':<10} {'P&L':<12} {'PF':<8} {'MaxDD%':<10} {'LossStrk':<10}")
    print("-" * 100)

    best = None
    for cfg in configs:
        strat = M15Strategy(sl_pips=cfg["sl"], tp_pips=cfg["tp"], use_trend_filter=cfg["filter"])
        strat.run(dfs)
        stats = strat.get_stats()
        if stats:
            marker = "***" if stats['max_loss_streak'] <= 3 and stats['return_pct'] >= 20 else ""
            print(f"{cfg['name']:<18} {stats['trades']:<8} {stats['win_rate']:<8.1f} {stats['return_pct']:<10.0f} ${stats['pnl']:>+8,.0f}    {stats['pf']:<8.2f} {stats['max_dd']:<10.2f} {stats['max_loss_streak']:<10} {marker}")

            if stats['max_loss_streak'] <= 4 and (best is None or stats['pnl'] > best['pnl']):
                best = {**stats, 'cfg': cfg, 'strat': strat}

    print("=" * 100)
    print("\n*** = Loss Streak <= 3 AND Return >= 20%")

    if best:
        print(f"\n\nBEST CONFIG: {best['cfg']['name']}")
        print("=" * 80)
        print(f"""
  2-YEAR BACKTEST RESULTS
  -----------------------
  Total Trades:       {best['trades']}
  Win Rate:           {best['win_rate']:.1f}%
  Net Profit:         ${best['pnl']:+,.0f} ({best['return_pct']:+.0f}%)
  Profit Factor:      {best['pf']:.2f}
  Max Drawdown:       {best['max_dd']:.2f}%
  Max Loss Streak:    {best['max_loss_streak']}

  Avg Trades/Month:   {best['trades'] / 24:.1f}
  Avg Return/Month:   {best['return_pct'] / 24:.1f}%
""")

        # Monthly breakdown
        trades = best['strat'].trades
        print("  MONTHLY P&L")
        print("  " + "-" * 50)
        monthly = {}
        for t in trades:
            month = t.entry_time.strftime("%Y-%m")
            if month not in monthly:
                monthly[month] = {"trades": 0, "pnl": 0, "wins": 0}
            monthly[month]["trades"] += 1
            monthly[month]["pnl"] += t.pnl
            if t.result == "WIN":
                monthly[month]["wins"] += 1

        for month in sorted(monthly.keys()):
            data = monthly[month]
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            bar = "+" * int(max(0, data["pnl"]) / 100) + "-" * int(max(0, -data["pnl"]) / 100)
            print(f"  {month}: {data['trades']:>2} trades, {wr:>3.0f}% WR, ${data['pnl']:>+6,.0f}  {bar}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
