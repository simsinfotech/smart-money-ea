"""
ICT Scalp - Only Best Setups Based on Data Analysis
Focus on setups that showed positive results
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
    sl: float
    tp: float
    exit_price: float
    exit_time: datetime
    pnl: float
    result: str
    setup: str


class BestSetupScalp:
    def __init__(self, sl_pips=10, tp_pips=25):
        self.symbol = "EURUSD"
        self.pip_size = 0.0001
        self.risk_per_trade = 100
        self.sl_pips = sl_pips
        self.tp_pips = tp_pips
        self.max_trades_per_day = 2  # Conservative
        self.min_sweep_pips = 3

        # Sessions
        self.asian_start = 0
        self.asian_end = 6
        self.london_start = 7
        self.london_end = 11  # Tighter window
        self.ny_start = 13
        self.ny_end = 16

        # BEST SETUPS ONLY (based on historical analysis)
        # London: ASH sweep -> SELL (100% WR), PDL sweep -> BUY
        # NY: ASH sweep -> SELL (50%+), ASL sweep -> BUY (50%+)
        self.allowed_setups = {
            'LONDON': {
                'HIGH': ['ASH'],  # Sweep high -> SELL
                'LOW': ['PDL', 'PLL']  # Sweep low -> BUY
            },
            'NY': {
                'HIGH': ['ASH', 'PDH'],  # Sweep high -> SELL
                'LOW': ['ASL']  # Sweep low -> BUY
            }
        }

        self.trades = []

    def fetch_data(self):
        m5 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M5, 0, 50000)
        h1 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H1, 0, 5000)
        d1 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_D1, 0, 365)

        dfs = {}
        for name, rates in [('m5', m5), ('h1', h1), ('d1', d1)]:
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
        m5 = dfs['m5']
        d1 = dfs['d1']
        current_date = current_time.date()
        yesterday = current_date - timedelta(days=1)

        # Asian Range
        asian_start = current_time.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = current_time.replace(hour=self.asian_end, minute=0, second=0, microsecond=0)
        mask = (m5.index >= asian_start) & (m5.index < asian_end)
        asian = m5[mask]
        if len(asian) >= 2:
            levels['ASH'] = asian['high'].max()
            levels['ASL'] = asian['low'].min()

        # PDH/PDL
        if not d1.empty:
            prev_days = d1[d1.index.date < current_date]
            if len(prev_days) >= 1:
                levels['PDH'] = prev_days.iloc[-1]['high']
                levels['PDL'] = prev_days.iloc[-1]['low']

        # Previous London Session
        prev_london_start = datetime.combine(yesterday, datetime.min.time()) + timedelta(hours=self.london_start)
        prev_london_end = datetime.combine(yesterday, datetime.min.time()) + timedelta(hours=self.london_end)
        mask = (m5.index >= prev_london_start) & (m5.index < prev_london_end)
        prev_london = m5[mask]
        if len(prev_london) >= 2:
            levels['PLH'] = prev_london['high'].max()
            levels['PLL'] = prev_london['low'].min()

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

    def detect_mss(self, df, idx, direction, lookback=5):
        if idx < lookback:
            return False
        current = df.iloc[idx]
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
                    return Trade(entry_time, direction, entry, sl, tp, sl, future.name, -self.risk_per_trade, "LOSS", setup)
                if future['high'] >= tp:
                    return Trade(entry_time, direction, entry, sl, tp, tp, future.name, self.risk_per_trade * rr, "WIN", setup)
            else:
                if future['high'] >= sl:
                    return Trade(entry_time, direction, entry, sl, tp, sl, future.name, -self.risk_per_trade, "LOSS", setup)
                if future['low'] <= tp:
                    return Trade(entry_time, direction, entry, sl, tp, tp, future.name, self.risk_per_trade * rr, "WIN", setup)
        return None

    def run(self, dfs):
        m5 = dfs['m5']
        h1 = dfs['h1']

        self.trades = []
        in_trade = False
        trade_exit_idx = 0
        last_date = None
        daily_trades = 0
        swept_today = set()

        for i in range(100, len(m5)):
            bar = m5.iloc[i]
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
            trend = self.get_trend(h1, current_time)

            trade = None

            # Check only allowed setups
            allowed_highs = self.allowed_setups.get(session, {}).get('HIGH', [])
            allowed_lows = self.allowed_setups.get(session, {}).get('LOW', [])

            # Check high sweeps (SELL signals) - only in downtrend
            for level_name in allowed_highs:
                if level_name in swept_today or level_name not in levels:
                    continue
                swept, sweep_type = self.detect_sweep(bar, levels[level_name])
                if swept and sweep_type == "HIGH":
                    swept_today.add(level_name)
                    if trend <= 0 and self.detect_mss(m5, i, "BEARISH"):
                        setup = f"{session}_{level_name}"
                        trade = self.simulate_trade(m5, i, "SELL", setup)
                        if trade:
                            break

            # Check low sweeps (BUY signals) - only in uptrend
            if trade is None:
                for level_name in allowed_lows:
                    if level_name in swept_today or level_name not in levels:
                        continue
                    swept, sweep_type = self.detect_sweep(bar, levels[level_name])
                    if swept and sweep_type == "LOW":
                        swept_today.add(level_name)
                        if trend >= 0 and self.detect_mss(m5, i, "BULLISH"):
                            setup = f"{session}_{level_name}"
                            trade = self.simulate_trade(m5, i, "BUY", setup)
                            if trade:
                                break

            if trade:
                self.trades.append(trade)
                in_trade = True
                if trade.exit_time in m5.index:
                    trade_exit_idx = m5.index.get_loc(trade.exit_time) + 1
                else:
                    trade_exit_idx = i + 1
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

    scalp = BestSetupScalp()
    dfs = scalp.fetch_data()

    print("=" * 100)
    print("ICT SCALP - BEST SETUPS ONLY (WITH H1 TREND FILTER)")
    print("=" * 100)
    print(f"Data: {len(dfs['m5']):,} M5 bars | {dfs['m5'].index.min().date()} to {dfs['m5'].index.max().date()}")
    print()

    # Test different R:R
    configs = [
        {"sl": 10, "tp": 20, "name": "2R"},
        {"sl": 10, "tp": 25, "name": "2.5R"},
        {"sl": 10, "tp": 30, "name": "3R"},
        {"sl": 8, "tp": 24, "name": "8/24 (3R)"},
        {"sl": 8, "tp": 20, "name": "8/20 (2.5R)"},
    ]

    print(f"{'Config':<15} {'Trades':<8} {'WR%':<8} {'Return%':<10} {'P&L':<12} {'PF':<8} {'MaxDD%':<10} {'LossStrk':<10}")
    print("-" * 95)

    best = None
    for cfg in configs:
        scalp = BestSetupScalp(sl_pips=cfg["sl"], tp_pips=cfg["tp"])
        scalp.run(dfs)
        stats = scalp.get_stats()
        if stats:
            marker = "***" if stats['max_loss_streak'] <= 3 else ""
            print(f"{cfg['name']:<15} {stats['trades']:<8} {stats['win_rate']:<8.1f} {stats['return_pct']:<10.0f} ${stats['pnl']:>+8,.0f}    {stats['pf']:<8.2f} {stats['max_dd']:<10.2f} {stats['max_loss_streak']:<10} {marker}")
            if best is None or (stats['max_loss_streak'] <= 3 and stats['pnl'] > (best.get('pnl', 0))):
                best = {**stats, 'cfg': cfg, 'scalp': scalp}

    print("=" * 95)
    print("\n*** = Loss Streak <= 3")

    if best and best.get('scalp'):
        print(f"\n\nBEST CONFIG: {best['cfg']['name']}")
        print("=" * 80)

        scalp = best['scalp']
        trades = scalp.trades

        print(f"""
  PERFORMANCE SUMMARY
  -------------------
  Total Trades:       {best['trades']}
  Winning Trades:     {best['wins']}
  Win Rate:           {best['win_rate']:.1f}%
  Net Profit:         ${best['pnl']:+,.0f} ({best['return_pct']:+.0f}%)
  Profit Factor:      {best['pf']:.2f}
  Max Drawdown:       {best['max_dd']:.2f}%
  Max Loss Streak:    {best['max_loss_streak']}
""")

        # Setup breakdown
        print("  SETUP BREAKDOWN")
        print("  " + "-" * 50)
        setups = {}
        for t in trades:
            if t.setup not in setups:
                setups[t.setup] = {"trades": 0, "wins": 0, "pnl": 0}
            setups[t.setup]["trades"] += 1
            setups[t.setup]["pnl"] += t.pnl
            if t.result == "WIN":
                setups[t.setup]["wins"] += 1

        for setup in sorted(setups.keys()):
            data = setups[setup]
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {setup:<20} {data['trades']} trades, {wr:.0f}% WR, ${data['pnl']:+,.0f}")

        # Monthly
        print(f"\n  MONTHLY BREAKDOWN")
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
            print(f"  {month}: {data['trades']} trades, {wr:.0f}% WR, ${data['pnl']:+,.0f}")

        # Trade log
        print(f"\n  COMPLETE TRADE LOG")
        print("  " + "-" * 100)
        print(f"  {'#':<4} {'Date':<20} {'Dir':<6} {'Setup':<15} {'Result':<8} {'P&L':<10}")
        print("  " + "-" * 100)
        for i, t in enumerate(trades, 1):
            print(f"  {i:<4} {str(t.entry_time)[:19]:<20} {t.direction:<6} {t.setup:<15} {t.result:<8} ${t.pnl:>+,.0f}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
