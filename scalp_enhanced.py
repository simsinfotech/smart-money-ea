"""
Enhanced ICT Scalp - Add more liquidity levels for more trades
- Asian Session High/Low
- Previous Day High/Low (PDH/PDL)
- Previous Session Highs/Lows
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
    result: str
    setup: str


class EnhancedScalp:
    def __init__(self, sl_pips=10, tp_pips=20, use_trend_filter=True):
        self.symbol = "EURUSD"
        self.pip_size = 0.0001
        self.risk_per_trade = 100
        self.sl_pips = sl_pips
        self.tp_pips = tp_pips
        self.max_trades_per_day = 3
        self.min_sweep_pips = 3
        self.use_trend_filter = use_trend_filter

        # Sessions (UTC)
        self.asian_start = 0
        self.asian_end = 6
        self.london_start = 7
        self.london_end = 12
        self.ny_start = 13
        self.ny_end = 17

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
        """Get all liquidity levels for current time"""
        levels = {}
        m5 = dfs['m5']
        d1 = dfs['d1']

        current_date = current_time.date()
        yesterday = current_date - timedelta(days=1)

        # Asian Range (today)
        asian_start = current_time.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = current_time.replace(hour=self.asian_end, minute=0, second=0, microsecond=0)
        mask = (m5.index >= asian_start) & (m5.index < asian_end)
        asian = m5[mask]
        if len(asian) >= 2:
            levels['ASH'] = asian['high'].max()
            levels['ASL'] = asian['low'].min()

        # Previous Day High/Low
        if not d1.empty:
            prev_days = d1[d1.index.date < current_date]
            if len(prev_days) >= 1:
                levels['PDH'] = prev_days.iloc[-1]['high']
                levels['PDL'] = prev_days.iloc[-1]['low']

            # 2-Day High/Low
            if len(prev_days) >= 2:
                levels['2DH'] = prev_days.iloc[-2:]['high'].max()
                levels['2DL'] = prev_days.iloc[-2:]['low'].min()

        # Previous London Session High/Low (yesterday's London)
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

        # Sweep high (wick above, close below)
        if bar['high'] > level and bar['close'] < level:
            if (bar['high'] - level) >= min_pen:
                return True, "HIGH"

        # Sweep low (wick below, close above)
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

            # Reset daily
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

            # Get levels
            levels = self.get_levels(dfs, current_time)
            trend = self.get_trend(h1, current_time) if self.use_trend_filter else 0

            trade = None

            # Check each level for sweeps
            # Priority: ASH/ASL > PDH/PDL > 2DH/2DL > PLH/PLL
            level_priority = ['ASH', 'ASL', 'PDH', 'PDL', '2DH', '2DL', 'PLH', 'PLL']

            for level_name in level_priority:
                if level_name in swept_today:
                    continue
                if level_name not in levels:
                    continue

                level = levels[level_name]
                swept, sweep_type = self.detect_sweep(bar, level)

                if swept:
                    swept_today.add(level_name)

                    # Determine direction
                    if sweep_type == "HIGH":
                        # Swept high -> look for SELL
                        direction = "SELL"
                        mss_direction = "BEARISH"
                        trend_ok = (not self.use_trend_filter) or (trend <= 0)
                    else:
                        # Swept low -> look for BUY
                        direction = "BUY"
                        mss_direction = "BULLISH"
                        trend_ok = (not self.use_trend_filter) or (trend >= 0)

                    if trend_ok and self.detect_mss(m5, i, mss_direction):
                        setup = f"{session}_{level_name}"
                        trade = self.simulate_trade(m5, i, direction, setup)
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

    def print_report(self):
        stats = self.get_stats()
        if not stats:
            print("No trades")
            return

        print("=" * 100)
        print("ENHANCED ICT SCALP - EUR/USD REPORT")
        print("=" * 100)
        print(f"""
  PERFORMANCE
  -----------
  Total Trades:       {stats['trades']}
  Win Rate:           {stats['win_rate']:.1f}%
  Net Profit:         ${stats['pnl']:+,.0f} ({stats['return_pct']:+.0f}%)
  Profit Factor:      {stats['pf']:.2f}
  Max Drawdown:       {stats['max_dd']:.2f}%
  Max Loss Streak:    {stats['max_loss_streak']}
""")

        # Setup breakdown
        print("  SETUP BREAKDOWN")
        print("  " + "-" * 60)
        setups = {}
        for t in self.trades:
            if t.setup not in setups:
                setups[t.setup] = {"trades": 0, "wins": 0, "pnl": 0}
            setups[t.setup]["trades"] += 1
            setups[t.setup]["pnl"] += t.pnl
            if t.result == "WIN":
                setups[t.setup]["wins"] += 1

        print(f"  {'Setup':<20} {'Trades':<8} {'WR%':<8} {'P&L':<12}")
        for setup in sorted(setups.keys()):
            data = setups[setup]
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {setup:<20} {data['trades']:<8} {wr:<8.0f} ${data['pnl']:>+,}")

        # Monthly
        print(f"\n  MONTHLY BREAKDOWN")
        print("  " + "-" * 60)
        monthly = {}
        for t in self.trades:
            month = t.entry_time.strftime("%Y-%m")
            if month not in monthly:
                monthly[month] = {"trades": 0, "pnl": 0, "wins": 0}
            monthly[month]["trades"] += 1
            monthly[month]["pnl"] += t.pnl
            if t.result == "WIN":
                monthly[month]["wins"] += 1

        print(f"  {'Month':<12} {'Trades':<8} {'WR%':<8} {'P&L':<12}")
        for month in sorted(monthly.keys()):
            data = monthly[month]
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {month:<12} {data['trades']:<8} {wr:<8.0f} ${data['pnl']:>+,}")

        print("\n" + "=" * 100)


def main():
    mt5.initialize(login=config.MT5_LOGIN, password=config.MT5_PASSWORD, server=config.MT5_SERVER)

    # Test configs
    configs = [
        {"name": "No Filter 2R", "sl": 10, "tp": 20, "filter": False},
        {"name": "H1 Filter 2R", "sl": 10, "tp": 20, "filter": True},
        {"name": "No Filter 3R", "sl": 10, "tp": 30, "filter": False},
        {"name": "H1 Filter 3R", "sl": 10, "tp": 30, "filter": True},
        {"name": "No Filter 2.5R", "sl": 10, "tp": 25, "filter": False},
        {"name": "H1 Filter 2.5R", "sl": 10, "tp": 25, "filter": True},
    ]

    print("=" * 110)
    print("ENHANCED SCALP WITH MORE LEVELS (ASH/ASL + PDH/PDL + 2DH/2DL + PLH/PLL)")
    print("=" * 110)

    # Fetch data
    scalp = EnhancedScalp()
    dfs = scalp.fetch_data()
    print(f"Data: {len(dfs['m5']):,} M5 bars | {dfs['m5'].index.min().date()} to {dfs['m5'].index.max().date()}")
    print()

    print(f"{'Config':<20} {'Trades':<8} {'WR%':<8} {'Return%':<10} {'P&L':<12} {'PF':<8} {'MaxDD%':<10} {'LossStrk':<10}")
    print("-" * 110)

    best = None
    for cfg in configs:
        scalp = EnhancedScalp(sl_pips=cfg["sl"], tp_pips=cfg["tp"], use_trend_filter=cfg["filter"])
        scalp.run(dfs)
        stats = scalp.get_stats()
        if stats:
            marker = "***" if stats['max_loss_streak'] <= 3 and stats['return_pct'] >= 25 else ""
            print(f"{cfg['name']:<20} {stats['trades']:<8} {stats['win_rate']:<8.1f} {stats['return_pct']:<10.0f} ${stats['pnl']:>+8,.0f}    {stats['pf']:<8.2f} {stats['max_dd']:<10.2f} {stats['max_loss_streak']:<10} {marker}")

            if best is None or (stats['max_loss_streak'] <= 4 and stats['pnl'] > best['pnl']):
                best = {**stats, 'cfg': cfg, 'scalp': scalp}

    print("=" * 110)
    print("\n*** = Good (Loss Streak <= 3 AND Return >= 25%)")

    # Print detailed report of best config
    if best:
        print(f"\n\nBEST CONFIGURATION: {best['cfg']['name']}")
        best['scalp'].print_report()

        # Trade log
        print("\nTRADE LOG")
        print("-" * 120)
        print(f"{'#':<4} {'Date':<20} {'Dir':<6} {'Setup':<20} {'Entry':<10} {'Exit':<10} {'Result':<8} {'P&L':<10}")
        print("-" * 120)
        for i, t in enumerate(best['scalp'].trades, 1):
            print(f"{i:<4} {str(t.entry_time)[:19]:<20} {t.direction:<6} {t.setup:<20} {t.entry_price:.5f} {t.exit_price:.5f} {t.result:<8} ${t.pnl:>+,.0f}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
