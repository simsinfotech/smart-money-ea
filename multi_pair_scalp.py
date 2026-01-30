"""
ICT Scalp Strategy - Multi-Pair Backtest
EUR/USD, GBP/USD, AUD/USD, NZD/USD
M5 Timeframe with H1 Trend Filter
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
    pair: str
    entry_time: datetime
    direction: str
    entry_price: float
    pnl: float
    result: str
    setup: str


class MultiPairScalp:
    def __init__(self, symbol: str, sl_pips=10, tp_pips=20):
        self.symbol = symbol
        self.pip_size = 0.0001 if 'JPY' not in symbol else 0.01
        self.risk_per_trade = 100
        self.sl_pips = sl_pips
        self.tp_pips = tp_pips
        self.max_trades_per_day = 5
        self.min_sweep_pips = 3

        self.asian_start = 0
        self.asian_end = 6
        self.london_kz_start = 7
        self.london_kz_end = 10
        self.ny_kz_start = 13
        self.ny_kz_end = 16

        self.trades: List[Trade] = []

    def fetch_data(self) -> Dict[str, pd.DataFrame]:
        dfs = {}

        # M5 data
        m5 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M5, 0, 50000)
        if m5 is not None:
            df = pd.DataFrame(m5)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            dfs['m5'] = df
        else:
            dfs['m5'] = pd.DataFrame()

        # H1 data for trend
        h1 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H1, 0, 5000)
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

    def get_asian_range(self, df: pd.DataFrame, date: datetime) -> Optional[tuple]:
        day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = date.replace(hour=self.asian_end, minute=0, second=0, microsecond=0)
        mask = (df.index >= day_start) & (df.index < asian_end)
        asian = df[mask]
        if len(asian) < 2:
            return None
        return asian['high'].max(), asian['low'].min()

    def get_trend(self, h1_df: pd.DataFrame, current_time: datetime) -> int:
        if h1_df.empty:
            return 0
        mask = h1_df.index <= current_time
        if mask.sum() == 0:
            return 0
        return h1_df.loc[mask, 'trend'].iloc[-1]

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
        bars = df.iloc[idx-5:idx]
        if direction == "BULLISH":
            return current['close'] > bars['high'].max()
        else:
            return current['close'] < bars['low'].min()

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
                    return Trade(self.symbol, entry_time, direction, entry, -self.risk_per_trade, "LOSS", setup)
                if future['high'] >= tp:
                    return Trade(self.symbol, entry_time, direction, entry, self.risk_per_trade * rr, "WIN", setup)
            else:
                if future['high'] >= sl:
                    return Trade(self.symbol, entry_time, direction, entry, -self.risk_per_trade, "LOSS", setup)
                if future['low'] <= tp:
                    return Trade(self.symbol, entry_time, direction, entry, self.risk_per_trade * rr, "WIN", setup)
        return None

    def run(self, dfs: Dict[str, pd.DataFrame]):
        m5 = dfs['m5']
        h1 = dfs['h1']

        if m5.empty:
            return

        self.trades = []
        in_trade = False
        trade_exit_idx = 0
        last_date = None
        daily_trades = 0
        sweep_today = {'high': False, 'low': False}
        asian_ranges = {}

        for i in range(50, len(m5)):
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

    def get_stats(self) -> Optional[dict]:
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
            'symbol': self.symbol,
            'trades': len(self.trades),
            'wins': len(wins),
            'win_rate': win_rate,
            'pnl': total_pnl,
            'return_pct': total_pnl / 100,
            'pf': pf,
            'max_dd': max_dd,
            'max_loss_streak': max_loss_streak,
            'trade_list': self.trades
        }


def main():
    mt5.initialize(login=config.MT5_LOGIN, password=config.MT5_PASSWORD, server=config.MT5_SERVER)

    # Pairs to test
    pairs = [
        ('EURUSD', 'EURUSD'),
        ('GBPUSD', 'GBPUSD'),
        ('AUDUSD', 'AUDUSD'),
        ('NZDUSD', 'NZDUSD.s'),
    ]

    print("=" * 100)
    print("ICT SCALP STRATEGY - MULTI-PAIR BACKTEST")
    print("M5 Timeframe | H1 Trend Filter | 10 pip SL | 20 pip TP")
    print("=" * 100)
    print()

    all_results = []
    all_trades = []

    print(f"{'Pair':<12} {'Trades':<8} {'Wins':<8} {'WR%':<8} {'Return%':<10} {'P&L':<12} {'PF':<8} {'MaxDD%':<10} {'LossStrk':<10}")
    print("-" * 100)

    for name, symbol in pairs:
        scalp = MultiPairScalp(symbol=symbol)
        dfs = scalp.fetch_data()

        if dfs['m5'].empty:
            print(f"{name:<12} No data available")
            continue

        scalp.run(dfs)
        stats = scalp.get_stats()

        if stats:
            all_results.append(stats)
            all_trades.extend(stats['trade_list'])
            print(f"{name:<12} {stats['trades']:<8} {stats['wins']:<8} {stats['win_rate']:<8.1f} {stats['return_pct']:<10.0f} ${stats['pnl']:>+8,.0f}    {stats['pf']:<8.2f} {stats['max_dd']:<10.2f} {stats['max_loss_streak']:<10}")
        else:
            print(f"{name:<12} No trades")

    print("-" * 100)

    # Combined stats
    if all_trades:
        total_trades = len(all_trades)
        total_wins = len([t for t in all_trades if t.result == "WIN"])
        total_pnl = sum(t.pnl for t in all_trades)
        total_wr = total_wins / total_trades * 100 if total_trades > 0 else 0

        # Combined equity curve
        equity = 10000
        peak = equity
        max_dd = 0

        # Sort all trades by time
        all_trades.sort(key=lambda x: x.entry_time)

        for t in all_trades:
            equity += t.pnl
            peak = max(peak, equity)
            dd = (peak - equity) / peak * 100
            max_dd = max(max_dd, dd)

        total_wins_amount = sum(t.pnl for t in all_trades if t.result == "WIN")
        total_losses_amount = abs(sum(t.pnl for t in all_trades if t.result == "LOSS"))
        pf = total_wins_amount / total_losses_amount if total_losses_amount > 0 else 0

        # Max loss streak across all pairs combined
        max_loss_streak = 0
        current_streak = 0
        for t in all_trades:
            if t.result == "LOSS":
                current_streak += 1
                max_loss_streak = max(max_loss_streak, current_streak)
            else:
                current_streak = 0

        print(f"{'COMBINED':<12} {total_trades:<8} {total_wins:<8} {total_wr:<8.1f} {total_pnl/100:<10.0f} ${total_pnl:>+8,.0f}    {pf:<8.2f} {max_dd:<10.2f} {max_loss_streak:<10}")

    print("=" * 100)

    # Summary
    if all_results:
        print(f"""
================================================================================
                           COMBINED PORTFOLIO SUMMARY
================================================================================

  TOTAL PERFORMANCE (8 Months: May 2025 - Jan 2026)
  -------------------------------------------------
  Total Trades:         {total_trades}
  Total Wins:           {total_wins}
  Win Rate:             {total_wr:.1f}%

  Starting Balance:     $10,000.00 per pair ($40,000 total)
  Ending Balance:       ${40000 + total_pnl:,.2f}
  Net Profit:           ${total_pnl:+,.2f}
  Return:               {total_pnl/400:.1f}%

  Profit Factor:        {pf:.2f}
  Max Drawdown:         {max_dd:.2f}%
  Max Loss Streak:      {max_loss_streak} (across all pairs)

  Avg Trades/Month:     {total_trades / 8:.1f}
  Avg Return/Month:     {total_pnl/100/8:.1f}%

================================================================================
                            PER-PAIR BREAKDOWN
================================================================================
""")

        for stats in all_results:
            trades = stats['trade_list']
            print(f"  {stats['symbol']}")
            print(f"  " + "-" * 50)
            print(f"  Trades: {stats['trades']} | WR: {stats['win_rate']:.0f}% | P&L: ${stats['pnl']:+,.0f} | Loss Streak: {stats['max_loss_streak']}")

            # Monthly for this pair
            monthly = {}
            for t in trades:
                month = t.entry_time.strftime("%Y-%m")
                if month not in monthly:
                    monthly[month] = {"trades": 0, "pnl": 0, "wins": 0}
                monthly[month]["trades"] += 1
                monthly[month]["pnl"] += t.pnl
                if t.result == "WIN":
                    monthly[month]["wins"] += 1

            print(f"  Monthly: ", end="")
            for month in sorted(monthly.keys())[-4:]:  # Last 4 months
                data = monthly[month]
                print(f"{month[-2:]}: ${data['pnl']:+,.0f} | ", end="")
            print()
            print()

        # Combined trade log (last 20)
        print("=" * 100)
        print("RECENT TRADES (Last 20)")
        print("-" * 100)
        print(f"{'Date':<20} {'Pair':<10} {'Dir':<6} {'Setup':<12} {'Result':<8} {'P&L':<10}")
        print("-" * 100)

        for t in all_trades[-20:]:
            print(f"{str(t.entry_time)[:19]:<20} {t.pair:<10} {t.direction:<6} {t.setup:<12} {t.result:<8} ${t.pnl:>+,.0f}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
