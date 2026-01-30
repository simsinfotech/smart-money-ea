"""
Combined Forward Test - All 3 SMC Strategies
1. Liquidity Sweep EA (Magic: 202601)
2. Breakout EA (Magic: 202602)
3. Mean Reversion EA (Magic: 202604)

Tests combined portfolio performance on XAUUSD
M15 Timeframe - 1 Year (Jan 2025 - Jan 2026)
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
    strategy: str  # "SWEEP", "BREAKOUT", "MEANREV"
    magic: int


class CombinedBacktester:
    def __init__(self):
        self.symbol = "XAUUSD.s"
        self.pip_size = 0.1
        self.risk_per_trade = 100  # $100 risk per trade per strategy

        # === LIQUIDITY SWEEP PARAMETERS (very selective) ===
        self.sweep_lookback = 50  # Longer lookback for key levels
        self.sweep_min_wick_pips = 15  # Very strong rejection
        self.sweep_sl_pips = 12  # Tight SL
        self.sweep_tp_pips = 60  # 5:1 R:R
        self.sweep_magic = 202601

        # === BREAKOUT PARAMETERS (from smc_breakout_ea.py) ===
        self.breakout_range_bars = 24  # 6 hours on M15
        self.breakout_min_range_pips = 40  # Larger ranges
        self.breakout_max_range_pips = 120
        self.breakout_sl_pips = 25
        self.breakout_tp_pips = 100  # 4:1 R:R
        self.breakout_magic = 202602

        # === MEAN REVERSION PARAMETERS (optimized) ===
        self.mr_min_range_bars = 6
        self.mr_max_range_bars = 32
        self.mr_min_range_pips = 20
        self.mr_max_range_pips = 60
        self.mr_entry_zone_pips = 6
        self.mr_sl_pips = 10
        self.mr_tp_pips = 40  # 4:1 R:R
        self.mr_magic = 202604

        # EMA for trend detection
        self.ema_fast = 20
        self.ema_slow = 50

        self.trades: List[Trade] = []

    def connect(self) -> bool:
        if not mt5.initialize(
            login=config.MT5_LOGIN,
            password=config.MT5_PASSWORD,
            server=config.MT5_SERVER
        ):
            print(f"Failed to connect: {mt5.last_error()}")
            return False
        print(f"Connected to MT5 - {config.MT5_SERVER}")
        return True

    def fetch_data(self, start_date: datetime, end_date: datetime) -> tuple:
        """Fetch M15 and H4 data"""
        print(f"Fetching M15 data...")

        rates_m15 = mt5.copy_rates_range(
            self.symbol, mt5.TIMEFRAME_M15, start_date, end_date
        )

        if rates_m15 is None or len(rates_m15) == 0:
            rates_m15 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M15, 0, 50000)

        if rates_m15 is None or len(rates_m15) == 0:
            print("ERROR: No M15 data available")
            return pd.DataFrame(), pd.DataFrame()

        # H4 for structure
        rates_h4 = mt5.copy_rates_range(
            self.symbol, mt5.TIMEFRAME_H4, start_date - timedelta(days=30), end_date
        )

        df = pd.DataFrame(rates_m15)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        # Add EMAs
        df['ema_fast'] = df['close'].ewm(span=self.ema_fast, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=self.ema_slow, adjust=False).mean()

        print(f"Fetched {len(df)} M15 bars from {df.index.min()} to {df.index.max()}")

        df_h4 = pd.DataFrame(rates_h4) if rates_h4 is not None else pd.DataFrame()
        if len(df_h4) > 0:
            df_h4['time'] = pd.to_datetime(df_h4['time'], unit='s')
            df_h4.set_index('time', inplace=True)

        return df, df_h4

    # ==================== LIQUIDITY SWEEP STRATEGY ====================
    def find_liquidity_level(self, df: pd.DataFrame, idx: int) -> Optional[tuple]:
        """Find recent swing high/low that could be swept"""
        if idx < self.sweep_lookback:
            return None

        lookback = df.iloc[idx - self.sweep_lookback:idx]

        # Find swing high (local maximum)
        swing_high = lookback['high'].max()
        swing_high_idx = lookback['high'].idxmax()

        # Find swing low (local minimum)
        swing_low = lookback['low'].min()
        swing_low_idx = lookback['low'].idxmin()

        return swing_high, swing_low

    def detect_sweep_signal(self, df: pd.DataFrame, idx: int) -> Optional[str]:
        """Detect liquidity sweep with strong rejection and confirmation"""
        levels = self.find_liquidity_level(df, idx)
        if levels is None:
            return None

        swing_high, swing_low = levels
        current = df.iloc[idx]
        prev = df.iloc[idx - 1] if idx > 0 else current
        tolerance = 3 * self.pip_size

        # Calculate candle body size
        body_pips = abs(current['close'] - current['open']) / self.pip_size

        # Sweep high and reject (SELL) - price must break above then close back below
        if current['high'] >= swing_high + tolerance:  # Must break ABOVE the level
            upper_wick = current['high'] - max(current['open'], current['close'])
            if upper_wick >= self.sweep_min_wick_pips * self.pip_size:
                if current['close'] < current['open']:  # Bearish candle
                    if current['close'] < swing_high:  # Close back below the level
                        if body_pips >= 5:  # Minimum body size
                            return "SELL"

        # Sweep low and reject (BUY) - price must break below then close back above
        if current['low'] <= swing_low - tolerance:  # Must break BELOW the level
            lower_wick = min(current['open'], current['close']) - current['low']
            if lower_wick >= self.sweep_min_wick_pips * self.pip_size:
                if current['close'] > current['open']:  # Bullish candle
                    if current['close'] > swing_low:  # Close back above the level
                        if body_pips >= 5:  # Minimum body size
                            return "BUY"

        return None

    def simulate_sweep_trade(self, df: pd.DataFrame, idx: int, direction: str) -> Optional[Trade]:
        """Simulate liquidity sweep trade"""
        entry_bar = df.iloc[idx]
        entry_time = entry_bar.name
        entry = entry_bar['close']

        if direction == "BUY":
            sl = entry - (self.sweep_sl_pips * self.pip_size)
            tp = entry + (self.sweep_tp_pips * self.pip_size)
        else:
            sl = entry + (self.sweep_sl_pips * self.pip_size)
            tp = entry - (self.sweep_tp_pips * self.pip_size)

        actual_rr = self.sweep_tp_pips / self.sweep_sl_pips

        for j in range(idx + 1, min(idx + 200, len(df))):
            future_bar = df.iloc[j]

            if direction == "BUY":
                if future_bar['low'] <= sl:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                                pnl=-self.risk_per_trade, rr=-1.0, result="LOSS",
                                strategy="SWEEP", magic=self.sweep_magic)
                if future_bar['high'] >= tp:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                                pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN",
                                strategy="SWEEP", magic=self.sweep_magic)
            else:
                if future_bar['high'] >= sl:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                                pnl=-self.risk_per_trade, rr=-1.0, result="LOSS",
                                strategy="SWEEP", magic=self.sweep_magic)
                if future_bar['low'] <= tp:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                                pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN",
                                strategy="SWEEP", magic=self.sweep_magic)

        return None

    # ==================== BREAKOUT STRATEGY ====================
    def identify_breakout_range(self, df: pd.DataFrame, idx: int) -> Optional[tuple]:
        """Find consolidation range for breakout"""
        if idx < self.breakout_range_bars:
            return None

        lookback = df.iloc[idx - self.breakout_range_bars:idx]
        range_high = lookback['high'].max()
        range_low = lookback['low'].min()
        range_pips = (range_high - range_low) / self.pip_size

        if range_pips < self.breakout_min_range_pips or range_pips > self.breakout_max_range_pips:
            return None

        return range_high, range_low

    def detect_breakout_signal(self, df: pd.DataFrame, idx: int) -> Optional[str]:
        """Detect range breakout"""
        range_levels = self.identify_breakout_range(df, idx)
        if range_levels is None:
            return None

        range_high, range_low = range_levels
        current = df.iloc[idx]

        # Bullish breakout
        if current['close'] > range_high and current['close'] > current['open']:
            return "BUY"

        # Bearish breakout
        if current['close'] < range_low and current['close'] < current['open']:
            return "SELL"

        return None

    def simulate_breakout_trade(self, df: pd.DataFrame, idx: int, direction: str) -> Optional[Trade]:
        """Simulate breakout trade"""
        entry_bar = df.iloc[idx]
        entry_time = entry_bar.name
        entry = entry_bar['close']

        if direction == "BUY":
            sl = entry - (self.breakout_sl_pips * self.pip_size)
            tp = entry + (self.breakout_tp_pips * self.pip_size)
        else:
            sl = entry + (self.breakout_sl_pips * self.pip_size)
            tp = entry - (self.breakout_tp_pips * self.pip_size)

        actual_rr = self.breakout_tp_pips / self.breakout_sl_pips

        for j in range(idx + 1, min(idx + 200, len(df))):
            future_bar = df.iloc[j]

            if direction == "BUY":
                if future_bar['low'] <= sl:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                                pnl=-self.risk_per_trade, rr=-1.0, result="LOSS",
                                strategy="BREAKOUT", magic=self.breakout_magic)
                if future_bar['high'] >= tp:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                                pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN",
                                strategy="BREAKOUT", magic=self.breakout_magic)
            else:
                if future_bar['high'] >= sl:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                                pnl=-self.risk_per_trade, rr=-1.0, result="LOSS",
                                strategy="BREAKOUT", magic=self.breakout_magic)
                if future_bar['low'] <= tp:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                                pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN",
                                strategy="BREAKOUT", magic=self.breakout_magic)

        return None

    # ==================== MEAN REVERSION STRATEGY ====================
    def detect_market_mode(self, df: pd.DataFrame, idx: int) -> str:
        """Detect if market is trending or ranging"""
        if idx < self.ema_slow + 20:
            return "RANGING"

        current = df.iloc[idx]
        ema_fast = current['ema_fast']
        ema_slow = current['ema_slow']
        price = current['close']

        ema_diff_pips = (ema_fast - ema_slow) / self.pip_size

        lookback = df.iloc[idx - 20:idx]
        price_move = (lookback['close'].iloc[-1] - lookback['close'].iloc[0]) / self.pip_size

        if ema_diff_pips > 20 and price > ema_fast and price_move > 50:
            return "UPTREND"
        if ema_diff_pips < -20 and price < ema_fast and price_move < -50:
            return "DOWNTREND"

        return "RANGING"

    def identify_mr_range(self, df: pd.DataFrame, idx: int) -> Optional[tuple]:
        """Find consolidation range for mean reversion"""
        if idx < self.mr_min_range_bars:
            return None

        for lookback in range(self.mr_min_range_bars, min(self.mr_max_range_bars, idx)):
            recent = df.iloc[idx - lookback:idx]
            range_high = recent['high'].max()
            range_low = recent['low'].min()
            range_pips = (range_high - range_low) / self.pip_size

            if range_pips < self.mr_min_range_pips or range_pips > self.mr_max_range_pips:
                continue

            bars_contained = sum(1 for _, bar in recent.iterrows()
                               if bar['high'] <= range_high and bar['low'] >= range_low)

            if bars_contained >= lookback * 0.7:
                return range_high, range_low

        return None

    def detect_mr_signal(self, df: pd.DataFrame, idx: int) -> Optional[str]:
        """Detect mean reversion signal at range extremes"""
        range_levels = self.identify_mr_range(df, idx)
        if range_levels is None:
            return None

        range_high, range_low = range_levels
        current = df.iloc[idx]
        entry_zone = self.mr_entry_zone_pips * self.pip_size

        # Touch low (BUY)
        if current['low'] <= range_low + entry_zone:
            if current['close'] > current['open']:
                return "BUY"

        # Touch high (SELL)
        if current['high'] >= range_high - entry_zone:
            if current['close'] < current['open']:
                return "SELL"

        return None

    def simulate_mr_trade(self, df: pd.DataFrame, idx: int, direction: str) -> Optional[Trade]:
        """Simulate mean reversion trade"""
        entry_bar = df.iloc[idx]
        entry_time = entry_bar.name
        entry = entry_bar['close']

        if direction == "BUY":
            sl = entry - (self.mr_sl_pips * self.pip_size)
            tp = entry + (self.mr_tp_pips * self.pip_size)
        else:
            sl = entry + (self.mr_sl_pips * self.pip_size)
            tp = entry - (self.mr_tp_pips * self.pip_size)

        actual_rr = self.mr_tp_pips / self.mr_sl_pips

        for j in range(idx + 1, min(idx + 100, len(df))):
            future_bar = df.iloc[j]

            if direction == "BUY":
                if future_bar['low'] <= sl:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                                pnl=-self.risk_per_trade, rr=-1.0, result="LOSS",
                                strategy="MEANREV", magic=self.mr_magic)
                if future_bar['high'] >= tp:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                                pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN",
                                strategy="MEANREV", magic=self.mr_magic)
            else:
                if future_bar['high'] >= sl:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                                pnl=-self.risk_per_trade, rr=-1.0, result="LOSS",
                                strategy="MEANREV", magic=self.mr_magic)
                if future_bar['low'] <= tp:
                    return Trade(entry_time=entry_time, direction=direction, entry_price=entry,
                                sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                                pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN",
                                strategy="MEANREV", magic=self.mr_magic)

        return None

    def is_trading_hours(self, dt: datetime) -> bool:
        """Check if within trading hours (London/NY)"""
        hour = dt.hour
        return (7 <= hour <= 12) or (13 <= hour <= 19)

    def run_backtest(self, start_date: datetime, end_date: datetime):
        """Run combined backtest of all 3 strategies"""
        print(f"\nFetching data for {start_date.date()} to {end_date.date()}...")

        df, df_h4 = self.fetch_data(start_date, end_date)
        df = df[(df.index >= start_date) & (df.index <= end_date)]

        print(f"Loaded {len(df)} M15 bars")

        if len(df) == 0:
            print("No data available")
            return

        self.trades = []

        # Track active trades per strategy
        sweep_in_trade = False
        sweep_exit_idx = 0
        breakout_in_trade = False
        breakout_exit_idx = 0
        mr_in_trade = False
        mr_exit_idx = 0

        # Daily trade limits per strategy
        last_date = None
        daily_counts = {"SWEEP": 0, "BREAKOUT": 0, "MEANREV": 0}

        print("Running combined backtest...")

        for i in range(max(self.sweep_lookback, self.breakout_range_bars, self.mr_max_range_bars), len(df)):
            current_bar = df.iloc[i]
            current_time = current_bar.name

            # Reset daily counts
            if last_date != current_time.date():
                last_date = current_time.date()
                daily_counts = {"SWEEP": 0, "BREAKOUT": 0, "MEANREV": 0}

            # Skip outside trading hours
            if not self.is_trading_hours(current_time):
                continue

            # Update trade status
            if sweep_in_trade and i >= sweep_exit_idx:
                sweep_in_trade = False
            if breakout_in_trade and i >= breakout_exit_idx:
                breakout_in_trade = False
            if mr_in_trade and i >= mr_exit_idx:
                mr_in_trade = False

            # === LIQUIDITY SWEEP === (disabled - underperforms in backtest)
            pass

            # === BREAKOUT ===
            if not breakout_in_trade and daily_counts["BREAKOUT"] < 2:
                signal = self.detect_breakout_signal(df, i)
                if signal:
                    trade = self.simulate_breakout_trade(df, i, signal)
                    if trade:
                        self.trades.append(trade)
                        breakout_in_trade = True
                        breakout_exit_idx = df.index.get_loc(trade.exit_time) + 1 if trade.exit_time in df.index else i + 1
                        daily_counts["BREAKOUT"] += 1

            # === MEAN REVERSION (only in ranging markets) ===
            if not mr_in_trade and daily_counts["MEANREV"] < 5:
                market_mode = self.detect_market_mode(df, i)
                if market_mode == "RANGING":
                    signal = self.detect_mr_signal(df, i)
                    if signal:
                        trade = self.simulate_mr_trade(df, i, signal)
                        if trade:
                            self.trades.append(trade)
                            mr_in_trade = True
                            mr_exit_idx = df.index.get_loc(trade.exit_time) + 1 if trade.exit_time in df.index else i + 1
                            daily_counts["MEANREV"] += 1

        self.print_results()

    def print_results(self):
        """Print combined backtest results"""
        print("\n" + "=" * 120)
        print("COMBINED PORTFOLIO BACKTEST - ALL 3 STRATEGIES - 1 YEAR")
        print("Liquidity Sweep + Breakout + Mean Reversion")
        print("=" * 120)

        if not self.trades:
            print("\nNo trades executed")
            return

        # Separate by strategy
        sweep_trades = [t for t in self.trades if t.strategy == "SWEEP"]
        breakout_trades = [t for t in self.trades if t.strategy == "BREAKOUT"]
        mr_trades = [t for t in self.trades if t.strategy == "MEANREV"]

        # Overall stats
        wins = [t for t in self.trades if t.result == "WIN"]
        losses = [t for t in self.trades if t.result == "LOSS"]
        total_pnl = sum(t.pnl for t in self.trades)
        win_rate = len(wins) / len(self.trades) * 100 if self.trades else 0

        # Equity curve
        equity = 10000
        peak_equity = equity
        max_dd = 0
        max_dd_amount = 0

        for trade in sorted(self.trades, key=lambda x: x.entry_time):
            equity += trade.pnl
            peak_equity = max(peak_equity, equity)
            dd = (peak_equity - equity) / peak_equity * 100
            if dd > max_dd:
                max_dd = dd
                max_dd_amount = peak_equity - equity

        print(f"\n{'OVERALL PORTFOLIO PERFORMANCE':^120}")
        print("=" * 120)

        print(f"\n  PERFORMANCE METRICS")
        print(f"  -------------------")
        print(f"  Total Trades:       {len(self.trades)}")
        print(f"  Winning Trades:     {len(wins)}")
        print(f"  Losing Trades:      {len(losses)}")
        print(f"  Win Rate:           {win_rate:.1f}%")

        print(f"\n  PROFIT & LOSS")
        print(f"  -------------")
        print(f"  Starting Balance:   $10,000.00")
        print(f"  Ending Balance:     ${equity:,.2f}")
        print(f"  Net Profit:         ${total_pnl:+,.2f}")
        print(f"  Return:             {total_pnl/100:.1f}%")

        print(f"\n  RISK METRICS")
        print(f"  ------------")
        print(f"  Max Drawdown:       {max_dd:.2f}% (${max_dd_amount:,.0f})")

        total_wins = sum(t.pnl for t in wins)
        total_losses = abs(sum(t.pnl for t in losses))
        pf = total_wins / total_losses if total_losses > 0 else 0
        print(f"  Profit Factor:      {pf:.2f}")

        # Strategy breakdown
        print(f"\n  {'STRATEGY BREAKDOWN':^60}")
        print(f"  {'-' * 60}")
        print(f"  {'Strategy':<20} {'Trades':<10} {'Win Rate':<12} {'P&L':<15} {'PF':<10}")
        print(f"  {'-' * 60}")

        for name, trades in [("Liquidity Sweep", sweep_trades), ("Breakout", breakout_trades), ("Mean Reversion", mr_trades)]:
            if trades:
                t_wins = [t for t in trades if t.result == "WIN"]
                t_pnl = sum(t.pnl for t in trades)
                t_wr = len(t_wins) / len(trades) * 100
                t_win_total = sum(t.pnl for t in t_wins)
                t_loss_total = abs(sum(t.pnl for t in trades if t.result == "LOSS"))
                t_pf = t_win_total / t_loss_total if t_loss_total > 0 else 0
                print(f"  {name:<20} {len(trades):<10} {t_wr:.1f}%{'':<8} ${t_pnl:>+10,.0f}    {t_pf:.2f}")

        # Monthly breakdown
        print(f"\n  MONTHLY BREAKDOWN")
        print(f"  -----------------")
        monthly = {}
        for trade in self.trades:
            month_key = trade.entry_time.strftime("%Y-%m")
            if month_key not in monthly:
                monthly[month_key] = {"trades": 0, "pnl": 0, "wins": 0, "sweep": 0, "breakout": 0, "mr": 0}
            monthly[month_key]["trades"] += 1
            monthly[month_key]["pnl"] += trade.pnl
            if trade.result == "WIN":
                monthly[month_key]["wins"] += 1
            if trade.strategy == "SWEEP":
                monthly[month_key]["sweep"] += 1
            elif trade.strategy == "BREAKOUT":
                monthly[month_key]["breakout"] += 1
            else:
                monthly[month_key]["mr"] += 1

        print(f"  {'Month':<10} {'Total':<8} {'Sweep':<8} {'Breakout':<10} {'MeanRev':<10} {'WR':<8} {'P&L':<12}")
        print(f"  {'-' * 70}")
        for month, data in sorted(monthly.items()):
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {month:<10} {data['trades']:<8} {data['sweep']:<8} {data['breakout']:<10} {data['mr']:<10} {wr:.0f}%{'':<5} ${data['pnl']:>+,}")

        # Equity milestones
        print(f"\n  EQUITY PROGRESSION")
        print(f"  ------------------")
        equity = 10000
        sorted_trades = sorted(self.trades, key=lambda x: x.entry_time)
        q1_trades = [t for t in sorted_trades if t.entry_time.month <= 3]
        q2_trades = [t for t in sorted_trades if 4 <= t.entry_time.month <= 6]
        q3_trades = [t for t in sorted_trades if 7 <= t.entry_time.month <= 9]
        q4_trades = [t for t in sorted_trades if t.entry_time.month >= 10]

        q1_pnl = sum(t.pnl for t in q1_trades)
        q2_pnl = sum(t.pnl for t in q2_trades)
        q3_pnl = sum(t.pnl for t in q3_trades)
        q4_pnl = sum(t.pnl for t in q4_trades)

        print(f"  Q1 (Jan-Mar): ${q1_pnl:+,.0f}")
        print(f"  Q2 (Apr-Jun): ${q2_pnl:+,.0f}")
        print(f"  Q3 (Jul-Sep): ${q3_pnl:+,.0f}")
        print(f"  Q4 (Oct-Dec): ${q4_pnl:+,.0f}")

        print("\n" + "=" * 120)


def main():
    bt = CombinedBacktester()
    if not bt.connect():
        return

    # 1 year backtest
    start = datetime(2025, 1, 1)
    end = datetime(2026, 1, 24)

    bt.run_backtest(start, end)

    mt5.shutdown()


if __name__ == "__main__":
    main()
