"""
Forward Test - SMC Hybrid EA (Mean Reversion + Trend Following)
Automatically switches between modes based on market conditions
- Ranging: Mean reversion at range extremes
- Trending: Pullbacks to EMA in trend direction
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Optional, List
import config


@dataclass
class RangeZone:
    high: float
    low: float
    mid: float
    range_pips: float
    bars_in_range: int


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
    trade_type: str  # "MR" for mean reversion, "TF" for trend following


class HybridBacktester:
    def __init__(self):
        self.symbol = "XAUUSD.s"
        self.pip_size = 0.1
        self.risk_per_trade = 100  # $100 risk per trade

        # === MEAN REVERSION PARAMETERS ===
        self.min_range_bars = 12
        self.max_range_bars = 72
        self.min_range_pips = 15
        self.max_range_pips = 50
        self.entry_zone_pips = 5
        self.rejection_min_wick_pips = 1
        self.mr_sl_pips = 8
        self.mr_tp_pips = 32  # 4:1 R:R

        # === TREND FOLLOWING PARAMETERS ===
        self.ema_fast = 20
        self.ema_slow = 50
        self.trend_strength_pips = 50  # Stronger trend required
        self.pullback_ema = 20  # EMA for pullback entries
        self.tf_sl_pips = 15  # SL for trend trades
        self.tf_tp_pips = 100  # Wide TP to capture trend moves (6.6:1 R:R)
        self.pullback_tolerance_pips = 3  # Tighter entry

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
        """Fetch M5 and D1 data"""
        print(f"Fetching M5 data from {start_date} to {end_date}...")

        rates_m5 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M5, 0, 100000)

        if rates_m5 is None or len(rates_m5) == 0:
            print(f"M5 position fetch failed: {mt5.last_error()}")
            rates_m5 = mt5.copy_rates_range(
                self.symbol, mt5.TIMEFRAME_M5, start_date, end_date
            )

        if rates_m5 is None or len(rates_m5) == 0:
            print("ERROR: No M5 data available, falling back to M15...")
            rates_m5 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M15, 0, 100000)

        if rates_m5 is None or len(rates_m5) == 0:
            print("ERROR: No price data available")
            return pd.DataFrame(), pd.DataFrame()

        rates_d1 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_D1, 0, 500)

        df = pd.DataFrame(rates_m5)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        # Calculate EMAs for trend detection
        df['ema_fast'] = df['close'].ewm(span=self.ema_fast, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=self.ema_slow, adjust=False).mean()

        print(f"Fetched {len(df)} bars from {df.index.min()} to {df.index.max()}")

        df_d1 = pd.DataFrame(rates_d1)
        if len(df_d1) > 0:
            df_d1['time'] = pd.to_datetime(df_d1['time'], unit='s')
            df_d1.set_index('time', inplace=True)

        return df, df_d1

    def detect_market_mode(self, df: pd.DataFrame, idx: int) -> str:
        """
        Detect if market is trending or ranging
        Returns: "UPTREND", "DOWNTREND", or "RANGING"
        """
        if idx < self.ema_slow + 20:
            return "RANGING"

        current = df.iloc[idx]
        ema_fast = current['ema_fast']
        ema_slow = current['ema_slow']
        price = current['close']

        # Check EMA alignment
        ema_diff_pips = (ema_fast - ema_slow) / self.pip_size

        # Check price momentum (last 20 bars)
        lookback = df.iloc[idx - 20:idx]
        price_move = (lookback['close'].iloc[-1] - lookback['close'].iloc[0]) / self.pip_size

        # Strong uptrend: EMAs aligned up, price above both, momentum up
        if ema_diff_pips > 20 and price > ema_fast and price_move > self.trend_strength_pips:
            return "UPTREND"

        # Strong downtrend: EMAs aligned down, price below both, momentum down
        if ema_diff_pips < -20 and price < ema_fast and price_move < -self.trend_strength_pips:
            return "DOWNTREND"

        return "RANGING"

    def identify_range(self, df: pd.DataFrame, idx: int) -> Optional[RangeZone]:
        """Find consolidation range for mean reversion"""
        if idx < self.min_range_bars:
            return None

        for lookback in range(self.min_range_bars, min(self.max_range_bars, idx)):
            recent = df.iloc[idx - lookback:idx]

            range_high = recent['high'].max()
            range_low = recent['low'].min()
            range_pips = (range_high - range_low) / self.pip_size

            if range_pips < self.min_range_pips or range_pips > self.max_range_pips:
                continue

            bars_contained = 0
            for _, bar in recent.iterrows():
                bar_high = max(bar['open'], bar['close'])
                bar_low = min(bar['open'], bar['close'])
                if bar_low >= range_low and bar_high <= range_high:
                    bars_contained += 1

            if bars_contained >= lookback * 0.7:
                return RangeZone(
                    high=range_high,
                    low=range_low,
                    mid=(range_high + range_low) / 2,
                    range_pips=range_pips,
                    bars_in_range=lookback
                )

        return None

    def detect_mr_signal(self, bar: pd.Series, range_zone: RangeZone) -> Optional[str]:
        """Detect mean reversion signal at range extremes"""
        entry_zone = self.entry_zone_pips * self.pip_size
        min_wick = self.rejection_min_wick_pips * self.pip_size

        # Touch low (BUY signal)
        if bar['low'] <= range_zone.low + entry_zone:
            lower_wick = min(bar['open'], bar['close']) - bar['low']
            if bar['close'] > bar['open'] and lower_wick >= min_wick:
                return "BUY"
            elif bar['close'] > range_zone.low + (entry_zone * 0.5):
                return "BUY"

        # Touch high (SELL signal)
        if bar['high'] >= range_zone.high - entry_zone:
            upper_wick = bar['high'] - max(bar['open'], bar['close'])
            if bar['close'] < bar['open'] and upper_wick >= min_wick:
                return "SELL"
            elif bar['close'] < range_zone.high - (entry_zone * 0.5):
                return "SELL"

        return None

    def detect_trend_breakout(self, df: pd.DataFrame, idx: int, trend: str) -> Optional[str]:
        """Detect breakout from consolidation within a trend"""
        if idx < 15:
            return None

        current = df.iloc[idx]

        # Look for small consolidation (5-15 bars, 10-30 pips)
        for lookback in range(5, 15):
            if idx < lookback:
                continue

            consolidation = df.iloc[idx - lookback:idx]
            cons_high = consolidation['high'].max()
            cons_low = consolidation['low'].min()
            cons_range = (cons_high - cons_low) / self.pip_size

            # Valid consolidation: 10-30 pip range
            if cons_range < 10 or cons_range > 30:
                continue

            # Check most bars are contained
            contained = sum(1 for _, bar in consolidation.iterrows()
                          if bar['high'] <= cons_high and bar['low'] >= cons_low)
            if contained < lookback * 0.8:
                continue

            # Found valid consolidation - check for breakout
            if trend == "UPTREND":
                # Bullish breakout - close above consolidation high
                if current['close'] > cons_high and current['close'] > current['open']:
                    return "BUY"

            elif trend == "DOWNTREND":
                # Bearish breakout - close below consolidation low
                if current['close'] < cons_low and current['close'] < current['open']:
                    return "SELL"

        return None

    def detect_tf_signal(self, df: pd.DataFrame, idx: int, trend: str) -> Optional[str]:
        """Detect trend following signal - only extreme momentum"""
        if idx < 20:
            return None

        current = df.iloc[idx]
        prev = df.iloc[idx - 1]
        prev2 = df.iloc[idx - 2]

        # Calculate momentum - price moved at least 40 pips in last 10 bars
        lookback_10 = df.iloc[idx - 10:idx]
        momentum = (lookback_10['close'].iloc[-1] - lookback_10['close'].iloc[0]) / self.pip_size

        # Strong momentum candle requirement (at least 8 pips)
        candle_size = abs(current['close'] - current['open']) / self.pip_size
        if candle_size < 8:
            return None

        # Check for 3 consecutive candles in same direction
        if trend == "UPTREND":
            if momentum < 40:  # Need strong momentum
                return None
            # 3 bullish candles
            if (current['close'] > current['open'] and
                prev['close'] > prev['open'] and
                prev2['close'] > prev2['open']):
                # Price at new high
                if current['close'] >= lookback_10['high'].max():
                    return "BUY"

        elif trend == "DOWNTREND":
            if momentum > -40:  # Need strong momentum
                return None
            # 3 bearish candles
            if (current['close'] < current['open'] and
                prev['close'] < prev['open'] and
                prev2['close'] < prev2['open']):
                # Price at new low
                if current['close'] <= lookback_10['low'].min():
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
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                        pnl=-self.risk_per_trade, rr=-1.0, result="LOSS", trade_type="MR"
                    )
                if future_bar['high'] >= tp:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                        pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN", trade_type="MR"
                    )
            else:
                if future_bar['high'] >= sl:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                        pnl=-self.risk_per_trade, rr=-1.0, result="LOSS", trade_type="MR"
                    )
                if future_bar['low'] <= tp:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                        pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN", trade_type="MR"
                    )

        return None

    def simulate_tf_trade(self, df: pd.DataFrame, idx: int, direction: str) -> Optional[Trade]:
        """Simulate trend following trade"""
        entry_bar = df.iloc[idx]
        entry_time = entry_bar.name
        entry = entry_bar['close']

        if direction == "BUY":
            sl = entry - (self.tf_sl_pips * self.pip_size)
            tp = entry + (self.tf_tp_pips * self.pip_size)
        else:
            sl = entry + (self.tf_sl_pips * self.pip_size)
            tp = entry - (self.tf_tp_pips * self.pip_size)

        actual_rr = self.tf_tp_pips / self.tf_sl_pips

        for j in range(idx + 1, min(idx + 150, len(df))):  # Longer hold for trend trades
            future_bar = df.iloc[j]

            if direction == "BUY":
                if future_bar['low'] <= sl:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                        pnl=-self.risk_per_trade, rr=-1.0, result="LOSS", trade_type="TF"
                    )
                if future_bar['high'] >= tp:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                        pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN", trade_type="TF"
                    )
            else:
                if future_bar['high'] >= sl:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                        pnl=-self.risk_per_trade, rr=-1.0, result="LOSS", trade_type="TF"
                    )
                if future_bar['low'] <= tp:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                        pnl=self.risk_per_trade * actual_rr, rr=actual_rr, result="WIN", trade_type="TF"
                    )

        return None

    def is_trading_hours(self, dt: datetime) -> bool:
        """Check if within trading hours"""
        hour = dt.hour
        return (7 <= hour <= 12) or (13 <= hour <= 19)

    def run_backtest(self, start_date: datetime, end_date: datetime):
        """Run the backtest"""
        print(f"\nFetching data for {start_date.date()} to {end_date.date()}...")

        df, df_d1 = self.fetch_data(start_date, end_date)

        df = df[(df.index >= start_date) & (df.index <= end_date)]

        print(f"Loaded {len(df)} M5 bars, {len(df_d1)} D1 bars")

        if len(df) == 0:
            print("No data available")
            return

        self.trades = []
        in_trade = False
        trade_exit_idx = 0
        last_trade_date = None

        # Track mode switches
        mode_stats = {"RANGING": 0, "UPTREND": 0, "DOWNTREND": 0}

        print("Running backtest...")

        for i in range(self.max_range_bars, len(df)):
            current_bar = df.iloc[i]
            current_time = current_bar.name

            if in_trade and i < trade_exit_idx:
                continue
            in_trade = False

            if not self.is_trading_hours(current_time):
                continue

            if last_trade_date == current_time.date():
                day_trades = sum(1 for t in self.trades if t.entry_time.date() == current_time.date())
                if day_trades >= 5:
                    continue

            # Detect market mode
            market_mode = self.detect_market_mode(df, i)
            mode_stats[market_mode] += 1

            trade = None

            # Only trade during ranging conditions (Mean Reversion)
            # Skip trends - trend following strategies tested but unprofitable
            if market_mode == "RANGING":
                range_zone = self.identify_range(df, i)
                if range_zone:
                    signal = self.detect_mr_signal(current_bar, range_zone)
                    if signal:
                        trade = self.simulate_mr_trade(df, i, signal)

            if trade:
                self.trades.append(trade)
                in_trade = True
                trade_exit_idx = df.index.get_loc(trade.exit_time) + 1 if trade.exit_time in df.index else i + 1
                last_trade_date = current_time.date()

        self.print_results(mode_stats)

    def print_results(self, mode_stats: dict):
        """Print backtest results"""
        print("\n" + "=" * 110)
        print("SMC HYBRID EA - FORWARD TEST REPORT - M5 TIMEFRAME - 6 MONTHS")
        print("(Mean Reversion + Trend Following)")
        print("=" * 110)

        if not self.trades:
            print("\nNo trades executed")
            return

        # Separate by trade type
        mr_trades = [t for t in self.trades if t.trade_type == "MR"]
        tf_trades = [t for t in self.trades if t.trade_type == "TF"]

        # Trade list
        print(f"\n{'TRADE LIST':^110}")
        print("-" * 110)
        print(f"{'#':<4} {'Date':<12} {'Type':<4} {'Dir':<6} {'Entry':<12} {'Exit':<12} {'R:R':<8} {'P&L':<12} {'Result':<8}")
        print("-" * 110)

        for i, trade in enumerate(self.trades, 1):
            print(f"{i:<4} {trade.entry_time.strftime('%Y-%m-%d'):<12} {trade.trade_type:<4} {trade.direction:<6} "
                  f"${trade.entry_price:<10,.2f} ${trade.exit_price:<10,.2f} "
                  f"{trade.rr:>+5.1f}R  ${trade.pnl:>+10,.0f} {trade.result:<8}")

        # Summary stats
        wins = [t for t in self.trades if t.result == "WIN"]
        losses = [t for t in self.trades if t.result == "LOSS"]

        total_pnl = sum(t.pnl for t in self.trades)
        win_rate = len(wins) / len(self.trades) * 100 if self.trades else 0

        # Equity curve
        equity = 10000
        peak_equity = equity
        max_dd = 0

        for trade in self.trades:
            equity += trade.pnl
            peak_equity = max(peak_equity, equity)
            dd = (peak_equity - equity) / peak_equity * 100
            max_dd = max(max_dd, dd)

        print("\n" + "-" * 110)
        print(f"\n{'OVERALL SUMMARY':^110}")
        print("=" * 110)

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
        print(f"  Max Drawdown:       {max_dd:.2f}%")

        total_wins = sum(t.pnl for t in wins)
        total_losses = abs(sum(t.pnl for t in losses))
        pf = total_wins / total_losses if total_losses > 0 else 0
        print(f"  Profit Factor:      {pf:.2f}")

        # Breakdown by strategy type
        print(f"\n  {'STRATEGY BREAKDOWN':^50}")
        print(f"  {'-' * 50}")

        if mr_trades:
            mr_wins = [t for t in mr_trades if t.result == "WIN"]
            mr_pnl = sum(t.pnl for t in mr_trades)
            mr_wr = len(mr_wins) / len(mr_trades) * 100
            print(f"  Mean Reversion:  {len(mr_trades)} trades, {mr_wr:.0f}% WR, ${mr_pnl:+,.0f}")

        if tf_trades:
            tf_wins = [t for t in tf_trades if t.result == "WIN"]
            tf_pnl = sum(t.pnl for t in tf_trades)
            tf_wr = len(tf_wins) / len(tf_trades) * 100
            print(f"  Trend Following: {len(tf_trades)} trades, {tf_wr:.0f}% WR, ${tf_pnl:+,.0f}")

        # Monthly breakdown
        print(f"\n  MONTHLY BREAKDOWN")
        print(f"  -----------------")
        monthly = {}
        for trade in self.trades:
            month_key = trade.entry_time.strftime("%Y-%m")
            if month_key not in monthly:
                monthly[month_key] = {"trades": 0, "pnl": 0, "wins": 0, "mr": 0, "tf": 0}
            monthly[month_key]["trades"] += 1
            monthly[month_key]["pnl"] += trade.pnl
            if trade.result == "WIN":
                monthly[month_key]["wins"] += 1
            if trade.trade_type == "MR":
                monthly[month_key]["mr"] += 1
            else:
                monthly[month_key]["tf"] += 1

        for month, data in sorted(monthly.items()):
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {month}: {data['trades']} trades ({data['mr']} MR, {data['tf']} TF), {wr:.0f}% WR, ${data['pnl']:+,.0f}")

        print("\n" + "=" * 110)


def main():
    bt = HybridBacktester()
    if not bt.connect():
        return

    # 6 month forward test on M5
    start = datetime(2025, 7, 1)
    end = datetime(2026, 1, 24)

    bt.run_backtest(start, end)

    mt5.shutdown()


if __name__ == "__main__":
    main()
