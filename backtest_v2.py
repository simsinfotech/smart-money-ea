"""
SmartMoney Python Trading Bot - Backtest V2 (High Win Rate)
Stricter filters for higher probability trades
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import config

@dataclass
class BacktestTrade:
    """Represents a single backtest trade."""
    entry_time: datetime
    exit_time: Optional[datetime]
    symbol: str
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_price: Optional[float] = None
    pnl_pips: float = 0.0
    pnl_dollars: float = 0.0
    result: str = "OPEN"
    sweep_level: str = ""
    market_bias: str = ""
    confluence_score: int = 0


class BacktesterV2:
    """High win rate backtester with stricter filters."""

    def __init__(self, symbol: str, start_date: datetime, end_date: datetime):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.trades: List[BacktestTrade] = []
        self.open_trade: Optional[BacktestTrade] = None

        # Get symbol info
        self.symbol_info = mt5.symbol_info(symbol)
        if self.symbol_info is None:
            raise ValueError(f"Symbol {symbol} not found")

        self.point = self.symbol_info.point
        self.digits = self.symbol_info.digits

        # Pip size
        if "JPY" in symbol:
            self.pip_size = 0.01
        elif "XAU" in symbol:
            self.pip_size = 0.1
        else:
            self.pip_size = 0.0001

    def fetch_data(self, timeframe_str: str = "M15") -> pd.DataFrame:
        """Fetch historical data."""
        tf_map = {
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
        }
        tf = tf_map.get(timeframe_str, mt5.TIMEFRAME_M15)
        buffer_start = self.start_date - timedelta(days=30)

        rates = mt5.copy_rates_range(self.symbol, tf, buffer_start, self.end_date)
        if rates is None or len(rates) == 0:
            raise ValueError(f"No data for {self.symbol}")

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def fetch_daily_data(self) -> pd.DataFrame:
        """Fetch daily data."""
        buffer_start = self.start_date - timedelta(days=30)
        rates = mt5.copy_rates_range(self.symbol, mt5.TIMEFRAME_D1, buffer_start, self.end_date)
        if rates is None:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def fetch_weekly_data(self) -> pd.DataFrame:
        """Fetch weekly data."""
        buffer_start = self.start_date - timedelta(days=60)
        rates = mt5.copy_rates_range(self.symbol, mt5.TIMEFRAME_W1, buffer_start, self.end_date)
        if rates is None:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_levels_for_date(self, current_date: datetime, daily_df: pd.DataFrame, weekly_df: pd.DataFrame) -> dict:
        """Get all liquidity levels for a date."""
        levels = {'pdh': None, 'pdl': None, 'pwh': None, 'pwl': None}

        # PDH/PDL
        mask = daily_df.index.date < current_date.date()
        if mask.any():
            prev_day = daily_df[mask].iloc[-1]
            levels['pdh'] = prev_day['high']
            levels['pdl'] = prev_day['low']

        # PWH/PWL
        current_week_start = current_date - timedelta(days=current_date.weekday())
        mask = weekly_df.index < current_week_start
        if mask.any():
            prev_week = weekly_df[mask].iloc[-1]
            levels['pwh'] = prev_week['high']
            levels['pwl'] = prev_week['low']

        return levels

    def detect_sweep(self, bar: pd.Series, level: float, is_high_level: bool, level_name: str) -> Optional[dict]:
        """Detect sweep with strict criteria."""
        if level is None:
            return None

        min_sweep_pips = 3.0  # Minimum 3 pips penetration
        min_sweep_points = min_sweep_pips * (self.pip_size / self.point)

        if is_high_level:
            # Bearish sweep - wick above, close below
            if bar['high'] > level and bar['close'] < level:
                penetration = (bar['high'] - level) / self.point
                body_high = max(bar['open'], bar['close'])

                # STRICT: Body must stay below level (wick sweep only)
                if body_high > level:
                    return None

                # STRICT: Minimum penetration
                if penetration < min_sweep_points:
                    return None

                # STRICT: Check for rejection (long upper wick)
                candle_range = bar['high'] - bar['low']
                upper_wick = bar['high'] - body_high
                if candle_range > 0:
                    wick_ratio = upper_wick / candle_range
                    if wick_ratio < 0.4:  # Need at least 40% upper wick
                        return None

                return {
                    'direction': 'BEARISH',
                    'level': level,
                    'level_name': level_name,
                    'penetration': penetration,
                    'is_high_level': True
                }
        else:
            # Bullish sweep - wick below, close above
            if bar['low'] < level and bar['close'] > level:
                penetration = (level - bar['low']) / self.point
                body_low = min(bar['open'], bar['close'])

                # STRICT: Body must stay above level (wick sweep only)
                if body_low < level:
                    return None

                # STRICT: Minimum penetration
                if penetration < min_sweep_points:
                    return None

                # STRICT: Check for rejection (long lower wick)
                candle_range = bar['high'] - bar['low']
                lower_wick = body_low - bar['low']
                if candle_range > 0:
                    wick_ratio = lower_wick / candle_range
                    if wick_ratio < 0.4:  # Need at least 40% lower wick
                        return None

                return {
                    'direction': 'BULLISH',
                    'level': level,
                    'level_name': level_name,
                    'penetration': penetration,
                    'is_high_level': False
                }

        return None

    def get_market_bias(self, df: pd.DataFrame, current_idx: int) -> str:
        """Determine strong market bias."""
        lookback = min(100, current_idx)
        if lookback < 30:
            return "NEUTRAL"

        subset = df.iloc[current_idx - lookback:current_idx + 1].copy()

        # Find swing points
        swing_lookback = 10
        swing_highs = []
        swing_lows = []

        for i in range(swing_lookback, len(subset) - swing_lookback):
            # Swing high
            is_high = True
            for j in range(1, swing_lookback + 1):
                if subset.iloc[i]['high'] <= subset.iloc[i - j]['high'] or \
                   subset.iloc[i]['high'] <= subset.iloc[i + j]['high']:
                    is_high = False
                    break
            if is_high:
                swing_highs.append((i, subset.iloc[i]['high']))

            # Swing low
            is_low = True
            for j in range(1, swing_lookback + 1):
                if subset.iloc[i]['low'] >= subset.iloc[i - j]['low'] or \
                   subset.iloc[i]['low'] >= subset.iloc[i + j]['low']:
                    is_low = False
                    break
            if is_low:
                swing_lows.append((i, subset.iloc[i]['low']))

        if len(swing_highs) < 3 or len(swing_lows) < 3:
            return "NEUTRAL"

        # Check last 3 swings for strong trend
        last_highs = [h[1] for h in swing_highs[-3:]]
        last_lows = [l[1] for l in swing_lows[-3:]]

        # Strong bullish: All higher highs AND higher lows
        hh_count = sum(1 for i in range(1, len(last_highs)) if last_highs[i] > last_highs[i-1])
        hl_count = sum(1 for i in range(1, len(last_lows)) if last_lows[i] > last_lows[i-1])

        # Strong bearish: All lower highs AND lower lows
        lh_count = sum(1 for i in range(1, len(last_highs)) if last_highs[i] < last_highs[i-1])
        ll_count = sum(1 for i in range(1, len(last_lows)) if last_lows[i] < last_lows[i-1])

        if hh_count >= 2 and hl_count >= 2:
            return "BULLISH"
        elif lh_count >= 2 and ll_count >= 2:
            return "BEARISH"

        return "NEUTRAL"

    def check_confirmation_candle(self, df: pd.DataFrame, idx: int, direction: str) -> bool:
        """Check for confirmation candle after sweep."""
        if idx + 1 >= len(df):
            return False

        confirm_bar = df.iloc[idx + 1]
        body = abs(confirm_bar['close'] - confirm_bar['open'])
        candle_range = confirm_bar['high'] - confirm_bar['low']

        if candle_range == 0:
            return False

        body_ratio = body / candle_range

        if direction == "BULLISH":
            # Need bullish confirmation candle
            is_bullish = confirm_bar['close'] > confirm_bar['open']
            strong_body = body_ratio >= 0.5  # At least 50% body
            return is_bullish and strong_body

        else:  # BEARISH
            # Need bearish confirmation candle
            is_bearish = confirm_bar['close'] < confirm_bar['open']
            strong_body = body_ratio >= 0.5
            return is_bearish and strong_body

    def check_level_confluence(self, sweep: dict, levels: dict) -> int:
        """Check how many levels confluence at sweep point."""
        sweep_level = sweep['level']
        tolerance = 50 * self.point  # 50 points tolerance

        confluence = 1  # The sweep level itself

        for name, level in levels.items():
            if level is None:
                continue
            if name == sweep['level_name'].lower():
                continue
            if abs(level - sweep_level) <= tolerance:
                confluence += 1

        return confluence

    def is_optimal_time(self, current_time: datetime) -> bool:
        """Check if it's optimal trading time."""
        hour = current_time.hour

        # Best hours: London open (8-10) and NY open (13-15)
        london_optimal = 8 <= hour <= 10
        ny_optimal = 13 <= hour <= 15

        return london_optimal or ny_optimal

    def check_trade_exit(self, trade: BacktestTrade, bar: pd.Series) -> bool:
        """Check trade exit with breakeven logic."""
        if trade.direction == "BUY":
            # Check stop loss
            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "LOSS" if trade.pnl_pips < 0 else "BE"
                return True

            # Check take profit
            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN"
                return True

            # Move to breakeven at 1R
            risk = trade.entry_price - trade.stop_loss
            if bar['high'] >= trade.entry_price + risk:
                trade.stop_loss = trade.entry_price + (2 * self.point)  # Small buffer

        else:  # SELL
            if bar['high'] >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "LOSS" if trade.pnl_pips < 0 else "BE"
                return True

            if bar['low'] <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN"
                return True

            # Move to breakeven at 1R
            risk = trade.stop_loss - trade.entry_price
            if bar['low'] <= trade.entry_price - risk:
                trade.stop_loss = trade.entry_price - (2 * self.point)

        return False

    def run(self):
        """Run high win rate backtest."""
        print(f"\n{'='*70}")
        print(f"HIGH WIN RATE BACKTEST - {self.symbol}")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print(f"{'='*70}")

        # Fetch data
        print("\nLoading data...")
        df = self.fetch_data("M15")
        daily_df = self.fetch_daily_data()
        weekly_df = self.fetch_weekly_data()
        print(f"  M15 bars: {len(df)}")
        print(f"  Daily bars: {len(daily_df)}")

        # Filter to backtest period
        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        backtest_df = df[mask].copy()

        print(f"\nBacktesting {len(backtest_df)} bars with STRICT filters...")
        print("-" * 70)

        # State tracking
        active_sweep = None
        sweep_bar_idx = None
        last_date = None
        levels = {}

        for i, (idx, bar) in enumerate(backtest_df.iterrows()):
            current_time = idx

            # Update levels daily
            if last_date is None or current_time.date() != last_date:
                levels = self.get_levels_for_date(current_time, daily_df, weekly_df)
                last_date = current_time.date()

            # Check open trade
            if self.open_trade:
                if self.check_trade_exit(self.open_trade, bar):
                    self.trades.append(self.open_trade)
                    result_emoji = "✓" if self.open_trade.result == "WIN" else "✗"
                    print(f"  {result_emoji} CLOSED: {self.open_trade.direction} | "
                          f"Result: {self.open_trade.result} | P&L: {self.open_trade.pnl_pips:.1f} pips")
                    self.open_trade = None
                continue

            # Only trade during optimal times
            if not self.is_optimal_time(current_time):
                active_sweep = None
                continue

            # Get bias
            main_idx = df.index.get_loc(idx)
            bias = self.get_market_bias(df, main_idx)

            # Check sweeps on all levels
            levels_to_check = [
                (levels.get('pdh'), True, "PDH"),
                (levels.get('pdl'), False, "PDL"),
                (levels.get('pwh'), True, "PWH"),
                (levels.get('pwl'), False, "PWL"),
            ]

            for level, is_high, level_name in levels_to_check:
                sweep = self.detect_sweep(bar, level, is_high, level_name)
                if sweep:
                    # Check bias alignment - STRICT (no NEUTRAL)
                    bias_aligned = False
                    if sweep['direction'] == 'BULLISH' and bias == 'BULLISH':
                        bias_aligned = True
                    elif sweep['direction'] == 'BEARISH' and bias == 'BEARISH':
                        bias_aligned = True

                    if not bias_aligned:
                        print(f"    [Skip] Sweep at {level_name} but bias={bias}, need {sweep['direction']}")
                        continue

                    # Check confirmation candle
                    if not self.check_confirmation_candle(df, main_idx, sweep['direction']):
                        print(f"    [Skip] Sweep at {level_name} but no confirmation candle")
                        continue

                    # Check confluence
                    confluence = self.check_level_confluence(sweep, levels)
                    sweep['confluence'] = confluence

                    active_sweep = sweep
                    sweep_bar_idx = i
                    print(f"  ★ VALID SWEEP: {level_name} @ {level:.2f} | "
                          f"Dir: {sweep['direction']} | Bias: {bias} | Confluence: {confluence}")

            # Entry after valid sweep
            if active_sweep and i == sweep_bar_idx + 2:  # Enter 2 bars after sweep
                # Use tighter SL and reasonable TP for high win rate
                if active_sweep['direction'] == 'BULLISH':
                    entry = bar['close']
                    # Tight SL below sweep candle low
                    sl = entry - (80 * self.point)  # 8 pips for gold
                    tp = entry + (120 * self.point)  # 12 pips TP (1.5 R:R)
                    direction = "BUY"
                else:
                    entry = bar['close']
                    sl = entry + (80 * self.point)
                    tp = entry - (120 * self.point)
                    direction = "SELL"

                self.open_trade = BacktestTrade(
                    entry_time=current_time,
                    exit_time=None,
                    symbol=self.symbol,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit=tp,
                    sweep_level=active_sweep['level_name'],
                    market_bias=bias,
                    confluence_score=active_sweep.get('confluence', 1)
                )

                print(f"  → ENTRY: {direction} @ {entry:.2f} | SL: {sl:.2f} | TP: {tp:.2f}")
                active_sweep = None

            # Expire sweep
            if active_sweep and i - sweep_bar_idx > 3:
                active_sweep = None

        # Close any open trade
        if self.open_trade:
            last_bar = backtest_df.iloc[-1]
            self.open_trade.exit_price = last_bar['close']
            self.open_trade.exit_time = backtest_df.index[-1]
            if self.open_trade.direction == "BUY":
                self.open_trade.pnl_pips = (self.open_trade.exit_price - self.open_trade.entry_price) / self.pip_size
            else:
                self.open_trade.pnl_pips = (self.open_trade.entry_price - self.open_trade.exit_price) / self.pip_size
            self.open_trade.result = "OPEN"
            self.trades.append(self.open_trade)

        self.print_results()

    def print_results(self):
        """Print backtest results."""
        trades = self.trades

        print(f"\n{'='*70}")
        print(f"BACKTEST RESULTS - {self.symbol}")
        print(f"{'='*70}")

        if not trades:
            print("No trades taken (filters too strict)")
            return

        total = len(trades)
        wins = sum(1 for t in trades if t.result == "WIN")
        losses = sum(1 for t in trades if t.result == "LOSS")
        be = sum(1 for t in trades if t.result == "BE")

        win_rate = (wins / total * 100) if total > 0 else 0
        total_pnl = sum(t.pnl_pips for t in trades)

        gross_profit = sum(t.pnl_pips for t in trades if t.pnl_pips > 0)
        gross_loss = abs(sum(t.pnl_pips for t in trades if t.pnl_pips < 0))
        pf = gross_profit / gross_loss if gross_loss > 0 else 999

        print(f"\nTotal Trades:    {total}")
        print(f"Wins:            {wins}")
        print(f"Losses:          {losses}")
        print(f"Breakeven:       {be}")
        print(f"Win Rate:        {win_rate:.1f}%")
        print(f"-" * 40)
        print(f"Total P&L:       {total_pnl:.1f} pips")
        print(f"Profit Factor:   {pf:.2f}")

        # Trade log
        print(f"\n{'='*70}")
        print("TRADE LOG")
        print(f"{'='*70}")
        print(f"{'Date':<12} {'Time':<6} {'Dir':<5} {'Entry':<10} {'Exit':<10} {'P&L':<8} {'Result':<6} {'Level':<5}")
        print("-" * 70)

        for t in trades:
            date_str = t.entry_time.strftime("%Y-%m-%d")
            time_str = t.entry_time.strftime("%H:%M")
            exit_str = f"{t.exit_price:.2f}" if t.exit_price else "N/A"
            pnl_str = f"{t.pnl_pips:+.1f}"
            print(f"{date_str:<12} {time_str:<6} {t.direction:<5} {t.entry_price:<10.2f} {exit_str:<10} {pnl_str:<8} {t.result:<6} {t.sweep_level:<5}")

        # Balance simulation
        print(f"\n{'='*70}")
        print("BALANCE SIMULATION ($10,000 start, 1% risk)")
        print(f"{'='*70}")

        balance = 10000.0
        risk_per_trade = 100.0  # $100 = 1%

        print(f"Starting Balance: ${balance:.2f}")
        print("-" * 40)

        for t in trades:
            if t.result == "WIN":
                # 1.5 R:R so win = $150
                pnl = risk_per_trade * 1.5
            elif t.result == "LOSS":
                pnl = -risk_per_trade
            else:  # BE or OPEN
                pnl = 0

            balance += pnl
            print(f"  {t.entry_time.strftime('%Y-%m-%d')} | {t.result:<6} | P&L: ${pnl:+.2f} | Balance: ${balance:.2f}")

        print("-" * 40)
        print(f"Final Balance:    ${balance:.2f}")
        print(f"Total Return:     {((balance - 10000) / 10000 * 100):+.1f}%")
        print(f"{'='*70}")


def main():
    """Run high win rate backtest."""
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"Failed to connect: {mt5.last_error()}")
        return

    print("Connected to MT5")

    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 1, 24)

    for symbol in config.SYMBOLS:
        try:
            bt = BacktesterV2(symbol, start_date, end_date)
            bt.run()
        except Exception as e:
            print(f"Error with {symbol}: {e}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
