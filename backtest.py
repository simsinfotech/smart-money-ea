"""
SmartMoney Python Trading Bot - Backtester
Backtests the trading strategy on historical data
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum
import config

# Import strategy components
# Note: We implement simplified versions of strategy logic for backtesting
# to avoid dependencies on live MT5 connection in the modules


@dataclass
class BacktestTrade:
    """Represents a single backtest trade."""
    entry_time: datetime
    exit_time: Optional[datetime]
    symbol: str
    direction: str  # "BUY" or "SELL"
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_price: Optional[float] = None
    pnl_pips: float = 0.0
    pnl_dollars: float = 0.0
    result: str = "OPEN"  # "WIN", "LOSS", "BE", "OPEN"
    sweep_level: str = ""
    market_bias: str = ""


@dataclass
class BacktestResults:
    """Stores backtest results."""
    trades: List[BacktestTrade] = field(default_factory=list)
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    breakeven: int = 0
    win_rate: float = 0.0
    total_pnl_pips: float = 0.0
    total_pnl_dollars: float = 0.0
    max_drawdown_pips: float = 0.0
    profit_factor: float = 0.0
    avg_win_pips: float = 0.0
    avg_loss_pips: float = 0.0


class Backtester:
    """Backtests the SmartMoney strategy on historical data."""

    def __init__(self, symbol: str, start_date: datetime, end_date: datetime):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.results = BacktestResults()
        self.open_trade: Optional[BacktestTrade] = None

        # Get symbol info
        self.symbol_info = mt5.symbol_info(symbol)
        if self.symbol_info is None:
            raise ValueError(f"Symbol {symbol} not found")

        self.point = self.symbol_info.point
        self.digits = self.symbol_info.digits

        # Pip value calculation
        if "JPY" in symbol:
            self.pip_size = 0.01
        elif "XAU" in symbol:
            self.pip_size = 0.1
        else:
            self.pip_size = 0.0001

        # Strategy components are implemented directly in backtest methods

    def fetch_data(self, timeframe: str = "M15") -> pd.DataFrame:
        """Fetch historical data for backtesting."""
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
        }

        tf = tf_map.get(timeframe, mt5.TIMEFRAME_M15)

        # Fetch data with buffer for level calculation
        buffer_start = self.start_date - timedelta(days=30)

        rates = mt5.copy_rates_range(self.symbol, tf, buffer_start, self.end_date)

        if rates is None or len(rates) == 0:
            raise ValueError(f"No data fetched for {self.symbol}")

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        return df

    def fetch_daily_data(self) -> pd.DataFrame:
        """Fetch daily data for PDH/PDL calculation."""
        buffer_start = self.start_date - timedelta(days=30)
        rates = mt5.copy_rates_range(self.symbol, mt5.TIMEFRAME_D1, buffer_start, self.end_date)

        if rates is None:
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def fetch_weekly_data(self) -> pd.DataFrame:
        """Fetch weekly data for PWH/PWL calculation."""
        buffer_start = self.start_date - timedelta(days=60)
        rates = mt5.copy_rates_range(self.symbol, mt5.TIMEFRAME_W1, buffer_start, self.end_date)

        if rates is None:
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_pdh_pdl_for_date(self, current_date: datetime, daily_df: pd.DataFrame) -> tuple:
        """Get PDH/PDL for a specific date."""
        # Get previous day's data
        prev_day = current_date.date() - timedelta(days=1)

        # Find the daily bar for previous day
        for idx in daily_df.index:
            if idx.date() == prev_day:
                return daily_df.loc[idx, 'high'], daily_df.loc[idx, 'low']

        # If not found, look for most recent
        mask = daily_df.index.date < current_date.date()
        if mask.any():
            prev_data = daily_df[mask].iloc[-1]
            return prev_data['high'], prev_data['low']

        return None, None

    def get_pwh_pwl_for_date(self, current_date: datetime, weekly_df: pd.DataFrame) -> tuple:
        """Get PWH/PWL for a specific date."""
        # Get previous week's data
        current_week_start = current_date - timedelta(days=current_date.weekday())
        prev_week_start = current_week_start - timedelta(days=7)

        for idx in weekly_df.index:
            if idx.date() >= prev_week_start.date() and idx.date() < current_week_start.date():
                return weekly_df.loc[idx, 'high'], weekly_df.loc[idx, 'low']

        # If not found, use most recent
        mask = weekly_df.index < current_week_start
        if mask.any():
            prev_data = weekly_df[mask].iloc[-1]
            return prev_data['high'], prev_data['low']

        return None, None

    def detect_sweep(self, bar: pd.Series, level: float, is_high_level: bool) -> Optional[dict]:
        """Detect if a bar sweeps a level."""
        if level is None:
            return None

        min_sweep_points = config.MIN_SWEEP_PIPS * (self.pip_size / self.point)

        if is_high_level:
            # Bearish sweep - price goes above level then closes below
            if bar['high'] > level and bar['close'] < level:
                penetration = (bar['high'] - level) / self.point
                if penetration >= min_sweep_points:
                    # Check wick sweep requirement
                    if config.REQUIRE_WICK_SWEEP:
                        body_high = max(bar['open'], bar['close'])
                        if body_high > level:
                            return None
                    return {
                        'direction': 'BEARISH',
                        'level': level,
                        'penetration': penetration,
                        'is_high_level': True
                    }
        else:
            # Bullish sweep - price goes below level then closes above
            if bar['low'] < level and bar['close'] > level:
                penetration = (level - bar['low']) / self.point
                if penetration >= min_sweep_points:
                    # Check wick sweep requirement
                    if config.REQUIRE_WICK_SWEEP:
                        body_low = min(bar['open'], bar['close'])
                        if body_low < level:
                            return None
                    return {
                        'direction': 'BULLISH',
                        'level': level,
                        'penetration': penetration,
                        'is_high_level': False
                    }

        return None

    def get_market_bias(self, df: pd.DataFrame, current_idx: int) -> str:
        """Determine market bias from swing structure."""
        lookback = min(100, current_idx)
        if lookback < 20:
            return "NEUTRAL"

        subset = df.iloc[current_idx - lookback:current_idx + 1].copy()

        # Find swing highs and lows
        swing_lookback = config.SWING_LOOKBACK
        swing_highs = []
        swing_lows = []

        for i in range(swing_lookback, len(subset) - swing_lookback):
            # Check swing high
            is_swing_high = True
            for j in range(1, swing_lookback + 1):
                if subset.iloc[i]['high'] <= subset.iloc[i - j]['high'] or \
                   subset.iloc[i]['high'] <= subset.iloc[i + j]['high']:
                    is_swing_high = False
                    break
            if is_swing_high:
                swing_highs.append((i, subset.iloc[i]['high']))

            # Check swing low
            is_swing_low = True
            for j in range(1, swing_lookback + 1):
                if subset.iloc[i]['low'] >= subset.iloc[i - j]['low'] or \
                   subset.iloc[i]['low'] >= subset.iloc[i + j]['low']:
                    is_swing_low = False
                    break
            if is_swing_low:
                swing_lows.append((i, subset.iloc[i]['low']))

        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return "NEUTRAL"

        # Check for HH/HL (bullish) or LH/LL (bearish)
        last_high = swing_highs[-1][1]
        prev_high = swing_highs[-2][1]
        last_low = swing_lows[-1][1]
        prev_low = swing_lows[-2][1]

        higher_high = last_high > prev_high
        higher_low = last_low > prev_low
        lower_high = last_high < prev_high
        lower_low = last_low < prev_low

        if higher_high and higher_low:
            return "BULLISH"
        elif lower_high and lower_low:
            return "BEARISH"
        else:
            return "NEUTRAL"

    def check_trade_exit(self, trade: BacktestTrade, bar: pd.Series) -> bool:
        """Check if trade should be exited."""
        if trade.direction == "BUY":
            # Check stop loss
            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "LOSS"
                return True
            # Check take profit
            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN"
                return True
        else:  # SELL
            # Check stop loss
            if bar['high'] >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "LOSS"
                return True
            # Check take profit
            if bar['low'] <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN"
                return True

        return False

    def run(self) -> BacktestResults:
        """Run the backtest."""
        print(f"\n{'='*60}")
        print(f"BACKTESTING {self.symbol}")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print(f"{'='*60}\n")

        # Fetch all required data
        print("Fetching M15 data...")
        df = self.fetch_data("M15")
        print(f"  Loaded {len(df)} bars")

        print("Fetching Daily data...")
        daily_df = self.fetch_daily_data()
        print(f"  Loaded {len(daily_df)} bars")

        print("Fetching Weekly data...")
        weekly_df = self.fetch_weekly_data()
        print(f"  Loaded {len(weekly_df)} bars")

        # Filter to backtest period
        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        backtest_df = df[mask].copy()

        print(f"\nBacktesting on {len(backtest_df)} bars...")
        print("-" * 60)

        # Track state
        active_sweep = None
        sweep_bar_idx = None
        last_pdh, last_pdl = None, None
        last_pwh, last_pwl = None, None
        last_date = None

        # Iterate through bars
        for i, (idx, bar) in enumerate(backtest_df.iterrows()):
            current_date = idx

            # Update daily levels once per day
            if last_date is None or current_date.date() != last_date:
                last_pdh, last_pdl = self.get_pdh_pdl_for_date(current_date, daily_df)
                last_date = current_date.date()

                # Update weekly at start of week
                if current_date.weekday() == 0:  # Monday
                    last_pwh, last_pwl = self.get_pwh_pwl_for_date(current_date, weekly_df)

            # Check open trade exit
            if self.open_trade:
                if self.check_trade_exit(self.open_trade, bar):
                    self.results.trades.append(self.open_trade)
                    print(f"  CLOSED: {self.open_trade.direction} @ {self.open_trade.exit_price:.5f} | "
                          f"Result: {self.open_trade.result} | PnL: {self.open_trade.pnl_pips:.1f} pips")
                    self.open_trade = None
                continue  # Don't look for new trades while in a trade

            # Check session filter
            hour = current_date.hour
            in_london = config.USE_LONDON_SESSION and 8 <= hour < 12
            in_ny = config.USE_NY_SESSION and 13 <= hour < 17

            if not (in_london or in_ny):
                active_sweep = None
                continue

            # Get current bar index in main df for bias calculation
            main_idx = df.index.get_loc(idx)

            # Check for sweeps on all levels
            levels_to_check = [
                (last_pdh, True, "PDH"),
                (last_pdl, False, "PDL"),
                (last_pwh, True, "PWH"),
                (last_pwl, False, "PWL"),
            ]

            for level, is_high, level_name in levels_to_check:
                if level is None:
                    continue

                sweep = self.detect_sweep(bar, level, is_high)
                if sweep:
                    active_sweep = sweep
                    active_sweep['level_name'] = level_name
                    sweep_bar_idx = i
                    print(f"  SWEEP: {level_name} @ {level:.5f} | Direction: {sweep['direction']}")

            # Check for entry after sweep
            if active_sweep and i > sweep_bar_idx:
                # Get market bias
                bias = self.get_market_bias(df, main_idx)

                # Check bias alignment (relaxed - also allow NEUTRAL)
                valid_signal = False
                if active_sweep['direction'] == 'BULLISH' and bias in ['BULLISH', 'NEUTRAL']:
                    valid_signal = True
                elif active_sweep['direction'] == 'BEARISH' and bias in ['BEARISH', 'NEUTRAL']:
                    valid_signal = True

                # Debug output
                if not valid_signal:
                    print(f"    [No entry] Sweep: {active_sweep['direction']} | Bias: {bias} | No alignment")

                if valid_signal:
                    # Calculate entry, SL, TP
                    if active_sweep['direction'] == 'BULLISH':
                        entry = bar['close']
                        sl = entry - (config.FIXED_SL_POINTS * self.point)
                        tp = entry + (config.FIXED_TP_POINTS * self.point)
                        direction = "BUY"
                    else:
                        entry = bar['close']
                        sl = entry + (config.FIXED_SL_POINTS * self.point)
                        tp = entry - (config.FIXED_TP_POINTS * self.point)
                        direction = "SELL"

                    # Check R:R
                    risk = abs(entry - sl)
                    reward = abs(tp - entry)
                    rr = reward / risk if risk > 0 else 0

                    if rr >= config.MIN_RR:
                        # Create trade
                        self.open_trade = BacktestTrade(
                            entry_time=current_date,
                            exit_time=None,
                            symbol=self.symbol,
                            direction=direction,
                            entry_price=entry,
                            stop_loss=sl,
                            take_profit=tp,
                            sweep_level=active_sweep['level_name'],
                            market_bias=bias
                        )
                        print(f"  ENTRY: {direction} @ {entry:.5f} | SL: {sl:.5f} | TP: {tp:.5f} | "
                              f"Sweep: {active_sweep['level_name']} | Bias: {bias}")

                        active_sweep = None  # Reset sweep after entry

                # Expire sweep after certain bars
                if i - sweep_bar_idx > 4:  # Expire after 4 bars
                    active_sweep = None

        # Close any open trade at end
        if self.open_trade:
            last_bar = backtest_df.iloc[-1]
            self.open_trade.exit_price = last_bar['close']
            self.open_trade.exit_time = backtest_df.index[-1]
            if self.open_trade.direction == "BUY":
                self.open_trade.pnl_pips = (self.open_trade.exit_price - self.open_trade.entry_price) / self.pip_size
            else:
                self.open_trade.pnl_pips = (self.open_trade.entry_price - self.open_trade.exit_price) / self.pip_size
            self.open_trade.result = "OPEN (Closed at end)"
            self.results.trades.append(self.open_trade)

        # Calculate results
        self._calculate_results()

        return self.results

    def _calculate_results(self):
        """Calculate backtest statistics."""
        trades = self.results.trades

        if not trades:
            return

        self.results.total_trades = len(trades)
        self.results.wins = sum(1 for t in trades if t.result == "WIN")
        self.results.losses = sum(1 for t in trades if t.result == "LOSS")
        self.results.breakeven = sum(1 for t in trades if t.result == "BE")

        if self.results.total_trades > 0:
            self.results.win_rate = (self.results.wins / self.results.total_trades) * 100

        self.results.total_pnl_pips = sum(t.pnl_pips for t in trades)

        # Calculate profit factor
        gross_profit = sum(t.pnl_pips for t in trades if t.pnl_pips > 0)
        gross_loss = abs(sum(t.pnl_pips for t in trades if t.pnl_pips < 0))

        if gross_loss > 0:
            self.results.profit_factor = gross_profit / gross_loss

        # Average win/loss
        wins = [t.pnl_pips for t in trades if t.result == "WIN"]
        losses = [t.pnl_pips for t in trades if t.result == "LOSS"]

        if wins:
            self.results.avg_win_pips = sum(wins) / len(wins)
        if losses:
            self.results.avg_loss_pips = sum(losses) / len(losses)

        # Max drawdown
        cumulative = 0
        peak = 0
        max_dd = 0
        for t in trades:
            cumulative += t.pnl_pips
            if cumulative > peak:
                peak = cumulative
            dd = peak - cumulative
            if dd > max_dd:
                max_dd = dd
        self.results.max_drawdown_pips = max_dd

    def print_results(self):
        """Print backtest results."""
        r = self.results

        print(f"\n{'='*60}")
        print(f"BACKTEST RESULTS - {self.symbol}")
        print(f"{'='*60}")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print(f"-" * 60)
        print(f"Total Trades:     {r.total_trades}")
        print(f"Wins:             {r.wins}")
        print(f"Losses:           {r.losses}")
        print(f"Win Rate:         {r.win_rate:.1f}%")
        print(f"-" * 60)
        print(f"Total P&L:        {r.total_pnl_pips:.1f} pips")
        print(f"Profit Factor:    {r.profit_factor:.2f}")
        print(f"Avg Win:          {r.avg_win_pips:.1f} pips")
        print(f"Avg Loss:         {r.avg_loss_pips:.1f} pips")
        print(f"Max Drawdown:     {r.max_drawdown_pips:.1f} pips")
        print(f"{'='*60}")

        if r.trades:
            print(f"\nTRADE LOG:")
            print(f"-" * 100)
            print(f"{'Time':<20} {'Dir':<5} {'Entry':<12} {'Exit':<12} {'P&L':<10} {'Result':<8} {'Level':<6}")
            print(f"-" * 100)
            for t in r.trades:
                entry_str = f"{t.entry_price:.5f}"
                exit_str = f"{t.exit_price:.5f}" if t.exit_price else "N/A"
                pnl_str = f"{t.pnl_pips:.1f}"
                print(f"{str(t.entry_time):<20} {t.direction:<5} {entry_str:<12} {exit_str:<12} {pnl_str:<10} {t.result:<8} {t.sweep_level:<6}")


def main():
    """Run backtest."""
    # Connect to MT5
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"Failed to connect to MT5: {mt5.last_error()}")
        return

    print("Connected to MT5")

    # Backtest period - January 2026
    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 1, 24)  # Up to today

    # Run backtest for each symbol
    all_results = {}

    for symbol in config.SYMBOLS:
        try:
            backtester = Backtester(symbol, start_date, end_date)
            results = backtester.run()
            backtester.print_results()
            all_results[symbol] = results
        except Exception as e:
            print(f"Error backtesting {symbol}: {e}")

    # Print summary
    print(f"\n{'='*60}")
    print("OVERALL SUMMARY")
    print(f"{'='*60}")

    total_trades = sum(r.total_trades for r in all_results.values())
    total_wins = sum(r.wins for r in all_results.values())
    total_pnl = sum(r.total_pnl_pips for r in all_results.values())

    print(f"Total Trades (all symbols): {total_trades}")
    print(f"Total Wins: {total_wins}")
    print(f"Overall Win Rate: {(total_wins/total_trades*100) if total_trades > 0 else 0:.1f}%")
    print(f"Total P&L: {total_pnl:.1f} pips")
    print(f"{'='*60}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
