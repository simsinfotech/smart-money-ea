"""
SmartMoney Python Trading Bot - Backtest V3 (Optimized High Win Rate)
Uses price action confirmation instead of strict bias requirement
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Optional
import config


@dataclass
class Trade:
    entry_time: datetime
    exit_time: Optional[datetime] = None
    symbol: str = ""
    direction: str = ""
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    exit_price: Optional[float] = None
    pnl_pips: float = 0.0
    result: str = "OPEN"
    level_name: str = ""
    notes: str = ""


class BacktesterV3:
    def __init__(self, symbol: str, start_date: datetime, end_date: datetime):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.trades: List[Trade] = []
        self.open_trade: Optional[Trade] = None

        self.symbol_info = mt5.symbol_info(symbol)
        if not self.symbol_info:
            raise ValueError(f"Symbol {symbol} not found")

        self.point = self.symbol_info.point

        if "XAU" in symbol:
            self.pip_size = 0.1
        elif "JPY" in symbol:
            self.pip_size = 0.01
        else:
            self.pip_size = 0.0001

    def fetch_m15_data(self) -> pd.DataFrame:
        buffer_start = self.start_date - timedelta(days=30)
        rates = mt5.copy_rates_range(self.symbol, mt5.TIMEFRAME_M15, buffer_start, self.end_date)
        if rates is None:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def fetch_daily_data(self) -> pd.DataFrame:
        buffer_start = self.start_date - timedelta(days=30)
        rates = mt5.copy_rates_range(self.symbol, mt5.TIMEFRAME_D1, buffer_start, self.end_date)
        if rates is None:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_pdh_pdl(self, current_date: datetime, daily_df: pd.DataFrame):
        mask = daily_df.index.date < current_date.date()
        if not mask.any():
            return None, None
        prev = daily_df[mask].iloc[-1]
        return prev['high'], prev['low']

    def is_rejection_candle(self, bar: pd.Series, direction: str) -> bool:
        """Check if candle shows strong rejection."""
        body = abs(bar['close'] - bar['open'])
        full_range = bar['high'] - bar['low']

        if full_range == 0:
            return False

        body_ratio = body / full_range

        if direction == "BULLISH":
            # Bullish rejection: small body, long lower wick, close near high
            lower_wick = min(bar['open'], bar['close']) - bar['low']
            upper_wick = bar['high'] - max(bar['open'], bar['close'])

            wick_ratio = lower_wick / full_range
            is_bullish_close = bar['close'] > bar['open']

            # Strong rejection: lower wick > 50% of range, body < 40%
            return wick_ratio >= 0.5 and body_ratio <= 0.4 and is_bullish_close

        else:  # BEARISH
            upper_wick = bar['high'] - max(bar['open'], bar['close'])
            wick_ratio = upper_wick / full_range
            is_bearish_close = bar['close'] < bar['open']

            return wick_ratio >= 0.5 and body_ratio <= 0.4 and is_bearish_close

    def is_engulfing_candle(self, prev_bar: pd.Series, curr_bar: pd.Series, direction: str) -> bool:
        """Check for engulfing pattern."""
        if direction == "BULLISH":
            # Bullish engulfing: current bar fully engulfs previous bearish bar
            prev_bearish = prev_bar['close'] < prev_bar['open']
            curr_bullish = curr_bar['close'] > curr_bar['open']
            engulfs = curr_bar['close'] > prev_bar['open'] and curr_bar['open'] < prev_bar['close']
            return prev_bearish and curr_bullish and engulfs

        else:  # BEARISH
            prev_bullish = prev_bar['close'] > prev_bar['open']
            curr_bearish = curr_bar['close'] < curr_bar['open']
            engulfs = curr_bar['close'] < prev_bar['open'] and curr_bar['open'] > prev_bar['close']
            return prev_bullish and curr_bearish and engulfs

    def check_momentum(self, df: pd.DataFrame, idx: int, direction: str, lookback: int = 5) -> bool:
        """Check short-term momentum alignment."""
        if idx < lookback:
            return False

        recent = df.iloc[idx - lookback:idx + 1]

        if direction == "BULLISH":
            # Price should be making higher lows recently
            lows = recent['low'].tolist()
            higher_lows = sum(1 for i in range(1, len(lows)) if lows[i] > lows[i-1])
            return higher_lows >= 2

        else:  # BEARISH
            highs = recent['high'].tolist()
            lower_highs = sum(1 for i in range(1, len(highs)) if highs[i] < highs[i-1])
            return lower_highs >= 2

    def detect_sweep(self, bar: pd.Series, level: float, is_high: bool) -> Optional[dict]:
        """Detect clean sweep with rejection."""
        if level is None:
            return None

        min_penetration = 2.0 * (self.pip_size / self.point)  # 2 pips minimum

        if is_high:
            # Bearish sweep - wick above, close below
            if bar['high'] > level and bar['close'] < level:
                penetration = (bar['high'] - level) / self.point
                body_high = max(bar['open'], bar['close'])

                # Body must stay below level
                if body_high > level:
                    return None

                if penetration < min_penetration:
                    return None

                return {'direction': 'BEARISH', 'level': level}

        else:
            # Bullish sweep
            if bar['low'] < level and bar['close'] > level:
                penetration = (level - bar['low']) / self.point
                body_low = min(bar['open'], bar['close'])

                if body_low < level:
                    return None

                if penetration < min_penetration:
                    return None

                return {'direction': 'BULLISH', 'level': level}

        return None

    def check_exit(self, trade: Trade, bar: pd.Series) -> bool:
        """Check for trade exit."""
        if trade.direction == "BUY":
            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "LOSS"
                return True

            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN"
                return True

            # Breakeven at 1R
            risk = trade.entry_price - trade.stop_loss
            if bar['high'] >= trade.entry_price + risk:
                trade.stop_loss = trade.entry_price + (1 * self.point)

        else:  # SELL
            if bar['high'] >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "LOSS"
                return True

            if bar['low'] <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN"
                return True

            risk = trade.stop_loss - trade.entry_price
            if bar['low'] <= trade.entry_price - risk:
                trade.stop_loss = trade.entry_price - (1 * self.point)

        return False

    def run(self):
        print(f"\n{'='*70}")
        print(f"BACKTEST V3 (Optimized) - {self.symbol}")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print(f"{'='*70}")

        df = self.fetch_m15_data()
        daily_df = self.fetch_daily_data()

        print(f"  M15 bars loaded: {len(df)}")

        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        test_df = df[mask].copy()

        print(f"  Testing on: {len(test_df)} bars")
        print(f"\nFilters: Sweep + Rejection/Engulfing + Momentum + Optimal Time")
        print("-" * 70)

        last_date = None
        pdh, pdl = None, None
        pending_sweep = None
        sweep_idx = None

        for i, (idx, bar) in enumerate(test_df.iterrows()):
            curr_time = idx
            hour = curr_time.hour

            # Update levels
            if last_date is None or curr_time.date() != last_date:
                pdh, pdl = self.get_pdh_pdl(curr_time, daily_df)
                last_date = curr_time.date()

            # Check open trade
            if self.open_trade:
                if self.check_exit(self.open_trade, bar):
                    self.trades.append(self.open_trade)
                    marker = "[WIN]" if self.open_trade.result == "WIN" else "[LOSS]"
                    print(f"  {marker} EXIT: {self.open_trade.result} | P&L: {self.open_trade.pnl_pips:+.1f} pips")
                    self.open_trade = None
                continue

            # Optimal hours only (London 8-11, NY 13-16)
            if not ((8 <= hour <= 11) or (13 <= hour <= 16)):
                pending_sweep = None
                continue

            main_idx = df.index.get_loc(idx)

            # Check for new sweeps
            for level, is_high, name in [(pdh, True, "PDH"), (pdl, False, "PDL")]:
                sweep = self.detect_sweep(bar, level, is_high)
                if sweep:
                    sweep['name'] = name

                    # Check for rejection candle at sweep
                    is_rejection = self.is_rejection_candle(bar, sweep['direction'])

                    if is_rejection:
                        # Check momentum
                        has_momentum = self.check_momentum(df, main_idx, sweep['direction'])

                        if has_momentum:
                            pending_sweep = sweep
                            sweep_idx = i
                            print(f"  *** SWEEP + REJECTION: {name} @ {level:.2f} | {sweep['direction']}")
                        else:
                            print(f"    [Skip] Sweep at {name} - no momentum")
                    else:
                        # Check next bar for engulfing
                        if main_idx + 1 < len(df):
                            next_bar = df.iloc[main_idx + 1]
                            is_engulf = self.is_engulfing_candle(bar, next_bar, sweep['direction'])
                            if is_engulf:
                                has_momentum = self.check_momentum(df, main_idx, sweep['direction'])
                                if has_momentum:
                                    pending_sweep = sweep
                                    sweep_idx = i
                                    print(f"  *** SWEEP + ENGULFING: {name} @ {level:.2f} | {sweep['direction']}")

            # Entry on next bar after sweep confirmation
            if pending_sweep and i == sweep_idx + 1:
                direction = "BUY" if pending_sweep['direction'] == "BULLISH" else "SELL"

                entry = bar['close']

                # Use sweep level for SL placement
                if direction == "BUY":
                    # SL below sweep low + buffer
                    sl = pending_sweep['level'] - (30 * self.point)  # 3 pips below for gold
                    risk = entry - sl
                    tp = entry + (risk * 2)  # 2R target
                else:
                    sl = pending_sweep['level'] + (30 * self.point)
                    risk = sl - entry
                    tp = entry - (risk * 2)

                self.open_trade = Trade(
                    entry_time=curr_time,
                    symbol=self.symbol,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit=tp,
                    level_name=pending_sweep['name']
                )

                risk_pips = abs(entry - sl) / self.pip_size
                tp_pips = abs(tp - entry) / self.pip_size

                print(f"  -> ENTRY: {direction} @ {entry:.2f} | SL: {sl:.2f} ({risk_pips:.1f}p) | TP: {tp:.2f} ({tp_pips:.1f}p)")
                pending_sweep = None

            # Expire pending sweep after 2 bars
            if pending_sweep and i - sweep_idx > 2:
                pending_sweep = None

        # Close open trade at end
        if self.open_trade:
            last_bar = test_df.iloc[-1]
            self.open_trade.exit_price = last_bar['close']
            self.open_trade.exit_time = test_df.index[-1]
            if self.open_trade.direction == "BUY":
                self.open_trade.pnl_pips = (self.open_trade.exit_price - self.open_trade.entry_price) / self.pip_size
            else:
                self.open_trade.pnl_pips = (self.open_trade.entry_price - self.open_trade.exit_price) / self.pip_size
            self.open_trade.result = "OPEN"
            self.trades.append(self.open_trade)

        self.print_results()

    def print_results(self):
        print(f"\n{'='*70}")
        print(f"RESULTS - {self.symbol}")
        print(f"{'='*70}")

        if not self.trades:
            print("No trades taken")
            return

        total = len(self.trades)
        wins = sum(1 for t in self.trades if t.result == "WIN")
        losses = sum(1 for t in self.trades if t.result == "LOSS")
        win_rate = wins / total * 100 if total > 0 else 0
        total_pnl = sum(t.pnl_pips for t in self.trades)

        print(f"\nTrades: {total} | Wins: {wins} | Losses: {losses}")
        print(f"Win Rate: {win_rate:.1f}%")
        print(f"Total P&L: {total_pnl:+.1f} pips")

        # Trade list
        print(f"\n{'Date':<12} {'Dir':<5} {'Entry':<10} {'Exit':<10} {'P&L':<10} {'Result'}")
        print("-" * 60)
        for t in self.trades:
            exit_p = f"{t.exit_price:.2f}" if t.exit_price else "N/A"
            print(f"{t.entry_time.strftime('%Y-%m-%d'):<12} {t.direction:<5} {t.entry_price:<10.2f} {exit_p:<10} {t.pnl_pips:+.1f} pips   {t.result}")

        # Balance calculation
        print(f"\n{'='*70}")
        print("BALANCE ($10,000 | 1% risk per trade)")
        print(f"{'='*70}")

        balance = 10000.0
        for t in self.trades:
            if t.result == "WIN":
                pnl = 200  # 2R win = $200
            elif t.result == "LOSS":
                pnl = -100  # 1R loss = $100
            else:
                pnl = 0
            balance += pnl
            print(f"  {t.entry_time.strftime('%m/%d')} {t.result:<6} ${pnl:+.0f}  ->  Balance: ${balance:.2f}")

        print(f"\n  Starting: $10,000.00")
        print(f"  Final:    ${balance:.2f}")
        print(f"  Return:   {(balance - 10000) / 100:+.1f}%")
        print(f"{'='*70}")


def main():
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"MT5 connection failed: {mt5.last_error()}")
        return

    print("Connected to MT5\n")

    start = datetime(2026, 1, 1)
    end = datetime(2026, 1, 24)

    for symbol in config.SYMBOLS:
        try:
            bt = BacktesterV3(symbol, start, end)
            bt.run()
        except Exception as e:
            print(f"Error with {symbol}: {e}")
            import traceback
            traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
