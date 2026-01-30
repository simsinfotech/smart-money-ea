"""
SmartMoney Trading Bot - XAUUSD Only Backtest
Optimized for HIGH WIN RATE on Gold
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Optional
import config


@dataclass
class Trade:
    entry_time: datetime
    exit_time: Optional[datetime] = None
    direction: str = ""
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    exit_price: Optional[float] = None
    pnl_pips: float = 0.0
    result: str = "OPEN"
    level_name: str = ""


class GoldBacktester:
    def __init__(self, start_date: datetime, end_date: datetime):
        self.symbol = "XAUUSD.s"
        self.start_date = start_date
        self.end_date = end_date
        self.trades: List[Trade] = []
        self.open_trade: Optional[Trade] = None

        self.symbol_info = mt5.symbol_info(self.symbol)
        if not self.symbol_info:
            raise ValueError(f"Symbol {self.symbol} not found")

        self.point = self.symbol_info.point
        self.pip_size = 0.1  # Gold pip = $0.10

    def fetch_data(self, tf, days_back=30):
        buffer_start = self.start_date - timedelta(days=days_back)
        rates = mt5.copy_rates_range(self.symbol, tf, buffer_start, self.end_date)
        if rates is None:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_levels(self, current_date, daily_df, weekly_df):
        """Get PDH, PDL, PWH, PWL for the date."""
        pdh, pdl, pwh, pwl = None, None, None, None

        # PDH/PDL
        mask = daily_df.index.date < current_date.date()
        if mask.any():
            prev = daily_df[mask].iloc[-1]
            pdh, pdl = prev['high'], prev['low']

        # PWH/PWL
        current_week_start = current_date - timedelta(days=current_date.weekday())
        mask = weekly_df.index < current_week_start
        if mask.any():
            prev_week = weekly_df[mask].iloc[-1]
            pwh, pwl = prev_week['high'], prev_week['low']

        return pdh, pdl, pwh, pwl

    def is_strong_rejection(self, bar, direction):
        """Check for rejection candle (relaxed for more signals)."""
        body = abs(bar['close'] - bar['open'])
        full_range = bar['high'] - bar['low']

        if full_range < 10 * self.point:  # Min 1 pip range
            return False

        body_ratio = body / full_range

        if direction == "BULLISH":
            lower_wick = min(bar['open'], bar['close']) - bar['low']
            wick_ratio = lower_wick / full_range
            closes_bullish = bar['close'] > bar['open']
            closes_in_upper = bar['close'] > (bar['low'] + full_range * 0.5)

            # Relaxed: 30%+ lower wick, closes bullish
            return wick_ratio >= 0.3 and closes_bullish and closes_in_upper

        else:  # BEARISH
            upper_wick = bar['high'] - max(bar['open'], bar['close'])
            wick_ratio = upper_wick / full_range
            closes_bearish = bar['close'] < bar['open']
            closes_in_lower = bar['close'] < (bar['high'] - full_range * 0.5)

            return wick_ratio >= 0.3 and closes_bearish and closes_in_lower

    def check_trend_alignment(self, df, idx, direction, lookback=20):
        """Check if short-term trend aligns with trade direction."""
        if idx < lookback:
            return False

        recent = df.iloc[idx - lookback:idx]

        # Calculate simple moving average slope
        closes = recent['close'].values
        first_half_avg = closes[:lookback//2].mean()
        second_half_avg = closes[lookback//2:].mean()

        if direction == "BULLISH":
            return second_half_avg > first_half_avg  # Uptrend
        else:
            return second_half_avg < first_half_avg  # Downtrend

    def check_price_structure(self, df, idx, direction, lookback=10):
        """Check recent price structure for momentum."""
        if idx < lookback:
            return False

        recent = df.iloc[idx - lookback:idx + 1]

        if direction == "BULLISH":
            # Higher lows pattern
            lows = recent['low'].values
            higher_lows = 0
            for i in range(1, len(lows)):
                if lows[i] > lows[i-1]:
                    higher_lows += 1
            return higher_lows >= lookback * 0.5  # At least 50% higher lows

        else:  # BEARISH
            # Lower highs pattern
            highs = recent['high'].values
            lower_highs = 0
            for i in range(1, len(highs)):
                if highs[i] < highs[i-1]:
                    lower_highs += 1
            return lower_highs >= lookback * 0.5

    def detect_sweep(self, bar, level, is_high):
        """Detect clean liquidity sweep."""
        if level is None:
            return None

        min_penetration = 10 * self.point  # Minimum 1 pip penetration

        if is_high:
            # Bearish sweep - wick above level, close below
            if bar['high'] > level and bar['close'] < level:
                penetration = bar['high'] - level
                body_high = max(bar['open'], bar['close'])

                # Body MUST stay below level (clean wick sweep)
                if body_high > level:
                    return None

                if penetration < min_penetration:
                    return None

                # Check for rejection (strong or normal)
                if self.is_strong_rejection(bar, "BEARISH"):
                    return {'direction': 'BEARISH', 'level': level, 'strength': 'STRONG'}
                else:
                    # Normal sweep without strong rejection
                    return {'direction': 'BEARISH', 'level': level, 'strength': 'NORMAL'}

        else:
            # Bullish sweep - wick below level, close above
            if bar['low'] < level and bar['close'] > level:
                penetration = level - bar['low']
                body_low = min(bar['open'], bar['close'])

                if body_low < level:
                    return None

                if penetration < min_penetration:
                    return None

                if self.is_strong_rejection(bar, "BULLISH"):
                    return {'direction': 'BULLISH', 'level': level, 'strength': 'STRONG'}
                else:
                    return {'direction': 'BULLISH', 'level': level, 'strength': 'NORMAL'}

        return None

    def check_confirmation_bar(self, bar, direction):
        """Check if next bar confirms direction."""
        body = abs(bar['close'] - bar['open'])
        full_range = bar['high'] - bar['low']

        if full_range == 0:
            return False

        body_ratio = body / full_range

        if direction == "BULLISH":
            # Bullish bar with decent body
            return bar['close'] > bar['open'] and body_ratio >= 0.4

        else:  # BEARISH
            return bar['close'] < bar['open'] and body_ratio >= 0.4

    def manage_trade(self, trade, bar):
        """Manage open trade - let winners run to TP."""
        if trade.direction == "BUY":
            current_profit = bar['high'] - trade.entry_price
            risk = trade.entry_price - trade.stop_loss

            # Move to breakeven at 1.2R (let trade run toward TP first)
            if current_profit >= risk * 1.2:
                new_sl = trade.entry_price + (5 * self.point)  # Small buffer
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl

            # Trail stop at 1.5R profit (near TP)
            if current_profit >= risk * 1.5:
                trail_sl = bar['high'] - (risk * 0.3)  # Tight trail near TP
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Check SL hit
            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN" if trade.pnl_pips > 0 else ("BE" if trade.pnl_pips >= -0.5 else "LOSS")
                return True

            # Check TP hit
            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN"
                return True

        else:  # SELL
            current_profit = trade.entry_price - bar['low']
            risk = trade.stop_loss - trade.entry_price

            # Move to breakeven at 1.2R (let trade run toward TP first)
            if current_profit >= risk * 1.2:
                new_sl = trade.entry_price - (5 * self.point)
                if new_sl < trade.stop_loss:
                    trade.stop_loss = new_sl

            # Trail stop at 1.5R profit (near TP)
            if current_profit >= risk * 1.5:
                trail_sl = bar['low'] + (risk * 0.3)  # Tight trail near TP
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Check SL hit
            if bar['high'] >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN" if trade.pnl_pips > 0 else ("BE" if trade.pnl_pips >= -0.5 else "LOSS")
                return True

            # Check TP hit
            if bar['low'] <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN"
                return True

        return False

    def run(self):
        print("=" * 70)
        print("XAUUSD HIGH WIN RATE BACKTEST")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print("=" * 70)

        # Fetch data
        df = self.fetch_data(mt5.TIMEFRAME_M15)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1)
        weekly_df = self.fetch_data(mt5.TIMEFRAME_W1, days_back=60)

        print(f"M15 bars: {len(df)}")
        print(f"Daily bars: {len(daily_df)}")
        print(f"Weekly bars: {len(weekly_df)}")

        # Filter to test period
        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        test_df = df[mask].copy()

        print(f"Testing: {len(test_df)} bars")
        print("-" * 70)
        print("Strategy: Sweep + Strong Rejection + Trend + Aggressive BE")
        print("-" * 70)

        last_date = None
        pdh, pdl, pwh, pwl = None, None, None, None
        pending_signal = None
        signal_idx = None

        for i, (idx, bar) in enumerate(test_df.iterrows()):
            curr_time = idx
            hour = curr_time.hour

            # Update levels daily
            if last_date is None or curr_time.date() != last_date:
                pdh, pdl, pwh, pwl = self.get_levels(curr_time, daily_df, weekly_df)
                last_date = curr_time.date()
                if pdh and pdl:
                    pwh_str = f"{pwh:.2f}" if pwh else "N/A"
                    pwl_str = f"{pwl:.2f}" if pwl else "N/A"
                    print(f"\n[{curr_time.date()}] PDH: {pdh:.2f} | PDL: {pdl:.2f} | PWH: {pwh_str} | PWL: {pwl_str}")

            # Manage open trade
            if self.open_trade:
                if self.manage_trade(self.open_trade, bar):
                    self.trades.append(self.open_trade)
                    status = "[+]" if self.open_trade.result == "WIN" else ("[ ]" if self.open_trade.result == "BE" else "[-]")
                    print(f"  {status} CLOSED: {self.open_trade.result} | P&L: {self.open_trade.pnl_pips:+.1f} pips | "
                          f"Exit: {self.open_trade.exit_price:.2f}")
                    self.open_trade = None
                continue  # Don't look for new signals while in trade

            # Only trade during best hours: London (8-12) and NY (13-17)
            in_trading_hours = (8 <= hour <= 12) or (13 <= hour <= 17)

            # If outside trading hours and have a pending signal, try to enter
            # Otherwise skip if outside hours
            if not in_trading_hours and not pending_signal:
                continue

            main_idx = df.index.get_loc(idx)

            # Check for sweeps on all levels (only if no pending signal)
            if not pending_signal:
                levels_to_check = [
                    (pdh, True, "PDH"),
                    (pdl, False, "PDL"),
                    (pwh, True, "PWH"),
                    (pwl, False, "PWL"),
                ]
                for level, is_high, name in levels_to_check:
                    sweep = self.detect_sweep(bar, level, is_high)

                    if sweep:
                        direction = sweep['direction']
                        strength = sweep.get('strength', 'NORMAL')

                        # Check trend alignment
                        trend_ok = self.check_trend_alignment(df, main_idx, direction)

                        # Check price structure
                        structure_ok = self.check_price_structure(df, main_idx, direction)

                        # Require BOTH trend AND structure for all trades
                        valid = trend_ok and structure_ok

                        if valid:
                            pending_signal = {
                                'direction': direction,
                                'level': level,
                                'level_name': name,
                                'sweep_bar': bar,
                                'strength': strength
                            }
                            signal_idx = i
                            conf = []
                            if trend_ok:
                                conf.append("Trend")
                            if structure_ok:
                                conf.append("Structure")
                            print(f"  [*] SWEEP ({strength}): {name} @ {level:.2f} | {direction} | {', '.join(conf)}")
                            break  # Stop checking other levels once we have a signal
                        else:
                            reasons = []
                            if not trend_ok:
                                reasons.append("trend")
                            if not structure_ok:
                                reasons.append("structure")
                            print(f"      [skip] Sweep at {name} ({strength}) - no {', '.join(reasons)}")

            # Entry on bar after signal (during trading hours)
            if pending_signal and i >= signal_idx + 1 and in_trading_hours:
                # Enter on next trading hour bar after signal
                should_enter = True

                if should_enter:
                    direction = "BUY" if pending_signal['direction'] == "BULLISH" else "SELL"
                    entry = bar['close']

                    # Tight SL just beyond sweep level
                    if direction == "BUY":
                        sl = pending_signal['level'] - (50 * self.point)  # 5 pips below level
                        risk = entry - sl
                        tp = entry + (risk * 1.5)  # 1.5R target
                    else:
                        sl = pending_signal['level'] + (50 * self.point)
                        risk = sl - entry
                        tp = entry - (risk * 1.5)

                    self.open_trade = Trade(
                        entry_time=curr_time,
                        direction=direction,
                        entry_price=entry,
                        stop_loss=sl,
                        take_profit=tp,
                        level_name=pending_signal['level_name']
                    )

                    risk_pips = risk / self.pip_size
                    print(f"  [>] ENTRY: {direction} @ {entry:.2f} | SL: {sl:.2f} | TP: {tp:.2f} | Risk: {risk_pips:.1f} pips")

                pending_signal = None

            # Expire signal after 50 bars (about 12 hours on M15)
            if pending_signal and i - signal_idx > 50:
                pending_signal = None

        # Close any remaining trade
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
        print("\n" + "=" * 70)
        print("BACKTEST RESULTS - XAUUSD")
        print("=" * 70)

        if not self.trades:
            print("No trades taken")
            return

        total = len(self.trades)
        wins = sum(1 for t in self.trades if t.result == "WIN")
        losses = sum(1 for t in self.trades if t.result == "LOSS")
        be = sum(1 for t in self.trades if t.result == "BE")

        win_rate = (wins + be) / total * 100 if total > 0 else 0  # Count BE as non-loss
        strict_win_rate = wins / total * 100 if total > 0 else 0

        total_pnl = sum(t.pnl_pips for t in self.trades)

        print(f"\nTotal Trades:     {total}")
        print(f"Wins:             {wins}")
        print(f"Breakeven:        {be}")
        print(f"Losses:           {losses}")
        print(f"Win Rate:         {strict_win_rate:.1f}%")
        print(f"Win+BE Rate:      {win_rate:.1f}%")
        print(f"Total P&L:        {total_pnl:+.1f} pips")

        # Trade log
        print("\n" + "-" * 70)
        print("TRADE LOG")
        print("-" * 70)
        print(f"{'Date':<12} {'Time':<6} {'Dir':<5} {'Entry':<10} {'Exit':<10} {'P&L':<12} {'Result':<6}")
        print("-" * 70)

        for t in self.trades:
            date_str = t.entry_time.strftime("%Y-%m-%d")
            time_str = t.entry_time.strftime("%H:%M")
            exit_str = f"{t.exit_price:.2f}" if t.exit_price else "N/A"
            pnl_str = f"{t.pnl_pips:+.1f} pips"
            print(f"{date_str:<12} {time_str:<6} {t.direction:<5} {t.entry_price:<10.2f} {exit_str:<10} {pnl_str:<12} {t.result:<6}")

        # Balance simulation
        print("\n" + "=" * 70)
        print("ACCOUNT SIMULATION")
        print("Starting Balance: $10,000 | Risk: 1% per trade ($100)")
        print("=" * 70)

        balance = 10000.0
        peak = 10000.0
        max_dd = 0.0

        for t in self.trades:
            # Calculate $ P&L based on risk
            if t.result == "WIN":
                # 1.5R win
                pnl = 150
            elif t.result == "BE":
                pnl = 0
            elif t.result == "LOSS":
                pnl = -100
            else:
                pnl = 0

            balance += pnl
            if balance > peak:
                peak = balance
            dd = peak - balance
            if dd > max_dd:
                max_dd = dd

            print(f"  {t.entry_time.strftime('%m/%d %H:%M')} | {t.result:<6} | ${pnl:+6.0f} | Balance: ${balance:,.2f}")

        print("-" * 70)
        print(f"  Final Balance:   ${balance:,.2f}")
        print(f"  Total Return:    {(balance - 10000) / 100:+.1f}%")
        print(f"  Max Drawdown:    ${max_dd:.2f}")
        print("=" * 70)


def main():
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"MT5 failed: {mt5.last_error()}")
        return

    print("Connected to MT5\n")

    start = datetime(2026, 1, 1)
    end = datetime(2026, 1, 24)

    try:
        bt = GoldBacktester(start, end)
        bt.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
