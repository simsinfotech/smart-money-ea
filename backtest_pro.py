"""
SmartMoney Pro Backtest - Trade WITH The Trend
Only take signals that align with higher timeframe direction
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
    htf_trend: str = ""


class ProBacktester:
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
        self.pip_size = 0.1  # Gold

    def fetch_data(self, tf, days_back=60):
        buffer_start = self.start_date - timedelta(days=days_back)
        rates = mt5.copy_rates_range(self.symbol, tf, buffer_start, self.end_date)
        if rates is None:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_htf_trend(self, current_date: datetime, daily_df: pd.DataFrame) -> str:
        """
        Determine Higher Timeframe trend using Daily chart.
        Relaxed: Just use price vs 10-day MA for faster trend detection.
        """
        mask = daily_df.index < current_date
        if not mask.any() or mask.sum() < 10:
            return "NEUTRAL"

        recent = daily_df[mask].tail(10)

        # Simple: Price vs 10 MA
        ma_10 = recent['close'].mean()
        current_close = recent['close'].iloc[-1]

        # Also check momentum (last 3 days direction)
        last_3_closes = recent['close'].tail(3).tolist()
        momentum_up = last_3_closes[-1] > last_3_closes[0]
        momentum_down = last_3_closes[-1] < last_3_closes[0]

        # Uptrend: price above MA OR positive momentum
        if current_close > ma_10 or momentum_up:
            return "UPTREND"

        # Downtrend: price below MA OR negative momentum
        if current_close < ma_10 or momentum_down:
            return "DOWNTREND"

        return "NEUTRAL"

    def get_levels(self, current_date, daily_df, weekly_df):
        """Get multiple levels for more opportunities."""
        pdh, pdl, pwh, pwl = None, None, None, None
        pd2h, pd2l = None, None  # Previous 2-day high/low

        mask = daily_df.index.date < current_date.date()
        if mask.any():
            prev = daily_df[mask].iloc[-1]
            pdh, pdl = prev['high'], prev['low']

            # Get prev 2 days combined high/low
            if mask.sum() >= 2:
                prev_2 = daily_df[mask].tail(2)
                pd2h = prev_2['high'].max()
                pd2l = prev_2['low'].min()

        current_week_start = current_date - timedelta(days=current_date.weekday())
        mask = weekly_df.index < current_week_start
        if mask.any():
            prev_week = weekly_df[mask].iloc[-1]
            pwh, pwl = prev_week['high'], prev_week['low']

        return pdh, pdl, pwh, pwl, pd2h, pd2l

    def detect_sweep(self, bar, level, is_high):
        """Detect sweep - relaxed for more signals."""
        if level is None:
            return None

        min_penetration = 5 * self.point  # Reduced from 10

        if is_high:
            # Bearish sweep - wick above, close below
            if bar['high'] > level and bar['close'] < level:
                penetration = bar['high'] - level
                if penetration < min_penetration:
                    return None
                # Relaxed: Just need close below level (rejection)
                return {'direction': 'BEARISH', 'level': level}

        else:
            # Bullish sweep - wick below, close above
            if bar['low'] < level and bar['close'] > level:
                penetration = level - bar['low']
                if penetration < min_penetration:
                    return None
                # Relaxed: Just need close above level (rejection)
                return {'direction': 'BULLISH', 'level': level}

        return None

    def manage_trade(self, trade, bar):
        """Professional trade management with proper BE and trailing."""
        if trade.direction == "BUY":
            current_profit = bar['high'] - trade.entry_price
            risk = trade.entry_price - trade.stop_loss

            # Move to breakeven at 1.0R
            if current_profit >= risk * 1.0:
                new_sl = trade.entry_price + (10 * self.point)
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl

            # Trail at 1.5R
            if current_profit >= risk * 1.5:
                trail_sl = bar['high'] - (risk * 0.5)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Check SL
            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN" if trade.pnl_pips > 5 else ("BE" if trade.pnl_pips >= -1 else "LOSS")
                return True

            # Check TP
            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN"
                return True

        else:  # SELL
            current_profit = trade.entry_price - bar['low']
            risk = trade.stop_loss - trade.entry_price

            # Move to breakeven at 1.0R
            if current_profit >= risk * 1.0:
                new_sl = trade.entry_price - (10 * self.point)
                if new_sl < trade.stop_loss:
                    trade.stop_loss = new_sl

            # Trail at 1.5R
            if current_profit >= risk * 1.5:
                trail_sl = bar['low'] + (risk * 0.5)
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Check SL
            if bar['high'] >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN" if trade.pnl_pips > 5 else ("BE" if trade.pnl_pips >= -1 else "LOSS")
                return True

            # Check TP
            if bar['low'] <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN"
                return True

        return False

    def run(self):
        print("=" * 70)
        print("SMARTMONEY PRO BACKTEST - TRADE WITH THE TREND")
        print(f"Symbol: {self.symbol}")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print("=" * 70)
        print("\nRULE: Only BUY in uptrend (sweep lows), Only SELL in downtrend (sweep highs)")
        print("-" * 70)

        # Fetch data
        df = self.fetch_data(mt5.TIMEFRAME_M15)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1)
        weekly_df = self.fetch_data(mt5.TIMEFRAME_W1, days_back=90)

        print(f"M15 bars: {len(df)} | Daily bars: {len(daily_df)} | Weekly bars: {len(weekly_df)}")

        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        test_df = df[mask].copy()

        print(f"Testing: {len(test_df)} bars\n")

        last_date = None
        pdh, pdl, pwh, pwl, pd2h, pd2l = None, None, None, None, None, None
        htf_trend = "NEUTRAL"
        pending_signal = None
        signal_idx = None
        used_levels = set()  # Track levels already traded today

        for i, (idx, bar) in enumerate(test_df.iterrows()):
            curr_time = idx
            hour = curr_time.hour

            # Update levels and trend daily
            if last_date is None or curr_time.date() != last_date:
                pdh, pdl, pwh, pwl, pd2h, pd2l = self.get_levels(curr_time, daily_df, weekly_df)
                htf_trend = self.get_htf_trend(curr_time, daily_df)
                last_date = curr_time.date()
                used_levels = set()  # Reset daily - each level can be traded once per day

                if pdh and pdl:
                    pd2h_str = f"{pd2h:.2f}" if pd2h else "N/A"
                    print(f"\n[{curr_time.date()}] HTF: {htf_trend} | PDH: {pdh:.2f} | PDL: {pdl:.2f} | 2DH: {pd2h_str}")

            # Manage open trade
            if self.open_trade:
                if self.manage_trade(self.open_trade, bar):
                    self.trades.append(self.open_trade)
                    icon = "[+]" if self.open_trade.result == "WIN" else ("[ ]" if self.open_trade.result == "BE" else "[-]")
                    print(f"  {icon} CLOSED: {self.open_trade.result} | P&L: {self.open_trade.pnl_pips:+.1f} pips")
                    self.open_trade = None
                continue

            # Extended trading hours: London (7-12) and NY (13-18)
            in_trading_hours = (7 <= hour <= 12) or (13 <= hour <= 18)
            if not in_trading_hours and not pending_signal:
                continue

            main_idx = df.index.get_loc(idx)

            # Check for sweeps aligned with HTF trend
            if not pending_signal and in_trading_hours:
                # UPTREND: Only look for sweeps of LOWS (buy signals)
                if htf_trend == "UPTREND":
                    low_levels = [(pdl, "PDL"), (pwl, "PWL"), (pd2l, "2DL")]
                    for level, name in low_levels:
                        if level is None:
                            continue
                        if level in used_levels:  # Skip if already traded this level today
                            continue
                        sweep = self.detect_sweep(bar, level, is_high=False)
                        if sweep:
                            pending_signal = {
                                'direction': 'BUY',
                                'level': level,
                                'level_name': name,
                            }
                            signal_idx = i
                            print(f"  [*] BULLISH SWEEP: {name} @ {level:.2f} | Trend: {htf_trend} | ALIGNED!")
                            break

                # DOWNTREND: Only look for sweeps of HIGHS (sell signals)
                elif htf_trend == "DOWNTREND":
                    high_levels = [(pdh, "PDH"), (pwh, "PWH"), (pd2h, "2DH")]
                    for level, name in high_levels:
                        if level is None:
                            continue
                        if level in used_levels:  # Skip if already traded this level today
                            continue
                        sweep = self.detect_sweep(bar, level, is_high=True)
                        if sweep:
                            pending_signal = {
                                'direction': 'SELL',
                                'level': level,
                                'level_name': name,
                            }
                            signal_idx = i
                            print(f"  [*] BEARISH SWEEP: {name} @ {level:.2f} | Trend: {htf_trend} | ALIGNED!")
                            break

            # Entry on next bar
            if pending_signal and i >= signal_idx + 1 and in_trading_hours:
                direction = pending_signal['direction']
                entry = bar['close']
                level = pending_signal['level']

                if direction == "BUY":
                    sl = level - (30 * self.point)  # SL below sweep level
                    risk = entry - sl
                    tp = entry + (risk * 2)  # 2R target
                else:
                    sl = level + (30 * self.point)  # SL above sweep level
                    risk = sl - entry
                    tp = entry - (risk * 2)  # 2R target

                self.open_trade = Trade(
                    entry_time=curr_time,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit=tp,
                    level_name=pending_signal['level_name'],
                    htf_trend=htf_trend
                )

                risk_pips = risk / self.pip_size
                print(f"  [>] ENTRY: {direction} @ {entry:.2f} | SL: {sl:.2f} | TP: {tp:.2f} | Risk: {risk_pips:.1f} pips")
                used_levels.add(level)  # Mark level as used for today
                pending_signal = None

            # Expire signal
            if pending_signal and i - signal_idx > 20:
                pending_signal = None

        # Close remaining trade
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
        print("BACKTEST RESULTS")
        print("=" * 70)

        if not self.trades:
            print("No trades taken")
            return

        total = len(self.trades)
        wins = sum(1 for t in self.trades if t.result == "WIN")
        losses = sum(1 for t in self.trades if t.result == "LOSS")
        be = sum(1 for t in self.trades if t.result == "BE")

        win_rate = wins / total * 100 if total > 0 else 0
        total_pnl = sum(t.pnl_pips for t in self.trades)

        gross_profit = sum(t.pnl_pips for t in self.trades if t.pnl_pips > 0)
        gross_loss = abs(sum(t.pnl_pips for t in self.trades if t.pnl_pips < 0))
        pf = gross_profit / gross_loss if gross_loss > 0 else 999

        print(f"\nTotal Trades:     {total}")
        print(f"Wins:             {wins}")
        print(f"Breakeven:        {be}")
        print(f"Losses:           {losses}")
        print(f"Win Rate:         {win_rate:.1f}%")
        print(f"Profit Factor:    {pf:.2f}")
        print(f"Total P&L:        {total_pnl:+.1f} pips")

        # Trade log
        print("\n" + "-" * 70)
        print("TRADE LOG")
        print("-" * 70)
        print(f"{'Date':<12} {'Dir':<5} {'Entry':<10} {'Exit':<10} {'P&L':<12} {'Result':<6} {'Trend'}")
        print("-" * 70)

        for t in self.trades:
            date_str = t.entry_time.strftime("%Y-%m-%d")
            exit_str = f"{t.exit_price:.2f}" if t.exit_price else "N/A"
            pnl_str = f"{t.pnl_pips:+.1f} pips"
            print(f"{date_str:<12} {t.direction:<5} {t.entry_price:<10.2f} {exit_str:<10} {pnl_str:<12} {t.result:<6} {t.htf_trend}")

        # Balance simulation
        print("\n" + "=" * 70)
        print("ACCOUNT SIMULATION ($10,000 | 1% risk)")
        print("=" * 70)

        balance = 10000.0
        peak = 10000.0
        max_dd = 0.0

        for t in self.trades:
            if t.result == "WIN":
                pnl = 200  # 2R
            elif t.result == "BE":
                pnl = 0
            else:
                pnl = -100  # 1R loss

            balance += pnl
            if balance > peak:
                peak = balance
            dd = peak - balance
            if dd > max_dd:
                max_dd = dd

            print(f"  {t.entry_time.strftime('%m/%d')} | {t.direction:<4} | {t.result:<6} | ${pnl:+6.0f} | Balance: ${balance:,.2f}")

        print("-" * 70)
        print(f"  Final Balance:   ${balance:,.2f}")
        print(f"  Total Return:    {(balance - 10000) / 100:+.1f}%")
        print(f"  Max Drawdown:    ${max_dd:.2f} ({max_dd/100:.1f}%)")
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
        bt = ProBacktester(start, end)
        bt.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
