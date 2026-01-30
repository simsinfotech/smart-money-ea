"""
SmartMoney SCALED Backtest - More Trades Version
Adds Asian Session levels and session-based entries for more opportunities
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Optional, Tuple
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


class ScaledBacktester:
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

        # For long backtests, fetch all available data
        rates = mt5.copy_rates_range(self.symbol, tf, buffer_start, self.end_date)

        # If range fetch fails, try fetching from position
        if rates is None or len(rates) == 0:
            rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, 99999)

        if rates is None or len(rates) == 0:
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_htf_trend(self, current_date: datetime, daily_df: pd.DataFrame) -> str:
        """Determine HTF trend - relaxed for more opportunities."""
        mask = daily_df.index < current_date
        if not mask.any() or mask.sum() < 5:
            return "NEUTRAL"

        recent = daily_df[mask].tail(5)

        # Use 5-day MA for faster response
        ma_5 = recent['close'].mean()
        current_close = recent['close'].iloc[-1]

        # Relaxed thresholds - just need clear direction
        if current_close > ma_5:
            return "UPTREND"
        if current_close < ma_5:
            return "DOWNTREND"

        return "NEUTRAL"

    def get_asian_session_range(self, current_date: datetime, df_m15: pd.DataFrame) -> Tuple[Optional[float], Optional[float]]:
        """Get Asian session (0:00 - 8:00 UTC) high/low."""
        # Asian session for current day
        day_start = current_date.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = current_date.replace(hour=8, minute=0, second=0, microsecond=0)

        mask = (df_m15.index >= day_start) & (df_m15.index < asian_end)
        if not mask.any():
            return None, None

        asian_bars = df_m15[mask]
        if len(asian_bars) < 4:  # Need at least 4 bars
            return None, None

        return asian_bars['high'].max(), asian_bars['low'].min()

    def get_levels(self, current_date, daily_df, weekly_df, df_m15):
        """Get all trading levels including Asian session."""
        pdh, pdl, pwh, pwl = None, None, None, None
        pd2h, pd2l = None, None
        ash, asl = None, None  # Asian session high/low

        # Previous day levels
        mask = daily_df.index.date < current_date.date()
        if mask.any():
            prev = daily_df[mask].iloc[-1]
            pdh, pdl = prev['high'], prev['low']

            # Previous 2 days combined
            if mask.sum() >= 2:
                prev_2 = daily_df[mask].tail(2)
                pd2h = prev_2['high'].max()
                pd2l = prev_2['low'].min()

        # Previous week levels
        current_week_start = current_date - timedelta(days=current_date.weekday())
        mask = weekly_df.index < current_week_start
        if mask.any():
            prev_week = weekly_df[mask].iloc[-1]
            pwh, pwl = prev_week['high'], prev_week['low']

        # Asian session levels (today)
        ash, asl = self.get_asian_session_range(current_date, df_m15)

        return pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl

    def detect_sweep(self, bar, level, is_high):
        """Relaxed sweep detection for more signals."""
        if level is None:
            return None

        # Very relaxed - just needs to touch and reject
        min_penetration = 3 * self.point

        if is_high:
            if bar['high'] > level and bar['close'] < level:
                penetration = bar['high'] - level
                if penetration < min_penetration:
                    return None
                return {'direction': 'BEARISH', 'level': level}

        else:
            if bar['low'] < level and bar['close'] > level:
                penetration = level - bar['low']
                if penetration < min_penetration:
                    return None
                return {'direction': 'BULLISH', 'level': level}

        return None

    def manage_trade(self, trade, bar):
        """Trade management - wide trailing to catch 5R-10R+ moves."""
        if trade.direction == "BUY":
            current_profit = bar['high'] - trade.entry_price
            risk = trade.entry_price - trade.stop_loss

            # Move to breakeven at 1.5R (give more room)
            if current_profit >= risk * 1.5:
                new_sl = trade.entry_price + (5 * self.point)
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl

            # Trail at 3R - lock in 1.5R profit
            if current_profit >= risk * 3.0:
                trail_sl = trade.entry_price + (risk * 1.5)  # Lock 1.5R
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Trail at 5R+ - trail 2R behind highs (wide)
            if current_profit >= risk * 5.0:
                trail_sl = bar['high'] - (risk * 2.0)  # Trail 2R behind
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Check SL
            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN" if trade.pnl_pips > 5 else ("BE" if trade.pnl_pips >= -1 else "LOSS")
                return True

            # Check TP (20R max)
            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.result = "WIN"
                return True

        else:  # SELL
            current_profit = trade.entry_price - bar['low']
            risk = trade.stop_loss - trade.entry_price

            # Move to breakeven at 1.5R
            if current_profit >= risk * 1.5:
                new_sl = trade.entry_price - (5 * self.point)
                if new_sl < trade.stop_loss:
                    trade.stop_loss = new_sl

            # Trail at 3R - lock in 1.5R profit
            if current_profit >= risk * 3.0:
                trail_sl = trade.entry_price - (risk * 1.5)  # Lock 1.5R
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Trail at 5R+ - trail 2R behind lows
            if current_profit >= risk * 5.0:
                trail_sl = bar['low'] + (risk * 2.0)  # Trail 2R behind
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Check SL
            if bar['high'] >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN" if trade.pnl_pips > 5 else ("BE" if trade.pnl_pips >= -1 else "LOSS")
                return True

            # Check TP (20R max)
            if bar['low'] <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.result = "WIN"
                return True

        return False

    def run(self):
        print("=" * 70)
        print("SMARTMONEY SCALED BACKTEST - MORE TRADES")
        print(f"Symbol: {self.symbol}")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print("=" * 70)
        print("\nLevels: PDH/PDL + PWH/PWL + 2-Day H/L + Asian Session H/L")
        print("Target: ~10-15 trades for scaling analysis")
        print("-" * 70)

        # Fetch data
        df = self.fetch_data(mt5.TIMEFRAME_M15)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1)
        weekly_df = self.fetch_data(mt5.TIMEFRAME_W1, days_back=90)

        print(f"M15 bars: {len(df)} | Daily bars: {len(daily_df)}")

        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        test_df = df[mask].copy()

        print(f"Testing: {len(test_df)} bars\n")

        last_date = None
        levels = [None] * 8  # pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl
        htf_trend = "NEUTRAL"
        pending_signal = None
        signal_idx = None
        used_levels = set()
        daily_trade_count = 0
        max_trades_per_day = 2  # Allow up to 2 trades per day

        for i, (idx, bar) in enumerate(test_df.iterrows()):
            curr_time = idx
            hour = curr_time.hour

            # Update levels daily
            if last_date is None or curr_time.date() != last_date:
                pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl = self.get_levels(curr_time, daily_df, weekly_df, df)
                levels = [pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl]
                htf_trend = self.get_htf_trend(curr_time, daily_df)
                last_date = curr_time.date()
                used_levels = set()
                daily_trade_count = 0

                if pdh and pdl:
                    ash_str = f"{ash:.2f}" if ash else "N/A"
                    asl_str = f"{asl:.2f}" if asl else "N/A"
                    print(f"\n[{curr_time.date()}] Trend: {htf_trend} | PDH: {pdh:.2f} | PDL: {pdl:.2f} | ASH: {ash_str} | ASL: {asl_str}")

            # Update Asian session levels after Asian close (8:00)
            if hour >= 8 and (ash is None or asl is None):
                ash, asl = self.get_asian_session_range(curr_time, df)
                if ash and asl:
                    levels[6], levels[7] = ash, asl

            # Manage open trade
            if self.open_trade:
                if self.manage_trade(self.open_trade, bar):
                    self.trades.append(self.open_trade)
                    icon = "[+]" if self.open_trade.result == "WIN" else ("[ ]" if self.open_trade.result == "BE" else "[-]")
                    print(f"  {icon} CLOSED: {self.open_trade.result} | P&L: {self.open_trade.pnl_pips:+.1f} pips")
                    self.open_trade = None
                continue

            # Check max trades per day
            if daily_trade_count >= max_trades_per_day:
                continue

            # Extended trading hours: London (7-12) and NY (13-19)
            in_trading_hours = (7 <= hour <= 12) or (13 <= hour <= 19)
            if not in_trading_hours and not pending_signal:
                continue

            # Define level sets based on trend
            pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl = levels

            # Check for sweeps
            if not pending_signal and in_trading_hours:
                # UPTREND: Sweep lows -> BUY
                if htf_trend in ["UPTREND", "NEUTRAL"]:
                    low_levels = [
                        (pdl, "PDL"),
                        (pwl, "PWL"),
                        (pd2l, "2DL"),
                        (asl, "ASL")  # Asian session low
                    ]
                    for level, name in low_levels:
                        if level is None or level in used_levels:
                            continue
                        sweep = self.detect_sweep(bar, level, is_high=False)
                        if sweep:
                            pending_signal = {
                                'direction': 'BUY',
                                'level': level,
                                'level_name': name,
                            }
                            signal_idx = i
                            print(f"  [*] BULLISH SWEEP: {name} @ {level:.2f} | Trend: {htf_trend}")
                            break

                # DOWNTREND: Sweep highs -> SELL
                if pending_signal is None and htf_trend in ["DOWNTREND", "NEUTRAL"]:
                    high_levels = [
                        (pdh, "PDH"),
                        (pwh, "PWH"),
                        (pd2h, "2DH"),
                        (ash, "ASH")  # Asian session high
                    ]
                    for level, name in high_levels:
                        if level is None or level in used_levels:
                            continue
                        sweep = self.detect_sweep(bar, level, is_high=True)
                        if sweep:
                            pending_signal = {
                                'direction': 'SELL',
                                'level': level,
                                'level_name': name,
                            }
                            signal_idx = i
                            print(f"  [*] BEARISH SWEEP: {name} @ {level:.2f} | Trend: {htf_trend}")
                            break

            # Entry on next bar
            if pending_signal and i >= signal_idx + 1 and in_trading_hours:
                direction = pending_signal['direction']
                entry = bar['close']
                level = pending_signal['level']

                if direction == "BUY":
                    sl = level - (25 * self.point)  # Tighter SL for more trades
                    risk = entry - sl
                    tp = entry + (risk * 20)  # 20R max target (let it run)
                else:
                    sl = level + (25 * self.point)
                    risk = sl - entry
                    tp = entry - (risk * 20)  # 20R max target (let it run)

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
                used_levels.add(level)
                daily_trade_count += 1
                pending_signal = None

            # Expire signal
            if pending_signal and i - signal_idx > 15:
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
        print("BACKTEST RESULTS - SCALED VERSION")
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

        avg_win = gross_profit / wins if wins > 0 else 0
        avg_loss = gross_loss / losses if losses > 0 else 0

        # Trading days
        trading_days = len(set(t.entry_time.date() for t in self.trades))
        trades_per_day = total / trading_days if trading_days > 0 else 0

        print(f"\nTotal Trades:     {total}")
        print(f"Trading Days:     {trading_days}")
        print(f"Trades/Day:       {trades_per_day:.2f}")
        print(f"Wins:             {wins}")
        print(f"Breakeven:        {be}")
        print(f"Losses:           {losses}")
        print(f"Win Rate:         {win_rate:.1f}%")
        print(f"Profit Factor:    {pf:.2f}")
        print(f"Avg Win:          {avg_win:.1f} pips")
        print(f"Avg Loss:         {avg_loss:.1f} pips")
        print(f"Total P&L:        {total_pnl:+.1f} pips")

        # Trade log
        print("\n" + "-" * 70)
        print("TRADE LOG")
        print("-" * 70)
        print(f"{'Date':<12} {'Dir':<5} {'Level':<5} {'Entry':<10} {'Exit':<10} {'P&L':<12} {'Result'}")
        print("-" * 70)

        for t in self.trades:
            date_str = t.entry_time.strftime("%Y-%m-%d")
            exit_str = f"{t.exit_price:.2f}" if t.exit_price else "N/A"
            pnl_str = f"{t.pnl_pips:+.1f} pips"
            print(f"{date_str:<12} {t.direction:<5} {t.level_name:<5} {t.entry_price:<10.2f} {exit_str:<10} {pnl_str:<12} {t.result}")

        # Balance simulation
        print("\n" + "=" * 70)
        print("ACCOUNT SIMULATION ($10,000 | 1% risk per trade)")
        print("=" * 70)

        balance = 10000.0
        peak = 10000.0
        max_dd = 0.0

        for t in self.trades:
            # Calculate actual R multiple based on pips
            risk_pips = 25  # Our fixed SL is 25 points = 2.5 pips for gold
            r_multiple = t.pnl_pips / risk_pips if risk_pips > 0 else 0

            if t.result == "WIN":
                pnl = r_multiple * 100  # Each R = $100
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

            print(f"  {t.entry_time.strftime('%m/%d')} | {t.direction:<4} | {t.level_name:<4} | {t.result:<6} | ${pnl:+6.0f} | Balance: ${balance:,.2f}")

        print("-" * 70)
        print(f"  Final Balance:   ${balance:,.2f}")
        print(f"  Total Return:    {(balance - 10000) / 100:+.1f}%")
        print(f"  Max Drawdown:    ${max_dd:.2f} ({max_dd/100:.1f}%)")

        # Scaling analysis
        print("\n" + "=" * 70)
        print("SCALING ANALYSIS")
        print("=" * 70)

        # Expected value per trade
        ev_per_trade = (win_rate/100 * 200) - ((100 - win_rate)/100 * 100)
        monthly_trades = total
        monthly_ev = ev_per_trade * monthly_trades

        print(f"  Expected Value per trade: ${ev_per_trade:.2f}")
        print(f"  Monthly trades:           {monthly_trades}")
        print(f"  Expected Monthly P&L:     ${monthly_ev:.2f}")
        print(f"  Actual Monthly P&L:       ${balance - 10000:.2f}")

        # Projection for 2x, 3x trades
        print(f"\n  IF we doubled trades (same quality):")
        print(f"    Expected Monthly P&L:   ${monthly_ev * 2:.2f}")
        print(f"    Expected Max DD:        ${max_dd * 2:.2f}")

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

    start = datetime(2024, 8, 26)
    end = datetime(2026, 1, 24)

    try:
        bt = ScaledBacktester(start, end)
        bt.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
