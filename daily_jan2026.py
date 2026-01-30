"""
Daily P&L Report - January 2026 Forward Test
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
    pnl_dollars: float = 0.0
    result: str = "OPEN"
    level_name: str = ""


class DailyBacktester:
    def __init__(self, start_date: datetime, end_date: datetime):
        self.symbol = "XAUUSD.s"
        self.start_date = start_date
        self.end_date = end_date
        self.trades: List[Trade] = []
        self.open_trade: Optional[Trade] = None

        self.symbol_info = mt5.symbol_info(self.symbol)
        self.point = self.symbol_info.point
        self.pip_size = 0.1

    def fetch_data(self, tf, days_back=60):
        buffer_start = self.start_date - timedelta(days=days_back)
        rates = mt5.copy_rates_range(self.symbol, tf, buffer_start, self.end_date)
        if rates is None or len(rates) == 0:
            rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, 99999)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_htf_trend(self, current_date, daily_df):
        mask = daily_df.index < current_date
        if not mask.any() or mask.sum() < 5:
            return "NEUTRAL"
        recent = daily_df[mask].tail(5)
        ma_5 = recent['close'].mean()
        current_close = recent['close'].iloc[-1]
        if current_close > ma_5:
            return "UPTREND"
        if current_close < ma_5:
            return "DOWNTREND"
        return "NEUTRAL"

    def get_asian_session_range(self, current_date, df_m15):
        day_start = current_date.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = current_date.replace(hour=8, minute=0, second=0, microsecond=0)
        mask = (df_m15.index >= day_start) & (df_m15.index < asian_end)
        if not mask.any():
            return None, None
        asian_bars = df_m15[mask]
        if len(asian_bars) < 4:
            return None, None
        return asian_bars['high'].max(), asian_bars['low'].min()

    def get_levels(self, current_date, daily_df, weekly_df, df_m15):
        pdh, pdl, pwh, pwl = None, None, None, None
        pd2h, pd2l = None, None
        ash, asl = None, None

        mask = daily_df.index.date < current_date.date()
        if mask.any():
            prev = daily_df[mask].iloc[-1]
            pdh, pdl = prev['high'], prev['low']
            if mask.sum() >= 2:
                prev_2 = daily_df[mask].tail(2)
                pd2h = prev_2['high'].max()
                pd2l = prev_2['low'].min()

        current_week_start = current_date - timedelta(days=current_date.weekday())
        mask = weekly_df.index < current_week_start
        if mask.any():
            prev_week = weekly_df[mask].iloc[-1]
            pwh, pwl = prev_week['high'], prev_week['low']

        ash, asl = self.get_asian_session_range(current_date, df_m15)
        return pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl

    def detect_sweep(self, bar, level, is_high):
        if level is None:
            return None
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
        if trade.direction == "BUY":
            current_profit = bar['high'] - trade.entry_price
            risk = trade.entry_price - trade.stop_loss

            if current_profit >= risk * 1.5:
                new_sl = trade.entry_price + (5 * self.point)
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl

            if current_profit >= risk * 3.0:
                trail_sl = trade.entry_price + (risk * 1.5)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            if current_profit >= risk * 5.0:
                trail_sl = bar['high'] - (risk * 2.0)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                risk_pips = 25
                r_multiple = trade.pnl_pips / risk_pips if risk_pips > 0 else 0
                if trade.pnl_pips > 5:
                    trade.pnl_dollars = r_multiple * 100
                    trade.result = "WIN"
                elif trade.pnl_pips >= -1:
                    trade.pnl_dollars = 0
                    trade.result = "BE"
                else:
                    trade.pnl_dollars = -100
                    trade.result = "LOSS"
                return True

            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                risk_pips = 25
                r_multiple = trade.pnl_pips / risk_pips
                trade.pnl_dollars = r_multiple * 100
                trade.result = "WIN"
                return True

        else:  # SELL
            current_profit = trade.entry_price - bar['low']
            risk = trade.stop_loss - trade.entry_price

            if current_profit >= risk * 1.5:
                new_sl = trade.entry_price - (5 * self.point)
                if new_sl < trade.stop_loss:
                    trade.stop_loss = new_sl

            if current_profit >= risk * 3.0:
                trail_sl = trade.entry_price - (risk * 1.5)
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            if current_profit >= risk * 5.0:
                trail_sl = bar['low'] + (risk * 2.0)
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            if bar['high'] >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                risk_pips = 25
                r_multiple = trade.pnl_pips / risk_pips if risk_pips > 0 else 0
                if trade.pnl_pips > 5:
                    trade.pnl_dollars = r_multiple * 100
                    trade.result = "WIN"
                elif trade.pnl_pips >= -1:
                    trade.pnl_dollars = 0
                    trade.result = "BE"
                else:
                    trade.pnl_dollars = -100
                    trade.result = "LOSS"
                return True

            if bar['low'] <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                risk_pips = 25
                r_multiple = trade.pnl_pips / risk_pips
                trade.pnl_dollars = r_multiple * 100
                trade.result = "WIN"
                return True

        return False

    def run(self):
        df = self.fetch_data(mt5.TIMEFRAME_M15)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1)
        weekly_df = self.fetch_data(mt5.TIMEFRAME_W1, days_back=90)

        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        test_df = df[mask].copy()

        last_date = None
        levels = [None] * 8
        htf_trend = "NEUTRAL"
        pending_signal = None
        signal_idx = None
        used_levels = set()
        daily_trade_count = 0
        max_trades_per_day = 2

        for i, (idx, bar) in enumerate(test_df.iterrows()):
            curr_time = idx
            hour = curr_time.hour

            if last_date is None or curr_time.date() != last_date:
                pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl = self.get_levels(curr_time, daily_df, weekly_df, df)
                levels = [pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl]
                htf_trend = self.get_htf_trend(curr_time, daily_df)
                last_date = curr_time.date()
                used_levels = set()
                daily_trade_count = 0

            if hour >= 8 and (levels[6] is None or levels[7] is None):
                ash, asl = self.get_asian_session_range(curr_time, df)
                if ash and asl:
                    levels[6], levels[7] = ash, asl

            if self.open_trade:
                if self.manage_trade(self.open_trade, bar):
                    self.trades.append(self.open_trade)
                    self.open_trade = None
                continue

            if daily_trade_count >= max_trades_per_day:
                continue

            in_trading_hours = (7 <= hour <= 12) or (13 <= hour <= 19)
            if not in_trading_hours and not pending_signal:
                continue

            pdh, pdl, pwh, pwl, pd2h, pd2l, ash, asl = levels

            if not pending_signal and in_trading_hours:
                if htf_trend in ["UPTREND", "NEUTRAL"]:
                    low_levels = [(pdl, "PDL"), (pwl, "PWL"), (pd2l, "2DL"), (asl, "ASL")]
                    for level, name in low_levels:
                        if level is None or level in used_levels:
                            continue
                        sweep = self.detect_sweep(bar, level, is_high=False)
                        if sweep:
                            pending_signal = {'direction': 'BUY', 'level': level, 'level_name': name}
                            signal_idx = i
                            break

                if pending_signal is None and htf_trend in ["DOWNTREND", "NEUTRAL"]:
                    high_levels = [(pdh, "PDH"), (pwh, "PWH"), (pd2h, "2DH"), (ash, "ASH")]
                    for level, name in high_levels:
                        if level is None or level in used_levels:
                            continue
                        sweep = self.detect_sweep(bar, level, is_high=True)
                        if sweep:
                            pending_signal = {'direction': 'SELL', 'level': level, 'level_name': name}
                            signal_idx = i
                            break

            if pending_signal and i >= signal_idx + 1 and in_trading_hours:
                direction = pending_signal['direction']
                entry = bar['close']
                level = pending_signal['level']

                if direction == "BUY":
                    sl = level - (25 * self.point)
                    risk = entry - sl
                    tp = entry + (risk * 20)
                else:
                    sl = level + (25 * self.point)
                    risk = sl - entry
                    tp = entry - (risk * 20)

                self.open_trade = Trade(
                    entry_time=curr_time,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit=tp,
                    level_name=pending_signal['level_name']
                )

                used_levels.add(level)
                daily_trade_count += 1
                pending_signal = None

            if pending_signal and i - signal_idx > 15:
                pending_signal = None

        if self.open_trade:
            last_bar = test_df.iloc[-1]
            self.open_trade.exit_price = last_bar['close']
            self.open_trade.exit_time = test_df.index[-1]
            self.open_trade.result = "OPEN"
            self.open_trade.pnl_dollars = 0
            self.open_trade.pnl_pips = 0
            self.trades.append(self.open_trade)

    def print_daily_report(self):
        print("=" * 100)
        print(f"BACKTEST REPORT - {self.start_date.strftime('%B %Y').upper()}")
        print("=" * 100)
        print(f"Symbol: {self.symbol} | Timeframe: M15 | Strategy: Wide Trailing")
        print(f"Period: {self.start_date.date()} to {self.end_date.date()}")
        print("=" * 100)

        if not self.trades:
            print("No trades")
            return

        # Get daily gold prices
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1)

        # Group trades by day
        daily_data = {}
        for t in self.trades:
            day_key = t.entry_time.strftime("%Y-%m-%d")
            if day_key not in daily_data:
                daily_data[day_key] = []
            daily_data[day_key].append(t)

        # Print header
        print(f"\n{'Date':<12} {'Day':<5} {'Gold Price':<12} {'Trades':<8} {'W/L/BE':<10} {'P&L':<12} {'Balance':<12} {'Notes'}")
        print("-" * 100)

        balance = 10000.0

        # Generate all days in January
        current = self.start_date
        while current <= self.end_date:
            day_str = current.strftime("%Y-%m-%d")
            day_name = current.strftime("%a")

            # Skip weekends
            if current.weekday() >= 5:
                current += timedelta(days=1)
                continue

            # Get gold price for the day
            mask = daily_df.index.date == current.date()
            if mask.any():
                gold_close = daily_df[mask].iloc[-1]['close']
            else:
                gold_close = 0

            if day_str in daily_data:
                trades = daily_data[day_str]
                num_trades = len(trades)
                wins = sum(1 for t in trades if t.result == "WIN")
                losses = sum(1 for t in trades if t.result == "LOSS")
                be = sum(1 for t in trades if t.result == "BE")
                day_pnl = sum(t.pnl_dollars for t in trades)
                balance += day_pnl

                # Notes about trades
                notes = []
                for t in trades:
                    if t.result == "WIN" and t.pnl_dollars >= 500:
                        notes.append(f"BIG WIN +${t.pnl_dollars:.0f}")
                    elif t.result == "WIN":
                        notes.append(f"{t.direction} {t.level_name}")

                notes_str = ", ".join(notes) if notes else ""

                print(f"{day_str:<12} {day_name:<5} ${gold_close:<11.2f} {num_trades:<8} {wins}W/{losses}L/{be}BE   ${day_pnl:>+8,.0f}   ${balance:>10,.2f}   {notes_str}")
            else:
                print(f"{day_str:<12} {day_name:<5} ${gold_close:<11.2f} {'0':<8} {'-':<10} ${'0':>8}   ${balance:>10,.2f}   No signals")

            current += timedelta(days=1)

        # Summary
        print("-" * 100)

        total_trades = len(self.trades)
        total_wins = sum(1 for t in self.trades if t.result == "WIN")
        total_losses = sum(1 for t in self.trades if t.result == "LOSS")
        total_be = sum(1 for t in self.trades if t.result == "BE")
        total_pnl = sum(t.pnl_dollars for t in self.trades)

        print(f"\n{'TOTAL':<12} {'':<5} {'':<12} {total_trades:<8} {total_wins}W/{total_losses}L/{total_be}BE   ${total_pnl:>+8,.0f}   ${balance:>10,.2f}")

        # Detailed trade log
        print("\n" + "=" * 120)
        print(f"DETAILED TRADE LOG - {self.start_date.strftime('%B %Y').upper()}")
        print("=" * 120)

        for i, t in enumerate(self.trades, 1):
            entry_date = t.entry_time.strftime("%Y-%m-%d")
            entry_time = t.entry_time.strftime("%H:%M")
            exit_time = t.exit_time.strftime("%H:%M") if t.exit_time else "OPEN"
            exit_price = t.exit_price if t.exit_price else 0

            # Calculate RR
            if t.direction == "BUY":
                risk_pips = (t.entry_price - t.stop_loss) / self.pip_size
                reward_pips = t.pnl_pips
            else:
                risk_pips = (t.stop_loss - t.entry_price) / self.pip_size
                reward_pips = t.pnl_pips

            rr = reward_pips / risk_pips if risk_pips > 0 else 0

            # Calculate lot size for $100 risk (1% of $10k)
            # For gold: 1 lot = 100 oz, pip value ~$10/pip for 1 lot
            # Risk = SL pips * pip value * lots
            # $100 = risk_pips * 10 * lots
            # lots = $100 / (risk_pips * 10)
            lot_size = 100 / (abs(risk_pips) * 10) if risk_pips != 0 else 0

            print(f"\n  Trade #{i}")
            print(f"  {'-'*50}")
            print(f"  Date:        {entry_date} ({t.entry_time.strftime('%A')})")
            print(f"  Direction:   {t.direction}")
            print(f"  Level:       {t.level_name}")
            print(f"  Entry Time:  {entry_time}")
            print(f"  Entry Price: ${t.entry_price:.2f}")
            print(f"  Stop Loss:   ${t.stop_loss:.2f} ({abs(risk_pips):.1f} pips)")
            print(f"  Take Profit: ${t.take_profit:.2f}")
            print(f"  Lot Size:    {lot_size:.2f} lots (for $100 risk)")
            print(f"  Exit Time:   {exit_time}")
            print(f"  Exit Price:  ${exit_price:.2f}")
            print(f"  P&L Pips:    {t.pnl_pips:+.1f} pips")
            print(f"  R:R Achieved:{rr:+.1f}R")
            print(f"  P&L:         ${t.pnl_dollars:+,.0f}")
            print(f"  Result:      {t.result}")

        # Summary stats
        print("\n" + "=" * 100)
        print(f"{self.start_date.strftime('%B %Y').upper()} SUMMARY")
        print("=" * 100)

        trading_days = len([d for d in daily_data.keys()])
        win_rate = (total_wins / total_trades * 100) if total_trades > 0 else 0

        print(f"""
  Trading Days:       {trading_days}
  Total Trades:       {total_trades}
  Wins:               {total_wins}
  Losses:             {total_losses}
  Breakeven:          {total_be}
  Win Rate:           {win_rate:.1f}%

  Starting Balance:   $10,000.00
  Ending Balance:     ${balance:,.2f}
  Total Profit:       ${total_pnl:+,.2f}
  Return:             {(total_pnl/10000)*100:+.1f}%

  Best Trade:         ${max(t.pnl_dollars for t in self.trades):+,.0f}
  Worst Trade:        ${min(t.pnl_dollars for t in self.trades):+,.0f}
  Avg Win:            ${sum(t.pnl_dollars for t in self.trades if t.result=='WIN')/total_wins:,.0f}
""")
        print("=" * 100)


def main():
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"MT5 failed: {mt5.last_error()}")
        return

    print("Connected to MT5\n")

    # January 2025 - BACKTEST
    start = datetime(2025, 1, 1)
    end = datetime(2025, 1, 31)

    try:
        bt = DailyBacktester(start, end)
        bt.run()
        bt.print_daily_report()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
