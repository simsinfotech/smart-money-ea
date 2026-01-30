"""
Drawdown Analysis - Floating Drawdown Overall and Per Trade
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
    direction: str = ""
    entry_price: float = 0.0
    stop_loss: float = 0.0
    original_sl: float = 0.0  # Track original SL for MAE calculation
    take_profit: float = 0.0
    exit_price: Optional[float] = None
    pnl_dollars: float = 0.0
    result: str = "OPEN"
    level_name: str = ""
    actual_risk_pips: float = 0.0  # Actual Entry→SL distance in pips
    # Floating drawdown per trade (Maximum Adverse Excursion)
    max_adverse_excursion_pips: float = 0.0  # Worst floating loss in pips
    max_adverse_excursion_dollars: float = 0.0  # Worst floating loss in dollars
    max_favorable_excursion_pips: float = 0.0  # Best floating profit in pips


class DrawdownBacktester:
    def __init__(self, start_date: datetime, end_date: datetime):
        self.symbol = "XAUUSD.s"
        self.start_date = start_date
        self.end_date = end_date
        self.trades: List[Trade] = []
        self.open_trade: Optional[Trade] = None

        self.symbol_info = mt5.symbol_info(self.symbol)
        self.point = self.symbol_info.point
        self.pip_size = 0.1

        # Overall drawdown tracking
        self.equity_curve = []  # List of (time, equity, floating_pnl)
        self.peak_equity = 10000.0
        self.max_drawdown_dollars = 0.0
        self.max_drawdown_percent = 0.0
        self.max_drawdown_time = None
        self.current_balance = 10000.0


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

    def calculate_floating_pnl(self, trade, bar):
        """Calculate current floating P&L for an open trade"""
        if trade.direction == "BUY":
            # Use mid-price for floating calculation
            current_price = (bar['high'] + bar['low']) / 2
            pnl_pips = (current_price - trade.entry_price) / self.pip_size
        else:  # SELL
            current_price = (bar['high'] + bar['low']) / 2
            pnl_pips = (trade.entry_price - current_price) / self.pip_size

        # Convert to dollars ($100 risk = actual entry→SL distance)
        risk_pips = trade.actual_risk_pips if trade.actual_risk_pips > 0 else 25
        r_multiple = pnl_pips / risk_pips
        return r_multiple * 100, pnl_pips

    def update_trade_mae(self, trade, bar):
        """Update Maximum Adverse Excursion for the trade"""
        if trade.direction == "BUY":
            # Worst case for BUY is when price goes to bar low
            worst_pips = (bar['low'] - trade.entry_price) / self.pip_size
            best_pips = (bar['high'] - trade.entry_price) / self.pip_size
        else:  # SELL
            # Worst case for SELL is when price goes to bar high
            worst_pips = (trade.entry_price - bar['high']) / self.pip_size
            best_pips = (trade.entry_price - bar['low']) / self.pip_size

        # Update MAE (worst floating loss - negative value)
        if worst_pips < trade.max_adverse_excursion_pips:
            trade.max_adverse_excursion_pips = worst_pips
            risk_pips = trade.actual_risk_pips if trade.actual_risk_pips > 0 else 25
            r_multiple = worst_pips / risk_pips
            trade.max_adverse_excursion_dollars = r_multiple * 100

        # Update MFE (best floating profit - positive value)
        if best_pips > trade.max_favorable_excursion_pips:
            trade.max_favorable_excursion_pips = best_pips

    def update_overall_drawdown(self, curr_time, floating_pnl):
        """Track overall equity and drawdown"""
        current_equity = self.current_balance + floating_pnl

        # Update peak
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity

        # Calculate drawdown
        drawdown_dollars = self.peak_equity - current_equity
        drawdown_percent = (drawdown_dollars / self.peak_equity) * 100 if self.peak_equity > 0 else 0

        # Track max drawdown
        if drawdown_dollars > self.max_drawdown_dollars:
            self.max_drawdown_dollars = drawdown_dollars
            self.max_drawdown_percent = drawdown_percent
            self.max_drawdown_time = curr_time

        self.equity_curve.append({
            'time': curr_time,
            'balance': self.current_balance,
            'equity': current_equity,
            'floating_pnl': floating_pnl,
            'drawdown_dollars': drawdown_dollars,
            'drawdown_percent': drawdown_percent
        })

    def manage_trade(self, trade, bar):
        # First update MAE for this bar
        self.update_trade_mae(trade, bar)

        if trade.direction == "BUY":
            current_profit = bar['high'] - trade.entry_price
            risk = trade.entry_price - trade.original_sl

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
                pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                risk_pips = trade.actual_risk_pips if trade.actual_risk_pips > 0 else 25
                r_multiple = pnl_pips / risk_pips if risk_pips > 0 else 0
                if pnl_pips > 5:
                    trade.pnl_dollars = r_multiple * 100
                    trade.result = "WIN"
                elif pnl_pips >= -1:
                    trade.pnl_dollars = 0
                    trade.result = "BE"
                else:
                    trade.pnl_dollars = -100
                    trade.result = "LOSS"
                return True

            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                risk_pips = trade.actual_risk_pips if trade.actual_risk_pips > 0 else 25
                r_multiple = pnl_pips / risk_pips
                trade.pnl_dollars = r_multiple * 100
                trade.result = "WIN"
                return True

        else:  # SELL
            current_profit = trade.entry_price - bar['low']
            risk = trade.original_sl - trade.entry_price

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
                pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                risk_pips = trade.actual_risk_pips if trade.actual_risk_pips > 0 else 25
                r_multiple = pnl_pips / risk_pips if risk_pips > 0 else 0
                if pnl_pips > 5:
                    trade.pnl_dollars = r_multiple * 100
                    trade.result = "WIN"
                elif pnl_pips >= -1:
                    trade.pnl_dollars = 0
                    trade.result = "BE"
                else:
                    trade.pnl_dollars = -100
                    trade.result = "LOSS"
                return True

            if bar['low'] <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                risk_pips = trade.actual_risk_pips if trade.actual_risk_pips > 0 else 25
                r_multiple = pnl_pips / risk_pips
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
        max_trades_per_day = 999  # Unlimited trades per day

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

            # Calculate floating P&L and update overall drawdown
            floating_pnl = 0.0
            if self.open_trade:
                floating_pnl, _ = self.calculate_floating_pnl(self.open_trade, bar)
            self.update_overall_drawdown(curr_time, floating_pnl)

            if self.open_trade:
                if self.manage_trade(self.open_trade, bar):
                    self.current_balance += self.open_trade.pnl_dollars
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

                # Skip if entry is too far from level (max 10 pips)
                max_entry_distance = 10 * self.pip_size  # 10 pips = $1.00
                if direction == "BUY":
                    entry_distance = entry - level
                else:
                    entry_distance = level - entry

                if entry_distance > max_entry_distance:
                    pending_signal = None  # Skip this trade
                    continue

                if direction == "BUY":
                    sl = level - (25 * self.point)
                    risk = entry - sl
                    tp = entry + (risk * 20)
                    actual_risk_pips = (entry - sl) / self.pip_size
                else:
                    sl = level + (25 * self.point)
                    risk = sl - entry
                    tp = entry - (risk * 20)
                    actual_risk_pips = (sl - entry) / self.pip_size

                # Minimum risk = 25 pips to prevent tiny risk trades
                actual_risk_pips = max(actual_risk_pips, 25.0)

                self.open_trade = Trade(
                    entry_time=curr_time,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    original_sl=sl,  # Store original SL
                    take_profit=tp,
                    level_name=pending_signal['level_name'],
                    actual_risk_pips=actual_risk_pips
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
            self.trades.append(self.open_trade)

    def print_drawdown_report(self):
        print("=" * 90)
        print("FORWARD TEST - AUG 2025 TO JAN 2026 - TRADE BY TRADE")
        print("=" * 90)

        if not self.trades:
            print("No trades")
            return

        # Overall Drawdown Summary
        print("\n" + "=" * 90)
        print("OVERALL FLOATING DRAWDOWN")
        print("=" * 90)
        print(f"  Starting Balance:      $10,000.00")
        print(f"  Ending Balance:        ${self.current_balance:,.2f}")
        print(f"  Peak Equity:           ${self.peak_equity:,.2f}")
        print(f"  Max Floating Drawdown: ${self.max_drawdown_dollars:,.2f} ({self.max_drawdown_percent:.2f}%)")
        if self.max_drawdown_time:
            print(f"  Max DD Occurred At:    {self.max_drawdown_time}")

        # Per-Trade Drawdown Analysis
        print("\n" + "=" * 90)
        print("PER-TRADE FLOATING DRAWDOWN (Maximum Adverse Excursion)")
        print("=" * 90)
        print(f"\n{'#':<4} {'Date':<12} {'Dir':<5} {'Level':<5} {'Entry':<10} {'MAE Pips':<10} {'MAE $':<10} {'MFE Pips':<10} {'P&L':<10} {'Result':<6}")
        print("-" * 90)

        total_mae_pips = 0
        total_mae_dollars = 0
        worst_mae_pips = 0
        worst_mae_trade = None

        for i, t in enumerate(self.trades, 1):
            entry_date = t.entry_time.strftime("%Y-%m-%d")

            print(f"{i:<4} {entry_date:<12} {t.direction:<5} {t.level_name:<5} ${t.entry_price:<9.2f} "
                  f"{t.max_adverse_excursion_pips:>+8.1f}  ${t.max_adverse_excursion_dollars:>+8.0f}  "
                  f"{t.max_favorable_excursion_pips:>+8.1f}  ${t.pnl_dollars:>+8.0f}  {t.result:<6}")

            total_mae_pips += abs(t.max_adverse_excursion_pips)
            total_mae_dollars += abs(t.max_adverse_excursion_dollars)

            if t.max_adverse_excursion_pips < worst_mae_pips:
                worst_mae_pips = t.max_adverse_excursion_pips
                worst_mae_trade = t

        print("-" * 90)

        # MAE Statistics
        print("\n" + "=" * 90)
        print("DRAWDOWN STATISTICS")
        print("=" * 90)

        avg_mae_pips = total_mae_pips / len(self.trades) if self.trades else 0
        avg_mae_dollars = total_mae_dollars / len(self.trades) if self.trades else 0

        print(f"\n  OVERALL EQUITY DRAWDOWN:")
        print(f"    - Maximum Floating Drawdown: ${self.max_drawdown_dollars:,.2f} ({self.max_drawdown_percent:.2f}%)")
        print(f"    - Peak Equity:               ${self.peak_equity:,.2f}")

        print(f"\n  PER-TRADE MAE (Maximum Adverse Excursion):")
        print(f"    - Average MAE per trade:     {avg_mae_pips:.1f} pips (${avg_mae_dollars:,.0f})")
        print(f"    - Worst MAE (single trade):  {worst_mae_pips:.1f} pips (${worst_mae_pips/25*100:,.0f})")

        if worst_mae_trade:
            print(f"    - Worst MAE Trade:           {worst_mae_trade.entry_time.strftime('%Y-%m-%d')} "
                  f"{worst_mae_trade.direction} @ ${worst_mae_trade.entry_price:.2f}")

        # Win/Loss with MAE analysis
        wins = [t for t in self.trades if t.result == "WIN"]
        losses = [t for t in self.trades if t.result == "LOSS"]

        if wins:
            avg_win_mae = sum(abs(t.max_adverse_excursion_pips) for t in wins) / len(wins)
            print(f"\n  WINNING TRADES MAE:")
            print(f"    - Average MAE on wins:       {avg_win_mae:.1f} pips")
            print(f"    - Count:                     {len(wins)}")

        if losses:
            avg_loss_mae = sum(abs(t.max_adverse_excursion_pips) for t in losses) / len(losses)
            print(f"\n  LOSING TRADES MAE:")
            print(f"    - Average MAE on losses:     {avg_loss_mae:.1f} pips")
            print(f"    - Count:                     {len(losses)}")

        # Risk Analysis
        total_pnl = sum(t.pnl_dollars for t in self.trades)
        total_return = (total_pnl / 10000) * 100

        print(f"\n  RISK-ADJUSTED METRICS:")
        print(f"    - Total Return:              ${total_pnl:,.0f} ({total_return:.1f}%)")
        print(f"    - Max DD / Total Return:     {self.max_drawdown_dollars/total_pnl*100:.1f}%" if total_pnl > 0 else "    - Max DD / Total Return:     N/A")
        print(f"    - Return / Max DD Ratio:     {total_pnl/self.max_drawdown_dollars:.2f}x" if self.max_drawdown_dollars > 0 else "    - Return / Max DD Ratio:     N/A")

        print("\n" + "=" * 90)


def main():
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"MT5 failed: {mt5.last_error()}")
        return

    print("Connected to MT5\n")

    start = datetime(2025, 1, 1)
    end = datetime(2026, 1, 24)

    try:
        bt = DrawdownBacktester(start, end)
        bt.run()
        bt.print_drawdown_report()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
