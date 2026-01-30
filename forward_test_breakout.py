"""
SMC Breakout EA - Forward Test January 2026
Simulates real-time trading bar by bar
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Optional
import config


@dataclass
class Trade:
    trade_id: int = 0
    entry_time: datetime = None
    exit_time: Optional[datetime] = None
    direction: str = ""
    entry_price: float = 0.0
    stop_loss: float = 0.0
    original_sl: float = 0.0
    take_profit: float = 0.0
    exit_price: Optional[float] = None
    pnl_dollars: float = 0.0
    pnl_pips: float = 0.0
    r_multiple: float = 0.0
    result: str = "OPEN"
    range_high: float = 0.0
    range_low: float = 0.0
    actual_risk_pips: float = 0.0


class BreakoutForwardTest:
    def __init__(self, start_date: datetime, end_date: datetime):
        self.symbol = "XAUUSD.s"
        self.start_date = start_date
        self.end_date = end_date
        self.trades: List[Trade] = []
        self.open_trade: Optional[Trade] = None
        self.trade_counter = 0

        self.symbol_info = mt5.symbol_info(self.symbol)
        self.point = self.symbol_info.point
        self.pip_size = 0.1

        # Parameters
        self.min_range_bars = 8
        self.max_range_bars = 48
        self.min_range_size_pips = 30
        self.max_range_size_pips = 150
        self.breakout_buffer_pips = 3
        self.pullback_zone_pips = 15
        self.sl_buffer_pips = 10
        self.target_rr = 20

        # Account
        self.starting_balance = 10000.0
        self.current_balance = 10000.0
        self.peak_equity = 10000.0
        self.max_drawdown = 0.0

    def fetch_data(self, tf, days_back=400):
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

    def get_htf_trend(self, current_idx, daily_df, current_date):
        mask = daily_df.index < current_date
        if not mask.any() or mask.sum() < 10:
            return "NEUTRAL"
        recent = daily_df[mask].tail(10)
        ma_10 = recent['close'].mean()
        current_close = recent['close'].iloc[-1]
        prev_close = recent['close'].iloc[-2] if len(recent) > 1 else current_close
        if current_close > ma_10 and current_close > prev_close:
            return "UPTREND"
        if current_close < ma_10 and current_close < prev_close:
            return "DOWNTREND"
        return "NEUTRAL"

    def identify_range(self, df, current_idx):
        if current_idx < self.min_range_bars:
            return None

        for lookback in range(self.min_range_bars, min(self.max_range_bars, current_idx)):
            start_idx = current_idx - lookback
            recent = df.iloc[start_idx:current_idx]

            range_high = recent['high'].max()
            range_low = recent['low'].min()
            range_size = (range_high - range_low) / self.pip_size

            if range_size < self.min_range_size_pips or range_size > self.max_range_size_pips:
                continue

            bars_in_range = 0
            for _, bar in recent.iterrows():
                bar_range = bar['high'] - bar['low']
                if bar_range < (range_high - range_low) * 0.5:
                    bar_mid = (bar['high'] + bar['low']) / 2
                    if range_low <= bar_mid <= range_high:
                        bars_in_range += 1

            if bars_in_range >= lookback * 0.6:
                return {'high': range_high, 'low': range_low, 'bars': lookback}

        return None

    def detect_breakout(self, bar, range_zone, htf_trend):
        if range_zone is None:
            return None

        buffer = self.breakout_buffer_pips * self.pip_size

        if htf_trend in ["UPTREND", "NEUTRAL"]:
            if bar['close'] > range_zone['high'] + buffer:
                bar_body = abs(bar['close'] - bar['open'])
                bar_range = bar['high'] - bar['low']
                if bar_body > bar_range * 0.5:
                    return {
                        'direction': 'BUY',
                        'breakout_level': range_zone['high'],
                        'entry_zone_high': range_zone['high'] + (self.pullback_zone_pips * self.pip_size),
                        'entry_zone_low': range_zone['high'] - (self.pullback_zone_pips * 0.5 * self.pip_size)
                    }

        if htf_trend in ["DOWNTREND", "NEUTRAL"]:
            if bar['close'] < range_zone['low'] - buffer:
                bar_body = abs(bar['close'] - bar['open'])
                bar_range = bar['high'] - bar['low']
                if bar_body > bar_range * 0.5:
                    return {
                        'direction': 'SELL',
                        'breakout_level': range_zone['low'],
                        'entry_zone_high': range_zone['low'] + (self.pullback_zone_pips * 0.5 * self.pip_size),
                        'entry_zone_low': range_zone['low'] - (self.pullback_zone_pips * self.pip_size)
                    }

        return None

    def check_pullback(self, bar, signal):
        mid_price = (bar['high'] + bar['low']) / 2
        return signal['entry_zone_low'] <= mid_price <= signal['entry_zone_high']

    def manage_trade(self, trade, bar):
        if trade.direction == "BUY":
            current_profit = bar['high'] - trade.entry_price
            risk = trade.entry_price - trade.original_sl

            if current_profit >= risk * 3.0:
                new_sl = trade.entry_price + (10 * self.point)
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl

            if current_profit >= risk * 5.0:
                trail_sl = trade.entry_price + (risk * 2.0)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            if current_profit >= risk * 10.0:
                trail_sl = trade.entry_price + (risk * 5.0)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            if current_profit >= risk * 15.0:
                trail_sl = bar['high'] - (risk * 3.0)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                trade.r_multiple = trade.pnl_pips / trade.actual_risk_pips if trade.actual_risk_pips > 0 else 0

                if trade.pnl_pips > 5:
                    trade.pnl_dollars = trade.r_multiple * 100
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
                trade.r_multiple = trade.pnl_pips / trade.actual_risk_pips
                trade.pnl_dollars = trade.r_multiple * 100
                trade.result = "WIN"
                return True

        else:  # SELL
            current_profit = trade.entry_price - bar['low']
            risk = trade.original_sl - trade.entry_price

            if current_profit >= risk * 3.0:
                new_sl = trade.entry_price - (10 * self.point)
                if new_sl < trade.stop_loss:
                    trade.stop_loss = new_sl

            if current_profit >= risk * 5.0:
                trail_sl = trade.entry_price - (risk * 2.0)
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            if current_profit >= risk * 10.0:
                trail_sl = trade.entry_price - (risk * 5.0)
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            if current_profit >= risk * 15.0:
                trail_sl = bar['low'] + (risk * 3.0)
                if trail_sl < trade.stop_loss:
                    trade.stop_loss = trail_sl

            if bar['high'] >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                trade.pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                trade.r_multiple = trade.pnl_pips / trade.actual_risk_pips if trade.actual_risk_pips > 0 else 0

                if trade.pnl_pips > 5:
                    trade.pnl_dollars = trade.r_multiple * 100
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
                trade.r_multiple = trade.pnl_pips / trade.actual_risk_pips
                trade.pnl_dollars = trade.r_multiple * 100
                trade.result = "WIN"
                return True

        return False

    def run(self):
        df = self.fetch_data(mt5.TIMEFRAME_M15)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1)

        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        test_df = df[mask].copy()

        last_date = None
        htf_trend = "NEUTRAL"
        pending_signal = None
        signal_idx = None
        daily_trade_count = 0
        current_range = None

        for i, (idx, bar) in enumerate(test_df.iterrows()):
            curr_time = idx
            hour = curr_time.hour

            if last_date is None or curr_time.date() != last_date:
                htf_trend = self.get_htf_trend(i, daily_df, curr_time)
                last_date = curr_time.date()
                daily_trade_count = 0

            # Track equity
            floating_pnl = 0
            if self.open_trade:
                if self.open_trade.direction == "BUY":
                    floating_pnl = ((bar['close'] - self.open_trade.entry_price) / self.pip_size / self.open_trade.actual_risk_pips) * 100
                else:
                    floating_pnl = ((self.open_trade.entry_price - bar['close']) / self.pip_size / self.open_trade.actual_risk_pips) * 100

            current_equity = self.current_balance + floating_pnl
            if current_equity > self.peak_equity:
                self.peak_equity = current_equity
            dd = self.peak_equity - current_equity
            if dd > self.max_drawdown:
                self.max_drawdown = dd

            if self.open_trade:
                if self.manage_trade(self.open_trade, bar):
                    self.current_balance += self.open_trade.pnl_dollars
                    self.trades.append(self.open_trade)
                    self.open_trade = None
                continue

            if daily_trade_count >= 1:
                continue

            if not (7 <= hour <= 20):
                continue

            if pending_signal and current_range:
                if self.check_pullback(bar, pending_signal):
                    direction = pending_signal['direction']
                    entry = bar['close']

                    if direction == "BUY":
                        sl = current_range['low'] - (self.sl_buffer_pips * self.pip_size)
                        risk = entry - sl
                        tp = entry + (risk * self.target_rr)
                        actual_risk_pips = (entry - sl) / self.pip_size
                    else:
                        sl = current_range['high'] + (self.sl_buffer_pips * self.pip_size)
                        risk = sl - entry
                        tp = entry - (risk * self.target_rr)
                        actual_risk_pips = (sl - entry) / self.pip_size

                    actual_risk_pips = max(actual_risk_pips, 25.0)

                    self.trade_counter += 1
                    self.open_trade = Trade(
                        trade_id=self.trade_counter,
                        entry_time=curr_time,
                        direction=direction,
                        entry_price=entry,
                        stop_loss=sl,
                        original_sl=sl,
                        take_profit=tp,
                        range_high=current_range['high'],
                        range_low=current_range['low'],
                        actual_risk_pips=actual_risk_pips
                    )

                    daily_trade_count += 1
                    pending_signal = None
                    current_range = None
                    continue

                if i - signal_idx > 16:
                    pending_signal = None
                    current_range = None

            if not pending_signal:
                full_idx = df.index.get_loc(idx)
                range_zone = self.identify_range(df, full_idx)

                if range_zone:
                    breakout = self.detect_breakout(bar, range_zone, htf_trend)
                    if breakout:
                        pending_signal = breakout
                        current_range = range_zone
                        signal_idx = i

        if self.open_trade:
            last_bar = test_df.iloc[-1]
            self.open_trade.exit_price = last_bar['close']
            self.open_trade.exit_time = test_df.index[-1]
            self.open_trade.result = "OPEN"
            self.open_trade.pnl_dollars = 0
            self.trades.append(self.open_trade)

    def print_report(self):
        print("=" * 100)
        print("SMC BREAKOUT EA - FORWARD TEST REPORT - JAN 2025 TO JAN 2026")
        print("=" * 100)
        print(f"Period: {self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}")
        print(f"Timeframe: M15 (entries) | D1 (trend filter)")
        print(f"Symbol: {self.symbol}")
        print("=" * 100)

        if not self.trades:
            print("\nNo trades executed during forward test period.")
            return

        # Monthly breakdown first
        monthly_data = {}
        for t in self.trades:
            month_key = t.entry_time.strftime("%Y-%m")
            if month_key not in monthly_data:
                monthly_data[month_key] = {'trades': 0, 'wins': 0, 'losses': 0, 'be': 0, 'pnl': 0.0}
            monthly_data[month_key]['trades'] += 1
            monthly_data[month_key]['pnl'] += t.pnl_dollars
            if t.result == "WIN":
                monthly_data[month_key]['wins'] += 1
            elif t.result == "LOSS":
                monthly_data[month_key]['losses'] += 1
            else:
                monthly_data[month_key]['be'] += 1

        print(f"\n{'MONTHLY BREAKDOWN':^100}")
        print("-" * 100)
        print(f"{'Month':<10} {'Trades':<8} {'Wins':<8} {'Losses':<8} {'P&L':<15} {'Balance':<15} {'Return':<10}")
        print("-" * 100)

        balance = self.starting_balance
        for month in sorted(monthly_data.keys()):
            data = monthly_data[month]
            prev_balance = balance
            balance += data['pnl']
            ret = (data['pnl'] / prev_balance) * 100 if prev_balance > 0 else 0
            print(f"{month:<10} {data['trades']:<8} {data['wins']:<8} {data['losses']:<8} ${data['pnl']:>+10,.0f}    ${balance:>12,.2f}   {ret:>+.1f}%")

        print("-" * 100)

        if not self.trades:
            print("\nNo trades executed during forward test period.")
            return

        # Trade by trade
        print(f"\n{'TRADE LOG':^100}")
        print("-" * 100)

        running_balance = self.starting_balance
        for t in self.trades:
            running_balance_before = running_balance
            running_balance += t.pnl_dollars

            print(f"\nTrade #{t.trade_id}")
            print(f"  Entry Date:     {t.entry_time.strftime('%Y-%m-%d %H:%M')}")
            print(f"  Direction:      {t.direction}")
            print(f"  Entry Price:    ${t.entry_price:,.2f}")
            print(f"  Stop Loss:      ${t.original_sl:,.2f}")
            print(f"  Take Profit:    ${t.take_profit:,.2f}")
            print(f"  Range:          ${t.range_low:,.2f} - ${t.range_high:,.2f}")
            print(f"  Risk:           {t.actual_risk_pips:.1f} pips (${100:.0f})")
            if t.exit_time:
                print(f"  Exit Date:      {t.exit_time.strftime('%Y-%m-%d %H:%M')}")
                print(f"  Exit Price:     ${t.exit_price:,.2f}")
                print(f"  P&L Pips:       {t.pnl_pips:+.1f}")
                print(f"  R Multiple:     {t.r_multiple:+.1f}R")
                print(f"  P&L:            ${t.pnl_dollars:+,.0f}")
                print(f"  Result:         {t.result}")
                print(f"  Balance:        ${running_balance_before:,.2f} -> ${running_balance:,.2f}")

        # Summary Table
        print("\n" + "=" * 100)
        print(f"{'TRADE SUMMARY':^100}")
        print("=" * 100)
        print(f"\n{'#':<6} {'Date':<12} {'Type':<6} {'Entry':<12} {'Exit':<12} {'R:R':<10} {'P&L':<12} {'Balance':<12} {'Result':<8}")
        print("-" * 100)

        balance = self.starting_balance
        for t in self.trades:
            balance += t.pnl_dollars
            print(f"{t.trade_id:<6} {t.entry_time.strftime('%Y-%m-%d'):<12} {t.direction:<6} ${t.entry_price:<10,.2f} ${t.exit_price if t.exit_price else 0:<10,.2f} {t.r_multiple:>+6.1f}R   ${t.pnl_dollars:>+10,.0f} ${balance:>10,.2f}   {t.result:<8}")

        # Final Summary
        wins = [t for t in self.trades if t.result == "WIN"]
        losses = [t for t in self.trades if t.result == "LOSS"]
        be = [t for t in self.trades if t.result == "BE"]

        total_pnl = sum(t.pnl_dollars for t in self.trades)
        win_rate = (len(wins) / len(self.trades) * 100) if self.trades else 0

        print("\n" + "=" * 100)
        print(f"{'FORWARD TEST RESULTS':^100}")
        print("=" * 100)

        print(f"""
  PERFORMANCE METRICS
  -------------------
  Total Trades:         {len(self.trades)}
  Winning Trades:       {len(wins)}
  Losing Trades:        {len(losses)}
  Breakeven Trades:     {len(be)}
  Win Rate:             {win_rate:.1f}%

  PROFIT & LOSS
  -------------
  Starting Balance:     ${self.starting_balance:,.2f}
  Ending Balance:       ${self.current_balance:,.2f}
  Net Profit:           ${total_pnl:+,.2f}
  Return:               {(total_pnl/self.starting_balance)*100:+.2f}%

  RISK METRICS
  ------------
  Peak Equity:          ${self.peak_equity:,.2f}
  Max Drawdown:         ${self.max_drawdown:,.2f} ({(self.max_drawdown/self.peak_equity)*100:.2f}%)
  Risk per Trade:       1% (${self.starting_balance * 0.01:,.0f})
""")

        if wins:
            avg_win = sum(t.pnl_dollars for t in wins) / len(wins)
            avg_win_r = sum(t.r_multiple for t in wins) / len(wins)
            print(f"  Average Win:          ${avg_win:+,.2f} ({avg_win_r:+.1f}R)")

        if losses:
            avg_loss = sum(t.pnl_dollars for t in losses) / len(losses)
            avg_loss_r = sum(t.r_multiple for t in losses) / len(losses)
            print(f"  Average Loss:         ${avg_loss:+,.2f} ({avg_loss_r:+.1f}R)")

        if wins and losses:
            profit_factor = abs(sum(t.pnl_dollars for t in wins) / sum(t.pnl_dollars for t in losses))
            print(f"  Profit Factor:        {profit_factor:.2f}")

        print("\n" + "=" * 100)


def main():
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"MT5 failed: {mt5.last_error()}")
        return

    print("Connected to MT5 - PU Prime Demo\n")

    # Forward test Jan 2025 to Jan 2026
    start = datetime(2025, 1, 1)
    end = datetime(2026, 1, 24)

    try:
        ft = BreakoutForwardTest(start, end)
        ft.run()
        ft.print_report()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
