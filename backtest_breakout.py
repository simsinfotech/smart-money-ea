"""
SMC Breakout EA - Backtest for January 2026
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
    pnl_dollars: float = 0.0
    result: str = "OPEN"
    range_high: float = 0.0
    range_low: float = 0.0
    actual_risk_pips: float = 0.0


@dataclass
class RangeZone:
    high: float
    low: float
    start_idx: int
    bars_count: int


class BreakoutBacktester:
    def __init__(self, start_date: datetime, end_date: datetime):
        self.symbol = "XAUUSD.s"
        self.start_date = start_date
        self.end_date = end_date
        self.trades: List[Trade] = []
        self.open_trade: Optional[Trade] = None

        self.symbol_info = mt5.symbol_info(self.symbol)
        self.point = self.symbol_info.point
        self.pip_size = 0.1

        # Breakout parameters
        self.min_range_bars = 8
        self.max_range_bars = 48
        self.min_range_size_pips = 30
        self.max_range_size_pips = 150
        self.breakout_buffer_pips = 3
        self.pullback_zone_pips = 15
        self.sl_buffer_pips = 10
        self.target_rr = 20

        # Tracking
        self.current_balance = 10000.0
        self.peak_equity = 10000.0
        self.max_drawdown = 0.0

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

    def identify_range(self, df, current_idx) -> Optional[RangeZone]:
        """Identify consolidation range before current bar"""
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

            # Check consolidation quality
            bars_in_range = 0
            for _, bar in recent.iterrows():
                bar_range = bar['high'] - bar['low']
                if bar_range < (range_high - range_low) * 0.5:
                    bar_mid = (bar['high'] + bar['low']) / 2
                    if range_low <= bar_mid <= range_high:
                        bars_in_range += 1

            if bars_in_range >= lookback * 0.6:
                return RangeZone(
                    high=range_high,
                    low=range_low,
                    start_idx=start_idx,
                    bars_count=lookback
                )

        return None

    def detect_breakout(self, bar, range_zone: RangeZone, htf_trend: str) -> Optional[dict]:
        """Detect breakout from range"""
        if range_zone is None:
            return None

        buffer = self.breakout_buffer_pips * self.pip_size

        # Bullish breakout
        if htf_trend in ["UPTREND", "NEUTRAL"]:
            if bar['close'] > range_zone.high + buffer:
                bar_body = abs(bar['close'] - bar['open'])
                bar_range = bar['high'] - bar['low']
                if bar_body > bar_range * 0.5:  # Momentum candle
                    return {
                        'direction': 'BUY',
                        'breakout_level': range_zone.high,
                        'entry_zone_high': range_zone.high + (self.pullback_zone_pips * self.pip_size),
                        'entry_zone_low': range_zone.high - (self.pullback_zone_pips * 0.5 * self.pip_size)
                    }

        # Bearish breakout
        if htf_trend in ["DOWNTREND", "NEUTRAL"]:
            if bar['close'] < range_zone.low - buffer:
                bar_body = abs(bar['close'] - bar['open'])
                bar_range = bar['high'] - bar['low']
                if bar_body > bar_range * 0.5:
                    return {
                        'direction': 'SELL',
                        'breakout_level': range_zone.low,
                        'entry_zone_high': range_zone.low + (self.pullback_zone_pips * 0.5 * self.pip_size),
                        'entry_zone_low': range_zone.low - (self.pullback_zone_pips * self.pip_size)
                    }

        return None

    def check_pullback(self, bar, signal: dict) -> bool:
        """Check if price pulled back to entry zone"""
        mid_price = (bar['high'] + bar['low']) / 2
        return signal['entry_zone_low'] <= mid_price <= signal['entry_zone_high']

    def manage_trade(self, trade: Trade, bar) -> bool:
        """Manage open trade with wide trailing"""
        if trade.direction == "BUY":
            current_profit = bar['high'] - trade.entry_price
            risk = trade.entry_price - trade.stop_loss

            # At 3R: Breakeven
            if current_profit >= risk * 3.0:
                new_sl = trade.entry_price + (10 * self.point)
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl

            # At 5R: Lock 2R
            if current_profit >= risk * 5.0:
                trail_sl = trade.entry_price + (risk * 2.0)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            # At 10R: Lock 5R
            if current_profit >= risk * 10.0:
                trail_sl = trade.entry_price + (risk * 5.0)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            # At 15R+: Trail 3R behind
            if current_profit >= risk * 15.0:
                trail_sl = bar['high'] - (risk * 3.0)
                if trail_sl > trade.stop_loss:
                    trade.stop_loss = trail_sl

            # Check SL hit
            if bar['low'] <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.name
                pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                risk_pips = trade.actual_risk_pips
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

            # Check TP hit
            if bar['high'] >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.name
                pnl_pips = (trade.exit_price - trade.entry_price) / self.pip_size
                risk_pips = trade.actual_risk_pips
                r_multiple = pnl_pips / risk_pips
                trade.pnl_dollars = r_multiple * 100
                trade.result = "WIN"
                return True

        else:  # SELL
            current_profit = trade.entry_price - bar['low']
            risk = trade.stop_loss - trade.entry_price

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
                pnl_pips = (trade.entry_price - trade.exit_price) / self.pip_size
                risk_pips = trade.actual_risk_pips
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
                risk_pips = trade.actual_risk_pips
                r_multiple = pnl_pips / risk_pips
                trade.pnl_dollars = r_multiple * 100
                trade.result = "WIN"
                return True

        return False

    def run(self):
        df = self.fetch_data(mt5.TIMEFRAME_M15)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1)

        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        test_df = df[mask].copy()

        print(f"Testing {len(test_df)} bars from {self.start_date} to {self.end_date}")

        last_date = None
        htf_trend = "NEUTRAL"
        pending_signal = None
        signal_idx = None
        daily_trade_count = 0
        current_range = None

        for i, (idx, bar) in enumerate(test_df.iterrows()):
            curr_time = idx
            hour = curr_time.hour

            # Reset daily
            if last_date is None or curr_time.date() != last_date:
                htf_trend = self.get_htf_trend(curr_time, daily_df)
                last_date = curr_time.date()
                daily_trade_count = 0

            # Update equity tracking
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

            # Manage open trade
            if self.open_trade:
                if self.manage_trade(self.open_trade, bar):
                    self.current_balance += self.open_trade.pnl_dollars
                    self.trades.append(self.open_trade)
                    self.open_trade = None
                continue

            # Max 1 trade per day for swing
            if daily_trade_count >= 1:
                continue

            # Trading hours
            if not (7 <= hour <= 20):
                continue

            # Check for pullback entry
            if pending_signal and current_range:
                if self.check_pullback(bar, pending_signal):
                    direction = pending_signal['direction']
                    entry = bar['close']

                    if direction == "BUY":
                        sl = current_range.low - (self.sl_buffer_pips * self.pip_size)
                        risk = entry - sl
                        tp = entry + (risk * self.target_rr)
                        actual_risk_pips = (entry - sl) / self.pip_size
                    else:
                        sl = current_range.high + (self.sl_buffer_pips * self.pip_size)
                        risk = sl - entry
                        tp = entry - (risk * self.target_rr)
                        actual_risk_pips = (sl - entry) / self.pip_size

                    actual_risk_pips = max(actual_risk_pips, 25.0)

                    self.open_trade = Trade(
                        entry_time=curr_time,
                        direction=direction,
                        entry_price=entry,
                        stop_loss=sl,
                        take_profit=tp,
                        range_high=current_range.high,
                        range_low=current_range.low,
                        actual_risk_pips=actual_risk_pips
                    )

                    daily_trade_count += 1
                    pending_signal = None
                    current_range = None
                    continue

                # Expire signal after 16 bars (4 hours)
                if i - signal_idx > 16:
                    pending_signal = None
                    current_range = None

            # Look for new breakout
            if not pending_signal:
                # Get absolute index in full dataframe
                full_idx = df.index.get_loc(idx)
                range_zone = self.identify_range(df, full_idx)

                if range_zone:
                    breakout = self.detect_breakout(bar, range_zone, htf_trend)
                    if breakout:
                        pending_signal = breakout
                        current_range = range_zone
                        signal_idx = i

        # Close open trade at end
        if self.open_trade:
            last_bar = test_df.iloc[-1]
            self.open_trade.exit_price = last_bar['close']
            self.open_trade.exit_time = test_df.index[-1]
            self.open_trade.result = "OPEN"
            self.open_trade.pnl_dollars = 0
            self.trades.append(self.open_trade)

    def print_report(self):
        print("=" * 90)
        print("SMC BREAKOUT EA - BACKTEST REPORT - JANUARY 2026")
        print("=" * 90)

        if not self.trades:
            print("No trades")
            return

        print(f"\n{'#':<4} {'Date':<12} {'Dir':<5} {'Entry':<10} {'Exit':<10} {'Range':<20} {'R:R':<8} {'P&L':<10} {'Result':<8}")
        print("-" * 90)

        for i, t in enumerate(self.trades, 1):
            entry_date = t.entry_time.strftime("%Y-%m-%d")
            range_str = f"{t.range_low:.2f}-{t.range_high:.2f}"

            if t.exit_price and t.actual_risk_pips > 0:
                if t.direction == "BUY":
                    rr = (t.exit_price - t.entry_price) / self.pip_size / t.actual_risk_pips
                else:
                    rr = (t.entry_price - t.exit_price) / self.pip_size / t.actual_risk_pips
            else:
                rr = 0

            print(f"{i:<4} {entry_date:<12} {t.direction:<5} ${t.entry_price:<9.2f} ${t.exit_price if t.exit_price else 0:<9.2f} {range_str:<20} {rr:>+6.1f}R  ${t.pnl_dollars:>+8.0f}  {t.result:<8}")

        print("-" * 90)

        # Summary
        wins = sum(1 for t in self.trades if t.result == "WIN")
        losses = sum(1 for t in self.trades if t.result == "LOSS")
        be = sum(1 for t in self.trades if t.result == "BE")
        total_pnl = sum(t.pnl_dollars for t in self.trades)
        win_rate = (wins / len(self.trades) * 100) if self.trades else 0

        print(f"\n{'SUMMARY':^90}")
        print("=" * 90)
        print(f"  Total Trades:      {len(self.trades)}")
        print(f"  Wins:              {wins}")
        print(f"  Losses:            {losses}")
        print(f"  Breakeven:         {be}")
        print(f"  Win Rate:          {win_rate:.1f}%")
        print(f"  ")
        print(f"  Starting Balance:  $10,000.00")
        print(f"  Ending Balance:    ${self.current_balance:,.2f}")
        print(f"  Total P&L:         ${total_pnl:+,.0f}")
        print(f"  Return:            {(total_pnl/10000)*100:+.1f}%")
        print(f"  Peak Equity:       ${self.peak_equity:,.2f}")
        print(f"  Max Drawdown:      ${self.max_drawdown:,.2f} ({(self.max_drawdown/self.peak_equity)*100:.2f}%)")
        print("=" * 90)

        # Average win/loss
        if wins > 0:
            avg_win = sum(t.pnl_dollars for t in self.trades if t.result == "WIN") / wins
            print(f"  Avg Win:           ${avg_win:+,.0f}")
        if losses > 0:
            avg_loss = sum(t.pnl_dollars for t in self.trades if t.result == "LOSS") / losses
            print(f"  Avg Loss:          ${avg_loss:+,.0f}")

        print("=" * 90)


def main():
    if not mt5.initialize(
        login=config.MT5_LOGIN,
        password=config.MT5_PASSWORD,
        server=config.MT5_SERVER
    ):
        print(f"MT5 failed: {mt5.last_error()}")
        return

    print("Connected to MT5\n")

    # January 2026 backtest
    start = datetime(2026, 1, 1)
    end = datetime(2026, 1, 24)

    try:
        bt = BreakoutBacktester(start, end)
        bt.run()
        bt.print_report()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
