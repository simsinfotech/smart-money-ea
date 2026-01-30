"""
SMC News EA - Forward Test Jan 2025 to Jan 2026
Tests across all high-impact news events
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta, time as dt_time
from dataclasses import dataclass
from typing import List, Optional
import config


@dataclass
class NewsEvent:
    name: str
    date: datetime
    time_utc: dt_time
    impact: str


@dataclass
class Trade:
    trade_id: int = 0
    news_event: str = ""
    entry_time: datetime = None
    exit_time: datetime = None
    direction: str = ""
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    exit_price: float = 0.0
    pnl_dollars: float = 0.0
    r_multiple: float = 0.0
    result: str = ""
    pre_range_high: float = 0.0
    pre_range_low: float = 0.0


class NewsEAForwardTest:
    def __init__(self):
        self.symbol = "XAUUSD.s"
        self.symbol_info = mt5.symbol_info(self.symbol)
        self.point = self.symbol_info.point
        self.pip_size = 0.1

        # Parameters (adjusted for M15 timeframe)
        self.pre_news_minutes = 60  # 4 bars on M15
        self.post_news_minutes = 120  # 8 bars on M15
        self.min_range_pips = 5  # Lower minimum for valid range
        self.max_range_pips = 150  # Higher max for volatile events
        self.sweep_buffer_pips = 3  # Buffer for valid sweep
        self.sl_buffer_pips = 10
        self.target_rr = 15

        # Tracking
        self.trades: List[Trade] = []
        self.trade_counter = 0
        self.starting_balance = 10000.0
        self.current_balance = 10000.0
        self.peak_equity = 10000.0
        self.max_drawdown = 0.0

        # News events
        self.news_events: List[NewsEvent] = []

    def load_news_events(self):
        """Load all high-impact news events from Jan 2025 to Jan 2026"""
        self.news_events = []

        # NFP - First Friday of each month at 13:30 UTC
        nfp_dates = [
            datetime(2025, 1, 10),   # Jan 2025
            datetime(2025, 2, 7),    # Feb 2025
            datetime(2025, 3, 7),    # Mar 2025
            datetime(2025, 4, 4),    # Apr 2025
            datetime(2025, 5, 2),    # May 2025
            datetime(2025, 6, 6),    # Jun 2025
            datetime(2025, 7, 4),    # Jul 2025
            datetime(2025, 8, 1),    # Aug 2025
            datetime(2025, 9, 5),    # Sep 2025
            datetime(2025, 10, 3),   # Oct 2025
            datetime(2025, 11, 7),   # Nov 2025
            datetime(2025, 12, 5),   # Dec 2025
            datetime(2026, 1, 10),   # Jan 2026
        ]
        for d in nfp_dates:
            self.news_events.append(NewsEvent("NFP", d, dt_time(13, 30), "HIGH"))

        # FOMC - 8 meetings per year at 19:00 UTC
        fomc_dates = [
            datetime(2025, 1, 29),
            datetime(2025, 3, 19),
            datetime(2025, 5, 7),
            datetime(2025, 6, 18),
            datetime(2025, 7, 30),
            datetime(2025, 9, 17),
            datetime(2025, 11, 5),
            datetime(2025, 12, 17),
        ]
        for d in fomc_dates:
            self.news_events.append(NewsEvent("FOMC", d, dt_time(19, 0), "HIGH"))

        # CPI - Usually 2nd week of month at 13:30 UTC
        cpi_dates = [
            datetime(2025, 1, 15),
            datetime(2025, 2, 12),
            datetime(2025, 3, 12),
            datetime(2025, 4, 10),
            datetime(2025, 5, 13),
            datetime(2025, 6, 11),
            datetime(2025, 7, 11),
            datetime(2025, 8, 13),
            datetime(2025, 9, 11),
            datetime(2025, 10, 10),
            datetime(2025, 11, 13),
            datetime(2025, 12, 11),
            datetime(2026, 1, 15),
        ]
        for d in cpi_dates:
            self.news_events.append(NewsEvent("CPI", d, dt_time(13, 30), "HIGH"))

        # PPI - Usually day after CPI at 13:30 UTC
        ppi_dates = [
            datetime(2025, 1, 14),
            datetime(2025, 2, 13),
            datetime(2025, 3, 13),
            datetime(2025, 4, 11),
            datetime(2025, 5, 15),
            datetime(2025, 6, 12),
            datetime(2025, 7, 15),
            datetime(2025, 8, 14),
            datetime(2025, 9, 12),
            datetime(2025, 10, 11),
            datetime(2025, 11, 14),
            datetime(2025, 12, 12),
            datetime(2026, 1, 14),
        ]
        for d in ppi_dates:
            self.news_events.append(NewsEvent("PPI", d, dt_time(13, 30), "HIGH"))

        # Retail Sales - Mid month at 13:30 UTC
        retail_dates = [
            datetime(2025, 1, 16),
            datetime(2025, 2, 14),
            datetime(2025, 3, 17),
            datetime(2025, 4, 16),
            datetime(2025, 5, 15),
            datetime(2025, 6, 17),
            datetime(2025, 7, 16),
            datetime(2025, 8, 15),
            datetime(2025, 9, 17),
            datetime(2025, 10, 17),
            datetime(2025, 11, 15),
            datetime(2025, 12, 17),
            datetime(2026, 1, 16),
        ]
        for d in retail_dates:
            self.news_events.append(NewsEvent("Retail Sales", d, dt_time(13, 30), "HIGH"))

        # Sort by date
        self.news_events.sort(key=lambda x: datetime.combine(x.date, x.time_utc))

        print(f"Loaded {len(self.news_events)} news events")

    def fetch_m5_data(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Fetch M15 data for the period (more history available)"""
        # Try M15 first as it has more history
        rates = mt5.copy_rates_range(self.symbol, mt5.TIMEFRAME_M15,
                                      start_date - timedelta(days=1),
                                      end_date + timedelta(days=1))
        if rates is None or len(rates) == 0:
            # Fallback to fetching from position
            rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M15, 0, 99999)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        # Filter to date range
        mask = (df.index >= start_date) & (df.index <= end_date)
        return df[mask]

    def get_pre_news_range(self, df: pd.DataFrame, event: NewsEvent) -> Optional[tuple]:
        """Get the pre-news range"""
        event_datetime = datetime.combine(event.date.date(), event.time_utc)
        pre_news_start = event_datetime - timedelta(minutes=self.pre_news_minutes)

        mask = (df.index >= pre_news_start) & (df.index < event_datetime)
        pre_news_bars = df[mask]

        if len(pre_news_bars) < 3:
            return None

        range_high = pre_news_bars['high'].max()
        range_low = pre_news_bars['low'].min()
        range_size = (range_high - range_low) / self.pip_size

        if range_size < self.min_range_pips or range_size > self.max_range_pips:
            return None

        return range_high, range_low

    def detect_sweep(self, bar, range_high: float, range_low: float) -> Optional[str]:
        """Detect sweep of pre-news range"""
        buffer = self.sweep_buffer_pips * self.pip_size

        # Bullish sweep - spike below, close above
        if bar['low'] < range_low - buffer and bar['close'] > range_low:
            return "BUY"

        # Bearish sweep - spike above, close below
        if bar['high'] > range_high + buffer and bar['close'] < range_high:
            return "SELL"

        return None

    def simulate_trade(self, df: pd.DataFrame, event: NewsEvent,
                       direction: str, entry_bar_idx: int,
                       range_high: float, range_low: float) -> Optional[Trade]:
        """Simulate trade execution and management"""
        entry_bar = df.iloc[entry_bar_idx]
        entry_price = entry_bar['close']
        entry_time = entry_bar.name

        if direction == "BUY":
            sl = range_low - (self.sl_buffer_pips * self.pip_size)
            risk = entry_price - sl
            tp = entry_price + (risk * self.target_rr)
        else:
            sl = range_high + (self.sl_buffer_pips * self.pip_size)
            risk = sl - entry_price
            tp = entry_price - (risk * self.target_rr)

        original_sl = sl
        original_risk = risk

        # Simulate bar by bar
        for i in range(entry_bar_idx + 1, len(df)):
            bar = df.iloc[i]

            if direction == "BUY":
                current_profit = bar['high'] - entry_price

                # Trailing stop logic
                if current_profit >= original_risk * 2.0:
                    new_sl = entry_price + (5 * self.point)
                    if new_sl > sl:
                        sl = new_sl

                if current_profit >= original_risk * 5.0:
                    new_sl = entry_price + (original_risk * 2.0)
                    if new_sl > sl:
                        sl = new_sl

                if current_profit >= original_risk * 8.0:
                    new_sl = entry_price + (original_risk * 5.0)
                    if new_sl > sl:
                        sl = new_sl

                if current_profit >= original_risk * 12.0:
                    new_sl = bar['high'] - (original_risk * 2.0)
                    if new_sl > sl:
                        sl = new_sl

                # Check SL hit
                if bar['low'] <= sl:
                    exit_price = sl
                    pnl_pips = (exit_price - entry_price) / self.pip_size
                    r_mult = pnl_pips / (original_risk / self.pip_size)

                    if pnl_pips > 5:
                        result = "WIN"
                        pnl_dollars = r_mult * 100
                    elif pnl_pips >= -1:
                        result = "BE"
                        pnl_dollars = 0
                    else:
                        result = "LOSS"
                        pnl_dollars = -100

                    self.trade_counter += 1
                    return Trade(
                        trade_id=self.trade_counter,
                        news_event=event.name,
                        entry_time=entry_time,
                        exit_time=bar.name,
                        direction=direction,
                        entry_price=entry_price,
                        stop_loss=original_sl,
                        take_profit=tp,
                        exit_price=exit_price,
                        pnl_dollars=pnl_dollars,
                        r_multiple=r_mult,
                        result=result,
                        pre_range_high=range_high,
                        pre_range_low=range_low
                    )

                # Check TP hit
                if bar['high'] >= tp:
                    exit_price = tp
                    pnl_pips = (exit_price - entry_price) / self.pip_size
                    r_mult = pnl_pips / (original_risk / self.pip_size)

                    self.trade_counter += 1
                    return Trade(
                        trade_id=self.trade_counter,
                        news_event=event.name,
                        entry_time=entry_time,
                        exit_time=bar.name,
                        direction=direction,
                        entry_price=entry_price,
                        stop_loss=original_sl,
                        take_profit=tp,
                        exit_price=exit_price,
                        pnl_dollars=r_mult * 100,
                        r_multiple=r_mult,
                        result="WIN",
                        pre_range_high=range_high,
                        pre_range_low=range_low
                    )

            else:  # SELL
                current_profit = entry_price - bar['low']

                if current_profit >= original_risk * 2.0:
                    new_sl = entry_price - (5 * self.point)
                    if new_sl < sl:
                        sl = new_sl

                if current_profit >= original_risk * 5.0:
                    new_sl = entry_price - (original_risk * 2.0)
                    if new_sl < sl:
                        sl = new_sl

                if current_profit >= original_risk * 8.0:
                    new_sl = entry_price - (original_risk * 5.0)
                    if new_sl < sl:
                        sl = new_sl

                if current_profit >= original_risk * 12.0:
                    new_sl = bar['low'] + (original_risk * 2.0)
                    if new_sl < sl:
                        sl = new_sl

                if bar['high'] >= sl:
                    exit_price = sl
                    pnl_pips = (entry_price - exit_price) / self.pip_size
                    r_mult = pnl_pips / (original_risk / self.pip_size)

                    if pnl_pips > 5:
                        result = "WIN"
                        pnl_dollars = r_mult * 100
                    elif pnl_pips >= -1:
                        result = "BE"
                        pnl_dollars = 0
                    else:
                        result = "LOSS"
                        pnl_dollars = -100

                    self.trade_counter += 1
                    return Trade(
                        trade_id=self.trade_counter,
                        news_event=event.name,
                        entry_time=entry_time,
                        exit_time=bar.name,
                        direction=direction,
                        entry_price=entry_price,
                        stop_loss=original_sl,
                        take_profit=tp,
                        exit_price=exit_price,
                        pnl_dollars=pnl_dollars,
                        r_multiple=r_mult,
                        result=result,
                        pre_range_high=range_high,
                        pre_range_low=range_low
                    )

                if bar['low'] <= tp:
                    exit_price = tp
                    pnl_pips = (entry_price - exit_price) / self.pip_size
                    r_mult = pnl_pips / (original_risk / self.pip_size)

                    self.trade_counter += 1
                    return Trade(
                        trade_id=self.trade_counter,
                        news_event=event.name,
                        entry_time=entry_time,
                        exit_time=bar.name,
                        direction=direction,
                        entry_price=entry_price,
                        stop_loss=original_sl,
                        take_profit=tp,
                        exit_price=exit_price,
                        pnl_dollars=r_mult * 100,
                        r_multiple=r_mult,
                        result="WIN",
                        pre_range_high=range_high,
                        pre_range_low=range_low
                    )

            # Timeout after 24 hours
            if (bar.name - entry_time).total_seconds() > 24 * 3600:
                exit_price = bar['close']
                if direction == "BUY":
                    pnl_pips = (exit_price - entry_price) / self.pip_size
                else:
                    pnl_pips = (entry_price - exit_price) / self.pip_size

                r_mult = pnl_pips / (original_risk / self.pip_size)

                self.trade_counter += 1
                return Trade(
                    trade_id=self.trade_counter,
                    news_event=event.name,
                    entry_time=entry_time,
                    exit_time=bar.name,
                    direction=direction,
                    entry_price=entry_price,
                    stop_loss=original_sl,
                    take_profit=tp,
                    exit_price=exit_price,
                    pnl_dollars=r_mult * 100 if pnl_pips > 0 else -100,
                    r_multiple=r_mult,
                    result="TIMEOUT",
                    pre_range_high=range_high,
                    pre_range_low=range_low
                )

        return None

    def test_event(self, event: NewsEvent, df: pd.DataFrame) -> Optional[Trade]:
        """Test a single news event"""
        event_datetime = datetime.combine(event.date.date(), event.time_utc)
        post_news_end = event_datetime + timedelta(minutes=self.post_news_minutes)

        # Get pre-news range
        range_result = self.get_pre_news_range(df, event)
        if range_result is None:
            return None

        range_high, range_low = range_result

        # Look for sweep in post-news period
        mask = (df.index >= event_datetime) & (df.index <= post_news_end)
        post_news_bars = df[mask]

        for i, (idx, bar) in enumerate(post_news_bars.iterrows()):
            direction = self.detect_sweep(bar, range_high, range_low)

            if direction:
                # Get the index in the full dataframe
                full_idx = df.index.get_loc(idx)
                trade = self.simulate_trade(df, event, direction, full_idx, range_high, range_low)
                return trade

        return None

    def run(self):
        """Run forward test"""
        self.load_news_events()

        print("\nFetching M5 data for Jan 2025 - Jan 2026...")
        df = self.fetch_m5_data(datetime(2025, 1, 1), datetime(2026, 1, 24))

        if df.empty:
            print("Failed to fetch data")
            return

        print(f"Loaded {len(df)} M5 bars\n")

        # Test each event
        events_tested = 0
        events_with_signal = 0

        for event in self.news_events:
            event_datetime = datetime.combine(event.date.date(), event.time_utc)

            # Skip if event is outside our data range
            if event_datetime < df.index.min() or event_datetime > df.index.max():
                continue

            events_tested += 1
            trade = self.test_event(event, df)

            if trade:
                events_with_signal += 1
                self.trades.append(trade)
                self.current_balance += trade.pnl_dollars

                if self.current_balance > self.peak_equity:
                    self.peak_equity = self.current_balance

                dd = self.peak_equity - self.current_balance
                if dd > self.max_drawdown:
                    self.max_drawdown = dd

        print(f"Events tested: {events_tested}")
        print(f"Events with signals: {events_with_signal}")
        print(f"Trades executed: {len(self.trades)}")

    def print_report(self):
        """Print forward test report"""
        print("\n" + "=" * 100)
        print("SMC NEWS EA - FORWARD TEST REPORT - JAN 2025 TO JAN 2026")
        print("=" * 100)

        if not self.trades:
            print("No trades executed")
            return

        # Group by event type
        event_stats = {}
        for t in self.trades:
            if t.news_event not in event_stats:
                event_stats[t.news_event] = {'trades': 0, 'wins': 0, 'losses': 0, 'pnl': 0}
            event_stats[t.news_event]['trades'] += 1
            event_stats[t.news_event]['pnl'] += t.pnl_dollars
            if t.result == "WIN":
                event_stats[t.news_event]['wins'] += 1
            elif t.result == "LOSS":
                event_stats[t.news_event]['losses'] += 1

        print(f"\n{'PERFORMANCE BY NEWS EVENT':^100}")
        print("-" * 100)
        print(f"{'Event':<20} {'Trades':<10} {'Wins':<10} {'Losses':<10} {'Win Rate':<12} {'P&L':<15}")
        print("-" * 100)

        for event_name in sorted(event_stats.keys()):
            stats = event_stats[event_name]
            win_rate = (stats['wins'] / stats['trades'] * 100) if stats['trades'] > 0 else 0
            print(f"{event_name:<20} {stats['trades']:<10} {stats['wins']:<10} {stats['losses']:<10} {win_rate:>6.1f}%{'':<5} ${stats['pnl']:>+10,.0f}")

        print("-" * 100)

        # Trade list
        print(f"\n{'TRADE LIST':^100}")
        print("-" * 100)
        print(f"{'#':<4} {'Date':<12} {'Event':<15} {'Dir':<6} {'Entry':<10} {'Exit':<10} {'R:R':<8} {'P&L':<12} {'Result':<8}")
        print("-" * 100)

        for t in self.trades:
            print(f"{t.trade_id:<4} {t.entry_time.strftime('%Y-%m-%d'):<12} {t.news_event:<15} {t.direction:<6} ${t.entry_price:<8,.2f} ${t.exit_price:<8,.2f} {t.r_multiple:>+5.1f}R  ${t.pnl_dollars:>+10,.0f} {t.result:<8}")

        print("-" * 100)

        # Summary
        wins = [t for t in self.trades if t.result == "WIN"]
        losses = [t for t in self.trades if t.result == "LOSS"]
        be = [t for t in self.trades if t.result == "BE"]

        total_pnl = sum(t.pnl_dollars for t in self.trades)
        win_rate = (len(wins) / len(self.trades) * 100) if self.trades else 0

        print(f"\n{'FORWARD TEST SUMMARY':^100}")
        print("=" * 100)
        print(f"""
  PERFORMANCE METRICS
  -------------------
  Total News Events:    {len(self.news_events)}
  Events with Trades:   {len(self.trades)}
  Winning Trades:       {len(wins)}
  Losing Trades:        {len(losses)}
  Breakeven Trades:     {len(be)}
  Win Rate:             {win_rate:.1f}%

  PROFIT & LOSS
  -------------
  Starting Balance:     ${self.starting_balance:,.2f}
  Ending Balance:       ${self.current_balance:,.2f}
  Net Profit:           ${total_pnl:+,.2f}
  Return:               {(total_pnl/self.starting_balance)*100:+.1f}%

  RISK METRICS
  ------------
  Peak Equity:          ${self.peak_equity:,.2f}
  Max Drawdown:         ${self.max_drawdown:,.2f} ({(self.max_drawdown/self.peak_equity)*100:.2f}%)
""")

        if wins:
            avg_win = sum(t.pnl_dollars for t in wins) / len(wins)
            avg_win_r = sum(t.r_multiple for t in wins) / len(wins)
            print(f"  Average Win:          ${avg_win:+,.2f} ({avg_win_r:+.1f}R)")

        if losses:
            avg_loss = sum(t.pnl_dollars for t in losses) / len(losses)
            print(f"  Average Loss:         ${avg_loss:+,.2f} (-1.0R)")

        if wins and losses:
            pf = abs(sum(t.pnl_dollars for t in wins) / sum(t.pnl_dollars for t in losses))
            print(f"  Profit Factor:        {pf:.2f}")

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

    try:
        tester = NewsEAForwardTest()
        tester.run()
        tester.print_report()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    mt5.shutdown()


if __name__ == "__main__":
    main()
