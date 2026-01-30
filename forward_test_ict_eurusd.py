"""
Forward Test - ICT London Killzone Strategy on EUR/USD
Tests all 3 modes: Scalp, Intraday, Swing
Period: Jan 2025 - Jan 2026
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Optional, List, Dict
from enum import Enum
import config


class TradingMode(Enum):
    SCALP = "SCALP"
    INTRADAY = "INTRADAY"
    SWING = "SWING"


@dataclass
class Trade:
    entry_time: datetime
    direction: str
    entry_price: float
    sl: float
    tp: float
    exit_price: float
    exit_time: datetime
    pnl: float
    rr: float
    result: str
    mode: str
    setup: str


class ICTBacktester:
    def __init__(self, mode: TradingMode = TradingMode.INTRADAY):
        self.symbol = "EURUSD"
        self.mode = mode
        self.pip_size = 0.0001
        self.risk_per_trade = 100

        # Mode parameters
        self.mode_params = {
            TradingMode.SCALP: {
                'timeframe': mt5.TIMEFRAME_M5,
                'tf_name': 'M5',
                'sl_pips': 10,
                'tp_pips': 20,
                'max_trades': 5,
                'min_sweep_pips': 3,
            },
            TradingMode.INTRADAY: {
                'timeframe': mt5.TIMEFRAME_M15,
                'tf_name': 'M15',
                'sl_pips': 15,
                'tp_pips': 45,
                'max_trades': 3,
                'min_sweep_pips': 5,
            },
            TradingMode.SWING: {
                'timeframe': mt5.TIMEFRAME_H4,
                'tf_name': 'H4',
                'sl_pips': 30,
                'tp_pips': 120,
                'max_trades': 1,
                'min_sweep_pips': 10,
            }
        }

        self.params = self.mode_params[mode]
        self.trades: List[Trade] = []

        # Session times (UTC)
        self.asian_start = 0
        self.asian_end = 6
        self.london_kz_start = 7
        self.london_kz_end = 10
        self.ny_kz_start = 13
        self.ny_kz_end = 16

    def connect(self) -> bool:
        if not mt5.initialize(
            login=config.MT5_LOGIN,
            password=config.MT5_PASSWORD,
            server=config.MT5_SERVER
        ):
            print(f"Failed to connect: {mt5.last_error()}")
            return False

        # Find EUR/USD symbol
        for sym in ["EURUSD", "EURUSD.s", "EURUSDm"]:
            info = mt5.symbol_info(sym)
            if info is not None:
                self.symbol = sym
                if info.digits == 5:
                    self.pip_size = 0.0001
                break

        print(f"Connected to MT5 - Symbol: {self.symbol}")
        return True

    def fetch_data(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Fetch data for the test period"""
        print(f"Fetching {self.params['tf_name']} data...")

        rates = mt5.copy_rates_range(
            self.symbol, self.params['timeframe'], start_date, end_date
        )

        if rates is None or len(rates) == 0:
            rates = mt5.copy_rates_from_pos(self.symbol, self.params['timeframe'], 0, 50000)

        if rates is None or len(rates) == 0:
            print("ERROR: No data available")
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        print(f"Fetched {len(df)} bars from {df.index.min()} to {df.index.max()}")
        return df

    def get_asian_range(self, df: pd.DataFrame, date: datetime) -> Optional[tuple]:
        """Get Asian session high/low for a specific date"""
        day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = date.replace(hour=self.asian_end, minute=0, second=0, microsecond=0)

        mask = (df.index >= day_start) & (df.index < asian_end)
        asian_bars = df[mask]

        if len(asian_bars) < 2:
            return None

        return asian_bars['high'].max(), asian_bars['low'].min()

    def is_in_killzone(self, dt: datetime) -> tuple:
        """Check if time is in a killzone"""
        hour = dt.hour

        if self.london_kz_start <= hour < self.london_kz_end:
            return True, "LONDON"
        if self.ny_kz_start <= hour < self.ny_kz_end:
            return True, "NY"

        return False, ""

    def detect_sweep(self, bar: pd.Series, level: float, is_high: bool) -> bool:
        """Detect liquidity sweep"""
        if level is None:
            return False

        min_penetration = self.params['min_sweep_pips'] * self.pip_size

        if is_high:
            if bar['high'] > level and bar['close'] < level:
                return (bar['high'] - level) >= min_penetration
        else:
            if bar['low'] < level and bar['close'] > level:
                return (level - bar['low']) >= min_penetration

        return False

    def detect_mss(self, df: pd.DataFrame, idx: int, direction: str) -> bool:
        """Detect Market Structure Shift"""
        if idx < 5:
            return False

        current = df.iloc[idx]
        lookback = df.iloc[idx-5:idx]

        if direction == "BULLISH":
            swing_high = lookback['high'].max()
            return current['close'] > swing_high
        else:
            swing_low = lookback['low'].min()
            return current['close'] < swing_low

    def simulate_trade(self, df: pd.DataFrame, idx: int, direction: str, setup: str) -> Optional[Trade]:
        """Simulate a trade"""
        entry_bar = df.iloc[idx]
        entry_time = entry_bar.name
        entry = entry_bar['close']

        sl_pips = self.params['sl_pips']
        tp_pips = self.params['tp_pips']

        if direction == "BUY":
            sl = entry - (sl_pips * self.pip_size)
            tp = entry + (tp_pips * self.pip_size)
        else:
            sl = entry + (sl_pips * self.pip_size)
            tp = entry - (tp_pips * self.pip_size)

        rr = tp_pips / sl_pips

        # Simulate forward
        for j in range(idx + 1, min(idx + 200, len(df))):
            future_bar = df.iloc[j]

            if direction == "BUY":
                if future_bar['low'] <= sl:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                        pnl=-self.risk_per_trade, rr=-1.0, result="LOSS",
                        mode=self.mode.value, setup=setup
                    )
                if future_bar['high'] >= tp:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                        pnl=self.risk_per_trade * rr, rr=rr, result="WIN",
                        mode=self.mode.value, setup=setup
                    )
            else:
                if future_bar['high'] >= sl:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=sl, exit_time=future_bar.name,
                        pnl=-self.risk_per_trade, rr=-1.0, result="LOSS",
                        mode=self.mode.value, setup=setup
                    )
                if future_bar['low'] <= tp:
                    return Trade(
                        entry_time=entry_time, direction=direction, entry_price=entry,
                        sl=sl, tp=tp, exit_price=tp, exit_time=future_bar.name,
                        pnl=self.risk_per_trade * rr, rr=rr, result="WIN",
                        mode=self.mode.value, setup=setup
                    )

        return None

    def run_backtest(self, start_date: datetime, end_date: datetime):
        """Run the backtest"""
        print(f"\n{'='*80}")
        print(f"ICT London Killzone Backtest - {self.mode.value} Mode")
        print(f"{'='*80}")

        df = self.fetch_data(start_date, end_date)

        if df.empty:
            print("No data available")
            return

        df = df[(df.index >= start_date) & (df.index <= end_date)]
        print(f"Testing {len(df)} bars")

        self.trades = []
        in_trade = False
        trade_exit_idx = 0
        last_date = None
        daily_trades = 0
        sweep_today = {'high': False, 'low': False}

        # Cache for Asian ranges
        asian_ranges: Dict[str, tuple] = {}

        for i in range(50, len(df)):
            current_bar = df.iloc[i]
            current_time = current_bar.name
            current_date = current_time.date()
            current_hour = current_time.hour

            # Reset daily counters
            if last_date != current_date:
                last_date = current_date
                daily_trades = 0
                sweep_today = {'high': False, 'low': False}

            # Skip if in trade
            if in_trade and i < trade_exit_idx:
                continue
            in_trade = False

            # Check max daily trades
            if daily_trades >= self.params['max_trades']:
                continue

            # Check if in killzone
            in_kz, kz_name = self.is_in_killzone(current_time)
            if not in_kz:
                continue

            # Get Asian range for today
            date_key = str(current_date)
            if date_key not in asian_ranges:
                ar = self.get_asian_range(df, current_time)
                if ar:
                    asian_ranges[date_key] = ar

            if date_key not in asian_ranges:
                continue

            asian_high, asian_low = asian_ranges[date_key]

            # Look for sweeps
            trade = None

            # Sweep of Asian High -> SELL
            if not sweep_today['high'] and self.detect_sweep(current_bar, asian_high, is_high=True):
                sweep_today['high'] = True
                if self.detect_mss(df, i, "BEARISH"):
                    trade = self.simulate_trade(df, i, "SELL", f"{kz_name}_ASH")

            # Sweep of Asian Low -> BUY
            if trade is None and not sweep_today['low'] and self.detect_sweep(current_bar, asian_low, is_high=False):
                sweep_today['low'] = True
                if self.detect_mss(df, i, "BULLISH"):
                    trade = self.simulate_trade(df, i, "BUY", f"{kz_name}_ASL")

            if trade:
                self.trades.append(trade)
                in_trade = True
                if trade.exit_time in df.index:
                    trade_exit_idx = df.index.get_loc(trade.exit_time) + 1
                else:
                    trade_exit_idx = i + 1
                daily_trades += 1

        self.print_results()

    def print_results(self):
        """Print backtest results"""
        print(f"\n{'='*100}")
        print(f"ICT LONDON KILLZONE - {self.mode.value} MODE - BACKTEST RESULTS")
        print(f"{'='*100}")

        if not self.trades:
            print("\nNo trades executed")
            return

        wins = [t for t in self.trades if t.result == "WIN"]
        losses = [t for t in self.trades if t.result == "LOSS"]
        total_pnl = sum(t.pnl for t in self.trades)
        win_rate = len(wins) / len(self.trades) * 100

        # Equity curve
        equity = 10000
        peak = equity
        max_dd = 0

        for trade in self.trades:
            equity += trade.pnl
            peak = max(peak, equity)
            dd = (peak - equity) / peak * 100
            max_dd = max(max_dd, dd)

        total_wins = sum(t.pnl for t in wins)
        total_losses = abs(sum(t.pnl for t in losses))
        pf = total_wins / total_losses if total_losses > 0 else 0

        print(f"\n  PERFORMANCE METRICS")
        print(f"  -------------------")
        print(f"  Total Trades:       {len(self.trades)}")
        print(f"  Winning Trades:     {len(wins)}")
        print(f"  Losing Trades:      {len(losses)}")
        print(f"  Win Rate:           {win_rate:.1f}%")

        print(f"\n  PROFIT & LOSS")
        print(f"  -------------")
        print(f"  Starting Balance:   $10,000.00")
        print(f"  Ending Balance:     ${equity:,.2f}")
        print(f"  Net Profit:         ${total_pnl:+,.2f}")
        print(f"  Return:             {total_pnl/100:.1f}%")

        print(f"\n  RISK METRICS")
        print(f"  ------------")
        print(f"  Max Drawdown:       {max_dd:.2f}%")
        print(f"  Profit Factor:      {pf:.2f}")

        if wins:
            avg_win = sum(t.pnl for t in wins) / len(wins)
            print(f"  Average Win:        ${avg_win:+,.2f}")
        if losses:
            avg_loss = sum(t.pnl for t in losses) / len(losses)
            print(f"  Average Loss:       ${avg_loss:+,.2f}")

        # Setup breakdown
        print(f"\n  SETUP BREAKDOWN")
        print(f"  ----------------")
        setups = {}
        for trade in self.trades:
            if trade.setup not in setups:
                setups[trade.setup] = {"trades": 0, "wins": 0, "pnl": 0}
            setups[trade.setup]["trades"] += 1
            setups[trade.setup]["pnl"] += trade.pnl
            if trade.result == "WIN":
                setups[trade.setup]["wins"] += 1

        for setup, data in setups.items():
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {setup}: {data['trades']} trades, {wr:.0f}% WR, ${data['pnl']:+,.0f}")

        # Monthly breakdown
        print(f"\n  MONTHLY BREAKDOWN")
        print(f"  -----------------")
        monthly = {}
        for trade in self.trades:
            month_key = trade.entry_time.strftime("%Y-%m")
            if month_key not in monthly:
                monthly[month_key] = {"trades": 0, "pnl": 0, "wins": 0}
            monthly[month_key]["trades"] += 1
            monthly[month_key]["pnl"] += trade.pnl
            if trade.result == "WIN":
                monthly[month_key]["wins"] += 1

        for month, data in sorted(monthly.items()):
            wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
            print(f"  {month}: {data['trades']} trades, {wr:.0f}% WR, ${data['pnl']:+,.0f}")

        print(f"\n{'='*100}")


def main():
    print("\n" + "="*80)
    print("ICT LONDON KILLZONE - EUR/USD FORWARD TEST")
    print("="*80)

    # Test dates
    start = datetime(2025, 1, 1)
    end = datetime(2026, 1, 24)

    results = {}

    for mode in [TradingMode.SCALP, TradingMode.INTRADAY, TradingMode.SWING]:
        bt = ICTBacktester(mode=mode)
        if not bt.connect():
            return

        bt.run_backtest(start, end)

        # Store results
        if bt.trades:
            wins = len([t for t in bt.trades if t.result == "WIN"])
            total_pnl = sum(t.pnl for t in bt.trades)
            results[mode.value] = {
                "trades": len(bt.trades),
                "win_rate": wins / len(bt.trades) * 100,
                "pnl": total_pnl
            }

    # Summary
    print("\n" + "="*80)
    print("SUMMARY - ALL MODES")
    print("="*80)
    print(f"\n{'Mode':<15} {'Trades':<10} {'Win Rate':<12} {'P&L':<15}")
    print("-"*50)

    total_trades = 0
    total_pnl = 0

    for mode, data in results.items():
        print(f"{mode:<15} {data['trades']:<10} {data['win_rate']:.1f}%{'':<8} ${data['pnl']:>+,}")
        total_trades += data['trades']
        total_pnl += data['pnl']

    print("-"*50)
    print(f"{'COMBINED':<15} {total_trades:<10} {'':<12} ${total_pnl:>+,}")
    print("="*80)

    mt5.shutdown()


if __name__ == "__main__":
    main()
