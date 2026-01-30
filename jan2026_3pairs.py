"""
ICT Scalp - 3 Pair Portfolio - January 2026 Only
EUR/USD, GBP/USD, XAU/USD
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime
from dataclasses import dataclass
from typing import List
import config


@dataclass
class Trade:
    pair: str
    entry_time: datetime
    direction: str
    entry_price: float
    pnl: float
    result: str
    setup: str


class Scalp:
    def __init__(self, symbol, pip_size, sl_pips, tp_pips, min_sweep):
        self.symbol = symbol
        self.pip_size = pip_size
        self.risk = 100
        self.sl_pips = sl_pips
        self.tp_pips = tp_pips
        self.min_sweep = min_sweep
        self.trades: List[Trade] = []

    def run(self, start_date, end_date):
        m5 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M5, 0, 15000)
        h1 = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_H1, 0, 1000)

        if m5 is None:
            return

        m5_full = pd.DataFrame(m5)
        m5_full['time'] = pd.to_datetime(m5_full['time'], unit='s')
        m5_full.set_index('time', inplace=True)

        h1_df = pd.DataFrame(h1)
        h1_df['time'] = pd.to_datetime(h1_df['time'], unit='s')
        h1_df.set_index('time', inplace=True)
        h1_df['ema20'] = h1_df['close'].ewm(span=20).mean()
        h1_df['trend'] = np.where(h1_df['close'] > h1_df['ema20'], 1, -1)

        self.trades = []
        last_date = None
        sweep_today = {'high': False, 'low': False}
        asian_ranges = {}
        in_trade = False
        exit_idx = 0

        for i in range(50, len(m5_full)):
            bar = m5_full.iloc[i]
            current_time = bar.name

            # Only January 2026
            if current_time < start_date or current_time > end_date:
                continue

            current_date = current_time.date()
            hour = current_time.hour

            if last_date != current_date:
                last_date = current_date
                sweep_today = {'high': False, 'low': False}

            if in_trade and i < exit_idx:
                continue
            in_trade = False

            # Killzone check
            in_kz = (7 <= hour < 10) or (13 <= hour < 16)
            kz = 'LONDON' if 7 <= hour < 10 else 'NY'
            if not in_kz:
                continue

            # Asian range
            date_key = str(current_date)
            if date_key not in asian_ranges:
                day_start = current_time.replace(hour=0, minute=0, second=0, microsecond=0)
                asian_end = current_time.replace(hour=6, minute=0, second=0, microsecond=0)
                mask = (m5_full.index >= day_start) & (m5_full.index < asian_end)
                asian = m5_full[mask]
                if len(asian) >= 2:
                    asian_ranges[date_key] = (asian['high'].max(), asian['low'].min())

            if date_key not in asian_ranges:
                continue

            ah, al = asian_ranges[date_key]

            # Trend
            trend_mask = h1_df.index <= current_time
            trend = h1_df.loc[trend_mask, 'trend'].iloc[-1] if trend_mask.sum() > 0 else 0

            trade = None
            min_pen = self.min_sweep * self.pip_size

            # Sweep high -> SELL
            if not sweep_today['high'] and bar['high'] > ah and bar['close'] < ah and (bar['high'] - ah) >= min_pen:
                sweep_today['high'] = True
                if trend <= 0:
                    lookback = m5_full.iloc[max(0, i-5):i]
                    if len(lookback) >= 3 and bar['close'] < lookback['low'].min():
                        entry = bar['close']
                        sl = entry + self.sl_pips * self.pip_size
                        tp = entry - self.tp_pips * self.pip_size
                        for j in range(i+1, min(i+200, len(m5_full))):
                            f = m5_full.iloc[j]
                            if f['high'] >= sl:
                                trade = Trade(self.symbol, current_time, 'SELL', entry, -self.risk, 'LOSS', f'{kz}_ASH')
                                exit_idx = j + 1
                                break
                            if f['low'] <= tp:
                                trade = Trade(self.symbol, current_time, 'SELL', entry, self.risk * (self.tp_pips/self.sl_pips), 'WIN', f'{kz}_ASH')
                                exit_idx = j + 1
                                break

            # Sweep low -> BUY
            if trade is None and not sweep_today['low'] and bar['low'] < al and bar['close'] > al and (al - bar['low']) >= min_pen:
                sweep_today['low'] = True
                if trend >= 0:
                    lookback = m5_full.iloc[max(0, i-5):i]
                    if len(lookback) >= 3 and bar['close'] > lookback['high'].max():
                        entry = bar['close']
                        sl = entry - self.sl_pips * self.pip_size
                        tp = entry + self.tp_pips * self.pip_size
                        for j in range(i+1, min(i+200, len(m5_full))):
                            f = m5_full.iloc[j]
                            if f['low'] <= sl:
                                trade = Trade(self.symbol, current_time, 'BUY', entry, -self.risk, 'LOSS', f'{kz}_ASL')
                                exit_idx = j + 1
                                break
                            if f['high'] >= tp:
                                trade = Trade(self.symbol, current_time, 'BUY', entry, self.risk * (self.tp_pips/self.sl_pips), 'WIN', f'{kz}_ASL')
                                exit_idx = j + 1
                                break

            if trade:
                self.trades.append(trade)
                in_trade = True


def main():
    mt5.initialize(login=config.MT5_LOGIN, password=config.MT5_PASSWORD, server=config.MT5_SERVER)

    pairs = [
        ('EUR/USD', 'EURUSD', 0.0001, 10, 20, 3),
        ('GBP/USD', 'GBPUSD', 0.0001, 10, 20, 3),
        ('XAU/USD', 'XAUUSD.s', 0.1, 25, 50, 10),
    ]

    start = datetime(2026, 1, 1)
    end = datetime(2026, 1, 31, 23, 59, 59)

    print("=" * 90)
    print("ICT SCALP - 3 PAIR PORTFOLIO - JANUARY 2026")
    print("EUR/USD, GBP/USD, XAU/USD | M5 | H1 Trend Filter")
    print("=" * 90)
    print()

    all_trades = []
    results = []

    print(f"{'Pair':<12} {'Trades':<8} {'Wins':<8} {'WR%':<8} {'P&L':<12} {'Loss Streak':<12}")
    print("-" * 70)

    for name, sym, pip, sl, tp, sweep in pairs:
        s = Scalp(sym, pip, sl, tp, sweep)
        s.run(start, end)

        if s.trades:
            all_trades.extend(s.trades)
            wins = len([t for t in s.trades if t.result == 'WIN'])
            pnl = sum(t.pnl for t in s.trades)
            wr = wins / len(s.trades) * 100

            ls = 0
            curr = 0
            for t in s.trades:
                if t.result == 'LOSS':
                    curr += 1
                    ls = max(ls, curr)
                else:
                    curr = 0

            results.append({
                'name': name,
                'trades': len(s.trades),
                'wins': wins,
                'wr': wr,
                'pnl': pnl,
                'ls': ls
            })

            print(f"{name:<12} {len(s.trades):<8} {wins:<8} {wr:<8.0f} ${pnl:>+8,.0f}    {ls:<12}")
        else:
            print(f"{name:<12} 0        -        -        $       0    -")

    print("-" * 70)

    if all_trades:
        all_trades.sort(key=lambda x: x.entry_time)
        total = len(all_trades)
        wins = len([t for t in all_trades if t.result == 'WIN'])
        pnl = sum(t.pnl for t in all_trades)
        wr = wins / total * 100

        ls = 0
        curr = 0
        for t in all_trades:
            if t.result == 'LOSS':
                curr += 1
                ls = max(ls, curr)
            else:
                curr = 0

        print(f"{'COMBINED':<12} {total:<8} {wins:<8} {wr:<8.0f} ${pnl:>+8,.0f}    {ls:<12}")
        print("=" * 90)

        # Summary
        print(f"""
  JANUARY 2026 SUMMARY
  --------------------
  Total Trades:       {total}
  Winning Trades:     {wins}
  Losing Trades:      {total - wins}
  Win Rate:           {wr:.1f}%

  Starting Balance:   $10,000.00 per pair ($30,000 total)
  Net Profit:         ${pnl:+,.2f}
  Return:             {pnl/300:+.2f}%

  Max Loss Streak:    {ls}
  Trades per Week:    {total / 4:.1f}
""")

        print("  TRADE LOG - JANUARY 2026")
        print("  " + "-" * 85)
        print(f"  {'#':<3} {'Date':<20} {'Pair':<10} {'Dir':<6} {'Setup':<12} {'Entry':<12} {'Result':<8} {'P&L':<10}")
        print("  " + "-" * 85)

        for i, t in enumerate(all_trades, 1):
            pair = t.pair.replace('.s', '')[:8]
            print(f"  {i:<3} {str(t.entry_time)[:19]:<20} {pair:<10} {t.direction:<6} {t.setup:<12} {t.entry_price:<12.4f} {t.result:<8} ${t.pnl:>+,.0f}")

        print("  " + "=" * 85)

    mt5.shutdown()


if __name__ == "__main__":
    main()
