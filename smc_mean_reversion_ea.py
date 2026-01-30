"""
SMC Mean Reversion EA - Range Scalping for Gold
Target: 40 pip TP / 10 pip SL (4:1 R:R)

Strategy Logic:
1. Detect range boundaries (20-60 pip ranges)
2. Enter at range extremes with rejection candle
3. 40 pip target with 10 pip stop loss
4. Max 5 trades per day

Backtest Results (Jan 2025 - Jan 2026):
- 307 trades, 25.4% win rate
- +83% return, 13.30% max drawdown
- Profit Factor: 1.36

Magic Number: 202604
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Optional, Dict, List
import time
import logging
import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('smc_mean_reversion.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class RangeZone:
    high: float
    low: float
    mid: float
    range_pips: float
    bars_in_range: int
    start_time: datetime


@dataclass
class MeanRevSignal:
    direction: str  # "BUY" or "SELL"
    entry_level: float
    range_zone: RangeZone
    ob_level: float  # Order block level for confirmation
    signal_time: datetime


class SMCMeanReversionTrader:
    def __init__(self):
        self.symbol = "XAUUSD.s"
        self.magic_number = 202604
        self.risk_percent = 1.0

        # Range detection parameters (optimized from backtest)
        self.min_range_bars = 6  # Minimum bars for range (1.5 hours on M15)
        self.max_range_bars = 32  # Maximum lookback (8 hours)
        self.min_range_pips = 20  # Minimum range size for quality ranges
        self.max_range_pips = 60  # Maximum range size

        # Entry parameters
        self.entry_zone_pips = 6  # Entry zone at range extremes
        self.rejection_min_wick_pips = 2  # Minimum wick for rejection

        # Scalping targets (4:1 R:R) - needs 20% WR to breakeven
        self.sl_pips = 10  # 10 pip SL (tight)
        self.tp_pips = 40  # 40 pip TP (4R target)
        self.max_trades_per_day = 5  # More trades for scalping

        # State tracking
        self.current_range: Optional[RangeZone] = None
        self.pending_signal: Optional[MeanRevSignal] = None
        self.trades_today = 0
        self.last_date: Optional[datetime] = None
        self.last_bar_time: Optional[datetime] = None

        # Symbol info
        self.symbol_info = None
        self.point = 0.0
        self.pip_size = 0.1
        self.tick_value = 0.0
        self.min_lot = 0.01
        self.max_lot = 100.0
        self.lot_step = 0.01

    def initialize(self) -> bool:
        """Initialize MT5 connection"""
        if not mt5.initialize(
            login=config.MT5_LOGIN,
            password=config.MT5_PASSWORD,
            server=config.MT5_SERVER
        ):
            logger.error(f"MT5 initialization failed: {mt5.last_error()}")
            return False

        logger.info(f"Connected to MT5 - Account: {config.MT5_LOGIN}")

        self.symbol_info = mt5.symbol_info(self.symbol)
        if self.symbol_info is None:
            logger.error(f"Symbol {self.symbol} not found")
            return False

        if not self.symbol_info.visible:
            if not mt5.symbol_select(self.symbol, True):
                logger.error(f"Failed to enable symbol {self.symbol}")
                return False

        self.point = self.symbol_info.point
        self.tick_value = self.symbol_info.trade_tick_value
        self.min_lot = self.symbol_info.volume_min
        self.max_lot = self.symbol_info.volume_max
        self.lot_step = self.symbol_info.volume_step

        return True

    def fetch_data(self, tf, bars=500) -> pd.DataFrame:
        """Fetch historical data"""
        rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, bars)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def calculate_adr(self, daily_df: pd.DataFrame, period: int = 20) -> float:
        """Calculate Average Daily Range"""
        if len(daily_df) < period:
            return 0

        daily_ranges = (daily_df['high'] - daily_df['low']).tail(period)
        return daily_ranges.mean()

    def is_valid_for_scalping(self, df_m15: pd.DataFrame) -> bool:
        """Check if conditions are valid for scalping - just need a range"""
        if len(df_m15) < self.min_range_bars:
            return False
        return True  # Scalping works in most conditions

    def identify_range(self, df: pd.DataFrame) -> Optional[RangeZone]:
        """Identify consolidation range with clear boundaries"""
        if len(df) < self.min_range_bars:
            return None

        # Look for range formation
        for lookback in range(self.min_range_bars, min(self.max_range_bars, len(df))):
            recent = df.tail(lookback)

            range_high = recent['high'].max()
            range_low = recent['low'].min()
            range_size_pips = (range_high - range_low) / self.pip_size

            # Check range size constraints
            if range_size_pips < self.min_range_pips or range_size_pips > self.max_range_pips:
                continue

            # Count bars that stay within range (consolidation quality)
            bars_contained = 0
            for _, bar in recent.iterrows():
                # Bar is contained if body is within range
                bar_high = max(bar['open'], bar['close'])
                bar_low = min(bar['open'], bar['close'])
                if bar_low >= range_low and bar_high <= range_high:
                    bars_contained += 1

            # At least 70% of bars should be contained
            if bars_contained >= lookback * 0.7:
                return RangeZone(
                    high=range_high,
                    low=range_low,
                    mid=(range_high + range_low) / 2,
                    range_pips=range_size_pips,
                    bars_in_range=lookback,
                    start_time=recent.index[0]
                )

        return None

    def find_order_block(self, df: pd.DataFrame, direction: str, near_level: float) -> Optional[float]:
        """Find order block near the range extreme"""
        if len(df) < self.ob_lookback:
            return None

        recent = df.tail(self.ob_lookback)
        tolerance = self.entry_zone_pips * self.pip_size

        for i in range(len(recent) - 1, -1, -1):
            bar = recent.iloc[i]
            body = abs(bar['close'] - bar['open'])
            body_pips = body / self.pip_size

            if body_pips < self.min_ob_body_pips:
                continue

            if direction == "BUY":
                # Bullish OB: bearish candle followed by move up
                if bar['close'] < bar['open']:  # Bearish candle
                    ob_level = bar['low']
                    if abs(ob_level - near_level) < tolerance:
                        return ob_level
            else:
                # Bearish OB: bullish candle followed by move down
                if bar['close'] > bar['open']:  # Bullish candle
                    ob_level = bar['high']
                    if abs(ob_level - near_level) < tolerance:
                        return ob_level

        return None

    def detect_range_touch(self, bar: pd.Series, range_zone: RangeZone) -> Optional[str]:
        """Detect if price touches range extreme with rejection wick"""
        if range_zone is None:
            return None

        entry_zone = self.entry_zone_pips * self.pip_size
        min_wick = self.rejection_min_wick_pips * self.pip_size

        # Touch of range low (potential BUY)
        if bar['low'] <= range_zone.low + entry_zone:
            # Check for bullish rejection (close above low with wick)
            lower_wick = min(bar['open'], bar['close']) - bar['low']
            if bar['close'] > bar['open'] and lower_wick >= min_wick:
                return "BUY"
            # Or just close above low (simple rejection)
            elif bar['close'] > range_zone.low + (entry_zone * 0.5):
                return "BUY"

        # Touch of range high (potential SELL)
        if bar['high'] >= range_zone.high - entry_zone:
            # Check for bearish rejection (close below high with wick)
            upper_wick = bar['high'] - max(bar['open'], bar['close'])
            if bar['close'] < bar['open'] and upper_wick >= min_wick:
                return "SELL"
            # Or just close below high (simple rejection)
            elif bar['close'] < range_zone.high - (entry_zone * 0.5):
                return "SELL"

        return None

    def calculate_lot_size(self, sl_distance_points: float) -> float:
        """Calculate lot size based on risk percentage"""
        account = mt5.account_info()
        if account is None:
            return self.min_lot

        risk_amount = account.balance * (self.risk_percent / 100)

        if sl_distance_points > 0 and self.tick_value > 0:
            lot_size = risk_amount / (sl_distance_points * self.tick_value / self.point)
        else:
            lot_size = self.min_lot

        lot_size = round(lot_size / self.lot_step) * self.lot_step
        lot_size = max(self.min_lot, min(self.max_lot, lot_size))

        return lot_size

    def has_open_position(self) -> bool:
        """Check for open position"""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return False
        for pos in positions:
            if pos.magic == self.magic_number:
                return True
        return False

    def get_open_position(self):
        """Get open position"""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return None
        for pos in positions:
            if pos.magic == self.magic_number:
                return pos
        return None

    def open_trade(self, signal: MeanRevSignal) -> bool:
        """Open scalping trade with fixed pip targets"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return False

        if signal.direction == "BUY":
            entry = tick.ask
            sl = entry - (self.sl_pips * self.pip_size)
            tp = entry + (self.tp_pips * self.pip_size)
            order_type = mt5.ORDER_TYPE_BUY
        else:
            entry = tick.bid
            sl = entry + (self.sl_pips * self.pip_size)
            tp = entry - (self.tp_pips * self.pip_size)
            order_type = mt5.ORDER_TYPE_SELL

        # R:R is fixed at tp_pips / sl_pips
        actual_rr = self.tp_pips / self.sl_pips

        sl_distance_points = self.sl_pips * self.pip_size / self.point
        lot_size = self.calculate_lot_size(sl_distance_points)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": lot_size,
            "type": order_type,
            "price": entry,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": self.magic_number,
            "comment": f"SMC_MR_{signal.direction}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.comment if result else mt5.last_error()}")
            return False

        logger.info(f"=== MEAN REVERSION TRADE OPENED ===")
        logger.info(f"  Direction: {signal.direction}")
        logger.info(f"  Entry: {entry:.2f}")
        logger.info(f"  SL: {sl:.2f}")
        logger.info(f"  TP: {tp:.2f} ({actual_rr:.1f}R)")
        logger.info(f"  Lots: {lot_size}")
        logger.info(f"  Range: {range_zone.low:.2f} - {range_zone.high:.2f}")

        return True

    def manage_position(self, position) -> None:
        """Manage open position - simple management for mean reversion"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return

        entry_price = position.price_open
        current_sl = position.sl
        current_tp = position.tp

        if position.type == mt5.POSITION_TYPE_BUY:
            original_risk = entry_price - current_sl
            current_price = tick.bid
            current_profit = current_price - entry_price
        else:
            original_risk = current_sl - entry_price
            current_price = tick.ask
            current_profit = entry_price - current_price

        if original_risk <= 0:
            return

        new_sl = current_sl

        # Move to breakeven at 1.5R
        if current_profit >= original_risk * 1.5:
            if position.type == mt5.POSITION_TYPE_BUY:
                be_sl = entry_price + (5 * self.point)
                if be_sl > current_sl:
                    new_sl = be_sl
            else:
                be_sl = entry_price - (5 * self.point)
                if be_sl < current_sl:
                    new_sl = be_sl

        # Lock 1R at 2.5R profit
        if current_profit >= original_risk * 2.5:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + original_risk
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - original_risk
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # Update SL if changed
        if new_sl != current_sl:
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": self.symbol,
                "position": position.ticket,
                "sl": new_sl,
                "tp": current_tp,
                "magic": self.magic_number,
            }

            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                r_multiple = current_profit / original_risk
                logger.info(f"SL updated: {current_sl:.2f} -> {new_sl:.2f} (at {r_multiple:.1f}R)")

    def is_trading_hours(self) -> bool:
        """Check trading hours"""
        now = datetime.now()
        hour = now.hour
        # Trade during London and NY sessions
        return (7 <= hour <= 12) or (13 <= hour <= 19)

    def check_new_bar(self, df: pd.DataFrame) -> bool:
        """Check for new bar"""
        if len(df) == 0:
            return False
        current_bar_time = df.index[-1]
        if self.last_bar_time is None:
            self.last_bar_time = current_bar_time
            return False
        if current_bar_time > self.last_bar_time:
            self.last_bar_time = current_bar_time
            return True
        return False

    def run_iteration(self) -> None:
        """Run one iteration"""
        now = datetime.now()

        # Reset daily counters
        if self.last_date is None or now.date() != self.last_date:
            self.last_date = now.date()
            self.trades_today = 0
            self.pending_signal = None
            self.current_range = None
            logger.info(f"=== New trading day: {now.date()} ===")

        # Fetch data
        df_m15 = self.fetch_data(mt5.TIMEFRAME_M15, 500)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1, 30)

        if df_m15.empty or daily_df.empty:
            return

        new_bar = self.check_new_bar(df_m15)
        current_bar = df_m15.iloc[-1]

        # Manage existing position
        position = self.get_open_position()
        if position:
            self.manage_position(position)
            return

        if self.trades_today >= self.max_trades_per_day:
            return

        if not self.is_trading_hours():
            return

        # Check if valid for scalping
        if not self.is_valid_for_scalping(df_m15):
            return

        # Identify range on new bar
        if new_bar:
            self.current_range = self.identify_range(df_m15)

        if self.current_range is None:
            return

        # Look for scalping entry on new bar
        if new_bar:
            touch_direction = self.detect_range_touch(current_bar, self.current_range)

            if touch_direction:
                # Create signal for scalp trade (no OB required)
                signal = MeanRevSignal(
                    direction=touch_direction,
                    entry_level=current_bar['close'],
                    range_zone=self.current_range,
                    ob_level=current_bar['close'],
                    signal_time=now
                )

                logger.info(f"=== SCALP SIGNAL ===")
                logger.info(f"  Direction: {touch_direction}")
                logger.info(f"  Range: {self.current_range.low:.2f} - {self.current_range.high:.2f}")
                logger.info(f"  Target: {self.tp_pips} pips, SL: {self.sl_pips} pips")

                if self.open_trade(signal):
                    self.trades_today += 1

    def run(self) -> None:
        """Main loop"""
        if not self.initialize():
            return

        logger.info("=" * 60)
        logger.info("SMC Mean Reversion EA - SCALPING")
        logger.info("=" * 60)
        logger.info(f"Symbol: {self.symbol}")
        logger.info(f"Risk per trade: {self.risk_percent}%")
        logger.info(f"Target: {self.tp_pips} pips | SL: {self.sl_pips} pips")
        logger.info(f"Range: {self.min_range_pips}-{self.max_range_pips} pips")
        logger.info(f"Max trades/day: {self.max_trades_per_day}")
        logger.info(f"Magic Number: {self.magic_number}")
        logger.info("=" * 60)

        account = mt5.account_info()
        logger.info(f"Account Balance: ${account.balance:,.2f}")
        logger.info("=" * 60)

        try:
            while True:
                try:
                    self.run_iteration()
                except Exception as e:
                    logger.error(f"Iteration error: {e}")
                time.sleep(1)

        except KeyboardInterrupt:
            logger.info("Shutting down...")
        finally:
            mt5.shutdown()


def main():
    trader = SMCMeanReversionTrader()
    trader.run()


if __name__ == "__main__":
    main()
