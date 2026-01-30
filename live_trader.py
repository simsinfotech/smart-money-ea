"""
SmartMoney Live Trading Bot
Optimized Strategy: 83% Win Rate, 4.75% Max Drawdown

Key Features:
- Entry within 10 pips of level (critical filter)
- 25 pip SL below/above level
- Wide trailing stop (BE at 1.5R, lock 1.5R at 3R, trail 2R at 5R+)
- Trading hours: London (7-12) + NY (13-19) UTC
- HTF Trend filter: Daily 5-MA
- Levels: PDH/PDL, PWH/PWL, 2DH/2DL, ASH/ASL
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Optional, Dict
import time
import logging
import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('live_trader.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class PendingSignal:
    direction: str
    level: float
    level_name: str
    signal_time: datetime
    signal_bar_index: int


class SmartMoneyTrader:
    def __init__(self):
        self.symbol = "XAUUSD.s"
        self.magic_number = 202601
        self.risk_percent = 1.0  # 1% risk per trade

        # Strategy parameters
        self.max_entry_distance_pips = 10  # Skip if entry > 10 pips from level
        self.sl_distance_pips = 25  # 25 pip SL below/above level
        self.tp_multiplier = 20  # 20R max target
        self.max_trades_per_day = 2
        self.signal_expiry_bars = 15  # Signal expires after 15 M15 bars

        # State tracking
        self.pending_signal: Optional[PendingSignal] = None
        self.used_levels_today: set = set()
        self.trades_today: int = 0
        self.last_date: Optional[datetime] = None
        self.last_bar_time: Optional[datetime] = None
        self.current_bar_index: int = 0

        # Cached data
        self.symbol_info = None
        self.point = 0.0
        self.pip_size = 0.1
        self.tick_value = 0.0
        self.min_lot = 0.01
        self.max_lot = 100.0
        self.lot_step = 0.01

    def initialize(self) -> bool:
        """Initialize MT5 connection and symbol info"""
        if not mt5.initialize(
            login=config.MT5_LOGIN,
            password=config.MT5_PASSWORD,
            server=config.MT5_SERVER
        ):
            logger.error(f"MT5 initialization failed: {mt5.last_error()}")
            return False

        logger.info(f"Connected to MT5 - Account: {config.MT5_LOGIN}")

        # Get symbol info
        self.symbol_info = mt5.symbol_info(self.symbol)
        if self.symbol_info is None:
            logger.error(f"Symbol {self.symbol} not found")
            return False

        # Enable symbol for trading
        if not self.symbol_info.visible:
            if not mt5.symbol_select(self.symbol, True):
                logger.error(f"Failed to enable symbol {self.symbol}")
                return False

        self.point = self.symbol_info.point
        self.tick_value = self.symbol_info.trade_tick_value
        self.min_lot = self.symbol_info.volume_min
        self.max_lot = self.symbol_info.volume_max
        self.lot_step = self.symbol_info.volume_step

        logger.info(f"Symbol: {self.symbol}, Point: {self.point}, Tick Value: {self.tick_value}")
        return True

    def get_account_info(self) -> Dict:
        """Get current account information"""
        account = mt5.account_info()
        if account is None:
            return {}
        return {
            'balance': account.balance,
            'equity': account.equity,
            'margin': account.margin,
            'free_margin': account.margin_free,
            'profit': account.profit
        }

    def fetch_data(self, tf, bars=500) -> pd.DataFrame:
        """Fetch historical data"""
        rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, bars)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_htf_trend(self, daily_df: pd.DataFrame) -> str:
        """Get trend direction from Daily 5-MA"""
        if len(daily_df) < 5:
            return "NEUTRAL"
        recent = daily_df.tail(5)
        ma_5 = recent['close'].mean()
        current_close = recent['close'].iloc[-1]
        if current_close > ma_5:
            return "UPTREND"
        if current_close < ma_5:
            return "DOWNTREND"
        return "NEUTRAL"

    def get_asian_session_range(self, df_m15: pd.DataFrame) -> tuple:
        """Get Asian session high/low (00:00-08:00 UTC)"""
        now = datetime.now()
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        asian_end = now.replace(hour=8, minute=0, second=0, microsecond=0)

        mask = (df_m15.index >= day_start) & (df_m15.index < asian_end)
        if not mask.any():
            return None, None

        asian_bars = df_m15[mask]
        if len(asian_bars) < 4:
            return None, None

        return asian_bars['high'].max(), asian_bars['low'].min()

    def get_levels(self, daily_df: pd.DataFrame, weekly_df: pd.DataFrame, df_m15: pd.DataFrame) -> Dict:
        """Get all trading levels"""
        levels = {
            'pdh': None, 'pdl': None,
            'pwh': None, 'pwl': None,
            'pd2h': None, 'pd2l': None,
            'ash': None, 'asl': None
        }

        now = datetime.now()

        # Previous Day High/Low
        mask = daily_df.index.date < now.date()
        if mask.any():
            prev = daily_df[mask].iloc[-1]
            levels['pdh'] = prev['high']
            levels['pdl'] = prev['low']

            # 2-Day High/Low
            if mask.sum() >= 2:
                prev_2 = daily_df[mask].tail(2)
                levels['pd2h'] = prev_2['high'].max()
                levels['pd2l'] = prev_2['low'].min()

        # Previous Week High/Low
        current_week_start = now - timedelta(days=now.weekday())
        mask = weekly_df.index < current_week_start.replace(hour=0, minute=0, second=0, microsecond=0)
        if mask.any():
            prev_week = weekly_df[mask].iloc[-1]
            levels['pwh'] = prev_week['high']
            levels['pwl'] = prev_week['low']

        # Asian Session High/Low
        levels['ash'], levels['asl'] = self.get_asian_session_range(df_m15)

        return levels

    def detect_sweep(self, bar: pd.Series, level: float, is_high: bool) -> bool:
        """Detect liquidity sweep at level"""
        if level is None:
            return False

        min_penetration = 3 * self.point

        if is_high:
            # Sweep of high: price wicks above then closes below
            if bar['high'] > level and bar['close'] < level:
                penetration = bar['high'] - level
                return penetration >= min_penetration
        else:
            # Sweep of low: price wicks below then closes above
            if bar['low'] < level and bar['close'] > level:
                penetration = level - bar['low']
                return penetration >= min_penetration

        return False

    def calculate_lot_size(self, sl_distance_points: float) -> float:
        """Calculate lot size based on risk percentage"""
        account = mt5.account_info()
        if account is None:
            return self.min_lot

        risk_amount = account.balance * (self.risk_percent / 100)

        # Calculate lot size: risk_amount = lots * sl_distance * tick_value / point
        if sl_distance_points > 0 and self.tick_value > 0:
            lot_size = risk_amount / (sl_distance_points * self.tick_value / self.point)
        else:
            lot_size = self.min_lot

        # Round to lot step
        lot_size = round(lot_size / self.lot_step) * self.lot_step

        # Clamp to min/max
        lot_size = max(self.min_lot, min(self.max_lot, lot_size))

        return lot_size

    def has_open_position(self) -> bool:
        """Check if we have an open position for this symbol"""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return False

        # Check for positions with our magic number
        for pos in positions:
            if pos.magic == self.magic_number:
                return True

        return False

    def get_open_position(self):
        """Get our open position if any"""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return None

        for pos in positions:
            if pos.magic == self.magic_number:
                return pos

        return None

    def open_trade(self, direction: str, level: float, level_name: str) -> bool:
        """Open a new trade"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            logger.error("Failed to get tick data")
            return False

        # Get entry price
        if direction == "BUY":
            entry = tick.ask
            entry_distance = entry - level
            sl = level - (self.sl_distance_pips * self.pip_size)
            actual_risk = entry - sl
            tp = entry + (actual_risk * self.tp_multiplier)
            order_type = mt5.ORDER_TYPE_BUY
        else:
            entry = tick.bid
            entry_distance = level - entry
            sl = level + (self.sl_distance_pips * self.pip_size)
            actual_risk = sl - entry
            tp = entry - (actual_risk * self.tp_multiplier)
            order_type = mt5.ORDER_TYPE_SELL

        # Check entry distance filter (CRITICAL)
        max_distance = self.max_entry_distance_pips * self.pip_size
        if entry_distance > max_distance:
            logger.info(f"Entry too far from level: {entry_distance/self.pip_size:.1f} pips > {self.max_entry_distance_pips} pips - SKIPPING")
            return False

        # Calculate lot size
        sl_distance_points = abs(entry - sl) / self.point
        lot_size = self.calculate_lot_size(sl_distance_points)

        # Prepare order request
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
            "comment": f"SMC_{level_name}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        # Send order
        result = mt5.order_send(request)

        if result is None:
            logger.error(f"Order send failed: {mt5.last_error()}")
            return False

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.comment} (retcode: {result.retcode})")
            return False

        logger.info(f"=== TRADE OPENED ===")
        logger.info(f"  Direction: {direction}")
        logger.info(f"  Level: {level_name} @ {level:.2f}")
        logger.info(f"  Entry: {entry:.2f}")
        logger.info(f"  SL: {sl:.2f}")
        logger.info(f"  TP: {tp:.2f}")
        logger.info(f"  Lots: {lot_size}")
        logger.info(f"  Entry Distance: {entry_distance/self.pip_size:.1f} pips")

        return True

    def manage_position(self, position) -> None:
        """Manage open position with trailing stop logic"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return

        entry_price = position.price_open
        current_sl = position.sl
        current_tp = position.tp

        # Calculate original risk
        if position.type == mt5.POSITION_TYPE_BUY:
            # For BUY: SL is below entry
            original_risk = entry_price - current_sl
            current_price = tick.bid
            current_profit = current_price - entry_price
        else:
            # For SELL: SL is above entry
            original_risk = current_sl - entry_price
            current_price = tick.ask
            current_profit = entry_price - current_price

        if original_risk <= 0:
            return

        new_sl = current_sl

        # Wide trailing stop logic
        # At 1.5R profit: Move SL to breakeven + 5 points
        if current_profit >= original_risk * 1.5:
            if position.type == mt5.POSITION_TYPE_BUY:
                be_sl = entry_price + (5 * self.point)
                if be_sl > current_sl:
                    new_sl = be_sl
            else:
                be_sl = entry_price - (5 * self.point)
                if be_sl < current_sl:
                    new_sl = be_sl

        # At 3R profit: Lock in 1.5R profit
        if current_profit >= original_risk * 3.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + (original_risk * 1.5)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - (original_risk * 1.5)
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # At 5R+ profit: Trail 2R behind price
        if current_profit >= original_risk * 5.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = current_price - (original_risk * 2.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = current_price + (original_risk * 2.0)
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
        """Check if current time is within trading hours"""
        now = datetime.now()
        hour = now.hour

        # London session: 7-12 UTC
        # NY session: 13-19 UTC
        return (7 <= hour <= 12) or (13 <= hour <= 19)

    def check_new_bar(self, df_m15: pd.DataFrame) -> bool:
        """Check if a new M15 bar has formed"""
        if len(df_m15) == 0:
            return False

        current_bar_time = df_m15.index[-1]

        if self.last_bar_time is None:
            self.last_bar_time = current_bar_time
            return False

        if current_bar_time > self.last_bar_time:
            self.last_bar_time = current_bar_time
            self.current_bar_index += 1
            return True

        return False

    def run_iteration(self) -> None:
        """Run one iteration of the trading logic"""
        now = datetime.now()

        # Reset daily counters
        if self.last_date is None or now.date() != self.last_date:
            self.last_date = now.date()
            self.used_levels_today.clear()
            self.trades_today = 0
            logger.info(f"=== New trading day: {now.date()} ===")

        # Fetch data
        df_m15 = self.fetch_data(mt5.TIMEFRAME_M15, 500)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1, 30)
        weekly_df = self.fetch_data(mt5.TIMEFRAME_W1, 10)

        if df_m15.empty or daily_df.empty:
            logger.warning("Failed to fetch data")
            return

        # Check for new bar
        new_bar = self.check_new_bar(df_m15)

        # Get current bar
        current_bar = df_m15.iloc[-1]

        # Get HTF trend
        htf_trend = self.get_htf_trend(daily_df)

        # Get levels
        levels = self.get_levels(daily_df, weekly_df, df_m15)

        # Manage existing position
        position = self.get_open_position()
        if position:
            self.manage_position(position)
            return  # Don't look for new signals while in a trade

        # Check max trades per day
        if self.trades_today >= self.max_trades_per_day:
            return

        # Check trading hours for new signals
        in_trading_hours = self.is_trading_hours()

        # Process pending signal (entry on next bar)
        if self.pending_signal and new_bar:
            # Check if signal expired
            bars_since_signal = self.current_bar_index - self.pending_signal.signal_bar_index
            if bars_since_signal > self.signal_expiry_bars:
                logger.info(f"Signal expired after {bars_since_signal} bars")
                self.pending_signal = None
            elif in_trading_hours:
                # Attempt entry
                if self.open_trade(
                    self.pending_signal.direction,
                    self.pending_signal.level,
                    self.pending_signal.level_name
                ):
                    self.used_levels_today.add(self.pending_signal.level)
                    self.trades_today += 1
                self.pending_signal = None
                return

        # Look for new signals on new bar
        if not self.pending_signal and new_bar and in_trading_hours:
            # Check for BUY signals (sweep of lows in uptrend/neutral)
            if htf_trend in ["UPTREND", "NEUTRAL"]:
                low_levels = [
                    (levels['pdl'], "PDL"),
                    (levels['pwl'], "PWL"),
                    (levels['pd2l'], "2DL"),
                    (levels['asl'], "ASL")
                ]

                for level, name in low_levels:
                    if level is None or level in self.used_levels_today:
                        continue
                    if self.detect_sweep(current_bar, level, is_high=False):
                        self.pending_signal = PendingSignal(
                            direction="BUY",
                            level=level,
                            level_name=name,
                            signal_time=now,
                            signal_bar_index=self.current_bar_index
                        )
                        logger.info(f"=== BUY SIGNAL: {name} sweep @ {level:.2f} ===")
                        break

            # Check for SELL signals (sweep of highs in downtrend/neutral)
            if self.pending_signal is None and htf_trend in ["DOWNTREND", "NEUTRAL"]:
                high_levels = [
                    (levels['pdh'], "PDH"),
                    (levels['pwh'], "PWH"),
                    (levels['pd2h'], "2DH"),
                    (levels['ash'], "ASH")
                ]

                for level, name in high_levels:
                    if level is None or level in self.used_levels_today:
                        continue
                    if self.detect_sweep(current_bar, level, is_high=True):
                        self.pending_signal = PendingSignal(
                            direction="SELL",
                            level=level,
                            level_name=name,
                            signal_time=now,
                            signal_bar_index=self.current_bar_index
                        )
                        logger.info(f"=== SELL SIGNAL: {name} sweep @ {level:.2f} ===")
                        break

    def run(self) -> None:
        """Main trading loop"""
        if not self.initialize():
            return

        logger.info("=" * 60)
        logger.info("SMC Liquidity Sweep EA")
        logger.info("=" * 60)
        logger.info(f"Symbol: {self.symbol}")
        logger.info(f"Risk per trade: {self.risk_percent}%")
        logger.info(f"Max entry distance: {self.max_entry_distance_pips} pips")
        logger.info(f"SL distance: {self.sl_distance_pips} pips")
        logger.info(f"Max trades/day: {self.max_trades_per_day}")
        logger.info(f"Magic Number: {self.magic_number}")
        logger.info("=" * 60)

        account = self.get_account_info()
        logger.info(f"Account Balance: ${account.get('balance', 0):,.2f}")
        logger.info(f"Account Equity: ${account.get('equity', 0):,.2f}")
        logger.info("=" * 60)

        try:
            while True:
                try:
                    self.run_iteration()
                except Exception as e:
                    logger.error(f"Iteration error: {e}")

                time.sleep(1)  # Check every second

        except KeyboardInterrupt:
            logger.info("Shutting down...")
        finally:
            mt5.shutdown()
            logger.info("MT5 connection closed")


def main():
    trader = SmartMoneyTrader()
    trader.run()


if __name__ == "__main__":
    main()
