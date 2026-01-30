"""
SMC Breakout EA - Swing Trading
Target: 10:1 to 20:1 Risk:Reward

Strategy Logic:
1. Identify consolidation/range (Asian session or multi-day)
2. Wait for Break of Structure (BOS) with momentum
3. Enter on pullback to the broken level (flip zone)
4. Wide trailing stop for maximum profit capture

Key Concepts:
- Break of Structure (BOS)
- Order Block entry
- Flip Zone (resistance becomes support and vice versa)
- Momentum confirmation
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
        logging.FileHandler('smc_breakout.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class BreakoutSignal:
    direction: str  # "BUY" or "SELL"
    breakout_level: float  # The level that was broken
    entry_zone_high: float  # Upper bound of entry zone
    entry_zone_low: float  # Lower bound of entry zone
    signal_time: datetime
    momentum_confirmed: bool


@dataclass
class RangeZone:
    high: float
    low: float
    start_time: datetime
    end_time: datetime
    bars_in_range: int


class SMCBreakoutTrader:
    def __init__(self):
        self.symbol = "XAUUSD.s"
        self.magic_number = 202602
        self.risk_percent = 1.0  # 1% risk per trade

        # Breakout parameters
        self.min_range_bars = 8  # Minimum bars for valid range (2 hours on M15)
        self.max_range_bars = 48  # Maximum bars (12 hours)
        self.min_range_size_pips = 30  # Minimum range size
        self.max_range_size_pips = 150  # Maximum range size
        self.breakout_buffer_pips = 3  # Buffer beyond range for valid breakout
        self.pullback_zone_pips = 15  # Entry zone size for pullback

        # Risk management
        self.sl_buffer_pips = 10  # SL beyond the range
        self.min_rr = 10  # Minimum 10:1
        self.max_rr = 20  # Maximum 20:1 target
        self.max_trades_per_day = 1  # Swing trading = fewer trades

        # State tracking
        self.pending_signal: Optional[BreakoutSignal] = None
        self.current_range: Optional[RangeZone] = None
        self.trades_today: int = 0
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

    def get_htf_trend(self, daily_df: pd.DataFrame) -> str:
        """Get Daily trend direction"""
        if len(daily_df) < 10:
            return "NEUTRAL"

        # Use 10-day MA for swing trading
        ma_10 = daily_df['close'].tail(10).mean()
        current_close = daily_df['close'].iloc[-1]
        prev_close = daily_df['close'].iloc[-2]

        # Trend + momentum
        if current_close > ma_10 and current_close > prev_close:
            return "UPTREND"
        if current_close < ma_10 and current_close < prev_close:
            return "DOWNTREND"
        return "NEUTRAL"

    def identify_range(self, df: pd.DataFrame) -> Optional[RangeZone]:
        """Identify consolidation range"""
        if len(df) < self.min_range_bars:
            return None

        # Look back for range formation
        for lookback in range(self.min_range_bars, min(self.max_range_bars, len(df))):
            recent = df.tail(lookback)

            range_high = recent['high'].max()
            range_low = recent['low'].min()
            range_size = (range_high - range_low) / self.pip_size

            # Check if range is valid size
            if range_size < self.min_range_size_pips or range_size > self.max_range_size_pips:
                continue

            # Check if price is consolidating (most bars within range)
            bars_in_range = 0
            for _, bar in recent.iterrows():
                bar_range = bar['high'] - bar['low']
                bar_mid = (bar['high'] + bar['low']) / 2
                range_mid = (range_high + range_low) / 2

                # Bar should be relatively small and within range
                if bar_range < (range_high - range_low) * 0.5:
                    if range_low <= bar_mid <= range_high:
                        bars_in_range += 1

            # At least 60% of bars should be consolidating
            if bars_in_range >= lookback * 0.6:
                return RangeZone(
                    high=range_high,
                    low=range_low,
                    start_time=recent.index[0],
                    end_time=recent.index[-1],
                    bars_in_range=bars_in_range
                )

        return None

    def detect_breakout(self, bar: pd.Series, range_zone: RangeZone, htf_trend: str) -> Optional[BreakoutSignal]:
        """Detect valid breakout from range"""
        if range_zone is None:
            return None

        buffer = self.breakout_buffer_pips * self.pip_size
        pullback_zone = self.pullback_zone_pips * self.pip_size

        # Bullish breakout - price closes above range high
        if htf_trend in ["UPTREND", "NEUTRAL"]:
            if bar['close'] > range_zone.high + buffer:
                # Check for momentum (strong close)
                bar_body = abs(bar['close'] - bar['open'])
                bar_range = bar['high'] - bar['low']
                momentum = bar_body > bar_range * 0.5  # Body > 50% of range

                return BreakoutSignal(
                    direction="BUY",
                    breakout_level=range_zone.high,
                    entry_zone_high=range_zone.high + pullback_zone,
                    entry_zone_low=range_zone.high - (pullback_zone * 0.5),
                    signal_time=bar.name if hasattr(bar, 'name') else datetime.now(),
                    momentum_confirmed=momentum
                )

        # Bearish breakout - price closes below range low
        if htf_trend in ["DOWNTREND", "NEUTRAL"]:
            if bar['close'] < range_zone.low - buffer:
                bar_body = abs(bar['close'] - bar['open'])
                bar_range = bar['high'] - bar['low']
                momentum = bar_body > bar_range * 0.5

                return BreakoutSignal(
                    direction="SELL",
                    breakout_level=range_zone.low,
                    entry_zone_high=range_zone.low + (pullback_zone * 0.5),
                    entry_zone_low=range_zone.low - pullback_zone,
                    signal_time=bar.name if hasattr(bar, 'name') else datetime.now(),
                    momentum_confirmed=momentum
                )

        return None

    def check_pullback_entry(self, signal: BreakoutSignal) -> bool:
        """Check if price has pulled back to entry zone"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return False

        current_price = (tick.bid + tick.ask) / 2

        if signal.direction == "BUY":
            # Price should pull back to the broken level
            return signal.entry_zone_low <= current_price <= signal.entry_zone_high
        else:
            return signal.entry_zone_low <= current_price <= signal.entry_zone_high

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

    def open_trade(self, signal: BreakoutSignal, range_zone: RangeZone) -> bool:
        """Open breakout trade"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return False

        if signal.direction == "BUY":
            entry = tick.ask
            sl = range_zone.low - (self.sl_buffer_pips * self.pip_size)
            risk = entry - sl
            tp = entry + (risk * self.max_rr)  # 20R target
            order_type = mt5.ORDER_TYPE_BUY
        else:
            entry = tick.bid
            sl = range_zone.high + (self.sl_buffer_pips * self.pip_size)
            risk = sl - entry
            tp = entry - (risk * self.max_rr)
            order_type = mt5.ORDER_TYPE_SELL

        # Calculate lot size
        sl_distance_points = abs(entry - sl) / self.point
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
            "comment": f"SMC_BRK_{signal.direction}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.comment if result else mt5.last_error()}")
            return False

        rr_ratio = abs(tp - entry) / abs(entry - sl)
        logger.info(f"=== BREAKOUT TRADE OPENED ===")
        logger.info(f"  Direction: {signal.direction}")
        logger.info(f"  Entry: {entry:.2f}")
        logger.info(f"  SL: {sl:.2f} (below range)")
        logger.info(f"  TP: {tp:.2f} ({rr_ratio:.0f}R)")
        logger.info(f"  Lots: {lot_size}")
        logger.info(f"  Range: {range_zone.low:.2f} - {range_zone.high:.2f}")

        return True

    def manage_position(self, position) -> None:
        """Manage open position with wide trailing stop"""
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

        # Wide trailing for swing trades
        # At 3R: Move to breakeven
        if current_profit >= original_risk * 3.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                be_sl = entry_price + (10 * self.point)
                if be_sl > current_sl:
                    new_sl = be_sl
            else:
                be_sl = entry_price - (10 * self.point)
                if be_sl < current_sl:
                    new_sl = be_sl

        # At 5R: Lock 2R profit
        if current_profit >= original_risk * 5.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + (original_risk * 2.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - (original_risk * 2.0)
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # At 10R: Lock 5R profit
        if current_profit >= original_risk * 10.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + (original_risk * 5.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - (original_risk * 5.0)
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # At 15R+: Trail 3R behind price
        if current_profit >= original_risk * 15.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = current_price - (original_risk * 3.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = current_price + (original_risk * 3.0)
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
        """Check trading hours - swing trading uses wider window"""
        now = datetime.now()
        hour = now.hour
        # Trade during London and NY overlap for best breakouts
        return 7 <= hour <= 20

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
        htf_trend = self.get_htf_trend(daily_df)

        # Manage existing position
        position = self.get_open_position()
        if position:
            self.manage_position(position)
            return

        if self.trades_today >= self.max_trades_per_day:
            return

        if not self.is_trading_hours():
            return

        # Check for pullback entry on pending signal
        if self.pending_signal:
            if self.check_pullback_entry(self.pending_signal):
                if self.open_trade(self.pending_signal, self.current_range):
                    self.trades_today += 1
                self.pending_signal = None
                self.current_range = None
                return

            # Expire signal after 4 hours (16 M15 bars)
            time_since_signal = now - self.pending_signal.signal_time
            if time_since_signal.total_seconds() > 4 * 3600:
                logger.info("Breakout signal expired")
                self.pending_signal = None

        # Look for new breakout on new bar
        if new_bar and not self.pending_signal:
            # Identify range
            self.current_range = self.identify_range(df_m15)

            if self.current_range:
                # Check for breakout
                signal = self.detect_breakout(current_bar, self.current_range, htf_trend)

                if signal and signal.momentum_confirmed:
                    self.pending_signal = signal
                    logger.info(f"=== BREAKOUT DETECTED ===")
                    logger.info(f"  Direction: {signal.direction}")
                    logger.info(f"  Breakout Level: {signal.breakout_level:.2f}")
                    logger.info(f"  Entry Zone: {signal.entry_zone_low:.2f} - {signal.entry_zone_high:.2f}")
                    logger.info(f"  Waiting for pullback...")

    def run(self) -> None:
        """Main loop"""
        if not self.initialize():
            return

        logger.info("=" * 60)
        logger.info("SMC Breakout EA")
        logger.info("=" * 60)
        logger.info(f"Symbol: {self.symbol}")
        logger.info(f"Risk per trade: {self.risk_percent}%")
        logger.info(f"Target R:R: {self.min_rr}:1 to {self.max_rr}:1")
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
    trader = SMCBreakoutTrader()
    trader.run()


if __name__ == "__main__":
    main()
