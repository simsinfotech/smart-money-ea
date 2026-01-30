"""
SMC Breakout EA - Multi-Pair Version
Supports: EURUSD, GBPUSD, USDCAD, USDCHF

Strategy Logic:
1. Identify consolidation/range
2. Wait for Break of Structure (BOS) with momentum
3. Enter on pullback to the broken level (flip zone)
4. Wide trailing stop for maximum profit capture

Adjusted for forex pair volatility and pip sizes
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Optional, Dict
import time
import logging
import config
from symbol_config import (
    SYMBOL_CONFIG, FOREX_PAIRS, get_magic_number,
    get_symbol_config, get_correlated_symbols
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('smc_breakout_multi.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class BreakoutSignal:
    symbol: str
    direction: str
    breakout_level: float
    entry_zone_high: float
    entry_zone_low: float
    signal_time: datetime
    momentum_confirmed: bool


@dataclass
class RangeZone:
    high: float
    low: float
    start_time: datetime
    end_time: datetime
    bars_in_range: int


@dataclass
class SymbolState:
    pending_signal: Optional[BreakoutSignal] = None
    current_range: Optional[RangeZone] = None
    trades_today: int = 0
    last_bar_time: Optional[datetime] = None


class MultiPairBreakoutTrader:
    def __init__(self, symbols: List[str] = None):
        self.symbols = symbols or FOREX_PAIRS
        self.risk_percent = 1.0

        # Breakout parameters
        self.min_range_bars = 8
        self.max_range_bars = 48
        self.breakout_buffer_pips = 2  # Buffer for forex
        self.pullback_zone_pips = 10  # Entry zone for forex

        # Risk management
        self.sl_buffer_pips = 8  # SL beyond range for forex
        self.min_rr = 10
        self.max_rr = 15  # Slightly lower for forex
        self.max_trades_per_day_per_symbol = 1

        # State per symbol
        self.symbol_states: Dict[str, SymbolState] = {s: SymbolState() for s in self.symbols}
        self.symbol_info: Dict[str, any] = {}
        self.last_date: Optional[datetime] = None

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

        for symbol in self.symbols:
            info = mt5.symbol_info(symbol)
            if info is None:
                logger.warning(f"Symbol {symbol} not found - skipping")
                continue

            if not info.visible:
                if not mt5.symbol_select(symbol, True):
                    logger.warning(f"Failed to enable {symbol} - skipping")
                    continue

            self.symbol_info[symbol] = info
            logger.info(f"Enabled: {symbol}")

        if not self.symbol_info:
            logger.error("No valid symbols found")
            return False

        return True

    def fetch_data(self, symbol: str, tf, bars=500) -> pd.DataFrame:
        """Fetch historical data"""
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)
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

        ma_10 = daily_df['close'].tail(10).mean()
        current_close = daily_df['close'].iloc[-1]
        prev_close = daily_df['close'].iloc[-2]

        if current_close > ma_10 and current_close > prev_close:
            return "UPTREND"
        if current_close < ma_10 and current_close < prev_close:
            return "DOWNTREND"
        return "NEUTRAL"

    def identify_range(self, symbol: str, df: pd.DataFrame) -> Optional[RangeZone]:
        """Identify consolidation range for symbol"""
        if len(df) < self.min_range_bars:
            return None

        sym_config = get_symbol_config(symbol)
        pip_size = sym_config['pip_size']
        min_range_pips = sym_config['min_range_pips']
        max_range_pips = sym_config['max_range_pips']

        for lookback in range(self.min_range_bars, min(self.max_range_bars, len(df))):
            recent = df.tail(lookback)

            range_high = recent['high'].max()
            range_low = recent['low'].min()
            range_size = (range_high - range_low) / pip_size

            if range_size < min_range_pips or range_size > max_range_pips:
                continue

            # Check consolidation quality
            bars_in_range = 0
            for _, bar in recent.iterrows():
                bar_range = bar['high'] - bar['low']
                bar_mid = (bar['high'] + bar['low']) / 2
                range_mid = (range_high + range_low) / 2

                if bar_range < (range_high - range_low) * 0.5:
                    if range_low <= bar_mid <= range_high:
                        bars_in_range += 1

            if bars_in_range >= lookback * 0.6:
                return RangeZone(
                    high=range_high,
                    low=range_low,
                    start_time=recent.index[0],
                    end_time=recent.index[-1],
                    bars_in_range=bars_in_range
                )

        return None

    def detect_breakout(self, symbol: str, bar: pd.Series, range_zone: RangeZone, htf_trend: str) -> Optional[BreakoutSignal]:
        """Detect valid breakout from range"""
        if range_zone is None:
            return None

        sym_config = get_symbol_config(symbol)
        pip_size = sym_config['pip_size']

        buffer = self.breakout_buffer_pips * pip_size
        pullback_zone = self.pullback_zone_pips * pip_size

        # Bullish breakout
        if htf_trend in ["UPTREND", "NEUTRAL"]:
            if bar['close'] > range_zone.high + buffer:
                bar_body = abs(bar['close'] - bar['open'])
                bar_range = bar['high'] - bar['low']
                momentum = bar_body > bar_range * 0.5

                return BreakoutSignal(
                    symbol=symbol,
                    direction="BUY",
                    breakout_level=range_zone.high,
                    entry_zone_high=range_zone.high + pullback_zone,
                    entry_zone_low=range_zone.high - (pullback_zone * 0.5),
                    signal_time=bar.name if hasattr(bar, 'name') else datetime.now(),
                    momentum_confirmed=momentum
                )

        # Bearish breakout
        if htf_trend in ["DOWNTREND", "NEUTRAL"]:
            if bar['close'] < range_zone.low - buffer:
                bar_body = abs(bar['close'] - bar['open'])
                bar_range = bar['high'] - bar['low']
                momentum = bar_body > bar_range * 0.5

                return BreakoutSignal(
                    symbol=symbol,
                    direction="SELL",
                    breakout_level=range_zone.low,
                    entry_zone_high=range_zone.low + (pullback_zone * 0.5),
                    entry_zone_low=range_zone.low - pullback_zone,
                    signal_time=bar.name if hasattr(bar, 'name') else datetime.now(),
                    momentum_confirmed=momentum
                )

        return None

    def check_pullback_entry(self, symbol: str, signal: BreakoutSignal) -> bool:
        """Check if price has pulled back to entry zone"""
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return False

        current_price = (tick.bid + tick.ask) / 2
        return signal.entry_zone_low <= current_price <= signal.entry_zone_high

    def calculate_lot_size(self, symbol: str, sl_distance_points: float) -> float:
        """Calculate lot size based on risk percentage"""
        account = mt5.account_info()
        info = self.symbol_info.get(symbol)

        if account is None or info is None:
            return info.volume_min if info else 0.01

        risk_amount = account.balance * (self.risk_percent / 100)

        if sl_distance_points > 0 and info.trade_tick_value > 0:
            lot_size = risk_amount / (sl_distance_points * info.trade_tick_value / info.point)
        else:
            lot_size = info.volume_min

        lot_size = round(lot_size / info.volume_step) * info.volume_step
        lot_size = max(info.volume_min, min(info.volume_max, lot_size))

        return lot_size

    def has_open_position(self, symbol: str) -> bool:
        """Check for open position"""
        magic = get_magic_number("breakout", symbol)
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            return False
        for pos in positions:
            if pos.magic == magic:
                return True
        return False

    def has_correlated_position(self, symbol: str) -> bool:
        """Check if we have position in correlated pair"""
        correlated = get_correlated_symbols(symbol)
        for corr_symbol in correlated:
            if self.has_open_position(corr_symbol):
                logger.info(f"Skipping {symbol} - correlated position in {corr_symbol}")
                return True
        return False

    def get_open_position(self, symbol: str):
        """Get open position"""
        magic = get_magic_number("breakout", symbol)
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            return None
        for pos in positions:
            if pos.magic == magic:
                return pos
        return None

    def open_trade(self, symbol: str, signal: BreakoutSignal, range_zone: RangeZone) -> bool:
        """Open breakout trade"""
        info = self.symbol_info.get(symbol)
        sym_config = get_symbol_config(symbol)
        magic = get_magic_number("breakout", symbol)

        if info is None:
            return False

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return False

        pip_size = sym_config['pip_size']

        if signal.direction == "BUY":
            entry = tick.ask
            sl = range_zone.low - (self.sl_buffer_pips * pip_size)
            risk = entry - sl
            tp = entry + (risk * self.max_rr)
            order_type = mt5.ORDER_TYPE_BUY
        else:
            entry = tick.bid
            sl = range_zone.high + (self.sl_buffer_pips * pip_size)
            risk = sl - entry
            tp = entry - (risk * self.max_rr)
            order_type = mt5.ORDER_TYPE_SELL

        sl_distance_points = abs(entry - sl) / info.point
        lot_size = self.calculate_lot_size(symbol, sl_distance_points)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot_size,
            "type": order_type,
            "price": entry,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": magic,
            "comment": f"SMC_BRK_{signal.direction}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"{symbol}: Order failed: {result.comment if result else mt5.last_error()}")
            return False

        rr_ratio = abs(tp - entry) / abs(entry - sl)
        logger.info(f"=== BREAKOUT TRADE: {symbol} ===")
        logger.info(f"  Direction: {signal.direction}")
        logger.info(f"  Entry: {entry:.5f}, SL: {sl:.5f}, TP: {tp:.5f}")
        logger.info(f"  R:R: {rr_ratio:.0f}:1, Lots: {lot_size}")

        return True

    def manage_position(self, symbol: str, position) -> None:
        """Manage open position with wide trailing stop"""
        info = self.symbol_info.get(symbol)
        if info is None:
            return

        tick = mt5.symbol_info_tick(symbol)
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

        # At 3R: Move to breakeven
        if current_profit >= original_risk * 3.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                be_sl = entry_price + (10 * info.point)
                if be_sl > current_sl:
                    new_sl = be_sl
            else:
                be_sl = entry_price - (10 * info.point)
                if be_sl < current_sl:
                    new_sl = be_sl

        # At 5R: Lock 2R
        if current_profit >= original_risk * 5.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + (original_risk * 2.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - (original_risk * 2.0)
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # At 10R: Lock 5R
        if current_profit >= original_risk * 10.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + (original_risk * 5.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - (original_risk * 5.0)
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # Update SL if changed
        if new_sl != current_sl:
            magic = get_magic_number("breakout", symbol)
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": symbol,
                "position": position.ticket,
                "sl": new_sl,
                "tp": current_tp,
                "magic": magic,
            }

            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                r_multiple = current_profit / original_risk
                logger.info(f"{symbol}: SL updated {current_sl:.5f} -> {new_sl:.5f} ({r_multiple:.1f}R)")

    def is_trading_hours(self) -> bool:
        """Check trading hours"""
        now = datetime.now()
        hour = now.hour
        return 7 <= hour <= 20

    def check_new_bar(self, symbol: str, df: pd.DataFrame) -> bool:
        """Check for new bar"""
        if len(df) == 0:
            return False
        state = self.symbol_states[symbol]
        current_bar_time = df.index[-1]
        if state.last_bar_time is None:
            state.last_bar_time = current_bar_time
            return False
        if current_bar_time > state.last_bar_time:
            state.last_bar_time = current_bar_time
            return True
        return False

    def process_symbol(self, symbol: str) -> None:
        """Process trading logic for symbol"""
        state = self.symbol_states[symbol]

        df_m15 = self.fetch_data(symbol, mt5.TIMEFRAME_M15, 500)
        daily_df = self.fetch_data(symbol, mt5.TIMEFRAME_D1, 30)

        if df_m15.empty or daily_df.empty:
            return

        new_bar = self.check_new_bar(symbol, df_m15)
        current_bar = df_m15.iloc[-1]
        htf_trend = self.get_htf_trend(daily_df)

        # Manage existing position
        position = self.get_open_position(symbol)
        if position:
            self.manage_position(symbol, position)
            return

        if state.trades_today >= self.max_trades_per_day_per_symbol:
            return

        if not self.is_trading_hours():
            return

        # Check for pullback entry
        if state.pending_signal:
            if self.check_pullback_entry(symbol, state.pending_signal):
                if not self.has_correlated_position(symbol):
                    if self.open_trade(symbol, state.pending_signal, state.current_range):
                        state.trades_today += 1
                state.pending_signal = None
                state.current_range = None
                return

            # Expire after 4 hours
            time_since = datetime.now() - state.pending_signal.signal_time
            if time_since.total_seconds() > 4 * 3600:
                logger.info(f"{symbol}: Breakout signal expired")
                state.pending_signal = None

        # Look for new breakout
        if new_bar and not state.pending_signal:
            state.current_range = self.identify_range(symbol, df_m15)

            if state.current_range:
                signal = self.detect_breakout(symbol, current_bar, state.current_range, htf_trend)

                if signal and signal.momentum_confirmed:
                    state.pending_signal = signal
                    logger.info(f"=== {symbol} BREAKOUT DETECTED ===")
                    logger.info(f"  Direction: {signal.direction}")
                    logger.info(f"  Level: {signal.breakout_level:.5f}")
                    logger.info(f"  Waiting for pullback...")

    def run_iteration(self) -> None:
        """Run one iteration"""
        now = datetime.now()

        if self.last_date is None or now.date() != self.last_date:
            self.last_date = now.date()
            for symbol in self.symbols:
                state = self.symbol_states[symbol]
                state.trades_today = 0
                state.pending_signal = None
                state.current_range = None
            logger.info(f"=== New trading day: {now.date()} ===")

        for symbol in self.symbols:
            if symbol not in self.symbol_info:
                continue
            try:
                self.process_symbol(symbol)
            except Exception as e:
                logger.error(f"{symbol} error: {e}")

    def run(self) -> None:
        """Main loop"""
        if not self.initialize():
            return

        logger.info("=" * 60)
        logger.info("SMC Breakout EA - Multi-Pair")
        logger.info("=" * 60)
        logger.info(f"Symbols: {', '.join(self.symbols)}")
        logger.info(f"Risk per trade: {self.risk_percent}%")
        logger.info(f"Target R:R: {self.min_rr}:1 to {self.max_rr}:1")
        logger.info(f"Max trades/day/symbol: {self.max_trades_per_day_per_symbol}")
        logger.info("=" * 60)

        for symbol in self.symbols:
            magic = get_magic_number("breakout", symbol)
            logger.info(f"  {symbol}: Magic {magic}")

        account = mt5.account_info()
        logger.info(f"\nAccount Balance: ${account.balance:,.2f}")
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
    trader = MultiPairBreakoutTrader(symbols=FOREX_PAIRS)
    trader.run()


if __name__ == "__main__":
    main()
