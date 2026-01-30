"""
SMC Liquidity Sweep EA - Multi-Pair Version
Supports: EURUSD, GBPUSD, USDCAD, USDCHF

Based on the optimized gold strategy (83% win rate)
Adapted for forex pairs with appropriate pip sizes and SL distances

Key Features:
- Entry within threshold of swept level
- Dynamic SL based on pair volatility
- Wide trailing stop
- Correlation filter to avoid overexposure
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
    get_symbol_config, get_correlated_symbols, is_correlated
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('live_trader_multi.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class PendingSignal:
    symbol: str
    direction: str
    level: float
    level_name: str
    signal_time: datetime
    signal_bar_index: int


@dataclass
class SymbolState:
    pending_signal: Optional[PendingSignal] = None
    used_levels_today: set = None
    trades_today: int = 0
    last_bar_time: Optional[datetime] = None
    current_bar_index: int = 0

    def __post_init__(self):
        if self.used_levels_today is None:
            self.used_levels_today = set()


class MultiPairSweepTrader:
    def __init__(self, symbols: List[str] = None):
        self.symbols = symbols or FOREX_PAIRS
        self.risk_percent = 1.0

        # Strategy parameters (same logic, adjusted per symbol)
        self.max_entry_distance_pips = 8  # Slightly tighter for forex
        self.tp_multiplier = 15  # 15R target for forex
        self.max_trades_per_day_per_symbol = 2
        self.signal_expiry_bars = 12

        # State per symbol
        self.symbol_states: Dict[str, SymbolState] = {s: SymbolState() for s in self.symbols}
        self.symbol_info: Dict[str, any] = {}
        self.last_date: Optional[datetime] = None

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

        # Initialize each symbol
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
            logger.info(f"Enabled: {symbol} (point: {info.point})")

        if not self.symbol_info:
            logger.error("No valid symbols found")
            return False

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

    def fetch_data(self, symbol: str, tf, bars=500) -> pd.DataFrame:
        """Fetch historical data for symbol"""
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)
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

    def get_levels(self, symbol: str, daily_df: pd.DataFrame, weekly_df: pd.DataFrame, df_m15: pd.DataFrame) -> Dict:
        """Get all trading levels for symbol"""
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

    def detect_sweep(self, bar: pd.Series, level: float, is_high: bool, symbol: str) -> bool:
        """Detect liquidity sweep at level"""
        if level is None:
            return False

        info = self.symbol_info.get(symbol)
        if info is None:
            return False

        min_penetration = 3 * info.point

        if is_high:
            if bar['high'] > level and bar['close'] < level:
                penetration = bar['high'] - level
                return penetration >= min_penetration
        else:
            if bar['low'] < level and bar['close'] > level:
                penetration = level - bar['low']
                return penetration >= min_penetration

        return False

    def calculate_lot_size(self, symbol: str, sl_distance_points: float) -> float:
        """Calculate lot size based on risk percentage"""
        account = mt5.account_info()
        info = self.symbol_info.get(symbol)

        if account is None or info is None:
            return info.volume_min if info else 0.01

        risk_amount = account.balance * (self.risk_percent / 100)

        tick_value = info.trade_tick_value
        point = info.point

        if sl_distance_points > 0 and tick_value > 0:
            lot_size = risk_amount / (sl_distance_points * tick_value / point)
        else:
            lot_size = info.volume_min

        lot_size = round(lot_size / info.volume_step) * info.volume_step
        lot_size = max(info.volume_min, min(info.volume_max, lot_size))

        return lot_size

    def has_open_position(self, symbol: str) -> bool:
        """Check if we have an open position for this symbol"""
        magic = get_magic_number("sweep", symbol)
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
        """Get our open position if any"""
        magic = get_magic_number("sweep", symbol)
        positions = mt5.positions_get(symbol=symbol)
        if positions is None:
            return None
        for pos in positions:
            if pos.magic == magic:
                return pos
        return None

    def open_trade(self, symbol: str, direction: str, level: float, level_name: str) -> bool:
        """Open a new trade"""
        info = self.symbol_info.get(symbol)
        sym_config = get_symbol_config(symbol)
        magic = get_magic_number("sweep", symbol)

        if info is None:
            return False

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.error(f"Failed to get tick data for {symbol}")
            return False

        pip_size = sym_config['pip_size']
        sl_pips = sym_config['sl_pips']
        max_entry_pips = self.max_entry_distance_pips

        if direction == "BUY":
            entry = tick.ask
            entry_distance = entry - level
            sl = level - (sl_pips * pip_size)
            actual_risk = entry - sl
            tp = entry + (actual_risk * self.tp_multiplier)
            order_type = mt5.ORDER_TYPE_BUY
        else:
            entry = tick.bid
            entry_distance = level - entry
            sl = level + (sl_pips * pip_size)
            actual_risk = sl - entry
            tp = entry - (actual_risk * self.tp_multiplier)
            order_type = mt5.ORDER_TYPE_SELL

        # Check entry distance filter
        max_distance = max_entry_pips * pip_size
        if entry_distance > max_distance:
            logger.info(f"{symbol}: Entry too far - {entry_distance/pip_size:.1f} pips > {max_entry_pips} pips")
            return False

        # Calculate lot size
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
            "comment": f"SMC_SW_{level_name}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None:
            logger.error(f"{symbol}: Order send failed: {mt5.last_error()}")
            return False

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"{symbol}: Order failed: {result.comment} (retcode: {result.retcode})")
            return False

        logger.info(f"=== TRADE OPENED: {symbol} ===")
        logger.info(f"  Direction: {direction}")
        logger.info(f"  Level: {level_name} @ {level:.5f}")
        logger.info(f"  Entry: {entry:.5f}, SL: {sl:.5f}, TP: {tp:.5f}")
        logger.info(f"  Lots: {lot_size}, Magic: {magic}")

        return True

    def manage_position(self, symbol: str, position) -> None:
        """Manage open position with trailing stop logic"""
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

        # Wide trailing stop logic
        # At 1.5R: Move to breakeven
        if current_profit >= original_risk * 1.5:
            if position.type == mt5.POSITION_TYPE_BUY:
                be_sl = entry_price + (5 * info.point)
                if be_sl > current_sl:
                    new_sl = be_sl
            else:
                be_sl = entry_price - (5 * info.point)
                if be_sl < current_sl:
                    new_sl = be_sl

        # At 3R: Lock 1.5R
        if current_profit >= original_risk * 3.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + (original_risk * 1.5)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - (original_risk * 1.5)
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # At 5R+: Trail 2R behind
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
            magic = get_magic_number("sweep", symbol)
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
        """Check if current time is within trading hours"""
        now = datetime.now()
        hour = now.hour
        return (7 <= hour <= 12) or (13 <= hour <= 19)

    def check_new_bar(self, symbol: str, df_m15: pd.DataFrame) -> bool:
        """Check if a new M15 bar has formed"""
        if len(df_m15) == 0:
            return False

        state = self.symbol_states[symbol]
        current_bar_time = df_m15.index[-1]

        if state.last_bar_time is None:
            state.last_bar_time = current_bar_time
            return False

        if current_bar_time > state.last_bar_time:
            state.last_bar_time = current_bar_time
            state.current_bar_index += 1
            return True

        return False

    def process_symbol(self, symbol: str) -> None:
        """Process trading logic for a single symbol"""
        state = self.symbol_states[symbol]

        # Fetch data
        df_m15 = self.fetch_data(symbol, mt5.TIMEFRAME_M15, 500)
        daily_df = self.fetch_data(symbol, mt5.TIMEFRAME_D1, 30)
        weekly_df = self.fetch_data(symbol, mt5.TIMEFRAME_W1, 10)

        if df_m15.empty or daily_df.empty:
            return

        new_bar = self.check_new_bar(symbol, df_m15)
        current_bar = df_m15.iloc[-1]
        htf_trend = self.get_htf_trend(daily_df)
        levels = self.get_levels(symbol, daily_df, weekly_df, df_m15)

        # Manage existing position
        position = self.get_open_position(symbol)
        if position:
            self.manage_position(symbol, position)
            return

        # Check max trades
        if state.trades_today >= self.max_trades_per_day_per_symbol:
            return

        in_trading_hours = self.is_trading_hours()

        # Process pending signal
        if state.pending_signal and new_bar:
            bars_since = state.current_bar_index - state.pending_signal.signal_bar_index
            if bars_since > self.signal_expiry_bars:
                state.pending_signal = None
            elif in_trading_hours:
                # Check correlation before entry
                if not self.has_correlated_position(symbol):
                    if self.open_trade(
                        symbol,
                        state.pending_signal.direction,
                        state.pending_signal.level,
                        state.pending_signal.level_name
                    ):
                        state.used_levels_today.add(state.pending_signal.level)
                        state.trades_today += 1
                state.pending_signal = None
                return

        # Look for new signals
        if not state.pending_signal and new_bar and in_trading_hours:
            # BUY signals
            if htf_trend in ["UPTREND", "NEUTRAL"]:
                low_levels = [
                    (levels['pdl'], "PDL"),
                    (levels['pwl'], "PWL"),
                    (levels['pd2l'], "2DL"),
                    (levels['asl'], "ASL")
                ]

                for level, name in low_levels:
                    if level is None or level in state.used_levels_today:
                        continue
                    if self.detect_sweep(current_bar, level, is_high=False, symbol=symbol):
                        state.pending_signal = PendingSignal(
                            symbol=symbol,
                            direction="BUY",
                            level=level,
                            level_name=name,
                            signal_time=datetime.now(),
                            signal_bar_index=state.current_bar_index
                        )
                        logger.info(f"=== {symbol} BUY SIGNAL: {name} sweep @ {level:.5f} ===")
                        break

            # SELL signals
            if state.pending_signal is None and htf_trend in ["DOWNTREND", "NEUTRAL"]:
                high_levels = [
                    (levels['pdh'], "PDH"),
                    (levels['pwh'], "PWH"),
                    (levels['pd2h'], "2DH"),
                    (levels['ash'], "ASH")
                ]

                for level, name in high_levels:
                    if level is None or level in state.used_levels_today:
                        continue
                    if self.detect_sweep(current_bar, level, is_high=True, symbol=symbol):
                        state.pending_signal = PendingSignal(
                            symbol=symbol,
                            direction="SELL",
                            level=level,
                            level_name=name,
                            signal_time=datetime.now(),
                            signal_bar_index=state.current_bar_index
                        )
                        logger.info(f"=== {symbol} SELL SIGNAL: {name} sweep @ {level:.5f} ===")
                        break

    def run_iteration(self) -> None:
        """Run one iteration for all symbols"""
        now = datetime.now()

        # Reset daily counters
        if self.last_date is None or now.date() != self.last_date:
            self.last_date = now.date()
            for symbol in self.symbols:
                state = self.symbol_states[symbol]
                state.used_levels_today.clear()
                state.trades_today = 0
            logger.info(f"=== New trading day: {now.date()} ===")

        # Process each symbol
        for symbol in self.symbols:
            if symbol not in self.symbol_info:
                continue
            try:
                self.process_symbol(symbol)
            except Exception as e:
                logger.error(f"{symbol} error: {e}")

    def run(self) -> None:
        """Main trading loop"""
        if not self.initialize():
            return

        logger.info("=" * 60)
        logger.info("SMC Liquidity Sweep EA - Multi-Pair")
        logger.info("=" * 60)
        logger.info(f"Symbols: {', '.join(self.symbols)}")
        logger.info(f"Risk per trade: {self.risk_percent}%")
        logger.info(f"Max entry distance: {self.max_entry_distance_pips} pips")
        logger.info(f"Max trades/day/symbol: {self.max_trades_per_day_per_symbol}")
        logger.info("=" * 60)

        for symbol in self.symbols:
            magic = get_magic_number("sweep", symbol)
            logger.info(f"  {symbol}: Magic {magic}")

        account = self.get_account_info()
        logger.info(f"\nAccount Balance: ${account.get('balance', 0):,.2f}")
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
            logger.info("MT5 connection closed")


def main():
    # Trade forex pairs
    trader = MultiPairSweepTrader(symbols=FOREX_PAIRS)
    trader.run()


if __name__ == "__main__":
    main()
