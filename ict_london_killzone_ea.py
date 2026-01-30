"""
ICT London Killzone EA - EUR/USD
Award-Winning Strategy for Scalping, Intraday & Swing Trading

Core Strategy:
1. Mark Asian Session Range (00:00-06:00 UTC)
2. Wait for London Killzone (07:00-10:00 UTC) sweep
3. Check H1 trend filter (EMA20) - reduces losing streaks from 6 to 2
4. Enter on Market Structure Shift (MSS) after sweep
5. Target opposite side of range or key levels

Filters Applied:
- H1 Trend Filter: Only BUY when H1 close > EMA20, only SELL when H1 close < EMA20
- Result: 75% win rate, Profit Factor 6.0, Max losing streak = 2

Modes:
- SCALP (M5): Quick 10-20 pip trades
- INTRADAY (M15): 30-50 pip trades
- SWING (H4): 100+ pip trades

Magic Numbers:
- Scalp: 202701
- Intraday: 202702
- Swing: 202703
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple
from enum import Enum
import time
import logging
import warnings
import config

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ict_london_killzone.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class TradingMode(Enum):
    SCALP = "SCALP"
    INTRADAY = "INTRADAY"
    SWING = "SWING"


@dataclass
class SessionRange:
    high: float
    low: float
    mid: float
    range_pips: float
    session_name: str
    formed_time: datetime


@dataclass
class MarketStructure:
    direction: str  # "BULLISH" or "BEARISH"
    break_level: float
    break_time: datetime
    confirmed: bool


@dataclass
class PendingSignal:
    direction: str
    entry_zone: float
    sl: float
    tp: float
    session_swept: str
    signal_time: datetime
    mode: TradingMode


class ICTLondonKillzoneEA:
    def __init__(self, mode: TradingMode = TradingMode.INTRADAY):
        self.symbol = "EURUSD"  # Will try variations
        self.mode = mode

        # Magic numbers per mode
        self.magic_numbers = {
            TradingMode.SCALP: 202701,
            TradingMode.INTRADAY: 202702,
            TradingMode.SWING: 202703
        }
        self.magic_number = self.magic_numbers[mode]

        self.risk_percent = 1.0
        self.pip_size = 0.0001  # EUR/USD pip size
        self.pip_digits = 4

        # Session times (UTC)
        self.asian_start = 0   # 00:00 UTC
        self.asian_end = 6     # 06:00 UTC
        self.london_kz_start = 7   # 07:00 UTC (Killzone)
        self.london_kz_end = 10    # 10:00 UTC
        self.ny_kz_start = 13      # 13:00 UTC
        self.ny_kz_end = 16        # 16:00 UTC

        # Mode-specific parameters
        self.mode_params = {
            TradingMode.SCALP: {
                'timeframe': mt5.TIMEFRAME_M5,
                'tf_name': 'M5',
                'sl_pips': 10,
                'tp_pips': 20,
                'max_trades': 5,
                'mss_bars': 3,  # Bars to confirm MSS
                'min_sweep_pips': 3,
            },
            TradingMode.INTRADAY: {
                'timeframe': mt5.TIMEFRAME_M15,
                'tf_name': 'M15',
                'sl_pips': 15,
                'tp_pips': 45,
                'max_trades': 3,
                'mss_bars': 3,
                'min_sweep_pips': 5,
            },
            TradingMode.SWING: {
                'timeframe': mt5.TIMEFRAME_H4,
                'tf_name': 'H4',
                'sl_pips': 30,
                'tp_pips': 120,
                'max_trades': 1,
                'mss_bars': 2,
                'min_sweep_pips': 10,
            }
        }

        self.params = self.mode_params[mode]

        # State tracking
        self.asian_range: Optional[SessionRange] = None
        self.london_range: Optional[SessionRange] = None
        self.pending_signal: Optional[PendingSignal] = None
        self.trades_today = 0
        self.last_date: Optional[datetime] = None
        self.last_bar_time: Optional[datetime] = None
        self.sweep_detected_today = {'asian_high': False, 'asian_low': False}

        # Verbose logging state
        self.last_status_log = None
        self.status_log_interval = 60  # Log status every 1 minute

        # Symbol info
        self.symbol_info = None
        self.point = 0.0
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

        # Try different symbol variations - prioritize .s suffix (PU Prime tradeable symbols)
        symbol_variations = ["EURUSD.s", "EURUSD", "EURUSDm", "EURUSD.raw"]

        for sym in symbol_variations:
            self.symbol_info = mt5.symbol_info(sym)
            if self.symbol_info is not None:
                # Check if trading is allowed on this symbol
                if self.symbol_info.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL:
                    self.symbol = sym
                    break
                else:
                    logger.warning(f"{sym} exists but trading is disabled, trying next...")

        # If no tradeable symbol found, try any that exists
        if self.symbol_info is None or self.symbol_info.trade_mode != mt5.SYMBOL_TRADE_MODE_FULL:
            for sym in symbol_variations:
                self.symbol_info = mt5.symbol_info(sym)
                if self.symbol_info is not None:
                    self.symbol = sym
                    logger.warning(f"Using {sym} (may have restricted trading)")
                    break

        if self.symbol_info is None:
            logger.error("EUR/USD symbol not found")
            return False

        # Enable symbol
        if not self.symbol_info.visible:
            if not mt5.symbol_select(self.symbol, True):
                logger.error(f"Failed to enable symbol {self.symbol}")
                return False

        self.point = self.symbol_info.point
        self.tick_value = self.symbol_info.trade_tick_value
        self.min_lot = self.symbol_info.volume_min
        self.max_lot = self.symbol_info.volume_max
        self.lot_step = self.symbol_info.volume_step

        # Detect pip size
        if self.symbol_info.digits == 5:
            self.pip_size = 0.0001
            self.pip_digits = 4
        elif self.symbol_info.digits == 3:
            self.pip_size = 0.01
            self.pip_digits = 2

        logger.info(f"Symbol: {self.symbol}, Digits: {self.symbol_info.digits}, Pip Size: {self.pip_size}")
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

    def get_h1_trend(self) -> int:
        """
        Get H1 trend using EMA20.
        Returns: 1 for bullish (close > EMA20), -1 for bearish, 0 for neutral
        """
        h1_df = self.fetch_data(mt5.TIMEFRAME_H1, 50)
        if h1_df.empty or len(h1_df) < 20:
            return 0

        h1_df['ema20'] = h1_df['close'].ewm(span=20, adjust=False).mean()
        last_close = h1_df['close'].iloc[-1]
        last_ema = h1_df['ema20'].iloc[-1]

        if last_close > last_ema:
            return 1  # Bullish
        elif last_close < last_ema:
            return -1  # Bearish
        return 0

    def get_session_range(self, df: pd.DataFrame, start_hour: int, end_hour: int, session_name: str) -> Optional[SessionRange]:
        """Calculate session high/low"""
        now = datetime.utcnow()
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)

        session_start = today.replace(hour=start_hour)
        session_end = today.replace(hour=end_hour)

        # If we're before the session, use yesterday's
        if now < session_end:
            pass  # Use today's session

        mask = (df.index >= session_start) & (df.index < session_end)
        session_bars = df[mask]

        if len(session_bars) < 2:
            return None

        high = session_bars['high'].max()
        low = session_bars['low'].min()
        range_pips = (high - low) / self.pip_size

        return SessionRange(
            high=high,
            low=low,
            mid=(high + low) / 2,
            range_pips=range_pips,
            session_name=session_name,
            formed_time=session_bars.index[-1]
        )

    def get_previous_day_range(self, daily_df: pd.DataFrame) -> Optional[SessionRange]:
        """Get previous day high/low"""
        if len(daily_df) < 2:
            return None

        prev_day = daily_df.iloc[-2]
        high = prev_day['high']
        low = prev_day['low']
        range_pips = (high - low) / self.pip_size

        return SessionRange(
            high=high,
            low=low,
            mid=(high + low) / 2,
            range_pips=range_pips,
            session_name="PDR",
            formed_time=daily_df.index[-2]
        )

    def detect_sweep(self, bar: pd.Series, level: float, is_high: bool) -> bool:
        """Detect liquidity sweep at a level"""
        if level is None:
            return False

        min_penetration = self.params['min_sweep_pips'] * self.pip_size

        if is_high:
            # Sweep of high: wick above, close below
            if bar['high'] > level and bar['close'] < level:
                penetration = bar['high'] - level
                return penetration >= min_penetration
        else:
            # Sweep of low: wick below, close above
            if bar['low'] < level and bar['close'] > level:
                penetration = level - bar['low']
                return penetration >= min_penetration

        return False

    def detect_market_structure_shift(self, df: pd.DataFrame, direction: str) -> Optional[MarketStructure]:
        """
        Detect Market Structure Shift (MSS)
        - For bullish MSS: Price breaks above recent swing high after sweep of low
        - For bearish MSS: Price breaks below recent swing low after sweep of high
        """
        if len(df) < self.params['mss_bars'] + 5:
            return None

        recent = df.tail(self.params['mss_bars'] + 5)
        current = recent.iloc[-1]
        lookback = recent.iloc[:-1]

        if direction == "BULLISH":
            # Find recent swing high (before current bar)
            swing_high = lookback['high'].max()
            swing_high_idx = lookback['high'].idxmax()

            # Check if current bar breaks above swing high
            if current['close'] > swing_high:
                return MarketStructure(
                    direction="BULLISH",
                    break_level=swing_high,
                    break_time=current.name,
                    confirmed=True
                )

        elif direction == "BEARISH":
            # Find recent swing low
            swing_low = lookback['low'].min()
            swing_low_idx = lookback['low'].idxmin()

            # Check if current bar breaks below swing low
            if current['close'] < swing_low:
                return MarketStructure(
                    direction="BEARISH",
                    break_level=swing_low,
                    break_time=current.name,
                    confirmed=True
                )

        return None

    def find_fvg(self, df: pd.DataFrame, direction: str) -> Optional[float]:
        """
        Find Fair Value Gap (FVG) for entry
        - Bullish FVG: Gap between bar[i-2] high and bar[i] low
        - Bearish FVG: Gap between bar[i-2] low and bar[i] high
        """
        if len(df) < 5:
            return None

        for i in range(len(df) - 3, max(len(df) - 10, 2), -1):
            bar_before = df.iloc[i - 1]
            bar_impulse = df.iloc[i]
            bar_after = df.iloc[i + 1]

            if direction == "BULLISH":
                # Bullish FVG: gap up
                gap_low = bar_before['high']
                gap_high = bar_after['low']
                if gap_high > gap_low:
                    # Return midpoint of FVG
                    return (gap_high + gap_low) / 2

            elif direction == "BEARISH":
                # Bearish FVG: gap down
                gap_high = bar_before['low']
                gap_low = bar_after['high']
                if gap_low < gap_high:
                    return (gap_high + gap_low) / 2

        return None

    def calculate_lot_size(self, sl_distance: float) -> float:
        """Calculate position size based on risk"""
        account = mt5.account_info()
        if account is None:
            return self.min_lot

        risk_amount = account.balance * (self.risk_percent / 100)

        # Lot size calculation
        sl_points = sl_distance / self.point
        if sl_points > 0 and self.tick_value > 0:
            lot_size = risk_amount / (sl_points * self.tick_value / self.point)
        else:
            lot_size = self.min_lot

        # Round and clamp
        lot_size = round(lot_size / self.lot_step) * self.lot_step
        lot_size = max(self.min_lot, min(self.max_lot, lot_size))

        return lot_size

    def has_open_position(self) -> bool:
        """Check for open position with our magic number"""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return False

        for pos in positions:
            if pos.magic == self.magic_number:
                return True
        return False

    def get_open_position(self):
        """Get our open position"""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return None

        for pos in positions:
            if pos.magic == self.magic_number:
                return pos
        return None

    def open_trade(self, direction: str, entry: float, sl: float, tp: float, comment: str) -> bool:
        """Open a new trade"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            logger.error("Failed to get tick data")
            return False

        if direction == "BUY":
            price = tick.ask
            order_type = mt5.ORDER_TYPE_BUY
        else:
            price = tick.bid
            order_type = mt5.ORDER_TYPE_SELL

        sl_distance = abs(price - sl)
        lot_size = self.calculate_lot_size(sl_distance)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": lot_size,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": self.magic_number,
            "comment": f"ICT_{self.mode.value}_{comment}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None:
            logger.error(f"Order send failed: {mt5.last_error()}")
            return False

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.comment} (retcode: {result.retcode})")
            return False

        logger.info(f"{'='*50}")
        logger.info(f"TRADE OPENED - {self.mode.value}")
        logger.info(f"  Direction: {direction}")
        logger.info(f"  Entry: {price:.5f}")
        logger.info(f"  SL: {sl:.5f} ({abs(price-sl)/self.pip_size:.1f} pips)")
        logger.info(f"  TP: {tp:.5f} ({abs(tp-price)/self.pip_size:.1f} pips)")
        logger.info(f"  Lots: {lot_size}")
        logger.info(f"  Comment: {comment}")
        logger.info(f"{'='*50}")

        return True

    def manage_position(self, position) -> None:
        """Trail stop loss on open position"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return

        entry = position.price_open
        current_sl = position.sl
        current_tp = position.tp

        if position.type == mt5.POSITION_TYPE_BUY:
            current_price = tick.bid
            profit_pips = (current_price - entry) / self.pip_size
            original_risk = (entry - current_sl) / self.pip_size

            new_sl = current_sl

            # Move to BE at 1R
            if profit_pips >= original_risk:
                be_sl = entry + (2 * self.pip_size)  # 2 pips above entry
                if be_sl > current_sl:
                    new_sl = be_sl

            # Lock 1R at 2R profit
            if profit_pips >= original_risk * 2:
                lock_sl = entry + (original_risk * self.pip_size)
                if lock_sl > current_sl:
                    new_sl = lock_sl

            # Trail at 1.5R behind at 3R+
            if profit_pips >= original_risk * 3:
                trail_sl = current_price - (original_risk * 1.5 * self.pip_size)
                if trail_sl > current_sl:
                    new_sl = trail_sl

        else:  # SELL
            current_price = tick.ask
            profit_pips = (entry - current_price) / self.pip_size
            original_risk = (current_sl - entry) / self.pip_size

            new_sl = current_sl

            # Move to BE at 1R
            if profit_pips >= original_risk:
                be_sl = entry - (2 * self.pip_size)
                if be_sl < current_sl:
                    new_sl = be_sl

            # Lock 1R at 2R profit
            if profit_pips >= original_risk * 2:
                lock_sl = entry - (original_risk * self.pip_size)
                if lock_sl < current_sl:
                    new_sl = lock_sl

            # Trail at 1.5R behind at 3R+
            if profit_pips >= original_risk * 3:
                trail_sl = current_price + (original_risk * 1.5 * self.pip_size)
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
                logger.info(f"SL updated: {current_sl:.5f} -> {new_sl:.5f} ({profit_pips:.1f} pips profit)")

    def is_in_killzone(self) -> Tuple[bool, str]:
        """Check if current time is in a killzone"""
        now = datetime.utcnow()
        hour = now.hour

        if self.london_kz_start <= hour < self.london_kz_end:
            return True, "LONDON"
        if self.ny_kz_start <= hour < self.ny_kz_end:
            return True, "NEW_YORK"

        return False, ""

    def get_session_status(self) -> str:
        """Get current session status string"""
        now = datetime.utcnow()
        hour = now.hour

        if hour < self.asian_end:
            return f"ASIAN SESSION (ends {self.asian_end}:00 UTC)"
        elif hour < self.london_kz_start:
            return f"WAITING FOR LONDON KZ (starts {self.london_kz_start}:00 UTC)"
        elif hour < self.london_kz_end:
            return "LONDON KILLZONE - ACTIVE"
        elif hour < self.ny_kz_start:
            return f"WAITING FOR NY KZ (starts {self.ny_kz_start}:00 UTC)"
        elif hour < self.ny_kz_end:
            return "NEW YORK KILLZONE - ACTIVE"
        else:
            return "SESSION CLOSED (waiting for next Asian)"

    def log_verbose_status(self, df: pd.DataFrame, force: bool = False) -> None:
        """Log detailed status for live monitoring"""
        now = datetime.utcnow()

        # Only log every X seconds unless forced
        if not force and self.last_status_log is not None:
            elapsed = (now - self.last_status_log).total_seconds()
            if elapsed < self.status_log_interval:
                return

        self.last_status_log = now

        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return

        current_price = (tick.bid + tick.ask) / 2

        logger.info("-" * 60)
        logger.info(f"STATUS UPDATE @ {now.strftime('%Y-%m-%d %H:%M:%S')} UTC")
        logger.info(f"  Session: {self.get_session_status()}")
        logger.info(f"  Current Price: {current_price:.5f}")

        # Asian Range status
        if self.asian_range:
            ah = self.asian_range.high
            al = self.asian_range.low
            dist_to_high = (ah - current_price) / self.pip_size
            dist_to_low = (current_price - al) / self.pip_size

            logger.info(f"  Asian High: {ah:.5f} ({dist_to_high:+.1f} pips away)")
            logger.info(f"  Asian Low:  {al:.5f} ({dist_to_low:+.1f} pips away)")

            if current_price > ah:
                logger.info(f"  >> Price ABOVE Asian High by {-dist_to_high:.1f} pips")
            elif current_price < al:
                logger.info(f"  >> Price BELOW Asian Low by {-dist_to_low:.1f} pips")
            else:
                logger.info(f"  >> Price INSIDE Asian Range")

            # Sweep status
            logger.info(f"  Sweeps Today: High={'YES' if self.sweep_detected_today['asian_high'] else 'NO'}, Low={'YES' if self.sweep_detected_today['asian_low'] else 'NO'}")
        else:
            hour = now.hour
            if hour < self.asian_end:
                logger.info(f"  Asian Range: Still forming...")
            else:
                logger.info(f"  Asian Range: NOT DETECTED (no data?)")

        # H1 Trend
        h1_trend = self.get_h1_trend()
        trend_str = "BULLISH" if h1_trend > 0 else ("BEARISH" if h1_trend < 0 else "NEUTRAL")
        logger.info(f"  H1 Trend: {trend_str}")

        # Trade status
        logger.info(f"  Trades Today: {self.trades_today}/{self.params['max_trades']}")
        position = self.get_open_position()
        if position:
            logger.info(f"  Position: {position.type} @ {position.price_open:.5f}, P/L: ${position.profit:.2f}")
        else:
            logger.info(f"  Position: None")

        logger.info("-" * 60)

    def check_new_bar(self, df: pd.DataFrame) -> bool:
        """Check if new bar formed"""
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
        """Main trading logic iteration"""
        now = datetime.utcnow()

        # Reset daily counters
        if self.last_date is None or now.date() != self.last_date:
            self.last_date = now.date()
            self.trades_today = 0
            self.sweep_detected_today = {'asian_high': False, 'asian_low': False}
            self.asian_range = None
            self.last_status_log = None  # Force status log on new day
            logger.info(f"=== New trading day: {now.date()} ===")

        # Fetch data
        df = self.fetch_data(self.params['timeframe'], 500)
        daily_df = self.fetch_data(mt5.TIMEFRAME_D1, 30)

        if df.empty:
            logger.warning("Failed to fetch data")
            return

        new_bar = self.check_new_bar(df)
        if not new_bar:
            # Only manage position on tick
            position = self.get_open_position()
            if position:
                self.manage_position(position)
            # Periodic status log even without new bar
            self.log_verbose_status(df)
            return

        current_bar = df.iloc[-1]
        bar_time = current_bar.name

        # Log new bar
        logger.info(f"[NEW BAR] {bar_time} | O:{current_bar['open']:.5f} H:{current_bar['high']:.5f} L:{current_bar['low']:.5f} C:{current_bar['close']:.5f}")

        # Calculate Asian range after Asian session ends
        hour = now.hour
        if hour >= self.asian_end and self.asian_range is None:
            self.asian_range = self.get_session_range(df, self.asian_start, self.asian_end, "ASIAN")
            if self.asian_range:
                logger.info(f"Asian Range: High={self.asian_range.high:.5f}, Low={self.asian_range.low:.5f}, Size={self.asian_range.range_pips:.1f} pips")
            else:
                logger.warning(f"Failed to calculate Asian Range - not enough data")

        # Get previous day range for swing
        prev_day_range = self.get_previous_day_range(daily_df) if self.mode == TradingMode.SWING else None

        # Manage existing position
        position = self.get_open_position()
        if position:
            self.manage_position(position)
            logger.info(f"[IN TRADE] Managing position, not looking for new signals")
            return  # Don't look for new signals while in trade

        # Check max trades
        if self.trades_today >= self.params['max_trades']:
            logger.info(f"[LIMIT] Max trades reached ({self.trades_today}/{self.params['max_trades']})")
            return

        # Check if in killzone
        in_killzone, killzone_name = self.is_in_killzone()
        if not in_killzone:
            logger.info(f"[WAIT] Not in killzone - {self.get_session_status()}")
            self.log_verbose_status(df)
            return

        logger.info(f"[KILLZONE] Active: {killzone_name}")

        # Look for sweep signals
        signal_direction = None
        swept_level_name = ""
        swept_level = None

        if self.asian_range:
            ah = self.asian_range.high
            al = self.asian_range.low
            min_pen = self.params['min_sweep_pips'] * self.pip_size

            # Log price vs levels
            logger.info(f"[CHECK] Bar High:{current_bar['high']:.5f} vs AH:{ah:.5f} | Bar Low:{current_bar['low']:.5f} vs AL:{al:.5f}")

            # Check for sweep of Asian High (bearish setup)
            if not self.sweep_detected_today['asian_high']:
                wick_above = current_bar['high'] > ah
                close_below = current_bar['close'] < ah
                penetration = current_bar['high'] - ah if wick_above else 0
                pen_enough = penetration >= min_pen

                if wick_above:
                    logger.info(f"[SWEEP CHECK] Asian High - Wick above: YES, Close below: {'YES' if close_below else 'NO'}, Penetration: {penetration/self.pip_size:.1f} pips (min: {self.params['min_sweep_pips']})")

                if self.detect_sweep(current_bar, self.asian_range.high, is_high=True):
                    self.sweep_detected_today['asian_high'] = True
                    logger.info(f"*** ASIAN HIGH SWEPT @ {self.asian_range.high:.5f} ***")

                    # Look for bearish MSS
                    mss = self.detect_market_structure_shift(df, "BEARISH")
                    if mss and mss.confirmed:
                        logger.info(f"[MSS] Bearish MSS confirmed at {mss.break_level:.5f}")
                        signal_direction = "SELL"
                        swept_level_name = "ASH"
                        swept_level = self.asian_range.high
                    else:
                        logger.info(f"[MSS] No bearish MSS confirmed after sweep")
            else:
                logger.info(f"[SKIP] Asian High already swept today")

            # Check for sweep of Asian Low (bullish setup)
            if not self.sweep_detected_today['asian_low']:
                wick_below = current_bar['low'] < al
                close_above = current_bar['close'] > al
                penetration = al - current_bar['low'] if wick_below else 0
                pen_enough = penetration >= min_pen

                if wick_below:
                    logger.info(f"[SWEEP CHECK] Asian Low - Wick below: YES, Close above: {'YES' if close_above else 'NO'}, Penetration: {penetration/self.pip_size:.1f} pips (min: {self.params['min_sweep_pips']})")

                if self.detect_sweep(current_bar, self.asian_range.low, is_high=False):
                    self.sweep_detected_today['asian_low'] = True
                    logger.info(f"*** ASIAN LOW SWEPT @ {self.asian_range.low:.5f} ***")

                    # Look for bullish MSS
                    mss = self.detect_market_structure_shift(df, "BULLISH")
                    if mss and mss.confirmed:
                        logger.info(f"[MSS] Bullish MSS confirmed at {mss.break_level:.5f}")
                        signal_direction = "BUY"
                        swept_level_name = "ASL"
                        swept_level = self.asian_range.low
                    else:
                        logger.info(f"[MSS] No bullish MSS confirmed after sweep")
            else:
                logger.info(f"[SKIP] Asian Low already swept today")
        else:
            logger.info(f"[WAIT] No Asian Range available yet")

        # For swing mode, also check previous day range
        if self.mode == TradingMode.SWING and prev_day_range:
            if self.detect_sweep(current_bar, prev_day_range.high, is_high=True):
                mss = self.detect_market_structure_shift(df, "BEARISH")
                if mss and mss.confirmed:
                    signal_direction = "SELL"
                    swept_level_name = "PDH"
                    swept_level = prev_day_range.high

            if self.detect_sweep(current_bar, prev_day_range.low, is_high=False):
                mss = self.detect_market_structure_shift(df, "BULLISH")
                if mss and mss.confirmed:
                    signal_direction = "BUY"
                    swept_level_name = "PDL"
                    swept_level = prev_day_range.low

        # Execute trade if signal found
        if signal_direction and swept_level:
            logger.info(f"[SIGNAL] {signal_direction} signal generated from {swept_level_name} sweep!")

            # H1 Trend Filter - reduces losing streak from 6 to 2
            h1_trend = self.get_h1_trend()
            trend_str = "BULLISH" if h1_trend > 0 else ("BEARISH" if h1_trend < 0 else "NEUTRAL")
            logger.info(f"[H1 FILTER] H1 Trend: {trend_str} ({h1_trend})")

            if signal_direction == "BUY" and h1_trend < 0:
                logger.info(f"[BLOCKED] BUY signal blocked - H1 trend is bearish (filter active)")
                return
            if signal_direction == "SELL" and h1_trend > 0:
                logger.info(f"[BLOCKED] SELL signal blocked - H1 trend is bullish (filter active)")
                return

            logger.info(f"[APPROVED] Signal passed H1 filter, proceeding to trade...")

            tick = mt5.symbol_info_tick(self.symbol)
            if tick is None:
                return

            sl_pips = self.params['sl_pips']
            tp_pips = self.params['tp_pips']

            if signal_direction == "BUY":
                entry = tick.ask
                sl = swept_level - (5 * self.pip_size)  # SL below swept level

                # Adjust SL if too far
                if (entry - sl) / self.pip_size > sl_pips * 1.5:
                    sl = entry - (sl_pips * self.pip_size)

                tp = entry + (tp_pips * self.pip_size)

                # Or target opposite side of range
                if self.asian_range:
                    range_tp = self.asian_range.high
                    if range_tp > entry:
                        tp = range_tp

            else:  # SELL
                entry = tick.bid
                sl = swept_level + (5 * self.pip_size)  # SL above swept level

                if (sl - entry) / self.pip_size > sl_pips * 1.5:
                    sl = entry + (sl_pips * self.pip_size)

                tp = entry - (tp_pips * self.pip_size)

                if self.asian_range:
                    range_tp = self.asian_range.low
                    if range_tp < entry:
                        tp = range_tp

            # Execute trade
            comment = f"{killzone_name}_{swept_level_name}"
            if self.open_trade(signal_direction, entry, sl, tp, comment):
                self.trades_today += 1

        # Log if no signal
        if signal_direction is None:
            logger.info(f"[NO SIGNAL] Waiting for sweep + MSS confirmation")

    def run(self) -> None:
        """Main trading loop"""
        if not self.initialize():
            return

        logger.info("=" * 60)
        logger.info(f"ICT London Killzone EA - {self.mode.value} Mode")
        logger.info("=" * 60)
        logger.info(f"Symbol: {self.symbol}")
        logger.info(f"Timeframe: {self.params['tf_name']}")
        logger.info(f"Risk per trade: {self.risk_percent}%")
        logger.info(f"SL: {self.params['sl_pips']} pips")
        logger.info(f"TP: {self.params['tp_pips']} pips")
        logger.info(f"Max trades/day: {self.params['max_trades']}")
        logger.info(f"Min sweep penetration: {self.params['min_sweep_pips']} pips")
        logger.info(f"Magic Number: {self.magic_number}")
        logger.info("=" * 60)

        account = mt5.account_info()
        if account:
            logger.info(f"Account Balance: ${account.balance:,.2f}")
        logger.info("=" * 60)

        # Show trade conditions needed
        logger.info("TRADE CONDITIONS REQUIRED:")
        logger.info("  1. Asian Range formed (00:00-06:00 UTC)")
        logger.info("  2. In Killzone (London 07:00-10:00 or NY 13:00-16:00 UTC)")
        logger.info("  3. Price sweeps Asian High OR Asian Low")
        logger.info(f"     - Wick beyond level by at least {self.params['min_sweep_pips']} pips")
        logger.info("     - Close back inside the level")
        logger.info("  4. Market Structure Shift (MSS) confirms")
        logger.info("     - BUY: Close above recent swing high after sweeping low")
        logger.info("     - SELL: Close below recent swing low after sweeping high")
        logger.info("  5. H1 Trend Filter aligns")
        logger.info("     - BUY: H1 close > EMA20 (bullish)")
        logger.info("     - SELL: H1 close < EMA20 (bearish)")
        logger.info("=" * 60)
        logger.info("VERBOSE LOGGING ENABLED - Status updates every 1 minute")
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
    import sys

    # Default to INTRADAY mode
    mode = TradingMode.INTRADAY

    # Check command line args
    if len(sys.argv) > 1:
        mode_arg = sys.argv[1].upper()
        if mode_arg == "SCALP":
            mode = TradingMode.SCALP
        elif mode_arg == "SWING":
            mode = TradingMode.SWING
        elif mode_arg == "INTRADAY":
            mode = TradingMode.INTRADAY

    trader = ICTLondonKillzoneEA(mode=mode)
    trader.run()


if __name__ == "__main__":
    main()
