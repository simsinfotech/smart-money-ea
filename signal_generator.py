"""
SmartMoney Python Trading Bot - Signal Generator
Combines all conditions to generate entry signals
"""

import pandas as pd
from typing import Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import config
from mt5_connector import mt5_connector
from liquidity_levels import LiquidityLevels
from structure_analyzer import StructureAnalyzer, MarketBias
from sweep_detector import SweepDetector, SweepInfo, SweepDirection
from session_filter import is_within_trading_session, is_low_liquidity_time
from logger import logger


class SignalType(Enum):
    """Signal type enumeration."""
    NONE = "NONE"
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class TradeSignal:
    """Contains all information for a trade entry."""
    signal_type: SignalType
    symbol: str
    entry_price: float
    sl_price: float
    tp_price: float
    lot_size: float
    sweep_info: SweepInfo
    rr_ratio: float
    reason: str


class SignalGenerator:
    """Generates trading signals based on Smart Money concepts."""

    def __init__(self, symbol: str, liquidity_levels: LiquidityLevels,
                 structure_analyzer: StructureAnalyzer, sweep_detector: SweepDetector):
        self.symbol = symbol
        self.liquidity_levels = liquidity_levels
        self.structure_analyzer = structure_analyzer
        self.sweep_detector = sweep_detector

    def check_for_signal(self, df: pd.DataFrame = None) -> Optional[TradeSignal]:
        """
        Check all conditions and generate a trade signal if valid.

        Returns:
            TradeSignal if valid entry conditions met, None otherwise
        """
        # Get data if not provided
        if df is None:
            df = mt5_connector.get_ohlcv(self.symbol, config.TIMEFRAME, 50)
            if df is None:
                logger.warning(f"{self.symbol}: No data for signal check")
                return None

        # Check session filter
        if not is_within_trading_session():
            logger.debug(f"{self.symbol}: Not within trading session")
            return None

        if is_low_liquidity_time():
            logger.debug(f"{self.symbol}: Low liquidity time")
            return None

        # Check spread
        if not self._is_spread_acceptable():
            return None

        # Get active sweep
        sweep = self.sweep_detector.get_active_sweep()
        if sweep is None:
            logger.debug(f"{self.symbol}: No active sweep")
            return None

        # Check if sweep level is on cooldown
        if self.sweep_detector.cooldown.is_on_cooldown(sweep.swept_level):
            logger.info(f"{self.symbol}: Level {sweep.swept_level:.5f} is on cooldown")
            return None

        # Check liquidity candle
        if not self._is_liquidity_candle(df, sweep.direction):
            logger.debug(f"{self.symbol}: No liquidity candle")
            return None

        # Determine entry type based on sweep direction
        if sweep.direction == SweepDirection.BULLISH:
            return self._check_buy_signal(df, sweep)
        elif sweep.direction == SweepDirection.BEARISH:
            return self._check_sell_signal(df, sweep)

        return None

    def _check_buy_signal(self, df: pd.DataFrame, sweep: SweepInfo) -> Optional[TradeSignal]:
        """Check conditions for a BUY signal."""
        # Check bias
        if not self.structure_analyzer.is_bullish():
            logger.info(f"{self.symbol}: Bullish sweep but bias is "
                       f"{self.structure_analyzer.get_bias_string()}")
            return None

        # Calculate entry, SL, TP
        entry, sl, tp, rr = self._calculate_buy_levels(sweep)

        if rr < config.MIN_RR:
            logger.info(f"{self.symbol}: R:R {rr:.2f} < minimum {config.MIN_RR}")
            return None

        # Calculate lot size
        info = mt5_connector.get_symbol_info(self.symbol)
        if info is None:
            return None

        account = mt5_connector.get_account_info()
        if account is None:
            return None

        risk_amount = account['equity'] * (config.RISK_PERCENT / 100)
        sl_points = abs(entry - sl) / info['point']

        lots = mt5_connector.calculate_lot_size(self.symbol, risk_amount, sl_points)
        if lots <= 0:
            logger.warning(f"{self.symbol}: Lot size calculation failed")
            return None

        reason = (f"Bullish sweep on {sweep.level_type} at {sweep.swept_level:.5f} | "
                  f"Bias: BULLISH | Penetration: {sweep.penetration_pips:.1f} pips")

        return TradeSignal(
            signal_type=SignalType.BUY,
            symbol=self.symbol,
            entry_price=entry,
            sl_price=sl,
            tp_price=tp,
            lot_size=lots,
            sweep_info=sweep,
            rr_ratio=rr,
            reason=reason
        )

    def _check_sell_signal(self, df: pd.DataFrame, sweep: SweepInfo) -> Optional[TradeSignal]:
        """Check conditions for a SELL signal."""
        # Check bias
        if not self.structure_analyzer.is_bearish():
            logger.info(f"{self.symbol}: Bearish sweep but bias is "
                       f"{self.structure_analyzer.get_bias_string()}")
            return None

        # Calculate entry, SL, TP
        entry, sl, tp, rr = self._calculate_sell_levels(sweep)

        if rr < config.MIN_RR:
            logger.info(f"{self.symbol}: R:R {rr:.2f} < minimum {config.MIN_RR}")
            return None

        # Calculate lot size
        info = mt5_connector.get_symbol_info(self.symbol)
        if info is None:
            return None

        account = mt5_connector.get_account_info()
        if account is None:
            return None

        risk_amount = account['equity'] * (config.RISK_PERCENT / 100)
        sl_points = abs(sl - entry) / info['point']

        lots = mt5_connector.calculate_lot_size(self.symbol, risk_amount, sl_points)
        if lots <= 0:
            logger.warning(f"{self.symbol}: Lot size calculation failed")
            return None

        reason = (f"Bearish sweep on {sweep.level_type} at {sweep.swept_level:.5f} | "
                  f"Bias: BEARISH | Penetration: {sweep.penetration_pips:.1f} pips")

        return TradeSignal(
            signal_type=SignalType.SELL,
            symbol=self.symbol,
            entry_price=entry,
            sl_price=sl,
            tp_price=tp,
            lot_size=lots,
            sweep_info=sweep,
            rr_ratio=rr,
            reason=reason
        )

    def _calculate_buy_levels(self, sweep: SweepInfo) -> Tuple[float, float, float, float]:
        """Calculate entry, SL, TP for a BUY trade."""
        info = mt5_connector.get_symbol_info(self.symbol)
        if info is None:
            return 0, 0, 0, 0

        entry = info['ask']
        point = info['point']

        if config.USE_FIXED_SLTP:
            # Fixed SL/TP
            sl_distance = config.FIXED_SL_POINTS * point

            # Also consider ATR if enabled
            if config.USE_ATR_SL:
                atr_distance = self._get_atr_distance()
                sl_distance = max(sl_distance, atr_distance)

            # Ensure minimum broker distance
            min_distance = info['stops_level'] * point
            sl_distance = max(sl_distance, min_distance, 50 * point)

            # TP based on R:R
            tp_distance = sl_distance * config.MIN_RR
            tp_distance = max(tp_distance, config.FIXED_TP_POINTS * point)

            sl = round(entry - sl_distance, info['digits'])
            tp = round(entry + tp_distance, info['digits'])
        else:
            # Liquidity-based SL
            buffer = config.BE_BUFFER_PIPS * point * 10
            sl = round(sweep.swept_level - buffer, info['digits'])
            sl_distance = entry - sl
            tp_distance = sl_distance * config.MIN_RR
            tp = round(entry + tp_distance, info['digits'])

        rr = tp_distance / sl_distance if sl_distance > 0 else 0

        return entry, sl, tp, rr

    def _calculate_sell_levels(self, sweep: SweepInfo) -> Tuple[float, float, float, float]:
        """Calculate entry, SL, TP for a SELL trade."""
        info = mt5_connector.get_symbol_info(self.symbol)
        if info is None:
            return 0, 0, 0, 0

        entry = info['bid']
        point = info['point']

        if config.USE_FIXED_SLTP:
            # Fixed SL/TP
            sl_distance = config.FIXED_SL_POINTS * point

            # Also consider ATR if enabled
            if config.USE_ATR_SL:
                atr_distance = self._get_atr_distance()
                sl_distance = max(sl_distance, atr_distance)

            # Ensure minimum broker distance
            min_distance = info['stops_level'] * point
            sl_distance = max(sl_distance, min_distance, 50 * point)

            # TP based on R:R
            tp_distance = sl_distance * config.MIN_RR
            tp_distance = max(tp_distance, config.FIXED_TP_POINTS * point)

            sl = round(entry + sl_distance, info['digits'])
            tp = round(entry - tp_distance, info['digits'])
        else:
            # Liquidity-based SL
            buffer = config.BE_BUFFER_PIPS * point * 10
            sl = round(sweep.swept_level + buffer, info['digits'])
            sl_distance = sl - entry
            tp_distance = sl_distance * config.MIN_RR
            tp = round(entry - tp_distance, info['digits'])

        rr = tp_distance / sl_distance if sl_distance > 0 else 0

        return entry, sl, tp, rr

    def _get_atr_distance(self) -> float:
        """Calculate ATR-based SL distance."""
        df = mt5_connector.get_ohlcv(self.symbol, config.TIMEFRAME, config.ATR_PERIOD + 10)
        if df is None or len(df) < config.ATR_PERIOD:
            return 0.0

        # Calculate ATR
        high = df['high']
        low = df['low']
        close = df['close'].shift(1)

        tr1 = high - low
        tr2 = abs(high - close)
        tr3 = abs(low - close)

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=config.ATR_PERIOD).mean().iloc[-1]

        return atr * config.ATR_MULTIPLIER

    def _is_spread_acceptable(self) -> bool:
        """Check if current spread is acceptable."""
        if not config.USE_SPREAD_FILTER:
            return True

        spread = mt5_connector.get_spread_pips(self.symbol)
        if spread > config.MAX_SPREAD_PIPS:
            logger.info(f"{self.symbol}: Spread {spread:.1f} pips > Max {config.MAX_SPREAD_PIPS}")
            return False
        return True

    def _is_liquidity_candle(self, df: pd.DataFrame, sweep_direction: SweepDirection) -> bool:
        """Check if the most recent closed candle is a liquidity candle."""
        if len(df) < 2:
            return False

        # Use bar 1 (most recently closed bar)
        candle = df.iloc[-2]

        open_price = float(candle['open'])
        high = float(candle['high'])
        low = float(candle['low'])
        close = float(candle['close'])

        body = abs(close - open_price)

        # Get pip size
        info = mt5_connector.get_symbol_info(self.symbol)
        if info is None:
            return False
        pip_size = info['point'] * 10

        # Check minimum body size
        if body / pip_size < config.MIN_BODY_PIPS:
            return False

        total_range = high - low
        if total_range <= 0:
            return False

        if sweep_direction == SweepDirection.BULLISH:
            # Need bullish candle with small upper wick
            upper_wick = high - max(open_price, close)
            wick_ratio = upper_wick / total_range

            if wick_ratio <= config.MAX_WICK_RATIO and close > open_price:
                logger.debug(f"{self.symbol}: BULLISH Liquidity Candle - "
                           f"Body: {body/pip_size:.1f} pips, Wick: {wick_ratio*100:.1f}%")
                return True

        elif sweep_direction == SweepDirection.BEARISH:
            # Need bearish candle with small lower wick
            lower_wick = min(open_price, close) - low
            wick_ratio = lower_wick / total_range

            if wick_ratio <= config.MAX_WICK_RATIO and close < open_price:
                logger.debug(f"{self.symbol}: BEARISH Liquidity Candle - "
                           f"Body: {body/pip_size:.1f} pips, Wick: {wick_ratio*100:.1f}%")
                return True

        return False
