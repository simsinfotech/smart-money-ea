"""
SmartMoney Python Trading Bot - Structure Analyzer
Detects swing points and determines market bias
"""

import pandas as pd
from typing import List, Dict, Optional
from enum import Enum
from dataclasses import dataclass
import config
from mt5_connector import mt5_connector
from logger import logger


class MarketBias(Enum):
    """Market bias enumeration."""
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


@dataclass
class SwingPoint:
    """Represents a swing high or low point."""
    price: float
    time: pd.Timestamp
    bar_index: int
    is_high: bool  # True for swing high, False for swing low
    is_higher: Optional[bool] = None  # True if HH/HL, False if LH/LL


class StructureAnalyzer:
    """Analyzes market structure to determine bias."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.swing_highs: List[SwingPoint] = []
        self.swing_lows: List[SwingPoint] = []
        self.current_bias: MarketBias = MarketBias.NEUTRAL
        self.last_swing_high: float = 0.0
        self.prev_swing_high: float = 0.0
        self.last_swing_low: float = 0.0
        self.prev_swing_low: float = 0.0

    def update(self, df: pd.DataFrame = None):
        """Update structure analysis with current data."""
        if df is None:
            df = mt5_connector.get_ohlcv(self.symbol, config.TIMEFRAME, 150)

        if df is None or len(df) < config.SWING_LOOKBACK * 3:
            logger.warning(f"{self.symbol}: Insufficient data for structure analysis")
            return

        self.detect_swing_points(df)
        self.analyze_structure()

    def detect_swing_points(self, df: pd.DataFrame):
        """Detect swing high and low points."""
        self.swing_highs = []
        self.swing_lows = []

        lookback = config.SWING_LOOKBACK
        bars_to_check = min(100, len(df) - lookback)

        for i in range(lookback, bars_to_check):
            # Check for swing high
            if self._is_swing_high(df, i, lookback):
                sp = SwingPoint(
                    price=float(df.iloc[i]['high']),
                    time=df.iloc[i]['time'],
                    bar_index=i,
                    is_high=True
                )
                self.swing_highs.append(sp)

            # Check for swing low
            if self._is_swing_low(df, i, lookback):
                sp = SwingPoint(
                    price=float(df.iloc[i]['low']),
                    time=df.iloc[i]['time'],
                    bar_index=i,
                    is_high=False
                )
                self.swing_lows.append(sp)

        # Sort by bar index (most recent first)
        self.swing_highs.sort(key=lambda x: x.bar_index)
        self.swing_lows.sort(key=lambda x: x.bar_index)

        # Mark as higher/lower
        self._classify_swing_points()

    def _is_swing_high(self, df: pd.DataFrame, bar: int, lookback: int) -> bool:
        """Check if bar is a swing high (local maximum)."""
        high = df.iloc[bar]['high']

        # Check bars before
        for i in range(1, lookback + 1):
            if bar + i >= len(df):
                return False
            if df.iloc[bar + i]['high'] >= high:
                return False

        # Check bars after
        for i in range(1, lookback + 1):
            if bar - i < 0:
                return False
            if df.iloc[bar - i]['high'] >= high:
                return False

        return True

    def _is_swing_low(self, df: pd.DataFrame, bar: int, lookback: int) -> bool:
        """Check if bar is a swing low (local minimum)."""
        low = df.iloc[bar]['low']

        # Check bars before
        for i in range(1, lookback + 1):
            if bar + i >= len(df):
                return False
            if df.iloc[bar + i]['low'] <= low:
                return False

        # Check bars after
        for i in range(1, lookback + 1):
            if bar - i < 0:
                return False
            if df.iloc[bar - i]['low'] <= low:
                return False

        return True

    def _classify_swing_points(self):
        """Classify swing points as HH/HL/LH/LL."""
        # Classify highs
        for i in range(len(self.swing_highs)):
            if i > 0:
                self.swing_highs[i].is_higher = (
                    self.swing_highs[i].price > self.swing_highs[i - 1].price
                )

        # Classify lows
        for i in range(len(self.swing_lows)):
            if i > 0:
                self.swing_lows[i].is_higher = (
                    self.swing_lows[i].price > self.swing_lows[i - 1].price
                )

    def analyze_structure(self):
        """Determine market bias from swing points."""
        high_count = len(self.swing_highs)
        low_count = len(self.swing_lows)

        if high_count < config.MIN_SWINGS or low_count < config.MIN_SWINGS:
            self.current_bias = MarketBias.NEUTRAL
            return

        # Store swing levels
        if high_count > 0:
            self.last_swing_high = self.swing_highs[-1].price
        if high_count > 1:
            self.prev_swing_high = self.swing_highs[-2].price
        if low_count > 0:
            self.last_swing_low = self.swing_lows[-1].price
        if low_count > 1:
            self.prev_swing_low = self.swing_lows[-2].price

        # Count HH/LH and HL/LL in recent swings
        recent_count = 5
        hh_count = 0
        lh_count = 0
        hl_count = 0
        ll_count = 0

        for sp in self.swing_highs[-recent_count:]:
            if sp.is_higher is True:
                hh_count += 1
            elif sp.is_higher is False:
                lh_count += 1

        for sp in self.swing_lows[-recent_count:]:
            if sp.is_higher is True:
                hl_count += 1
            elif sp.is_higher is False:
                ll_count += 1

        min_required = config.MIN_SWINGS - 1

        # Determine bias
        if hh_count >= min_required and hl_count >= min_required:
            self.current_bias = MarketBias.BULLISH
        elif lh_count >= min_required and ll_count >= min_required:
            self.current_bias = MarketBias.BEARISH
        else:
            # Check most recent swings
            last_highs_hh = high_count > 1 and self.last_swing_high > self.prev_swing_high
            last_lows_hl = low_count > 1 and self.last_swing_low > self.prev_swing_low
            last_highs_lh = high_count > 1 and self.last_swing_high < self.prev_swing_high
            last_lows_ll = low_count > 1 and self.last_swing_low < self.prev_swing_low

            if last_highs_hh and last_lows_hl:
                self.current_bias = MarketBias.BULLISH
            elif last_highs_lh and last_lows_ll:
                self.current_bias = MarketBias.BEARISH
            else:
                self.current_bias = MarketBias.NEUTRAL

        logger.debug(f"{self.symbol} Bias: {self.current_bias.value} "
                     f"(HH:{hh_count} LH:{lh_count} HL:{hl_count} LL:{ll_count})")

    def get_bias(self) -> MarketBias:
        """Get current market bias."""
        return self.current_bias

    def get_bias_string(self) -> str:
        """Get current market bias as string."""
        return self.current_bias.value

    def is_bullish(self) -> bool:
        """Check if bias is bullish."""
        return self.current_bias == MarketBias.BULLISH

    def is_bearish(self) -> bool:
        """Check if bias is bearish."""
        return self.current_bias == MarketBias.BEARISH

    def get_swing_summary(self) -> Dict:
        """Get summary of swing points for logging/dashboard."""
        return {
            'bias': self.current_bias.value,
            'swing_highs': len(self.swing_highs),
            'swing_lows': len(self.swing_lows),
            'last_high': self.last_swing_high,
            'prev_high': self.prev_swing_high,
            'last_low': self.last_swing_low,
            'prev_low': self.prev_swing_low
        }
