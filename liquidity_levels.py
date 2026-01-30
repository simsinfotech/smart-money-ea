"""
SmartMoney Python Trading Bot - Liquidity Levels
Calculates PDH/PDL, PWH/PWL, and ASH/ASL levels
"""

import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional, Tuple
import config
from mt5_connector import mt5_connector
from session_filter import time_string_to_minutes, is_asian_session_complete
from logger import logger


class LiquidityLevels:
    """Manages liquidity level calculations for a symbol."""

    def __init__(self, symbol: str):
        self.symbol = symbol

        # Previous Day High/Low
        self.pdh: float = 0.0
        self.pdl: float = 0.0
        self.last_day_update: Optional[datetime] = None

        # Previous Week High/Low
        self.pwh: float = 0.0
        self.pwl: float = 0.0
        self.last_week_update: Optional[datetime] = None

        # Asian Session High/Low
        self.ash: float = 0.0
        self.asl: float = 0.0
        self.last_asian_update: Optional[datetime] = None

    def update_all(self):
        """Update all liquidity levels."""
        if config.USE_PDH_PDL:
            self.calculate_pdh_pdl()
        if config.USE_PWH_PWL:
            self.calculate_pwh_pwl()
        if config.USE_ASH_ASL:
            self.calculate_ash_asl()

    def calculate_pdh_pdl(self):
        """Calculate Previous Day High and Low."""
        now = datetime.now(timezone.utc)
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

        # Only update once per day
        if self.last_day_update and self.last_day_update >= today_start:
            return

        # Get daily data
        df = mt5_connector.get_daily_ohlcv(self.symbol, 5)
        if df is None or len(df) < 2:
            logger.warning(f"{self.symbol}: Failed to get daily data for PDH/PDL")
            return

        # Previous day is the second-to-last bar (index -2)
        # The last bar is the current incomplete day
        prev_day = df.iloc[-2]
        self.pdh = float(prev_day['high'])
        self.pdl = float(prev_day['low'])
        self.last_day_update = today_start

        logger.info(f"{self.symbol} PDH/PDL Updated: PDH={self.pdh:.5f} PDL={self.pdl:.5f}")

    def calculate_pwh_pwl(self):
        """Calculate Previous Week High and Low."""
        now = datetime.now(timezone.utc)

        # Calculate start of current week (Monday)
        days_since_monday = now.weekday()
        week_start = (now - timedelta(days=days_since_monday)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )

        # Only update once per week
        if self.last_week_update and self.last_week_update >= week_start:
            return

        # Get weekly data
        df = mt5_connector.get_weekly_ohlcv(self.symbol, 3)
        if df is None or len(df) < 2:
            logger.warning(f"{self.symbol}: Failed to get weekly data for PWH/PWL")
            return

        # Previous week is the second-to-last bar
        prev_week = df.iloc[-2]
        self.pwh = float(prev_week['high'])
        self.pwl = float(prev_week['low'])
        self.last_week_update = week_start

        logger.info(f"{self.symbol} PWH/PWL Updated: PWH={self.pwh:.5f} PWL={self.pwl:.5f}")

    def calculate_ash_asl(self):
        """Calculate Asian Session High and Low."""
        # Only calculate after Asian session ends
        if not is_asian_session_complete():
            return

        now = datetime.now(timezone.utc)
        today_asian_end = now.replace(
            hour=int(config.ASIAN_END.split(':')[0]),
            minute=int(config.ASIAN_END.split(':')[1]),
            second=0,
            microsecond=0
        )

        # Only update once per day
        if self.last_asian_update and self.last_asian_update >= today_asian_end:
            return

        # Get intraday data for Asian session calculation
        # We need enough bars to cover the Asian session
        df = mt5_connector.get_ohlcv(self.symbol, config.TIMEFRAME, 200)
        if df is None or len(df) < 10:
            logger.warning(f"{self.symbol}: Failed to get data for ASH/ASL")
            return

        # Calculate Asian session time range for today
        asian_start_hour = int(config.ASIAN_START.split(':')[0])
        asian_start_min = int(config.ASIAN_START.split(':')[1])
        asian_end_hour = int(config.ASIAN_END.split(':')[0])
        asian_end_min = int(config.ASIAN_END.split(':')[1])

        today = now.date()
        asian_start = datetime(today.year, today.month, today.day,
                               asian_start_hour, asian_start_min, tzinfo=timezone.utc)
        asian_end = datetime(today.year, today.month, today.day,
                             asian_end_hour, asian_end_min, tzinfo=timezone.utc)

        # Filter bars within Asian session
        df['time'] = pd.to_datetime(df['time']).dt.tz_localize('UTC')
        asian_bars = df[(df['time'] >= asian_start) & (df['time'] < asian_end)]

        if len(asian_bars) == 0:
            logger.debug(f"{self.symbol}: No bars found for Asian session")
            return

        self.ash = float(asian_bars['high'].max())
        self.asl = float(asian_bars['low'].min())
        self.last_asian_update = today_asian_end

        logger.info(f"{self.symbol} ASH/ASL Updated: ASH={self.ash:.5f} ASL={self.asl:.5f}")

    def get_all_levels(self) -> Dict[str, float]:
        """Get all liquidity levels as a dictionary."""
        return {
            'PDH': self.pdh,
            'PDL': self.pdl,
            'PWH': self.pwh,
            'PWL': self.pwl,
            'ASH': self.ash,
            'ASL': self.asl
        }

    def get_high_levels(self) -> Dict[str, float]:
        """Get all high levels (for bearish sweep detection)."""
        levels = {}
        if self.pdh > 0:
            levels['PDH'] = self.pdh
        if self.pwh > 0:
            levels['PWH'] = self.pwh
        if self.ash > 0:
            levels['ASH'] = self.ash
        return levels

    def get_low_levels(self) -> Dict[str, float]:
        """Get all low levels (for bullish sweep detection)."""
        levels = {}
        if self.pdl > 0:
            levels['PDL'] = self.pdl
        if self.pwl > 0:
            levels['PWL'] = self.pwl
        if self.asl > 0:
            levels['ASL'] = self.asl
        return levels

    def get_nearest_high_level(self, current_price: float) -> Tuple[str, float]:
        """Get the nearest high level above current price."""
        levels = self.get_high_levels()
        above_price = {k: v for k, v in levels.items() if v > current_price}

        if not above_price:
            return '', 0.0

        nearest = min(above_price.items(), key=lambda x: x[1])
        return nearest

    def get_nearest_low_level(self, current_price: float) -> Tuple[str, float]:
        """Get the nearest low level below current price."""
        levels = self.get_low_levels()
        below_price = {k: v for k, v in levels.items() if v < current_price and v > 0}

        if not below_price:
            return '', 0.0

        nearest = max(below_price.items(), key=lambda x: x[1])
        return nearest
