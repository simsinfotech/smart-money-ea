"""
SmartMoney Python Trading Bot - Sweep Detector
Detects liquidity sweeps on key levels
"""

import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional
from enum import Enum
from dataclasses import dataclass, field
import config
from mt5_connector import mt5_connector
from liquidity_levels import LiquidityLevels
from logger import logger


class SweepDirection(Enum):
    """Sweep direction enumeration."""
    NONE = "NONE"
    BULLISH = "BULLISH"  # Swept below level (buy signal)
    BEARISH = "BEARISH"  # Swept above level (sell signal)


class SweepState(Enum):
    """Sweep state enumeration."""
    NONE = "NONE"
    ACTIVE = "ACTIVE"
    USED = "USED"
    EXPIRED = "EXPIRED"


@dataclass
class SweepInfo:
    """Information about a detected sweep."""
    id: int
    direction: SweepDirection
    level_type: str  # PDH, PDL, PWH, PWL, ASH, ASL
    swept_level: float
    sweep_low: float
    sweep_high: float
    sweep_time: datetime
    sweep_bar: int
    penetration_pips: float
    state: SweepState = SweepState.ACTIVE
    expiry_time: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if self.expiry_time == datetime.now():
            self.expiry_time = self.sweep_time + timedelta(hours=config.SWEEP_EXPIRY_HOURS)


class LevelCooldown:
    """Tracks cooldown for levels after SL hits."""

    def __init__(self):
        self.cooldowns: Dict[float, Dict] = {}  # level -> {until, hits}

    def add_cooldown(self, level: float):
        """Add a level to cooldown after SL hit."""
        tolerance = config.LEVEL_TOLERANCE_PIPS * 0.0001  # Convert to price

        # Find existing cooldown for this level
        for existing_level in list(self.cooldowns.keys()):
            if abs(existing_level - level) <= tolerance:
                self.cooldowns[existing_level]['hits'] += 1
                self.cooldowns[existing_level]['until'] = (
                    datetime.now(timezone.utc) +
                    timedelta(hours=config.LEVEL_COOLDOWN_HOURS)
                )
                logger.info(f"Level cooldown updated: {level:.5f} "
                           f"(Hits: {self.cooldowns[existing_level]['hits']})")
                return

        # Add new cooldown
        self.cooldowns[level] = {
            'until': datetime.now(timezone.utc) + timedelta(hours=config.LEVEL_COOLDOWN_HOURS),
            'hits': 1
        }
        logger.info(f"Level cooldown added: {level:.5f} for {config.LEVEL_COOLDOWN_HOURS} hours")

    def is_on_cooldown(self, level: float) -> bool:
        """Check if a level is on cooldown."""
        tolerance = config.LEVEL_TOLERANCE_PIPS * 0.0001

        for existing_level, data in self.cooldowns.items():
            if abs(existing_level - level) <= tolerance:
                # Check if permanently blocked
                if data['hits'] >= config.MAX_HITS_PER_LEVEL:
                    logger.debug(f"Level permanently blocked: {level:.5f} (Hit {data['hits']} times)")
                    return True

                # Check if still on cooldown
                if datetime.now(timezone.utc) < data['until']:
                    remaining = (data['until'] - datetime.now(timezone.utc)).total_seconds() / 60
                    logger.debug(f"Level on cooldown: {level:.5f} ({remaining:.0f} min remaining)")
                    return True

        return False

    def cleanup_expired(self):
        """Remove expired cooldowns (except permanent blocks)."""
        now = datetime.now(timezone.utc)
        expired = []

        for level, data in self.cooldowns.items():
            if now > data['until'] and data['hits'] < config.MAX_HITS_PER_LEVEL:
                expired.append(level)

        for level in expired:
            del self.cooldowns[level]


class SweepDetector:
    """Detects liquidity sweeps."""

    def __init__(self, symbol: str, liquidity_levels: LiquidityLevels):
        self.symbol = symbol
        self.liquidity_levels = liquidity_levels
        self.sweeps: List[SweepInfo] = []
        self.next_sweep_id = 1
        self.cooldown = LevelCooldown()

    def check_for_sweeps(self, df: pd.DataFrame = None):
        """Check for sweeps on all liquidity levels."""
        if df is None:
            df = mt5_connector.get_ohlcv(self.symbol, config.TIMEFRAME, 20)

        if df is None or len(df) < 5:
            return

        levels = self.liquidity_levels.get_all_levels()

        # Check high levels (bearish sweeps)
        for level_type in ['PDH', 'PWH', 'ASH']:
            level = levels.get(level_type, 0)
            if level > 0:
                self._detect_sweep(df, level, True, level_type)

        # Check low levels (bullish sweeps)
        for level_type in ['PDL', 'PWL', 'ASL']:
            level = levels.get(level_type, 0)
            if level > 0:
                self._detect_sweep(df, level, False, level_type)

        # Cleanup
        self.expire_sweeps()
        self.cooldown.cleanup_expired()

    def _detect_sweep(self, df: pd.DataFrame, level: float, is_high_level: bool,
                      level_type: str):
        """Detect a sweep on a specific level."""
        # Check if already have active sweep for this level type
        for sweep in self.sweeps:
            if sweep.level_type == level_type and sweep.state == SweepState.ACTIVE:
                return

        # Check if level is on cooldown
        if self.cooldown.is_on_cooldown(level):
            return

        # Use bar 1 (most recently closed bar)
        bar = 1
        if bar >= len(df):
            return

        candle = df.iloc[-bar-1]  # -1 because we want the bar from end
        high = float(candle['high'])
        low = float(candle['low'])
        open_price = float(candle['open'])
        close = float(candle['close'])
        time = candle['time']

        # Get symbol info for pip calculation
        info = mt5_connector.get_symbol_info(self.symbol)
        if info is None:
            return
        pip_size = info['point'] * 10

        if is_high_level:
            # Bearish sweep: price goes above level then closes below
            if high > level and close < level:
                penetration = (high - level) / pip_size

                if penetration >= config.MIN_SWEEP_PIPS:
                    if config.REQUIRE_WICK_SWEEP:
                        body_high = max(open_price, close)
                        if body_high > level:
                            return  # Body broke above - not a wick sweep

                    if self._is_sweep_confirmed(df, bar, is_high_level, level):
                        sweep = SweepInfo(
                            id=self.next_sweep_id,
                            direction=SweepDirection.BEARISH,
                            level_type=level_type,
                            swept_level=level,
                            sweep_high=high,
                            sweep_low=low,
                            sweep_time=time if isinstance(time, datetime) else pd.Timestamp(time).to_pydatetime(),
                            sweep_bar=bar,
                            penetration_pips=penetration
                        )
                        self._add_sweep(sweep)
        else:
            # Bullish sweep: price goes below level then closes above
            if low < level and close > level:
                penetration = (level - low) / pip_size

                if penetration >= config.MIN_SWEEP_PIPS:
                    if config.REQUIRE_WICK_SWEEP:
                        body_low = min(open_price, close)
                        if body_low < level:
                            return  # Body broke below - not a wick sweep

                    if self._is_sweep_confirmed(df, bar, is_high_level, level):
                        sweep = SweepInfo(
                            id=self.next_sweep_id,
                            direction=SweepDirection.BULLISH,
                            level_type=level_type,
                            swept_level=level,
                            sweep_high=high,
                            sweep_low=low,
                            sweep_time=time if isinstance(time, datetime) else pd.Timestamp(time).to_pydatetime(),
                            sweep_bar=bar,
                            penetration_pips=penetration
                        )
                        self._add_sweep(sweep)

    def _is_sweep_confirmed(self, df: pd.DataFrame, sweep_bar: int, is_high_level: bool,
                            level: float) -> bool:
        """Check if sweep is confirmed by subsequent bars."""
        if config.SWEEP_CONFIRM_BARS <= 0:
            return True

        opposite_confirm_count = 0

        for i in range(sweep_bar - 1, max(-1, sweep_bar - config.SWEEP_CONFIRM_BARS - 1), -1):
            if i < 0:
                break

            candle = df.iloc[-i-1]
            close = float(candle['close'])
            open_price = float(candle['open'])
            high = float(candle['high'])
            low = float(candle['low'])

            if is_high_level:
                # For bearish sweep: close must stay below level
                if close > level:
                    logger.debug(f"Sweep NOT confirmed: Bar {i} closed above level")
                    return False

                # High shouldn't break level again
                if high > level:
                    logger.debug(f"Sweep NOT confirmed: Bar {i} high broke above level again")
                    return False

                # Check for bullish candles in confirmation zone
                if config.REQUIRE_DIRECTIONAL_CONFIRM and close > open_price:
                    opposite_confirm_count += 1
                    if opposite_confirm_count > 1:
                        logger.debug("Sweep NOT confirmed: Too many bullish candles in confirmation zone")
                        return False
            else:
                # For bullish sweep: close must stay above level
                if close < level:
                    logger.debug(f"Sweep NOT confirmed: Bar {i} closed below level")
                    return False

                # Low shouldn't break level again
                if low < level:
                    logger.debug(f"Sweep NOT confirmed: Bar {i} low broke below level again")
                    return False

                # Check for bearish candles in confirmation zone
                if config.REQUIRE_DIRECTIONAL_CONFIRM and close < open_price:
                    opposite_confirm_count += 1
                    if opposite_confirm_count > 1:
                        logger.debug("Sweep NOT confirmed: Too many bearish candles in confirmation zone")
                        return False

        logger.debug(f"Sweep CONFIRMED after {config.SWEEP_CONFIRM_BARS} bars")
        return True

    def _add_sweep(self, sweep: SweepInfo):
        """Add a new sweep."""
        self.sweeps.append(sweep)
        self.next_sweep_id += 1

        logger.info(f"{sweep.direction.value} SWEEP on {sweep.level_type} "
                   f"at {sweep.swept_level:.5f} | Penetration: {sweep.penetration_pips:.1f} pips")

    def get_active_sweep(self) -> Optional[SweepInfo]:
        """Get the most recent active sweep."""
        active_sweeps = [s for s in self.sweeps if s.state == SweepState.ACTIVE]
        if not active_sweeps:
            return None

        # Return most recent
        return max(active_sweeps, key=lambda s: s.sweep_time)

    def mark_sweep_used(self, sweep_id: int):
        """Mark a sweep as used after trade entry."""
        for sweep in self.sweeps:
            if sweep.id == sweep_id:
                sweep.state = SweepState.USED
                logger.debug(f"Sweep {sweep_id} marked as used")
                return

    def expire_sweeps(self):
        """Expire old sweeps."""
        now = datetime.now(timezone.utc)

        for sweep in self.sweeps:
            if sweep.state != SweepState.ACTIVE:
                continue

            # Convert sweep_time to UTC if needed
            sweep_time = sweep.sweep_time
            if sweep_time.tzinfo is None:
                sweep_time = sweep_time.replace(tzinfo=timezone.utc)

            expiry = sweep_time + timedelta(hours=config.SWEEP_EXPIRY_HOURS)
            if now > expiry:
                sweep.state = SweepState.EXPIRED
                logger.debug(f"Sweep {sweep.id} expired")
                continue

            # Also expire if price moved too far from level
            bid, _ = mt5_connector.get_current_price(self.symbol)
            if bid > 0:
                info = mt5_connector.get_symbol_info(self.symbol)
                if info:
                    max_distance = 100 * info['point'] * 10  # 100 pips
                    if abs(bid - sweep.swept_level) > max_distance:
                        sweep.state = SweepState.EXPIRED
                        logger.debug(f"Sweep {sweep.id} expired (price moved away)")

    def add_level_cooldown(self, level: float):
        """Add a level to cooldown (called after SL hit)."""
        self.cooldown.add_cooldown(level)

    def has_active_bullish_sweep(self) -> bool:
        """Check if there's an active bullish sweep."""
        sweep = self.get_active_sweep()
        return sweep is not None and sweep.direction == SweepDirection.BULLISH

    def has_active_bearish_sweep(self) -> bool:
        """Check if there's an active bearish sweep."""
        sweep = self.get_active_sweep()
        return sweep is not None and sweep.direction == SweepDirection.BEARISH

    def get_sweep_summary(self) -> Dict:
        """Get summary for logging/dashboard."""
        active = [s for s in self.sweeps if s.state == SweepState.ACTIVE]
        return {
            'total_sweeps': len(self.sweeps),
            'active_sweeps': len(active),
            'cooldowns': len(self.cooldown.cooldowns),
            'active_direction': active[0].direction.value if active else 'NONE'
        }
