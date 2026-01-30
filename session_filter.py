"""
SmartMoney Python Trading Bot - Session Filter
Handles trading session time checks
"""

from datetime import datetime, timezone
import config
from logger import logger


def time_string_to_minutes(time_str: str) -> int:
    """Convert time string "HH:MM" to minutes from midnight."""
    parts = time_str.split(':')
    if len(parts) >= 2:
        hours = int(parts[0])
        mins = int(parts[1])
        return hours * 60 + mins
    return 0


def get_current_gmt_minutes() -> int:
    """Get current time in GMT as minutes from midnight."""
    now = datetime.now(timezone.utc)
    return now.hour * 60 + now.minute


def is_within_london_session() -> bool:
    """Check if current time is within London session."""
    if not config.USE_LONDON_SESSION:
        return False

    current = get_current_gmt_minutes()
    start = time_string_to_minutes(config.LONDON_START)
    end = time_string_to_minutes(config.LONDON_END)

    return start <= current < end


def is_within_ny_session() -> bool:
    """Check if current time is within New York session."""
    if not config.USE_NY_SESSION:
        return False

    current = get_current_gmt_minutes()
    start = time_string_to_minutes(config.NY_START)
    end = time_string_to_minutes(config.NY_END)

    return start <= current < end


def is_within_asian_session() -> bool:
    """Check if current time is within Asian session."""
    current = get_current_gmt_minutes()
    start = time_string_to_minutes(config.ASIAN_START)
    end = time_string_to_minutes(config.ASIAN_END)

    # Handle overnight session (e.g., 00:00 to 08:00)
    if start < end:
        return start <= current < end
    else:
        # Overnight period
        return current >= start or current < end


def is_low_liquidity_time() -> bool:
    """Check if current time is during low liquidity period."""
    if not config.AVOID_LOW_LIQUIDITY:
        return False

    current = get_current_gmt_minutes()
    start = time_string_to_minutes(config.LOW_LIQUIDITY_START)
    end = time_string_to_minutes(config.LOW_LIQUIDITY_END)

    # Handle overnight period (e.g., 21:00 to 00:00)
    if start > end:
        if current >= start or current < end:
            logger.debug("LOW LIQUIDITY TIME - Skipping entry")
            return True
    else:
        if start <= current < end:
            logger.debug("LOW LIQUIDITY TIME - Skipping entry")
            return True

    return False


def is_within_trading_session() -> bool:
    """Check if current time is within any active trading session."""
    if is_within_london_session():
        return True
    if is_within_ny_session():
        return True
    return False


def get_session_status() -> dict:
    """Get current session status for dashboard/logging."""
    return {
        'london': is_within_london_session(),
        'new_york': is_within_ny_session(),
        'asian': is_within_asian_session(),
        'low_liquidity': is_low_liquidity_time(),
        'can_trade': is_within_trading_session() and not is_low_liquidity_time()
    }


def is_asian_session_complete() -> bool:
    """Check if Asian session has completed for today (needed for ASH/ASL calculation)."""
    current = get_current_gmt_minutes()
    end = time_string_to_minutes(config.ASIAN_END)
    return current >= end
