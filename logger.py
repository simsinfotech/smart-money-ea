"""
SmartMoney Python Trading Bot - Logger Module
Handles logging for trades and system events
"""

import logging
import os
from datetime import datetime
import config


def setup_logger(name: str = "SmartMoney") -> logging.Logger:
    """Set up and return a configured logger."""
    logger = logging.getLogger(name)

    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger

    # Set log level
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR
    }
    logger.setLevel(level_map.get(config.LOG_LEVEL, logging.INFO))

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_format = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler
    if config.LOG_TO_FILE:
        log_dir = config.LOG_DIR
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        log_file = os.path.join(log_dir, f"smartmoney_{datetime.now().strftime('%Y%m%d')}.log")
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(funcName)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


def log_trade(logger: logging.Logger, trade_type: str, symbol: str,
              entry: float, sl: float, tp: float, lots: float,
              rr: float, reason: str = ""):
    """Log trade execution details."""
    logger.info("=" * 60)
    logger.info(f"TRADE OPENED: {trade_type} {symbol}")
    logger.info(f"Entry: {entry:.5f}")
    logger.info(f"SL: {sl:.5f} | TP: {tp:.5f}")
    logger.info(f"Lots: {lots:.2f} | R:R: 1:{rr:.2f}")
    if reason:
        logger.info(f"Reason: {reason}")
    logger.info("=" * 60)


def log_sweep(logger: logging.Logger, direction: str, level_type: str,
              level: float, penetration: float):
    """Log sweep detection."""
    logger.info(f"SWEEP DETECTED: {direction} on {level_type}")
    logger.info(f"Level: {level:.5f} | Penetration: {penetration:.1f} pips")


def log_signal(logger: logging.Logger, signal_type: str, symbol: str, reason: str):
    """Log signal generation or rejection."""
    logger.info(f"SIGNAL: {signal_type} on {symbol}")
    logger.info(f"Details: {reason}")


def log_position_update(logger: logging.Logger, action: str, ticket: int,
                        details: str = ""):
    """Log position management actions."""
    logger.info(f"POSITION UPDATE: {action} | Ticket: {ticket}")
    if details:
        logger.info(f"Details: {details}")


# Create a default logger instance
logger = setup_logger()
