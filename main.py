"""
SmartMoney Python Trading Bot - Main Entry Point
Runs the trading bot with all modules
"""

import time
import signal
import sys
from datetime import datetime, timezone
from typing import Dict
import pandas as pd

import config
from mt5_connector import mt5_connector
from logger import logger, log_trade
from session_filter import is_within_trading_session, is_low_liquidity_time, get_session_status
from liquidity_levels import LiquidityLevels
from structure_analyzer import StructureAnalyzer
from sweep_detector import SweepDetector
from signal_generator import SignalGenerator, SignalType
from risk_manager import risk_manager


class SmartMoneyBot:
    """Main trading bot class."""

    def __init__(self):
        self.running = False
        self.last_bar_times: Dict[str, datetime] = {}

        # Components per symbol
        self.liquidity_levels: Dict[str, LiquidityLevels] = {}
        self.structure_analyzers: Dict[str, StructureAnalyzer] = {}
        self.sweep_detectors: Dict[str, SweepDetector] = {}
        self.signal_generators: Dict[str, SignalGenerator] = {}

    def initialize(self) -> bool:
        """Initialize the bot and connect to MT5."""
        logger.info("=" * 60)
        logger.info("SmartMoney Python Trading Bot v1.0")
        logger.info("=" * 60)

        # Connect to MT5
        if not mt5_connector.connect():
            logger.error("Failed to connect to MT5")
            return False

        # Initialize components for each symbol
        for symbol in config.SYMBOLS:
            # Verify symbol exists
            info = mt5_connector.get_symbol_info(symbol)
            if info is None:
                logger.error(f"Symbol {symbol} not found, skipping")
                continue

            logger.info(f"Initializing {symbol}...")

            # Create components
            self.liquidity_levels[symbol] = LiquidityLevels(symbol)
            self.structure_analyzers[symbol] = StructureAnalyzer(symbol)
            self.sweep_detectors[symbol] = SweepDetector(
                symbol, self.liquidity_levels[symbol]
            )
            self.signal_generators[symbol] = SignalGenerator(
                symbol,
                self.liquidity_levels[symbol],
                self.structure_analyzers[symbol],
                self.sweep_detectors[symbol]
            )

            # Initialize last bar time
            df = mt5_connector.get_ohlcv(symbol, config.TIMEFRAME, 2)
            if df is not None and len(df) > 0:
                self.last_bar_times[symbol] = df.iloc[-1]['time']

            # Initial updates
            self.liquidity_levels[symbol].update_all()
            self.structure_analyzers[symbol].update()

            logger.info(f"{symbol} initialized - Point: {info['point']}, Spread: {info['spread']}")

        if not self.liquidity_levels:
            logger.error("No symbols initialized")
            return False

        logger.info("=" * 60)
        logger.info(f"Symbols: {list(self.liquidity_levels.keys())}")
        logger.info(f"Timeframe: {config.TIMEFRAME}")
        logger.info(f"Risk per trade: {config.RISK_PERCENT}%")
        logger.info(f"Max positions per symbol: {config.MAX_POSITIONS}")
        logger.info(f"Daily loss limit: {config.DAILY_LOSS_LIMIT}%")
        logger.info("=" * 60)

        return True

    def run(self):
        """Main trading loop."""
        self.running = True

        logger.info("Starting main loop...")

        while self.running:
            try:
                for symbol in self.liquidity_levels.keys():
                    self._process_symbol(symbol)

                # Manage all positions
                risk_manager.manage_positions(self.sweep_detectors)

                # Sleep before next iteration
                time.sleep(config.SLEEP_SECONDS)

            except KeyboardInterrupt:
                logger.info("Shutdown requested by user")
                self.running = False
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                time.sleep(5)  # Wait before retry

        self.shutdown()

    def _process_symbol(self, symbol: str):
        """Process a single symbol."""
        # Get current data
        df = mt5_connector.get_ohlcv(symbol, config.TIMEFRAME, 150)
        if df is None or len(df) < 10:
            return

        # Check for new bar
        current_bar_time = df.iloc[-1]['time']
        if symbol in self.last_bar_times and current_bar_time == self.last_bar_times[symbol]:
            return

        self.last_bar_times[symbol] = current_bar_time
        logger.debug(f"{symbol}: New bar at {current_bar_time}")

        # Update liquidity levels
        self.liquidity_levels[symbol].update_all()

        # Update structure
        self.structure_analyzers[symbol].update(df)

        # Check for sweeps
        self.sweep_detectors[symbol].check_for_sweeps(df)

        # Log current state
        levels = self.liquidity_levels[symbol].get_all_levels()
        bias = self.structure_analyzers[symbol].get_bias_string()
        sweep_summary = self.sweep_detectors[symbol].get_sweep_summary()

        logger.debug(f"{symbol}: Bias={bias} | Active Sweeps={sweep_summary['active_sweeps']}")

        # Check session and signals
        if is_within_trading_session() and not is_low_liquidity_time():
            # Check if we can open a position
            if risk_manager.can_open_position(symbol):
                # Check for entry signal
                signal = self.signal_generators[symbol].check_for_signal(df)
                if signal is not None:
                    self._execute_trade(signal)

    def _execute_trade(self, signal):
        """Execute a trade based on the signal."""
        symbol = signal.symbol

        logger.info("=" * 60)
        logger.info(f"ENTRY SIGNAL: {signal.signal_type.value} {symbol}")
        logger.info(f"Entry: {signal.entry_price:.5f}")
        logger.info(f"SL: {signal.sl_price:.5f} | TP: {signal.tp_price:.5f}")
        logger.info(f"Lots: {signal.lot_size:.2f} | R:R: 1:{signal.rr_ratio:.2f}")
        logger.info(f"Reason: {signal.reason}")
        logger.info("=" * 60)

        # Place the order
        ticket = mt5_connector.place_market_order(
            symbol=symbol,
            order_type=signal.signal_type.value,
            lots=signal.lot_size,
            sl=signal.sl_price,
            tp=signal.tp_price,
            comment="SML_EA"
        )

        if ticket is not None:
            # Track the position
            risk_manager.track_position(
                ticket=ticket,
                symbol=symbol,
                entry_price=signal.entry_price,
                lots=signal.lot_size,
                sl=signal.sl_price,
                tp=signal.tp_price,
                trade_type=signal.signal_type.value,
                swept_level=signal.sweep_info.swept_level
            )

            # Mark sweep as used
            self.sweep_detectors[symbol].mark_sweep_used(signal.sweep_info.id)

            log_trade(
                logger,
                signal.signal_type.value,
                symbol,
                signal.entry_price,
                signal.sl_price,
                signal.tp_price,
                signal.lot_size,
                signal.rr_ratio,
                signal.reason
            )
        else:
            logger.error(f"Failed to place order for {symbol}")

    def shutdown(self):
        """Clean shutdown of the bot."""
        logger.info("Shutting down...")
        mt5_connector.disconnect()
        logger.info("Bot stopped")

    def print_status(self):
        """Print current bot status."""
        logger.info("=" * 60)
        logger.info("Current Status:")
        logger.info("=" * 60)

        # Session status
        session = get_session_status()
        logger.info(f"London: {'Active' if session['london'] else 'Inactive'}")
        logger.info(f"New York: {'Active' if session['new_york'] else 'Inactive'}")
        logger.info(f"Low Liquidity: {'Yes' if session['low_liquidity'] else 'No'}")
        logger.info(f"Can Trade: {'Yes' if session['can_trade'] else 'No'}")

        # Risk stats
        stats = risk_manager.get_daily_stats()
        logger.info(f"Daily P&L: ${stats['daily_pnl']:.2f}")
        logger.info(f"Open Positions: {stats['open_positions']}")

        # Per symbol status
        for symbol in self.liquidity_levels.keys():
            levels = self.liquidity_levels[symbol].get_all_levels()
            bias = self.structure_analyzers[symbol].get_bias_string()
            sweep = self.sweep_detectors[symbol].get_sweep_summary()

            logger.info(f"\n{symbol}:")
            logger.info(f"  Bias: {bias}")
            logger.info(f"  PDH: {levels['PDH']:.5f} | PDL: {levels['PDL']:.5f}")
            logger.info(f"  Active Sweeps: {sweep['active_sweeps']}")

        logger.info("=" * 60)


def signal_handler(signum, frame):
    """Handle shutdown signals."""
    logger.info("Received shutdown signal")
    sys.exit(0)


def main():
    """Main entry point."""
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Create and run bot
    bot = SmartMoneyBot()

    if not bot.initialize():
        logger.error("Failed to initialize bot")
        sys.exit(1)

    # Print initial status
    bot.print_status()

    # Run main loop
    bot.run()


if __name__ == "__main__":
    main()
