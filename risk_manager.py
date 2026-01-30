"""
SmartMoney Python Trading Bot - Risk Manager
Handles lot sizing, position limits, and daily loss tracking
"""

from datetime import datetime, timezone
from typing import Dict, List, Optional
from dataclasses import dataclass
import config
from mt5_connector import mt5_connector
from logger import logger


@dataclass
class PositionState:
    """Tracks the state of an open position."""
    ticket: int
    symbol: str
    entry_price: float
    original_lots: float
    current_lots: float
    sl: float
    tp: float
    trade_type: str  # "BUY" or "SELL"
    tp1_hit: bool = False
    be_active: bool = False
    swept_level: float = 0.0  # For cooldown tracking


class RiskManager:
    """Manages risk across all trading operations."""

    def __init__(self):
        self.tracked_positions: Dict[int, PositionState] = {}
        self.daily_pnl: float = 0.0
        self.daily_wins: int = 0
        self.daily_losses: int = 0
        self.last_pnl_update: Optional[datetime] = None

    def can_open_position(self, symbol: str) -> bool:
        """Check if a new position can be opened."""
        # Check max positions
        position_count = mt5_connector.count_positions(symbol)
        if position_count >= config.MAX_POSITIONS:
            logger.info(f"{symbol}: Max positions reached ({position_count}/{config.MAX_POSITIONS})")
            return False

        # Check daily loss limit
        self.update_pnl()
        account = mt5_connector.get_account_info()
        if account is None:
            return False

        max_daily_loss = account['equity'] * (config.DAILY_LOSS_LIMIT / 100)
        if self.daily_pnl < -max_daily_loss:
            logger.warning(f"Daily loss limit reached: ${self.daily_pnl:.2f}")
            return False

        return True

    def update_pnl(self):
        """Update daily P&L tracking."""
        now = datetime.now(timezone.utc)

        # Only update once per minute
        if self.last_pnl_update:
            if (now - self.last_pnl_update).total_seconds() < 60:
                return

        self.last_pnl_update = now

        # Get today's P&L from history
        self.daily_pnl = mt5_connector.get_daily_pnl()

        # Add floating P&L from open positions
        positions = mt5_connector.get_positions()
        for pos in positions:
            self.daily_pnl += pos['profit'] + pos['swap']

    def track_position(self, ticket: int, symbol: str, entry_price: float,
                       lots: float, sl: float, tp: float, trade_type: str,
                       swept_level: float = 0.0):
        """Start tracking a new position."""
        self.tracked_positions[ticket] = PositionState(
            ticket=ticket,
            symbol=symbol,
            entry_price=entry_price,
            original_lots=lots,
            current_lots=lots,
            sl=sl,
            tp=tp,
            trade_type=trade_type,
            swept_level=swept_level
        )
        logger.info(f"Tracking position {ticket}: {trade_type} {symbol} @ {entry_price}")

    def manage_positions(self, sweep_detectors: Dict = None):
        """Manage all tracked positions (breakeven, trailing, partial close)."""
        positions = mt5_connector.get_positions()

        # Get list of open tickets
        open_tickets = {pos['ticket'] for pos in positions}

        # Check for closed positions
        closed_tickets = set(self.tracked_positions.keys()) - open_tickets
        for ticket in closed_tickets:
            self._handle_closed_position(ticket, sweep_detectors)

        # Manage open positions
        for pos in positions:
            ticket = pos['ticket']
            if ticket not in self.tracked_positions:
                continue

            state = self.tracked_positions[ticket]

            # Check for breakeven
            if config.USE_BREAKEVEN and not state.be_active:
                self._check_breakeven(pos, state)

            # Check for trailing stop
            if config.USE_TRAILING and state.be_active:
                self._check_trailing_stop(pos, state)

    def _handle_closed_position(self, ticket: int, sweep_detectors: Dict = None):
        """Handle a position that has been closed."""
        if ticket not in self.tracked_positions:
            return

        state = self.tracked_positions[ticket]

        # Determine if it was a win or loss (check history)
        # This is a simplified check - you may need to query deal history
        # For now, we'll mark the level as cooldown if position closed
        # (In production, check if closed at SL specifically)

        logger.info(f"Position {ticket} closed")

        # Add level to cooldown if we have sweep detector reference
        if sweep_detectors and state.symbol in sweep_detectors and state.swept_level > 0:
            sweep_detectors[state.symbol].add_level_cooldown(state.swept_level)
            logger.info(f"Added level {state.swept_level:.5f} to cooldown")

        # Remove from tracking
        del self.tracked_positions[ticket]

    def _check_breakeven(self, pos: dict, state: PositionState):
        """Check if position should be moved to breakeven."""
        info = mt5_connector.get_symbol_info(state.symbol)
        if info is None:
            return

        current_bid, current_ask = mt5_connector.get_current_price(state.symbol)

        if state.trade_type == "BUY":
            current_price = current_bid
            sl_distance = state.entry_price - state.sl
            profit_distance = current_price - state.entry_price

            # Check if profit reached BE trigger
            if sl_distance > 0:
                current_rr = profit_distance / sl_distance
                if current_rr >= config.BE_TRIGGER_RR:
                    # Move SL to entry + buffer
                    buffer = config.BE_BUFFER_PIPS * info['point'] * 10
                    new_sl = round(state.entry_price + buffer, info['digits'])

                    if new_sl > state.sl:
                        if mt5_connector.modify_position(state.ticket, sl=new_sl):
                            state.be_active = True
                            state.sl = new_sl
                            logger.info(f"Breakeven activated for {state.ticket} at {new_sl}")
        else:
            current_price = current_ask
            sl_distance = state.sl - state.entry_price
            profit_distance = state.entry_price - current_price

            if sl_distance > 0:
                current_rr = profit_distance / sl_distance
                if current_rr >= config.BE_TRIGGER_RR:
                    buffer = config.BE_BUFFER_PIPS * info['point'] * 10
                    new_sl = round(state.entry_price - buffer, info['digits'])

                    if new_sl < state.sl:
                        if mt5_connector.modify_position(state.ticket, sl=new_sl):
                            state.be_active = True
                            state.sl = new_sl
                            logger.info(f"Breakeven activated for {state.ticket} at {new_sl}")

    def _check_trailing_stop(self, pos: dict, state: PositionState):
        """Check and update trailing stop."""
        info = mt5_connector.get_symbol_info(state.symbol)
        if info is None:
            return

        trailing_distance = config.TRAILING_PIPS * info['point'] * 10
        current_bid, current_ask = mt5_connector.get_current_price(state.symbol)

        if state.trade_type == "BUY":
            new_sl = round(current_bid - trailing_distance, info['digits'])

            if new_sl > state.sl:
                if mt5_connector.modify_position(state.ticket, sl=new_sl):
                    state.sl = new_sl
                    logger.debug(f"Trailing stop updated for {state.ticket} to {new_sl}")
        else:
            new_sl = round(current_ask + trailing_distance, info['digits'])

            if new_sl < state.sl:
                if mt5_connector.modify_position(state.ticket, sl=new_sl):
                    state.sl = new_sl
                    logger.debug(f"Trailing stop updated for {state.ticket} to {new_sl}")

    def get_daily_stats(self) -> Dict:
        """Get daily trading statistics."""
        self.update_pnl()
        return {
            'daily_pnl': self.daily_pnl,
            'daily_wins': self.daily_wins,
            'daily_losses': self.daily_losses,
            'open_positions': len(self.tracked_positions)
        }

    def reset_daily_stats(self):
        """Reset daily statistics (call at start of new day)."""
        self.daily_pnl = 0.0
        self.daily_wins = 0
        self.daily_losses = 0
        logger.info("Daily stats reset")


# Global risk manager instance
risk_manager = RiskManager()
