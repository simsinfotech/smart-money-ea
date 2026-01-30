"""
SmartMoney Python Trading Bot - MT5 Connector
Handles MT5 connection, data fetching, and order execution
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import config
from logger import logger


# Timeframe mapping
TIMEFRAME_MAP = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
    "W1": mt5.TIMEFRAME_W1,
    "MN1": mt5.TIMEFRAME_MN1
}


class MT5Connector:
    """Handles all MT5 operations."""

    def __init__(self):
        self.connected = False
        self.symbol_info_cache: Dict[str, dict] = {}

    def connect(self) -> bool:
        """Initialize connection to MT5."""
        logger.info("Connecting to MT5...")

        # Initialize MT5 with credentials if provided
        init_success = False
        if config.MT5_LOGIN and config.MT5_PASSWORD and config.MT5_SERVER:
            # Initialize with credentials directly
            if config.MT5_PATH:
                init_success = mt5.initialize(
                    path=config.MT5_PATH,
                    login=config.MT5_LOGIN,
                    password=config.MT5_PASSWORD,
                    server=config.MT5_SERVER
                )
            else:
                init_success = mt5.initialize(
                    login=config.MT5_LOGIN,
                    password=config.MT5_PASSWORD,
                    server=config.MT5_SERVER
                )
        else:
            # Initialize without credentials (use logged-in account)
            if config.MT5_PATH:
                init_success = mt5.initialize(config.MT5_PATH)
            else:
                init_success = mt5.initialize()

        if not init_success:
            logger.error(f"MT5 initialize failed: {mt5.last_error()}")
            return False

        # Get account info
        account_info = mt5.account_info()
        if account_info is None:
            logger.error("Failed to get account info")
            mt5.shutdown()
            return False

        logger.info(f"Connected to MT5: {account_info.server}")
        logger.info(f"Account: {account_info.login} | Balance: ${account_info.balance:.2f}")
        logger.info(f"Leverage: 1:{account_info.leverage}")

        self.connected = True
        return True

    def disconnect(self):
        """Shutdown MT5 connection."""
        mt5.shutdown()
        self.connected = False
        logger.info("Disconnected from MT5")

    def get_symbol_info(self, symbol: str) -> Optional[dict]:
        """Get symbol information and cache it."""
        if symbol in self.symbol_info_cache:
            return self.symbol_info_cache[symbol]

        info = mt5.symbol_info(symbol)
        if info is None:
            logger.error(f"Symbol {symbol} not found")
            return None

        # Make sure symbol is visible
        if not info.visible:
            if not mt5.symbol_select(symbol, True):
                logger.error(f"Failed to select symbol {symbol}")
                return None
            info = mt5.symbol_info(symbol)

        symbol_data = {
            'name': info.name,
            'point': info.point,
            'digits': info.digits,
            'spread': info.spread,
            'tick_size': info.trade_tick_size,
            'tick_value': info.trade_tick_value,
            'contract_size': info.trade_contract_size,
            'volume_min': info.volume_min,
            'volume_max': info.volume_max,
            'volume_step': info.volume_step,
            'stops_level': info.trade_stops_level,
            'bid': info.bid,
            'ask': info.ask
        }

        self.symbol_info_cache[symbol] = symbol_data
        return symbol_data

    def refresh_symbol_info(self, symbol: str) -> Optional[dict]:
        """Refresh symbol info from MT5."""
        if symbol in self.symbol_info_cache:
            del self.symbol_info_cache[symbol]
        return self.get_symbol_info(symbol)

    def get_ohlcv(self, symbol: str, timeframe: str, bars: int = 100) -> Optional[pd.DataFrame]:
        """
        Get OHLCV data for a symbol.

        Args:
            symbol: Trading symbol
            timeframe: Timeframe string (M1, M5, M15, etc.)
            bars: Number of bars to fetch

        Returns:
            DataFrame with columns: time, open, high, low, close, volume
        """
        tf = TIMEFRAME_MAP.get(timeframe, mt5.TIMEFRAME_M15)

        rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)
        if rates is None or len(rates) == 0:
            logger.error(f"Failed to get OHLCV for {symbol}: {mt5.last_error()}")
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.rename(columns={'tick_volume': 'volume'}, inplace=True)

        return df[['time', 'open', 'high', 'low', 'close', 'volume']]

    def get_daily_ohlcv(self, symbol: str, bars: int = 5) -> Optional[pd.DataFrame]:
        """Get daily OHLCV data."""
        return self.get_ohlcv(symbol, "D1", bars)

    def get_weekly_ohlcv(self, symbol: str, bars: int = 3) -> Optional[pd.DataFrame]:
        """Get weekly OHLCV data."""
        return self.get_ohlcv(symbol, "W1", bars)

    def get_current_price(self, symbol: str) -> Tuple[float, float]:
        """Get current bid/ask prices."""
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.error(f"Failed to get tick for {symbol}")
            return 0.0, 0.0
        return tick.bid, tick.ask

    def get_account_info(self) -> Optional[dict]:
        """Get account information."""
        info = mt5.account_info()
        if info is None:
            return None

        return {
            'login': info.login,
            'balance': info.balance,
            'equity': info.equity,
            'margin': info.margin,
            'free_margin': info.margin_free,
            'leverage': info.leverage,
            'profit': info.profit,
            'currency': info.currency
        }

    def get_spread_pips(self, symbol: str) -> float:
        """Get current spread in pips."""
        info = mt5.symbol_info(symbol)
        if info is None:
            return 999.0
        return info.spread / 10.0

    def calculate_lot_size(self, symbol: str, risk_amount: float, sl_points: float,
                           order_type: int = mt5.ORDER_TYPE_BUY) -> float:
        """
        Calculate lot size based on risk amount and SL distance.

        Args:
            symbol: Trading symbol
            risk_amount: Amount willing to risk in account currency
            sl_points: Stop loss distance in points
            order_type: Order type for margin calculation

        Returns:
            Calculated lot size (normalized to lot step)
        """
        info = self.get_symbol_info(symbol)
        if info is None:
            return 0.0

        tick_value = info['tick_value']
        tick_size = info['tick_size']

        if tick_value <= 0 or tick_size <= 0:
            logger.error(f"Invalid tick value/size for {symbol}")
            return config.MIN_LOTS

        # Calculate ticks in SL
        sl_price_distance = sl_points * info['point']
        ticks_in_sl = sl_price_distance / tick_size

        # Loss per lot at SL
        loss_per_lot = ticks_in_sl * tick_value

        if loss_per_lot <= 0:
            return config.MIN_LOTS

        # Calculate lots
        lots = risk_amount / loss_per_lot

        # Normalize to lot step
        volume_step = info['volume_step']
        lots = int(lots / volume_step) * volume_step

        # Apply limits
        lots = max(lots, max(config.MIN_LOTS, info['volume_min']))
        lots = min(lots, min(config.MAX_LOTS, info['volume_max']))

        # Check margin
        price = info['ask'] if order_type == mt5.ORDER_TYPE_BUY else info['bid']
        margin_required = mt5.order_calc_margin(order_type, symbol, lots, price)

        if margin_required is not None:
            account = self.get_account_info()
            if account and margin_required > account['free_margin'] * 0.8:
                # Reduce lot size to fit margin
                max_lots_for_margin = (account['free_margin'] * 0.8) / (margin_required / lots)
                max_lots_for_margin = int(max_lots_for_margin / volume_step) * volume_step
                lots = min(lots, max_lots_for_margin)
                logger.warning(f"Lot size reduced due to margin: {lots}")

        return round(lots, 2)

    def place_market_order(self, symbol: str, order_type: str, lots: float,
                          sl: float, tp: float, comment: str = "SML_EA") -> Optional[int]:
        """
        Place a market order.

        Args:
            symbol: Trading symbol
            order_type: "BUY" or "SELL"
            lots: Lot size
            sl: Stop loss price
            tp: Take profit price
            comment: Order comment

        Returns:
            Order ticket number or None on failure
        """
        info = self.get_symbol_info(symbol)
        if info is None:
            return None

        # Determine order type and price
        if order_type.upper() == "BUY":
            mt5_type = mt5.ORDER_TYPE_BUY
            price = info['ask']
        else:
            mt5_type = mt5.ORDER_TYPE_SELL
            price = info['bid']

        # Normalize prices
        digits = info['digits']
        sl = round(sl, digits)
        tp = round(tp, digits)
        price = round(price, digits)

        # Build request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lots,
            "type": mt5_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 30,
            "magic": config.MAGIC_NUMBER,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        # Send order
        result = mt5.order_send(request)

        if result is None:
            logger.error(f"Order send failed: {mt5.last_error()}")
            return None

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.retcode} - {result.comment}")
            return None

        logger.info(f"Order placed successfully: Ticket {result.order}")
        return result.order

    def modify_position(self, ticket: int, sl: float = None, tp: float = None) -> bool:
        """Modify an existing position's SL/TP."""
        # Get position info
        position = mt5.positions_get(ticket=ticket)
        if not position:
            logger.error(f"Position {ticket} not found")
            return False

        pos = position[0]
        symbol = pos.symbol
        info = self.get_symbol_info(symbol)
        if info is None:
            return False

        digits = info['digits']

        # Use existing values if not provided
        new_sl = round(sl, digits) if sl is not None else pos.sl
        new_tp = round(tp, digits) if tp is not None else pos.tp

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": symbol,
            "position": ticket,
            "sl": new_sl,
            "tp": new_tp,
            "magic": config.MAGIC_NUMBER,
        }

        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Modify position failed: {result.retcode if result else 'None'}")
            return False

        logger.info(f"Position {ticket} modified: SL={new_sl}, TP={new_tp}")
        return True

    def close_position(self, ticket: int, lots: float = None) -> bool:
        """Close a position (full or partial)."""
        position = mt5.positions_get(ticket=ticket)
        if not position:
            logger.error(f"Position {ticket} not found")
            return False

        pos = position[0]
        symbol = pos.symbol
        info = self.get_symbol_info(symbol)
        if info is None:
            return False

        # Determine close direction and price
        if pos.type == mt5.ORDER_TYPE_BUY:
            close_type = mt5.ORDER_TYPE_SELL
            price = info['bid']
        else:
            close_type = mt5.ORDER_TYPE_BUY
            price = info['ask']

        # Use full volume if not specified
        close_volume = lots if lots else pos.volume

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": close_volume,
            "type": close_type,
            "position": ticket,
            "price": price,
            "deviation": 30,
            "magic": config.MAGIC_NUMBER,
            "comment": "SML_Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Close position failed: {result.retcode if result else 'None'}")
            return False

        logger.info(f"Position {ticket} closed: {close_volume} lots")
        return True

    def get_positions(self, symbol: str = None) -> List[dict]:
        """Get open positions for our magic number."""
        if symbol:
            positions = mt5.positions_get(symbol=symbol)
        else:
            positions = mt5.positions_get()

        if positions is None:
            return []

        result = []
        for pos in positions:
            if pos.magic == config.MAGIC_NUMBER:
                result.append({
                    'ticket': pos.ticket,
                    'symbol': pos.symbol,
                    'type': 'BUY' if pos.type == mt5.ORDER_TYPE_BUY else 'SELL',
                    'volume': pos.volume,
                    'price_open': pos.price_open,
                    'sl': pos.sl,
                    'tp': pos.tp,
                    'profit': pos.profit,
                    'swap': pos.swap,
                    'time': datetime.fromtimestamp(pos.time),
                    'comment': pos.comment
                })

        return result

    def count_positions(self, symbol: str = None) -> int:
        """Count open positions for our magic number."""
        return len(self.get_positions(symbol))

    def get_history_pnl(self, from_date: datetime = None) -> float:
        """Calculate P&L from trade history."""
        if from_date is None:
            from_date = datetime.now() - timedelta(days=30)

        to_date = datetime.now() + timedelta(days=1)

        deals = mt5.history_deals_get(from_date, to_date)
        if deals is None:
            return 0.0

        pnl = 0.0
        for deal in deals:
            if deal.magic == config.MAGIC_NUMBER:
                pnl += deal.profit + deal.swap + deal.commission

        return pnl

    def get_daily_pnl(self) -> float:
        """Get today's P&L."""
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        return self.get_history_pnl(today)


# Create global connector instance
mt5_connector = MT5Connector()
