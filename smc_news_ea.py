"""
SMC News EA - High Impact News Trading
Target: 10:1 to 15:1 Risk:Reward

Strategy Logic:
1. Only trades during scheduled high-impact news events
2. Identifies pre-news liquidity levels (15-30 min range)
3. Waits for news spike to sweep liquidity
4. Enters on reversal after the sweep
5. Targets large moves that follow news releases

Key News Events (USD/Gold Impact):
- NFP (Non-Farm Payrolls) - First Friday of month
- FOMC (Interest Rate Decision)
- CPI (Consumer Price Index)
- PPI (Producer Price Index)
- Retail Sales
- GDP
- Unemployment Claims (weekly)
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta, time as dt_time
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import time
import logging
import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('smc_news.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class NewsEvent:
    name: str
    date: datetime
    time_utc: dt_time
    impact: str  # "HIGH", "MEDIUM"
    currency: str  # "USD", "EUR", etc.


@dataclass
class PreNewsRange:
    high: float
    low: float
    formed_at: datetime


@dataclass
class NewsSignal:
    direction: str
    sweep_level: float
    entry_price: float
    signal_time: datetime


class SMCNewsTrader:
    def __init__(self):
        self.symbol = "XAUUSD.s"
        self.magic_number = 202603
        self.risk_percent = 1.0  # 1% risk per trade

        # News trading parameters
        self.pre_news_minutes = 30  # Minutes before news to form range
        self.post_news_minutes = 60  # Minutes after news to trade
        self.min_range_pips = 10  # Minimum pre-news range
        self.max_range_pips = 50  # Maximum pre-news range
        self.sweep_buffer_pips = 5  # Buffer for valid sweep

        # Risk management
        self.sl_buffer_pips = 10  # SL beyond the range
        self.target_rr = 15  # 15:1 target
        self.max_trades_per_news = 1

        # State tracking
        self.current_news: Optional[NewsEvent] = None
        self.pre_news_range: Optional[PreNewsRange] = None
        self.pending_signal: Optional[NewsSignal] = None
        self.traded_this_news: bool = False
        self.last_bar_time: Optional[datetime] = None

        # News schedule (manually defined - update weekly)
        self.news_schedule: List[NewsEvent] = []

        # Symbol info
        self.symbol_info = None
        self.point = 0.0
        self.pip_size = 0.1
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

        self.symbol_info = mt5.symbol_info(self.symbol)
        if self.symbol_info is None:
            logger.error(f"Symbol {self.symbol} not found")
            return False

        if not self.symbol_info.visible:
            if not mt5.symbol_select(self.symbol, True):
                logger.error(f"Failed to enable symbol {self.symbol}")
                return False

        self.point = self.symbol_info.point
        self.tick_value = self.symbol_info.trade_tick_value
        self.min_lot = self.symbol_info.volume_min
        self.max_lot = self.symbol_info.volume_max
        self.lot_step = self.symbol_info.volume_step

        # Load news schedule
        self.load_news_schedule()

        return True

    def load_news_schedule(self):
        """Load upcoming high-impact news events"""
        # This would ideally pull from an API like ForexFactory
        # For now, define major recurring events

        now = datetime.now()
        year = now.year
        month = now.month

        # Common high-impact USD news times (UTC)
        # NFP - First Friday 13:30 UTC
        # FOMC - Variable, usually 19:00 UTC
        # CPI - Usually around 13:30 UTC
        # Retail Sales - Usually around 13:30 UTC

        self.news_schedule = []

        # Add weekly unemployment claims (every Thursday 13:30 UTC)
        for day_offset in range(7):
            check_date = now.date() + timedelta(days=day_offset)
            if check_date.weekday() == 3:  # Thursday
                self.news_schedule.append(NewsEvent(
                    name="Unemployment Claims",
                    date=datetime.combine(check_date, dt_time(0, 0)),
                    time_utc=dt_time(13, 30),
                    impact="HIGH",
                    currency="USD"
                ))

        # Add first Friday NFP (if within next 7 days)
        for day_offset in range(14):
            check_date = now.date() + timedelta(days=day_offset)
            if check_date.weekday() == 4 and check_date.day <= 7:  # First Friday
                self.news_schedule.append(NewsEvent(
                    name="NFP",
                    date=datetime.combine(check_date, dt_time(0, 0)),
                    time_utc=dt_time(13, 30),
                    impact="HIGH",
                    currency="USD"
                ))

        # Manual news events can be added here
        # Example: FOMC meetings, CPI releases, etc.
        # self.news_schedule.append(NewsEvent(
        #     name="FOMC",
        #     date=datetime(2026, 1, 29),
        #     time_utc=dt_time(19, 0),
        #     impact="HIGH",
        #     currency="USD"
        # ))

        logger.info(f"Loaded {len(self.news_schedule)} upcoming news events")
        for event in self.news_schedule:
            logger.info(f"  - {event.name}: {event.date.date()} {event.time_utc}")

    def add_news_event(self, name: str, date: datetime, time_utc: dt_time):
        """Manually add a news event"""
        self.news_schedule.append(NewsEvent(
            name=name,
            date=date,
            time_utc=time_utc,
            impact="HIGH",
            currency="USD"
        ))
        logger.info(f"Added news event: {name} at {date.date()} {time_utc}")

    def fetch_data(self, tf, bars=500) -> pd.DataFrame:
        """Fetch historical data"""
        rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, bars)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_upcoming_news(self) -> Optional[NewsEvent]:
        """Get the next upcoming news event"""
        now = datetime.now()

        for event in self.news_schedule:
            event_datetime = datetime.combine(event.date.date(), event.time_utc)

            # Check if event is within trading window
            pre_news_start = event_datetime - timedelta(minutes=self.pre_news_minutes)
            post_news_end = event_datetime + timedelta(minutes=self.post_news_minutes)

            if pre_news_start <= now <= post_news_end:
                return event

        return None

    def is_pre_news_period(self, event: NewsEvent) -> bool:
        """Check if we're in the pre-news range formation period"""
        now = datetime.now()
        event_datetime = datetime.combine(event.date.date(), event.time_utc)
        pre_news_start = event_datetime - timedelta(minutes=self.pre_news_minutes)

        return pre_news_start <= now < event_datetime

    def is_post_news_period(self, event: NewsEvent) -> bool:
        """Check if we're in the post-news trading period"""
        now = datetime.now()
        event_datetime = datetime.combine(event.date.date(), event.time_utc)
        post_news_end = event_datetime + timedelta(minutes=self.post_news_minutes)

        return event_datetime <= now <= post_news_end

    def form_pre_news_range(self, df_m5: pd.DataFrame, event: NewsEvent) -> Optional[PreNewsRange]:
        """Form the pre-news liquidity range"""
        event_datetime = datetime.combine(event.date.date(), event.time_utc)
        pre_news_start = event_datetime - timedelta(minutes=self.pre_news_minutes)

        # Get bars in pre-news period
        mask = (df_m5.index >= pre_news_start) & (df_m5.index < event_datetime)
        pre_news_bars = df_m5[mask]

        if len(pre_news_bars) < 3:
            return None

        range_high = pre_news_bars['high'].max()
        range_low = pre_news_bars['low'].min()
        range_size = (range_high - range_low) / self.pip_size

        # Validate range size
        if range_size < self.min_range_pips or range_size > self.max_range_pips:
            return None

        return PreNewsRange(
            high=range_high,
            low=range_low,
            formed_at=datetime.now()
        )

    def detect_news_sweep(self, bar: pd.Series, pre_range: PreNewsRange) -> Optional[NewsSignal]:
        """Detect liquidity sweep during news spike"""
        if pre_range is None:
            return None

        buffer = self.sweep_buffer_pips * self.pip_size

        # Bullish sweep - spike below range low, close back above
        if bar['low'] < pre_range.low - buffer and bar['close'] > pre_range.low:
            return NewsSignal(
                direction="BUY",
                sweep_level=pre_range.low,
                entry_price=bar['close'],
                signal_time=datetime.now()
            )

        # Bearish sweep - spike above range high, close back below
        if bar['high'] > pre_range.high + buffer and bar['close'] < pre_range.high:
            return NewsSignal(
                direction="SELL",
                sweep_level=pre_range.high,
                entry_price=bar['close'],
                signal_time=datetime.now()
            )

        return None

    def calculate_lot_size(self, sl_distance_points: float) -> float:
        """Calculate lot size based on risk percentage"""
        account = mt5.account_info()
        if account is None:
            return self.min_lot

        risk_amount = account.balance * (self.risk_percent / 100)

        if sl_distance_points > 0 and self.tick_value > 0:
            lot_size = risk_amount / (sl_distance_points * self.tick_value / self.point)
        else:
            lot_size = self.min_lot

        lot_size = round(lot_size / self.lot_step) * self.lot_step
        lot_size = max(self.min_lot, min(self.max_lot, lot_size))

        return lot_size

    def has_open_position(self) -> bool:
        """Check for open position"""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return False
        for pos in positions:
            if pos.magic == self.magic_number:
                return True
        return False

    def get_open_position(self):
        """Get open position"""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return None
        for pos in positions:
            if pos.magic == self.magic_number:
                return pos
        return None

    def open_trade(self, signal: NewsSignal, pre_range: PreNewsRange) -> bool:
        """Open news trade"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return False

        if signal.direction == "BUY":
            entry = tick.ask
            sl = pre_range.low - (self.sl_buffer_pips * self.pip_size)
            risk = entry - sl
            tp = entry + (risk * self.target_rr)
            order_type = mt5.ORDER_TYPE_BUY
        else:
            entry = tick.bid
            sl = pre_range.high + (self.sl_buffer_pips * self.pip_size)
            risk = sl - entry
            tp = entry - (risk * self.target_rr)
            order_type = mt5.ORDER_TYPE_SELL

        sl_distance_points = abs(entry - sl) / self.point
        lot_size = self.calculate_lot_size(sl_distance_points)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": lot_size,
            "type": order_type,
            "price": entry,
            "sl": sl,
            "tp": tp,
            "deviation": 30,  # Wider deviation for news
            "magic": self.magic_number,
            "comment": f"SMC_NEWS_{self.current_news.name if self.current_news else 'EVENT'}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order failed: {result.comment if result else mt5.last_error()}")
            return False

        logger.info(f"=== NEWS TRADE OPENED ===")
        logger.info(f"  News Event: {self.current_news.name if self.current_news else 'Unknown'}")
        logger.info(f"  Direction: {signal.direction}")
        logger.info(f"  Entry: {entry:.2f}")
        logger.info(f"  SL: {sl:.2f}")
        logger.info(f"  TP: {tp:.2f} ({self.target_rr}R)")
        logger.info(f"  Lots: {lot_size}")
        logger.info(f"  Pre-News Range: {pre_range.low:.2f} - {pre_range.high:.2f}")

        return True

    def manage_position(self, position) -> None:
        """Manage news trade with trailing stop"""
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return

        entry_price = position.price_open
        current_sl = position.sl
        current_tp = position.tp

        if position.type == mt5.POSITION_TYPE_BUY:
            original_risk = entry_price - current_sl
            current_price = tick.bid
            current_profit = current_price - entry_price
        else:
            original_risk = current_sl - entry_price
            current_price = tick.ask
            current_profit = entry_price - current_price

        if original_risk <= 0:
            return

        new_sl = current_sl

        # News trades often move fast - aggressive trailing
        # At 2R: Breakeven
        if current_profit >= original_risk * 2.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                be_sl = entry_price + (5 * self.point)
                if be_sl > current_sl:
                    new_sl = be_sl
            else:
                be_sl = entry_price - (5 * self.point)
                if be_sl < current_sl:
                    new_sl = be_sl

        # At 5R: Lock 2R
        if current_profit >= original_risk * 5.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + (original_risk * 2.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - (original_risk * 2.0)
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # At 8R: Lock 5R
        if current_profit >= original_risk * 8.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = entry_price + (original_risk * 5.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = entry_price - (original_risk * 5.0)
                if trail_sl < current_sl:
                    new_sl = trail_sl

        # At 12R+: Trail 2R behind
        if current_profit >= original_risk * 12.0:
            if position.type == mt5.POSITION_TYPE_BUY:
                trail_sl = current_price - (original_risk * 2.0)
                if trail_sl > current_sl:
                    new_sl = trail_sl
            else:
                trail_sl = current_price + (original_risk * 2.0)
                if trail_sl < current_sl:
                    new_sl = trail_sl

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
                r_multiple = current_profit / original_risk
                logger.info(f"SL updated: {current_sl:.2f} -> {new_sl:.2f} (at {r_multiple:.1f}R)")

    def check_new_bar(self, df: pd.DataFrame) -> bool:
        """Check for new bar"""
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
        """Run one iteration"""
        # Check for upcoming news
        upcoming_news = self.get_upcoming_news()

        if upcoming_news is None:
            # No news event in window
            if self.current_news is not None:
                logger.info(f"News window ended: {self.current_news.name}")
                self.current_news = None
                self.pre_news_range = None
                self.pending_signal = None
                self.traded_this_news = False
            return

        # New news event detected
        if self.current_news is None or self.current_news.name != upcoming_news.name:
            self.current_news = upcoming_news
            self.pre_news_range = None
            self.pending_signal = None
            self.traded_this_news = False
            logger.info(f"=== NEWS EVENT ACTIVE: {upcoming_news.name} ===")

        # Fetch M5 data for finer granularity during news
        df_m5 = self.fetch_data(mt5.TIMEFRAME_M5, 200)
        if df_m5.empty:
            return

        # Manage existing position
        position = self.get_open_position()
        if position:
            self.manage_position(position)
            return

        # Already traded this news event
        if self.traded_this_news:
            return

        # Pre-news period: Form the range
        if self.is_pre_news_period(self.current_news):
            self.pre_news_range = self.form_pre_news_range(df_m5, self.current_news)
            if self.pre_news_range:
                logger.info(f"Pre-news range formed: {self.pre_news_range.low:.2f} - {self.pre_news_range.high:.2f}")
            return

        # Post-news period: Look for sweep and entry
        if self.is_post_news_period(self.current_news) and self.pre_news_range:
            new_bar = self.check_new_bar(df_m5)

            if new_bar:
                current_bar = df_m5.iloc[-1]
                signal = self.detect_news_sweep(current_bar, self.pre_news_range)

                if signal:
                    logger.info(f"=== NEWS SWEEP DETECTED ===")
                    logger.info(f"  Direction: {signal.direction}")
                    logger.info(f"  Sweep Level: {signal.sweep_level:.2f}")

                    if self.open_trade(signal, self.pre_news_range):
                        self.traded_this_news = True

    def run(self) -> None:
        """Main loop"""
        if not self.initialize():
            return

        logger.info("=" * 60)
        logger.info("SMC News EA")
        logger.info("=" * 60)
        logger.info(f"Symbol: {self.symbol}")
        logger.info(f"Risk per trade: {self.risk_percent}%")
        logger.info(f"Target R:R: {self.target_rr}:1")
        logger.info(f"Pre-news window: {self.pre_news_minutes} minutes")
        logger.info(f"Post-news window: {self.post_news_minutes} minutes")
        logger.info(f"Magic Number: {self.magic_number}")
        logger.info("=" * 60)
        logger.info("IMPORTANT: Add news events manually or integrate news API")
        logger.info("Use add_news_event() to add FOMC, CPI, NFP dates")
        logger.info("=" * 60)

        account = mt5.account_info()
        logger.info(f"Account Balance: ${account.balance:,.2f}")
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


def main():
    trader = SMCNewsTrader()

    # Example: Add upcoming news events manually
    # trader.add_news_event("FOMC", datetime(2026, 1, 29), dt_time(19, 0))
    # trader.add_news_event("NFP", datetime(2026, 2, 7), dt_time(13, 30))
    # trader.add_news_event("CPI", datetime(2026, 2, 12), dt_time(13, 30))

    trader.run()


if __name__ == "__main__":
    main()
