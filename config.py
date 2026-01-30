"""
SmartMoney Python Trading Bot - Configuration
All configurable parameters for the trading system
"""

# =============================================================================
# TRADING SYMBOLS
# =============================================================================
SYMBOLS = ["XAUUSD.s", "EURUSD", "GBPUSD"]  # PU Prime uses XAUUSD.s for gold
TIMEFRAME = "M15"  # M1, M5, M15, M30, H1, H4, D1

# =============================================================================
# MT5 CONNECTION
# =============================================================================
MT5_PATH = None  # Set to MT5 terminal path if needed, e.g., "C:\\Program Files\\MT5\\terminal64.exe"
MT5_LOGIN = 700044928  # PU Prime Demo account
MT5_PASSWORD = "#6OOg2Sv"  # PU Prime Demo password
MT5_SERVER = "PUPrime-Demo"  # PU Prime Demo server

# =============================================================================
# RISK MANAGEMENT
# =============================================================================
RISK_PERCENT = 1.0  # Risk per trade as percentage of equity
MAX_LOTS = 10.0  # Maximum lot size allowed
MIN_LOTS = 0.01  # Minimum lot size allowed
MAX_POSITIONS = 1  # Maximum positions per symbol
DAILY_LOSS_LIMIT = 5.0  # Daily loss limit as percentage of equity

# =============================================================================
# SESSION FILTERS (GMT/UTC times)
# =============================================================================
USE_LONDON_SESSION = True
LONDON_START = "08:00"
LONDON_END = "12:00"

USE_NY_SESSION = True
NY_START = "13:00"
NY_END = "17:00"

# Asian Session (for levels only)
ASIAN_START = "00:00"
ASIAN_END = "08:00"

# Low Liquidity Times (avoid trading)
AVOID_LOW_LIQUIDITY = True
LOW_LIQUIDITY_START = "21:00"
LOW_LIQUIDITY_END = "00:00"

# =============================================================================
# LIQUIDITY LEVELS
# =============================================================================
USE_PDH_PDL = True  # Previous Day High/Low
USE_PWH_PWL = True  # Previous Week High/Low
USE_ASH_ASL = True  # Asian Session High/Low

# =============================================================================
# SWEEP DETECTION
# =============================================================================
MIN_SWEEP_PIPS = 5.0  # Minimum penetration for valid sweep
SWEEP_CONFIRM_BARS = 3  # Bars to confirm sweep
REQUIRE_WICK_SWEEP = True  # Only accept wick sweeps (body stays inside level)
SWEEP_EXPIRY_HOURS = 4  # Hours until sweep signal expires
REQUIRE_DIRECTIONAL_CONFIRM = True  # Require matching candle direction in confirmation

# =============================================================================
# LEVEL COOLDOWN (After SL Hit)
# =============================================================================
LEVEL_COOLDOWN_HOURS = 24  # Hours to cooldown level after SL hit
MAX_HITS_PER_LEVEL = 1  # Max SL hits per level before permanent block
LEVEL_TOLERANCE_PIPS = 1.0  # Tolerance for matching levels

# =============================================================================
# SPREAD FILTER
# =============================================================================
USE_SPREAD_FILTER = True
MAX_SPREAD_PIPS = 5.0  # Maximum acceptable spread

# =============================================================================
# LIQUIDITY CANDLE (Entry Confirmation)
# =============================================================================
MIN_BODY_PIPS = 3.0  # Minimum candle body size
MAX_WICK_RATIO = 0.3  # Maximum wick as ratio of total range (30%)

# =============================================================================
# STRUCTURE BIAS
# =============================================================================
SWING_LOOKBACK = 10  # Bars on each side for swing point detection
MIN_SWINGS = 2  # Minimum swing points for bias determination

# =============================================================================
# SL/TP SETTINGS
# =============================================================================
FIXED_SL_POINTS = 100  # Fixed SL in points (100 = 10 pips)
FIXED_TP_POINTS = 200  # Fixed TP in points (200 = 20 pips)
USE_FIXED_SLTP = True  # Use fixed SL/TP (vs liquidity-based)
USE_ATR_SL = True  # Use ATR-based SL (takes larger of ATR vs Fixed)
ATR_PERIOD = 14  # ATR period
ATR_MULTIPLIER = 1.5  # ATR multiplier for SL calculation
MIN_RR = 1.5  # Minimum Risk:Reward ratio

# =============================================================================
# TRADE MANAGEMENT
# =============================================================================
TP1_PERCENT = 50.0  # Percentage to close at TP1
TP2_PERCENT = 50.0  # Percentage to close at TP2
USE_BREAKEVEN = True  # Move SL to breakeven after TP1
BE_TRIGGER_RR = 1.5  # R:R ratio to trigger breakeven
BE_BUFFER_PIPS = 2.0  # Buffer pips when moving to breakeven
USE_TRAILING = False  # Use trailing stop
TRAILING_PIPS = 10.0  # Trailing stop distance

# =============================================================================
# MAGIC NUMBER (Unique identifier for EA trades)
# =============================================================================
MAGIC_NUMBER = 202601

# =============================================================================
# LOGGING
# =============================================================================
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
LOG_TO_FILE = True
LOG_DIR = "logs"

# =============================================================================
# MAIN LOOP SETTINGS
# =============================================================================
SLEEP_SECONDS = 1  # Sleep between iterations
