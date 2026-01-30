"""
Symbol Configuration - Multi-Pair Trading Settings
SMC EA Suite
"""

# =============================================================================
# SYMBOL-SPECIFIC SETTINGS
# =============================================================================
SYMBOL_CONFIG = {
    "XAUUSD.s": {
        "pip_size": 0.1,
        "pip_digits": 1,
        "sl_pips": 25,
        "typical_spread": 3.0,
        "min_range_pips": 30,
        "max_range_pips": 150,
        "session_filter": True,
        "description": "Gold (PU Prime)"
    },
    "EURUSD": {
        "pip_size": 0.0001,
        "pip_digits": 4,
        "sl_pips": 15,
        "typical_spread": 0.5,
        "min_range_pips": 20,
        "max_range_pips": 80,
        "session_filter": True,
        "description": "Euro/US Dollar"
    },
    "GBPUSD": {
        "pip_size": 0.0001,
        "pip_digits": 4,
        "sl_pips": 20,
        "typical_spread": 0.8,
        "min_range_pips": 25,
        "max_range_pips": 100,
        "session_filter": True,
        "description": "British Pound/US Dollar"
    },
    "USDCAD": {
        "pip_size": 0.0001,
        "pip_digits": 4,
        "sl_pips": 15,
        "typical_spread": 1.0,
        "min_range_pips": 20,
        "max_range_pips": 70,
        "session_filter": True,
        "description": "US Dollar/Canadian Dollar"
    },
    "USDCHF": {
        "pip_size": 0.0001,
        "pip_digits": 4,
        "sl_pips": 15,
        "typical_spread": 1.0,
        "min_range_pips": 20,
        "max_range_pips": 70,
        "session_filter": True,
        "description": "US Dollar/Swiss Franc"
    }
}

# =============================================================================
# CORRELATION GROUPS
# Avoid trading pairs in the same group simultaneously
# =============================================================================
CORRELATION_GROUPS = [
    ["EURUSD", "USDCHF"],   # Negatively correlated (~-0.95)
    ["GBPUSD", "EURUSD"],   # Positively correlated (~0.85)
]

# =============================================================================
# MAGIC NUMBER BASE VALUES
# Format: YYMMSS where SS = strategy (01=Sweep, 02=Breakout, 04=MeanRev)
# Symbol offset: XAUUSD=0, EURUSD=10, GBPUSD=20, USDCAD=30, USDCHF=40
# =============================================================================
MAGIC_BASE = {
    "sweep": 202601,
    "breakout": 202602,
    "mean_reversion": 202604,
}

SYMBOL_OFFSET = {
    "XAUUSD.s": 0,
    "EURUSD": 10,
    "GBPUSD": 20,
    "USDCAD": 30,
    "USDCHF": 40,
}


def get_magic_number(strategy: str, symbol: str) -> int:
    """Get unique magic number for strategy+symbol combination"""
    base = MAGIC_BASE.get(strategy, 202600)
    offset = SYMBOL_OFFSET.get(symbol, 0)
    return base + offset


def get_symbol_config(symbol: str) -> dict:
    """Get configuration for a symbol"""
    return SYMBOL_CONFIG.get(symbol, SYMBOL_CONFIG["EURUSD"])


def get_correlated_symbols(symbol: str) -> list:
    """Get list of symbols correlated with the given symbol"""
    correlated = []
    for group in CORRELATION_GROUPS:
        if symbol in group:
            correlated.extend([s for s in group if s != symbol])
    return correlated


def is_correlated(symbol1: str, symbol2: str) -> bool:
    """Check if two symbols are correlated"""
    for group in CORRELATION_GROUPS:
        if symbol1 in group and symbol2 in group:
            return True
    return False


# =============================================================================
# TRADING PAIRS LIST
# =============================================================================
FOREX_PAIRS = ["EURUSD", "GBPUSD", "USDCAD", "USDCHF"]
GOLD_SYMBOL = "XAUUSD.s"
ALL_SYMBOLS = [GOLD_SYMBOL] + FOREX_PAIRS


if __name__ == "__main__":
    print("=" * 60)
    print("SYMBOL CONFIGURATION")
    print("=" * 60)

    for symbol, config in SYMBOL_CONFIG.items():
        print(f"\n{symbol} - {config['description']}")
        print(f"  Pip Size: {config['pip_size']}")
        print(f"  SL Pips: {config['sl_pips']}")
        print(f"  Typical Spread: {config['typical_spread']}")
        print(f"  Range: {config['min_range_pips']}-{config['max_range_pips']} pips")

    print("\n" + "=" * 60)
    print("MAGIC NUMBERS")
    print("=" * 60)

    for strategy in ["sweep", "breakout", "mean_reversion"]:
        print(f"\n{strategy.upper()}:")
        for symbol in ALL_SYMBOLS:
            magic = get_magic_number(strategy, symbol)
            print(f"  {symbol}: {magic}")

    print("\n" + "=" * 60)
    print("CORRELATION GROUPS")
    print("=" * 60)
    for group in CORRELATION_GROUPS:
        print(f"  {' <-> '.join(group)}")
