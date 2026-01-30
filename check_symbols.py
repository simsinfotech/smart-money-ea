"""Check available symbols on PU Prime"""
import MetaTrader5 as mt5

LOGIN = 700044928
PASSWORD = "#6OOg2Sv"
SERVER = "PUPrime-Demo"

if mt5.initialize(login=LOGIN, password=PASSWORD, server=SERVER):
    # Get all symbols
    symbols = mt5.symbols_get()

    print("=== GOLD/XAU SYMBOLS ===")
    for s in symbols:
        if "XAU" in s.name or "GOLD" in s.name.upper():
            print(f"  {s.name}")

    print()
    print("=== ALL FOREX PAIRS ===")
    for s in symbols:
        if "USD" in s.name and len(s.name) == 6:
            print(f"  {s.name}")

    mt5.shutdown()
else:
    print(f"Failed: {mt5.last_error()}")
