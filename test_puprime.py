"""Test PU Prime Demo Account Connection"""
import MetaTrader5 as mt5

# PU Prime Demo credentials
LOGIN = 700044928
PASSWORD = "#6OOg2Sv"
SERVER = "PUPrime-Demo"

# Initialize MT5 with credentials
if mt5.initialize(login=LOGIN, password=PASSWORD, server=SERVER):
    print("MT5 Connected Successfully!")
    print()

    # Get account info
    account = mt5.account_info()
    if account:
        print("=== ACCOUNT INFO ===")
        print(f"Login: {account.login}")
        print(f"Server: {account.server}")
        print(f"Name: {account.name}")
        print(f"Balance: ${account.balance:.2f}")
        print(f"Equity: ${account.equity:.2f}")
        print(f"Leverage: 1:{account.leverage}")
        print(f"Currency: {account.currency}")
        trade_mode = "Demo" if account.trade_mode == 0 else "Live"
        print(f"Trade Mode: {trade_mode}")
        print()

        # Check symbols
        print("=== CHECKING TRADING SYMBOLS ===")
        symbols = ["XAUUSD", "EURUSD", "GBPUSD"]
        for sym in symbols:
            info = mt5.symbol_info(sym)
            if info:
                print(f"{sym}: Available (Spread: {info.spread} points)")
            else:
                print(f"{sym}: NOT AVAILABLE")

    mt5.shutdown()
else:
    error = mt5.last_error()
    print(f"Failed to connect: {error}")
    print()
    print("This usually means:")
    print("1. You need to download PU Prime's MT5 terminal from their website")
    print("2. Or add PUPrime-Demo server to your current MT5 terminal")
