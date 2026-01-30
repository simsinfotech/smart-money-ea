"""
Portfolio Configuration - Capital Allocation
SMC EA Suite - 3 Strategy Portfolio + Multi-Pair

Strategies:
- Liquidity Sweep EA: Intraday reversals (Gold + Forex)
- Breakout EA: Swing trading (Gold + Forex)
- Mean Reversion EA: Range trading (Gold only)

Allocation:
- Gold Strategies: 60% (20% each)
- Forex Multi-Pair: 40% (split across pairs)
"""

# =============================================================================
# TOTAL CAPITAL
# =============================================================================
TOTAL_CAPITAL = 10000.0  # Total portfolio capital

# =============================================================================
# ALLOCATION PERCENTAGES
# =============================================================================
# Gold-specific strategies
SWEEP_GOLD_ALLOCATION = 0.20       # 20% for Gold Liquidity Sweep
BREAKOUT_GOLD_ALLOCATION = 0.20    # 20% for Gold Breakout
MEAN_REV_ALLOCATION = 0.20         # 20% for Gold Mean Reversion

# Forex multi-pair
SWEEP_FOREX_ALLOCATION = 0.20      # 20% for Forex Sweep (split across 4 pairs)
BREAKOUT_FOREX_ALLOCATION = 0.20   # 20% for Forex Breakout (split across 4 pairs)

# =============================================================================
# CALCULATED CAPITAL PER STRATEGY
# =============================================================================
SWEEP_GOLD_CAPITAL = TOTAL_CAPITAL * SWEEP_GOLD_ALLOCATION       # $2,000
BREAKOUT_GOLD_CAPITAL = TOTAL_CAPITAL * BREAKOUT_GOLD_ALLOCATION # $2,000
MEAN_REV_CAPITAL = TOTAL_CAPITAL * MEAN_REV_ALLOCATION           # $2,000
SWEEP_FOREX_CAPITAL = TOTAL_CAPITAL * SWEEP_FOREX_ALLOCATION     # $2,000
BREAKOUT_FOREX_CAPITAL = TOTAL_CAPITAL * BREAKOUT_FOREX_ALLOCATION # $2,000

# Per-pair capital for forex (4 pairs)
FOREX_PAIRS_COUNT = 4
SWEEP_PER_PAIR = SWEEP_FOREX_CAPITAL / FOREX_PAIRS_COUNT         # $500/pair
BREAKOUT_PER_PAIR = BREAKOUT_FOREX_CAPITAL / FOREX_PAIRS_COUNT   # $500/pair

# =============================================================================
# RISK PER TRADE (1% of allocated capital)
# =============================================================================
RISK_PERCENT = 1.0  # 1% risk per trade

SWEEP_GOLD_RISK = SWEEP_GOLD_CAPITAL * (RISK_PERCENT / 100)       # $20
BREAKOUT_GOLD_RISK = BREAKOUT_GOLD_CAPITAL * (RISK_PERCENT / 100) # $20
MEAN_REV_RISK = MEAN_REV_CAPITAL * (RISK_PERCENT / 100)           # $20
SWEEP_FOREX_RISK = SWEEP_PER_PAIR * (RISK_PERCENT / 100)          # $5/pair
BREAKOUT_FOREX_RISK = BREAKOUT_PER_PAIR * (RISK_PERCENT / 100)    # $5/pair

# =============================================================================
# MAGIC NUMBERS (Unique identifier for each EA)
# =============================================================================
# Gold
SWEEP_GOLD_MAGIC = 202601
BREAKOUT_GOLD_MAGIC = 202602
MEAN_REV_MAGIC = 202604

# Forex Sweep
SWEEP_EURUSD_MAGIC = 202611
SWEEP_GBPUSD_MAGIC = 202612
SWEEP_USDCAD_MAGIC = 202613
SWEEP_USDCHF_MAGIC = 202614

# Forex Breakout
BREAKOUT_EURUSD_MAGIC = 202621
BREAKOUT_GBPUSD_MAGIC = 202622
BREAKOUT_USDCAD_MAGIC = 202623
BREAKOUT_USDCHF_MAGIC = 202624

# =============================================================================
# PRINT PORTFOLIO SUMMARY
# =============================================================================
def print_portfolio():
    print("=" * 70)
    print("PORTFOLIO ALLOCATION SUMMARY")
    print("=" * 70)
    print(f"\nTotal Capital: ${TOTAL_CAPITAL:,.2f}")

    print(f"\n{'GOLD STRATEGIES':^70}")
    print("-" * 70)
    print(f"{'Strategy':<25} {'Allocation':<12} {'Capital':<12} {'Risk/Trade':<12}")
    print("-" * 70)
    print(f"{'Liquidity Sweep':<25} {SWEEP_GOLD_ALLOCATION*100:.0f}%{'':<8} ${SWEEP_GOLD_CAPITAL:>8,.2f}   ${SWEEP_GOLD_RISK:>8,.2f}")
    print(f"{'Breakout':<25} {BREAKOUT_GOLD_ALLOCATION*100:.0f}%{'':<8} ${BREAKOUT_GOLD_CAPITAL:>8,.2f}   ${BREAKOUT_GOLD_RISK:>8,.2f}")
    print(f"{'Mean Reversion':<25} {MEAN_REV_ALLOCATION*100:.0f}%{'':<8} ${MEAN_REV_CAPITAL:>8,.2f}   ${MEAN_REV_RISK:>8,.2f}")
    print("-" * 70)
    gold_total = SWEEP_GOLD_CAPITAL + BREAKOUT_GOLD_CAPITAL + MEAN_REV_CAPITAL
    gold_risk = SWEEP_GOLD_RISK + BREAKOUT_GOLD_RISK + MEAN_REV_RISK
    print(f"{'Gold Subtotal':<25} {60:.0f}%{'':<8} ${gold_total:>8,.2f}   ${gold_risk:>8,.2f}")

    print(f"\n{'FOREX MULTI-PAIR':^70}")
    print("-" * 70)
    print(f"{'Strategy':<25} {'Allocation':<12} {'Capital':<12} {'Risk/Trade':<12}")
    print("-" * 70)
    print(f"{'Sweep (4 pairs)':<25} {SWEEP_FOREX_ALLOCATION*100:.0f}%{'':<8} ${SWEEP_FOREX_CAPITAL:>8,.2f}   ${SWEEP_FOREX_RISK:>8,.2f}/pair")
    print(f"{'Breakout (4 pairs)':<25} {BREAKOUT_FOREX_ALLOCATION*100:.0f}%{'':<8} ${BREAKOUT_FOREX_CAPITAL:>8,.2f}   ${BREAKOUT_FOREX_RISK:>8,.2f}/pair")
    print("-" * 70)
    forex_total = SWEEP_FOREX_CAPITAL + BREAKOUT_FOREX_CAPITAL
    print(f"{'Forex Subtotal':<25} {40:.0f}%{'':<8} ${forex_total:>8,.2f}")

    print("\n" + "=" * 70)
    print("MAGIC NUMBERS")
    print("=" * 70)

    print("\nGold:")
    print(f"  Liquidity Sweep: {SWEEP_GOLD_MAGIC}")
    print(f"  Breakout:        {BREAKOUT_GOLD_MAGIC}")
    print(f"  Mean Reversion:  {MEAN_REV_MAGIC}")

    print("\nForex Sweep:")
    print(f"  EURUSD: {SWEEP_EURUSD_MAGIC}")
    print(f"  GBPUSD: {SWEEP_GBPUSD_MAGIC}")
    print(f"  USDCAD: {SWEEP_USDCAD_MAGIC}")
    print(f"  USDCHF: {SWEEP_USDCHF_MAGIC}")

    print("\nForex Breakout:")
    print(f"  EURUSD: {BREAKOUT_EURUSD_MAGIC}")
    print(f"  GBPUSD: {BREAKOUT_GBPUSD_MAGIC}")
    print(f"  USDCAD: {BREAKOUT_USDCAD_MAGIC}")
    print(f"  USDCHF: {BREAKOUT_USDCHF_MAGIC}")

    print("\n" + "=" * 70)
    print("EA FILES")
    print("=" * 70)
    print("\nGold EAs:")
    print("  live_trader.py          - Liquidity Sweep (Gold)")
    print("  smc_breakout_ea.py      - Breakout (Gold)")
    print("  smc_mean_reversion_ea.py - Mean Reversion (Gold)")
    print("\nForex Multi-Pair EAs:")
    print("  live_trader_multi.py    - Liquidity Sweep (EUR, GBP, CAD, CHF)")
    print("  smc_breakout_multi.py   - Breakout (EUR, GBP, CAD, CHF)")
    print("=" * 70)


if __name__ == "__main__":
    print_portfolio()
