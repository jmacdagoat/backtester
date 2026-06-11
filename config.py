"""
Configuration for WWOWS backtester.
Set SIMFIN_API_KEY to your Simfin+ API key (get it at simfin.com).
"""
import os

SIMFIN_API_KEY = os.environ.get("SIMFIN_API_KEY", "d8b4e6fb-c88d-4baf-b6fe-69c8be2e691d")
SIMFIN_DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "simfin")

# Backtest parameters
START_YEAR = 1999   # Simfin US data starts ~1999
END_YEAR   = 2024
REBALANCE_MONTH = 1  # January rebalance (after fiscal year data is available)

# Universe filters (O'Shaughnessy uses inflation-adjusted thresholds;
# we approximate with fixed values in 2024 dollars)
MIN_MARKET_CAP_SMALL  =  25_000_000   # $25M  — Tiny Titans lower bound
MAX_MARKET_CAP_SMALL  = 250_000_000   # $250M — Tiny Titans upper bound
MIN_MARKET_CAP_ALL    = 200_000_000   # $200M — "All Stocks" minimum
# Large Stocks = top 50% of All Stocks by market cap

# Portfolio sizes
N_STOCKS = 50   # stocks held per strategy (WWOWS standard)

# Benchmark ticker for comparison
BENCHMARK = "SPY"
