#!/Users/johnmacke/ai_trader/backtester/venv/bin/python3
"""
Precomputes two things that the dashboard needs:
  1. Historical annual returns for ALL 12 strategies (2011–2025)
  2. Company name + sector for every ticker that appears in any strategy

Run once before launching the dashboard, and again monthly to refresh:
    python3 precompute.py

Results saved to:
    results/historical_returns.csv   — strategy × year return matrix
    results/ticker_info.csv          — ticker → name, sector, industry
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

from data_edgar import load_all
from ytd_2026 import build_snap, get_picks, STRATEGIES as STRAT_LIST

RESULTS_DIR  = os.path.join(os.path.dirname(__file__), "results")
HIST_PATH    = os.path.join(RESULTS_DIR, "historical_returns.csv")
INFO_PATH    = os.path.join(RESULTS_DIR, "ticker_info.csv")
START_YEAR   = 2011
END_YEAR     = 2025


# ── Historical returns ─────────────────────────────────────────────────────────

def run_historical(prices, fund_by_year, cik_to_ticker):
    all_dates = prices.index.sort_values()
    records   = []

    for year in range(START_YEAR, END_YEAR + 1):
        target = pd.Timestamp(f"{year}-01-01")
        future = all_dates[all_dates >= target]
        if not len(future):
            continue
        rebal_date = future[0]

        target2 = pd.Timestamp(f"{year+1}-01-01")
        future2 = all_dates[all_dates >= target2]
        if not len(future2):
            continue
        next_rebal = future2[0]

        fund_year = year - 1
        if fund_year not in fund_by_year:
            print(f"  {year}: no fundamental data, skipping")
            continue

        snap = build_snap(prices, fund_by_year, cik_to_ticker,
                          date=rebal_date, fund_year=fund_year)
        if len(snap) < 200:
            print(f"  {year}: universe too small ({len(snap)}), skipping")
            continue

        print(f"  {year}: {len(snap)} stocks in universe")

        for strat_name, n in STRAT_LIST:
            try:
                picks = get_picks(strat_name, snap, prices, n)
                if not picks:
                    continue

                rets = []
                for ticker in picks:
                    try:
                        if ticker not in prices.columns:
                            continue
                        s = prices[ticker].loc[rebal_date:next_rebal].dropna()
                        if len(s) >= 2:
                            rets.append(s.iloc[-1] / s.iloc[0] - 1)
                    except Exception:
                        continue

                if rets:
                    records.append({
                        "year":     year,
                        "strategy": strat_name,
                        "return":   np.mean(rets),
                        "n_held":   len(rets),
                    })

            except Exception as e:
                print(f"    {strat_name}: {e}")

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Pivot to wide: rows=year, cols=strategy
    wide = df.pivot(index="year", columns="strategy", values="return")

    # Also save cumulative value columns
    for col in wide.columns:
        pv = (1 + wide[col].fillna(0)).cumprod()
        wide[f"{col}__pv"] = pv

    wide.to_csv(HIST_PATH)
    print(f"\n  Historical returns → {HIST_PATH}")
    return df


# ── Company info (name + sector) ───────────────────────────────────────────────

def fetch_ticker_info(all_tickers: list) -> pd.DataFrame:
    """
    Fetch longName, sector, industry for every ticker via yfinance.
    Batches to avoid rate limits. Caches to ticker_info.csv.
    """
    existing = pd.DataFrame()
    if os.path.exists(INFO_PATH):
        existing = pd.read_csv(INFO_PATH, index_col="ticker")
        already  = set(existing.index.tolist())
        all_tickers = [t for t in all_tickers if t not in already]
        print(f"  {len(already)} tickers already cached, fetching {len(all_tickers)} new…")

    rows = []
    total = len(all_tickers)
    for i, ticker in enumerate(all_tickers):
        if i % 50 == 0:
            print(f"    {i}/{total}…", end="\r", flush=True)
        try:
            info = yf.Ticker(ticker).fast_info
            # fast_info doesn't have sector, try full info
            full = yf.Ticker(ticker).info
            rows.append({
                "ticker":   ticker,
                "name":     full.get("longName") or full.get("shortName") or ticker,
                "sector":   full.get("sector", "Unknown"),
                "industry": full.get("industry", "Unknown"),
            })
        except Exception:
            rows.append({"ticker": ticker, "name": ticker,
                         "sector": "Unknown", "industry": "Unknown"})
        time.sleep(0.15)   # rate limit

    print()
    new_df = pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()

    if not existing.empty and not new_df.empty:
        combined = pd.concat([existing, new_df])
    elif not existing.empty:
        combined = existing
    else:
        combined = new_df

    combined.to_csv(INFO_PATH)
    print(f"  Ticker info → {INFO_PATH}  ({len(combined)} tickers)")
    return combined


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("╔══════════════════════════════════════════════════╗")
    print("║   PRECOMPUTE — Historical Returns + Ticker Info   ║")
    print("╚══════════════════════════════════════════════════╝\n")

    print("Loading market data…")
    prices, fund_by_year, cik_to_ticker = load_all(2009, 2026)

    # ── Step 1: historical returns ─────────────────────────────────────────────
    print("\n[1/2] Running historical backtests (2011–2025)…")
    hist_df = run_historical(prices, fund_by_year, cik_to_ticker)

    # ── Step 2: collect all tickers that appear in any strategy today or historically ──
    print("\n[2/2] Fetching company name + sector for all strategy tickers…")

    # Current picks
    today = prices.index.max()
    snap  = build_snap(prices, fund_by_year, cik_to_ticker,
                       date=today, fund_year=today.year - 1)
    all_tickers = set()
    for strat_name, n in STRAT_LIST:
        try:
            picks = get_picks(strat_name, snap, prices, n)
            all_tickers.update(picks)
        except Exception:
            pass

    # Also add tickers from historical holdings
    ytd_holdings_path = os.path.join(RESULTS_DIR, "ytd_2026_holdings.csv")
    if os.path.exists(ytd_holdings_path):
        ytd_h = pd.read_csv(ytd_holdings_path)
        all_tickers.update(ytd_h["ticker"].tolist())

    fetch_ticker_info(sorted(all_tickers))

    print("\n✓ Precompute complete. You can now run the dashboard:\n")
    print("  /usr/bin/python3 -m streamlit run dashboard.py\n")


if __name__ == "__main__":
    main()
