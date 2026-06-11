#!/Users/johnmacke/ai_trader/backtester/venv/bin/python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     EBITDA/EV Deep Value Strategy — FREE DATA VERSION                       ║
║                                                                              ║
║  Data sources (both free, no subscription):                                  ║
║    Fundamentals : SEC EDGAR XBRL API  (official US govt data, 2009–present) ║
║    Prices        : yfinance / Yahoo Finance (1990s–present)                  ║
║                                                                              ║
║  Usage:                                                                      ║
║    python3 strategy_ebitda_ev_free.py              # run full backtest       ║
║    python3 strategy_ebitda_ev_free.py --download   # refresh data only      ║
║    python3 strategy_ebitda_ev_free.py --n 25       # top 25 stocks          ║
║    python3 strategy_ebitda_ev_free.py --ytd        # 2025/26 YTD only       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

from data_edgar import load_all, build_snapshot, PRICES_PATH, FRAMES_DIR

MIN_MARKET_CAP  = 200_000_000
START_YEAR      = 2009
END_YEAR        = 2026
RESULTS_DIR     = os.path.join(os.path.dirname(__file__), "results")


# ── EBITDA / EV ────────────────────────────────────────────────────────────────

def compute_ebitda_ev(snap: pd.DataFrame) -> pd.Series:
    """
    EBITDA = Operating Income + D&A
    EV     = Market Cap + LT Debt + ST Debt − Cash
    Ratio  = EBITDA / EV   (higher = cheaper)
    """
    ebitda = snap["op_income"].fillna(0) + snap["da"].fillna(0)
    debt   = snap["lt_debt"].fillna(0) + snap["st_debt"].fillna(0)
    ev     = snap["market_cap"] + debt - snap["cash"].fillna(0)

    ratio  = ebitda / ev.replace(0, np.nan)
    ratio  = ratio.where((ebitda > 0) & (ev > 0))  # filter loss-makers & neg EV
    return ratio.rename("EBITDA/EV")


# ── Rebalance dates ────────────────────────────────────────────────────────────

def get_rebalance_dates(prices: pd.DataFrame) -> list:
    all_dates = prices.index.sort_values()
    dates = []
    for year in range(START_YEAR + 1, END_YEAR + 1):   # +1: need prev year fund data
        target = pd.Timestamp(year=year, month=1, day=1)
        future = all_dates[all_dates >= target]
        if len(future):
            dates.append(future[0])
    return dates


# ── Annual return for one ticker ───────────────────────────────────────────────

def ticker_return(prices: pd.DataFrame, ticker: str, start, end) -> float:
    try:
        if ticker not in prices.columns:
            return np.nan
        s = prices[ticker].loc[start:end].dropna()
        if len(s) < 2:
            return np.nan
        return s.iloc[-1] / s.iloc[0] - 1
    except Exception:
        return np.nan


# ── Backtest ───────────────────────────────────────────────────────────────────

def run_backtest(prices, fund_by_year, cik_to_ticker, n=50, verbose=True):
    rebal_dates = get_rebalance_dates(prices)
    if len(rebal_dates) < 2:
        print("Not enough rebalance dates.")
        return pd.DataFrame(), []

    print(f"Backtest: {rebal_dates[0].date()} → {rebal_dates[-1].date()}")
    print(f"Strategy: top-{n} EBITDA/EV, equal-weight, annual rebalance\n")

    portfolio_value = 1.0
    records, holdings = [], []

    for i, rebal_date in enumerate(rebal_dates[:-1]):
        next_rebal = rebal_dates[i + 1]
        year = rebal_date.year

        snap = build_snapshot(rebal_date, prices, fund_by_year, cik_to_ticker, MIN_MARKET_CAP)
        if len(snap) < n:
            if verbose:
                print(f"  {year}: only {len(snap)} stocks, skipping")
            continue

        ratio = compute_ebitda_ev(snap)
        top_n = ratio.dropna().nlargest(n)
        if top_n.empty:
            continue

        returns = {t: ticker_return(prices, t, rebal_date, next_rebal)
                   for t in top_n.index}
        returns = {t: r for t, r in returns.items() if not np.isnan(r)}
        if not returns:
            continue

        port_ret = np.mean(list(returns.values()))
        portfolio_value *= (1 + port_ret)

        records.append({
            "year":            year,
            "return":          port_ret,
            "portfolio_value": portfolio_value,
            "n_stocks":        len(returns),
            "avg_ebitda_ev":   top_n.mean(),
            "best_stock":      max(returns, key=returns.get),
            "best_return":     max(returns.values()),
            "worst_stock":     min(returns, key=returns.get),
            "worst_return":    min(returns.values()),
        })
        holdings.append({"year": year, "tickers": list(top_n.index),
                         "ratios": top_n.to_dict(), "returns": returns})

        if verbose:
            print(f"  {year}  ret={port_ret:+.1%}  cum=${portfolio_value:.2f}"
                  f"  n={len(returns)}  avgEBITDA/EV={top_n.mean():.1%}")

    return pd.DataFrame(records).set_index("year") if records else pd.DataFrame(), holdings


# ── SPY benchmark ──────────────────────────────────────────────────────────────

def spy_annual(start_year, end_year) -> pd.Series:
    try:
        raw = yf.download("SPY", start=f"{start_year}-01-01",
                          end=f"{end_year+1}-06-01", auto_adjust=True, progress=False)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        annual = close.resample("YS").first()
        ret = annual.pct_change().dropna()
        ret.index = ret.index.year - 1
        return ret.astype(float)
    except Exception:
        return pd.Series(dtype=float)


# ── Print report ───────────────────────────────────────────────────────────────

def print_report(results, holdings, n):
    ar, pv = results["return"], results["portfolio_value"]
    n_yr   = len(ar)
    cagr   = pv.iloc[-1] ** (1 / n_yr) - 1
    sharpe = ar.mean() / ar.std() if ar.std() > 0 else np.nan
    maxdd  = (pv / pv.cummax() - 1).min()
    spy    = spy_annual(results.index.min(), results.index.max())
    spy_al = spy.reindex(results.index)
    spy_cagr = float((1 + spy_al.fillna(0)).prod() ** (1 / n_yr) - 1) if n_yr else np.nan

    print("\n" + "═" * 68)
    print(f"  EBITDA/EV STRATEGY — TOP {n} STOCKS  (FREE DATA: EDGAR + yfinance)")
    print("═" * 68)
    print(f"  Period        : {results.index.min()}–{results.index.max()}  ({n_yr} years)")
    print(f"  Data source   : SEC EDGAR XBRL + Yahoo Finance  [FREE]")
    print(f"  Note          : Survivorship bias present (delisted stocks excluded)")
    print()
    print(f"  CAGR          : {cagr:>+8.2%}")
    print(f"  S&P 500 CAGR  : {spy_cagr:>+8.2%}  (same period)")
    print(f"  Avg ann. ret  : {ar.mean():>+8.2%}")
    print(f"  Volatility    : {ar.std():>8.2%}")
    print(f"  Sharpe ratio  : {sharpe:>8.2f}")
    print(f"  Max drawdown  : {maxdd:>8.2%}")
    print(f"  Win rate      : {(ar>0).mean():>8.1%}  ({(ar>0).sum()}/{n_yr} years up)")
    print(f"  Best year     : {ar.idxmax()}  ({ar.max():+.1%})")
    print(f"  Worst year    : {ar.idxmin()}  ({ar.min():+.1%})")
    print(f"  $1 grew to    : ${pv.iloc[-1]:.2f}")
    print()
    print(f"  {'YEAR':<6} {'RETURN':>8}  {'CUMUL':>8}  {'VS SPY':>8}  "
          f"{'STOCKS':>7}  {'AVG EBITDA/EV':>14}")
    print("─" * 68)
    for year, row in results.iterrows():
        spy_r = float(spy_al.get(year, np.nan)) if year in spy_al.index else np.nan
        vs    = f"{row['return']-spy_r:+.1%}" if not np.isnan(spy_r) else "  n/a"
        print(f"  {year:<6} {row['return']:>+8.1%}  "
              f"${row['portfolio_value']:>7.2f}  {vs:>8}  "
              f"{int(row['n_stocks']):>7}  {row['avg_ebitda_ev']:>13.1%}")
    print("═" * 68)

    from collections import Counter
    freq = Counter(t for h in holdings for t in h["tickers"]).most_common(15)
    print(f"\n  MOST FREQUENTLY HELD (top 15):")
    for ticker, count in freq:
        bar = "█" * count
        print(f"  {ticker:<8} {bar}  ({count} yrs)")
    print()


# ── Charts ─────────────────────────────────────────────────────────────────────

def plot_results(results, n, spy):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"EBITDA/EV Strategy — Top {n} | FREE DATA (SEC EDGAR + yfinance)",
        fontsize=13, fontweight="bold"
    )

    years = results.index.tolist()
    rets  = results["return"].values
    pv    = results["portfolio_value"].values
    spy_v = spy.reindex(results.index).values

    # Annual returns
    ax = axes[0, 0]
    colors = ["#2ecc71" if r >= 0 else "#e74c3c" for r in rets]
    ax.bar(years, rets * 100, color=colors, alpha=0.85, label="EBITDA/EV")
    if not np.all(np.isnan(spy_v)):
        ax.plot(years, spy_v * 100, "o--", color="#3498db", lw=1.5,
                markersize=4, label="S&P 500", alpha=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Annual Returns", fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # Equity curve
    ax = axes[0, 1]
    ax.plot(years, pv, "o-", color="#2c3e50", lw=2, markersize=4, label="EBITDA/EV")
    if not np.all(np.isnan(spy_v)):
        spy_cum = np.cumprod(1 + pd.Series(spy_v).fillna(0).values)
        ax.plot(years, spy_cum, "--", color="#3498db", lw=1.5, label="S&P 500", alpha=0.8)
    ax.set_title("Portfolio Growth ($1)", fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}"))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Drawdown
    ax = axes[1, 0]
    pv_s = pd.Series(pv, index=years)
    dd   = (pv_s / pv_s.cummax() - 1) * 100
    ax.fill_between(years, dd, 0, color="#e74c3c", alpha=0.5)
    ax.plot(years, dd, color="#c0392b", lw=1.5)
    ax.set_title("Drawdown", fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.grid(alpha=0.3)

    # Rolling 3yr Sharpe
    ax = axes[1, 1]
    rs = pd.Series(rets, index=years)
    if len(rs) >= 3:
        roll = rs.rolling(3).mean() / rs.rolling(3).std()
        ax.plot(years, roll, "o-", color="#9b59b6", lw=2, markersize=4)
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(1, color="#2ecc71", lw=0.8, ls="--", label="Sharpe=1")
        ax.set_title("Rolling 3-Year Sharpe", fontweight="bold")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "ebitda_ev_free.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Chart → {path}")
    plt.show()


def print_ytd(prices, fund_by_year, cik_to_ticker, n):
    today = prices.index.max()
    jan2  = pd.Timestamp("2026-01-02")
    if jan2 not in prices.index:
        jan2 = prices.index[prices.index >= jan2][0] if any(prices.index >= jan2) else prices.index[-90]

    snap  = build_snapshot(jan2, prices, fund_by_year, cik_to_ticker, MIN_MARKET_CAP)
    ratio = compute_ebitda_ev(snap)
    top_n = ratio.dropna().nlargest(n)

    returns = {t: ticker_return(prices, t, jan2, today) for t in top_n.index}
    returns = {t: r for t, r in returns.items() if not np.isnan(r)}
    if not returns:
        print("No 2026 data available yet.")
        return

    port_ret = np.mean(list(returns.values()))
    try:
        spy_p = yf.Ticker("SPY").history(start=str(jan2.date()), end=str(today.date()),
                                          auto_adjust=True)["Close"]
        spy_ret = spy_p.iloc[-1] / spy_p.iloc[0] - 1
    except Exception:
        spy_ret = np.nan

    print(f"\n{'═'*60}")
    print(f"  2026 YTD  ({jan2.date()} → {today.date()})  |  Top-{n} EBITDA/EV")
    print(f"{'═'*60}")
    print(f"  Portfolio YTD : {port_ret:+.2%}")
    if not np.isnan(spy_ret):
        print(f"  S&P 500 YTD   : {spy_ret:+.2%}")
    print(f"  Stocks held   : {len(returns)}")
    print(f"  Avg EBITDA/EV : {top_n.mean():.1%}")
    print(f"\n  {'TICKER':<8} {'EBITDA/EV':>10} {'YTD':>10}")
    print(f"  {'─'*32}")
    for ticker, ret in sorted(returns.items(), key=lambda x: x[1], reverse=True):
        print(f"  {ticker:<8} {top_n.get(ticker, np.nan):>9.1%} {ret:>+9.1%}")
    print(f"{'═'*60}")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n",        type=int,  default=50)
    p.add_argument("--no-plot",  action="store_true")
    p.add_argument("--ytd",      action="store_true")
    p.add_argument("--download", action="store_true", help="Refresh data and exit")
    return p.parse_args()


def print_current_portfolio(prices, fund_by_year, cik_to_ticker, n):
    today     = prices.index.max()
    fund_year = today.year - 1
    if fund_year not in fund_by_year:
        print("No fundamental data for current portfolio.")
        return

    fund = fund_by_year[fund_year].copy()
    fund.index = fund.index.map(cik_to_ticker)
    fund = fund[fund.index.notna()].copy()
    fund.index.name = "ticker"

    latest = prices.iloc[-1]
    snap = fund.copy()
    snap["price"]      = latest.reindex(snap.index)
    snap["shares"]     = fund["shares"]
    snap["market_cap"] = snap["price"] * snap["shares"]
    snap = snap.dropna(subset=["price"]).query("market_cap > @MIN_MARKET_CAP")

    ebitda = snap["op_income"].fillna(0) + snap["da"].fillna(0)
    debt   = snap["lt_debt"].fillna(0) + snap["st_debt"].fillna(0)
    ev     = snap["market_cap"] + debt - snap["cash"].fillna(0)
    ratio  = (ebitda / ev.replace(0, np.nan)).where((ebitda > 0) & (ev > 0))
    top_n  = ratio.dropna().nlargest(n)

    print(f"\n{'═'*65}")
    print(f"  CURRENT EBITDA/EV PORTFOLIO — Top {n}  (as of {today.date()})")
    print(f"  Based on {fund_year} annual fundamentals")
    print(f"{'═'*65}")
    print(f"  {'#':<4} {'Ticker':<8} {'EBITDA/EV':>10}  {'Mkt Cap':>10}  {'EBITDA':>10}")
    print(f"  {'─'*55}")
    for rank, (ticker, r) in enumerate(top_n.items(), 1):
        row   = snap.loc[ticker]
        ebitda_v = (row.get("op_income") or 0) + (row.get("da") or 0)
        mcap     = row["market_cap"]
        print(f"  {rank:<4} {ticker:<8} {r:>10.1%}  {mcap/1e9:>9.1f}B  {ebitda_v/1e6:>8.0f}M")
    print(f"{'═'*65}\n")


def main():
    args = parse_args()

    print("╔══════════════════════════════════════════════════╗")
    print("║   EBITDA/EV Strategy  —  FREE DATA EDITION       ║")
    print("║   SEC EDGAR XBRL + yfinance  (no subscription)   ║")
    print("╚══════════════════════════════════════════════════╝\n")

    prices, fund_by_year, cik_to_ticker = load_all(START_YEAR, END_YEAR)

    if args.download:
        print("Data download complete.")
        return

    if args.ytd:
        print_ytd(prices, fund_by_year, cik_to_ticker, args.n)
        return

    results, holdings = run_backtest(prices, fund_by_year, cik_to_ticker, args.n)

    if results.empty:
        print("No results.")
        return

    spy = spy_annual(results.index.min(), results.index.max())
    print_report(results, holdings, args.n)
    print_current_portfolio(prices, fund_by_year, cik_to_ticker, args.n)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results.to_csv(os.path.join(RESULTS_DIR, "ebitda_ev_free_annual.csv"))
    print(f"  CSV → results/ebitda_ev_free_annual.csv")

    if not args.no_plot:
        plot_results(results, args.n, spy)


if __name__ == "__main__":
    main()
