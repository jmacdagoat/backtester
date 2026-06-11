#!/Users/johnmacke/ai_trader/backtester/venv/bin/python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        O'SHAUGHNESSY TRENDING VALUE  —  Free Data Edition                   ║
║                                                                              ║
║  Strategy (from What Works on Wall Street, 4th ed.):                        ║
║    1. Universe  : All Stocks — US stocks ≥ $200M market cap                 ║
║    2. Value     : Compute Value Composite 2 (VC2) — composite percentile    ║
║                   rank across 6 factors:                                    ║
║                     • Price-to-Book (lower = better)                        ║
║                     • Price-to-Earnings (lower = better, positive only)     ║
║                     • Price-to-Sales (lower = better)                       ║
║                     • EBITDA/EV (higher = better)                           ║
║                     • Price-to-Cash Flow (lower = better, positive only)    ║
║                     • Shareholder Yield (dividends + buybacks, higher=better)║
║    3. Filter    : Keep only the cheapest 10% by VC2 score                   ║
║    4. Momentum  : From that group, rank by 6-month price momentum           ║
║    5. Buy       : Top 25 and Top 50 by momentum (tested separately)         ║
║    6. Rebalance : Every January — sell anything no longer qualifying        ║
║                                                                              ║
║  Data: SEC EDGAR XBRL + yfinance (free, no subscription)                   ║
║                                                                              ║
║  Usage:                                                                      ║
║    python3 strategy_trending_value.py           # run both n=25 and n=50    ║
║    python3 strategy_trending_value.py --n 25    # top 25 only               ║
║    python3 strategy_trending_value.py --current # show today's picks        ║
║    python3 strategy_trending_value.py --no-plot # skip charts               ║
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

from data_edgar import load_all

MIN_MARKET_CAP    = 200_000_000
START_YEAR        = 2009
END_YEAR          = 2026
MIN_UNIVERSE_SIZE = 1000   # skip years where EDGAR coverage is too sparse
MIN_POOL_MULTIPLE = 3      # pool must be at least 3x portfolio size
RESULTS_DIR    = os.path.join(os.path.dirname(__file__), "results")


# ── Value factor computation ───────────────────────────────────────────────────

def _safe_div(a, b):
    return (a / b.replace(0, np.nan)) if hasattr(b, "replace") else (a / b)


def compute_pb(snap):
    bv_ps = _safe_div(snap["equity"], snap["shares"])
    pb = _safe_div(snap["price"], bv_ps)
    return pb.where(pb > 0).rename("P/B")


def compute_pe(snap):
    eps = _safe_div(snap["net_income"], snap["shares"])
    pe  = _safe_div(snap["price"], eps)
    return pe.where(pe > 0).rename("P/E")


def compute_ps(snap):
    rev_ps = _safe_div(snap["revenue"], snap["shares"])
    ps = _safe_div(snap["price"], rev_ps)
    return ps.where(ps > 0).rename("P/S")


def compute_ebitda_ev(snap):
    ebitda = snap["op_income"].fillna(0) + snap["da"].fillna(0)
    debt   = snap["lt_debt"].fillna(0) + snap["st_debt"].fillna(0)
    ev     = snap["market_cap"] + debt - snap["cash"].fillna(0)
    ratio  = _safe_div(ebitda, ev)
    return ratio.where((ebitda > 0) & (ev > 0)).rename("EBITDA/EV")


def compute_pcf(snap):
    """Price-to-Operating Cash Flow."""
    cf_ps = _safe_div(snap["operating_cf"], snap["shares"])
    pcf   = _safe_div(snap["price"], cf_ps)
    return pcf.where(pcf > 0).rename("P/CF")


def compute_shareholder_yield(snap):
    """(Dividends + Buybacks) / Market Cap. Both reported as outflows (positive abs)."""
    div     = snap.get("dividends_paid", pd.Series(0, index=snap.index)).fillna(0).abs()
    buyback = snap.get("buybacks",       pd.Series(0, index=snap.index)).fillna(0).abs()
    sy = _safe_div(div + buyback, snap["market_cap"])
    return sy.where(sy >= 0).rename("SY")


# ── Value Composite 2 (VC2) ────────────────────────────────────────────────────

def compute_vc2(snap):
    """
    Percentile-rank each of the 6 factors, average the ranks.
    For value factors (lower multiple = better): use raw percentile (0=best).
    For Shareholder Yield (higher = better): invert rank (0=best).

    Returns a Series where LOWER score = better value.
    Stocks missing >3 of 6 factors are dropped.
    """
    factors = {
        "P/B":      (compute_pb(snap),          "lower"),
        "P/E":      (compute_pe(snap),           "lower"),
        "P/S":      (compute_ps(snap),           "lower"),
        "EBITDA/EV":(compute_ebitda_ev(snap),    "higher"),
        "P/CF":     (compute_pcf(snap),          "lower"),
        "SY":       (compute_shareholder_yield(snap), "higher"),
    }

    rank_df = pd.DataFrame(index=snap.index)
    for fname, (series, direction) in factors.items():
        pct = series.rank(pct=True)         # 0..1, higher rank = higher value
        if direction == "lower":
            rank_df[fname] = pct            # lower multiple → lower pct → better
        else:
            rank_df[fname] = 1 - pct        # higher yield   → lower score → better

    # Require at least 4 of 6 factors to avoid NaN-dominated scores
    valid = rank_df.notna().sum(axis=1)
    rank_df = rank_df[valid >= 4]

    vc2 = rank_df.mean(axis=1).rename("VC2")
    return vc2, rank_df


# ── 6-month momentum ───────────────────────────────────────────────────────────

def compute_momentum_6m(prices, date, tickers):
    """
    6-month price momentum, skip last month.
    Returns from (date - 6mo) to (date - 1mo).
    """
    end   = date - pd.Timedelta(days=21)
    start = date - pd.Timedelta(days=182)

    results = {}
    for ticker in tickers:
        if ticker not in prices.columns:
            continue
        s = prices[ticker].loc[start:end].dropna()
        if len(s) < 10:
            continue
        results[ticker] = s.iloc[-1] / s.iloc[0] - 1

    return pd.Series(results, name="Mom6M")


# ── Universe snapshot ──────────────────────────────────────────────────────────

def build_snapshot(date, prices, fund_by_year, cik_to_ticker):
    fund_year = date.year - 1
    if fund_year not in fund_by_year:
        return pd.DataFrame()

    fund = fund_by_year[fund_year].copy()
    fund.index = fund.index.map(cik_to_ticker)
    fund = fund[fund.index.notna()].copy()
    fund.index.name = "ticker"

    p = prices.loc[:date]
    if p.empty:
        return pd.DataFrame()

    snap = fund.copy()
    snap["price"]      = prices.loc[:date].iloc[-1].reindex(snap.index)
    snap["market_cap"] = snap["price"] * snap["shares"]

    snap = snap.dropna(subset=["price"])
    snap = snap[snap["market_cap"] > MIN_MARKET_CAP]
    return snap


# ── Backtest engine ────────────────────────────────────────────────────────────

def get_rebalance_dates(prices):
    all_dates = prices.index.sort_values()
    dates = []
    for year in range(START_YEAR + 1, END_YEAR + 1):
        target = pd.Timestamp(year=year, month=1, day=1)
        future = all_dates[all_dates >= target]
        if len(future):
            dates.append(future[0])
    return dates


def ticker_return(prices, ticker, start, end):
    try:
        s = prices[ticker].loc[start:end].dropna()
        return s.iloc[-1] / s.iloc[0] - 1 if len(s) >= 2 else np.nan
    except Exception:
        return np.nan


def run_backtest(prices, fund_by_year, cik_to_ticker, n=25, verbose=True):
    rebal_dates = get_rebalance_dates(prices)
    if len(rebal_dates) < 2:
        return pd.DataFrame(), []

    label = f"TrendingValue_Top{n}"
    print(f"\n{'='*60}")
    print(f"  Running: {label}")
    print(f"  Period : {rebal_dates[0].date()} → {rebal_dates[-1].date()}")
    print(f"{'='*60}")

    portfolio_value = 1.0
    records, holdings = [], []

    for i, rebal_date in enumerate(rebal_dates[:-1]):
        next_rebal = rebal_dates[i + 1]
        year = rebal_date.year

        snap = build_snapshot(rebal_date, prices, fund_by_year, cik_to_ticker)
        if len(snap) < MIN_UNIVERSE_SIZE:
            if verbose:
                print(f"  {year}: universe too small ({len(snap)} stocks, need {MIN_UNIVERSE_SIZE}), skipping")
            continue

        # Step 1: compute VC2
        vc2, factor_ranks = compute_vc2(snap)
        if vc2.empty:
            continue

        # Step 2: top decile by VC2, but ensure pool >= MIN_POOL_MULTIPLE * n
        min_pool = MIN_POOL_MULTIPLE * n
        for pct in [0.10, 0.15, 0.20, 0.25]:
            decile_cutoff = vc2.quantile(pct)
            value_pool    = vc2[vc2 <= decile_cutoff].index.tolist()
            if len(value_pool) >= min_pool:
                break

        if len(value_pool) < n:
            if verbose:
                print(f"  {year}: pool too small ({len(value_pool)}), skipping")
            continue

        # Step 3: 6-month momentum within value pool
        mom = compute_momentum_6m(prices, rebal_date, value_pool)
        if mom.empty:
            continue

        # Step 4: top N by momentum
        selected = mom.dropna().nlargest(n).index.tolist()
        if not selected:
            continue

        # Step 5: compute annual returns
        returns = {t: ticker_return(prices, t, rebal_date, next_rebal)
                   for t in selected}
        returns = {t: r for t, r in returns.items() if not np.isnan(r)}
        if not returns:
            continue

        port_ret = np.mean(list(returns.values()))
        portfolio_value *= (1 + port_ret)

        # Gather factor detail for report
        avg_vc2  = vc2[selected].mean() if all(t in vc2.index for t in selected) else np.nan
        avg_mom  = mom[selected].mean()

        records.append({
            "year":            year,
            "return":          port_ret,
            "portfolio_value": portfolio_value,
            "n_stocks":        len(returns),
            "value_pool_size": len(value_pool),
            "avg_vc2":         avg_vc2,
            "avg_mom_6m":      avg_mom,
            "best_stock":      max(returns, key=returns.get),
            "best_return":     max(returns.values()),
            "worst_stock":     min(returns, key=returns.get),
            "worst_return":    min(returns.values()),
        })
        holdings.append({
            "year":    year,
            "tickers": selected,
            "returns": returns,
            "mom":     mom[selected].to_dict(),
            "vc2":     vc2[selected].to_dict(),
        })

        if verbose:
            print(f"  {year}  ret={port_ret:+.1%}  cum=${portfolio_value:.2f}"
                  f"  pool={len(value_pool)}  n={len(returns)}"
                  f"  avgMom6m={avg_mom:+.1%}")

    return pd.DataFrame(records).set_index("year") if records else pd.DataFrame(), holdings


# ── SPY benchmark ──────────────────────────────────────────────────────────────

def spy_annual(start_year, end_year):
    try:
        raw = yf.download("SPY", start=f"{start_year}-01-01",
                          end=f"{end_year+1}-06-01", auto_adjust=True, progress=False)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        annual = close.resample("YS").first()
        ret = annual.pct_change().dropna()
        # resample gives start-of-year prices, so pct_change at 2022-01-01
        # = return earned during 2021. Shift index back one year to align.
        ret.index = ret.index.year - 1
        return ret.astype(float)
    except Exception:
        return pd.Series(dtype=float)


# ── Report ─────────────────────────────────────────────────────────────────────

def print_report(results, holdings, n, spy):
    ar, pv = results["return"], results["portfolio_value"]
    n_yr   = len(ar)
    cagr   = pv.iloc[-1] ** (1 / n_yr) - 1
    sharpe = ar.mean() / ar.std() if ar.std() > 0 else np.nan
    maxdd  = (pv / pv.cummax() - 1).min()
    spy_al   = spy.reindex(results.index)
    spy_cagr = float((1 + spy_al.fillna(0)).prod() ** (1 / n_yr) - 1)

    print(f"\n{'═'*72}")
    print(f"  TRENDING VALUE — TOP {n}  |  O'Shaughnessy VC2 + 6M Momentum")
    print(f"{'═'*72}")
    print(f"  Period        : {results.index.min()}–{results.index.max()}  ({n_yr} years)")
    print(f"  Data source   : SEC EDGAR XBRL + Yahoo Finance  [FREE]")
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
          f"{'POOL':>6}  {'N':>4}  {'AVG MOM':>8}")
    print(f"  {'─'*60}")
    for year, row in results.iterrows():
        spy_r = float(spy_al.get(year, np.nan)) if year in spy_al.index else np.nan
        vs    = f"{row['return']-spy_r:+.1%}" if not np.isnan(spy_r) else "  n/a"
        print(f"  {year:<6} {row['return']:>+8.1%}  "
              f"${row['portfolio_value']:>7.2f}  {vs:>8}  "
              f"{int(row['value_pool_size']):>6}  {int(row['n_stocks']):>4}  "
              f"{row['avg_mom_6m']:>+8.1%}")
    print(f"{'═'*72}")

    from collections import Counter
    freq = Counter(t for h in holdings for t in h["tickers"]).most_common(15)
    print(f"\n  MOST FREQUENTLY HELD:")
    for ticker, count in freq:
        print(f"  {ticker:<8} {'█'*count}  ({count} yrs)")
    print()


# ── Current picks ──────────────────────────────────────────────────────────────

def print_current(prices, fund_by_year, cik_to_ticker, n=25):
    today = prices.index.max()
    snap  = build_snapshot(today, prices, fund_by_year, cik_to_ticker)

    if len(snap) < 50:
        print("Not enough data for current picks.")
        return

    vc2, factor_ranks = compute_vc2(snap)
    decile_cutoff = vc2.quantile(0.10)
    value_pool    = vc2[vc2 <= decile_cutoff].index.tolist()
    mom           = compute_momentum_6m(prices, today, value_pool)
    top_n         = mom.dropna().nlargest(n)

    print(f"\n{'═'*80}")
    print(f"  TRENDING VALUE — CURRENT TOP {n} PICKS  (as of {today.date()})")
    print(f"  VC2 value pool: {len(value_pool)} stocks in cheapest 10% of universe")
    print(f"{'═'*80}")
    print(f"  {'#':<4} {'Ticker':<8} {'6M Mom':>8}  {'VC2':>6}  "
          f"{'P/B':>6}  {'P/E':>6}  {'P/S':>6}  {'EBITDA/EV':>10}  {'P/CF':>6}  {'SY':>6}")
    print(f"  {'─'*78}")

    pb  = compute_pb(snap)
    pe  = compute_pe(snap)
    ps  = compute_ps(snap)
    ee  = compute_ebitda_ev(snap)
    pcf = compute_pcf(snap)
    sy  = compute_shareholder_yield(snap)

    for rank, (ticker, m) in enumerate(top_n.items(), 1):
        def fmt(s, ticker, pct=False):
            v = s.get(ticker, np.nan)
            if np.isnan(v): return "  n/a"
            return f"{v:.1%}" if pct else f"{v:.1f}"

        print(f"  {rank:<4} {ticker:<8} {m:>+8.1%}  {vc2.get(ticker,np.nan):>6.2f}  "
              f"{fmt(pb,ticker):>6}  {fmt(pe,ticker):>6}  {fmt(ps,ticker):>6}  "
              f"{fmt(ee,ticker,True):>10}  {fmt(pcf,ticker):>6}  {fmt(sy,ticker,True):>6}")
    print(f"{'═'*80}\n")


# ── Charts ─────────────────────────────────────────────────────────────────────

def plot_results(results_25, results_50, spy):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("O'Shaughnessy Trending Value  |  FREE DATA (SEC EDGAR + yfinance)",
                 fontsize=13, fontweight="bold")

    colors_25 = "#e74c3c"
    colors_50 = "#3498db"
    spy_col   = "#95a5a6"

    def _years(r): return r.index.tolist()
    def _pv(r):    return r["portfolio_value"].values
    def _ret(r):   return r["return"].values

    # Annual returns
    ax = axes[0, 0]
    years = _years(results_25)
    w = 0.3
    x = np.arange(len(years))
    ax.bar(x - w/2, _ret(results_25)*100, w, label=f"Top 25", color=colors_25, alpha=0.8)
    ax.bar(x + w/2, _ret(results_50)*100, w, label=f"Top 50", color=colors_50, alpha=0.8)
    spy_al = spy.reindex(years).values
    ax.plot(x, spy_al*100, "o--", color=spy_col, lw=1.5, ms=4, label="S&P 500")
    ax.set_xticks(x); ax.set_xticklabels(years, rotation=45, ha="right", fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Annual Returns", fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # Equity curves
    ax = axes[0, 1]
    ax.plot(years, _pv(results_25), "o-", color=colors_25, lw=2, ms=4, label="Top 25")
    ax.plot(years, _pv(results_50), "s-", color=colors_50, lw=2, ms=4, label="Top 50")
    spy_cum = np.cumprod(1 + pd.Series(spy_al).fillna(0).values)
    ax.plot(years, spy_cum, "--", color=spy_col, lw=1.5, label="S&P 500")
    ax.set_title("Portfolio Growth ($1)", fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}"))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Drawdown
    ax = axes[1, 0]
    for res, col, lbl in [(results_25, colors_25, "Top 25"),
                           (results_50, colors_50, "Top 50")]:
        pv = pd.Series(_pv(res), index=_years(res))
        dd = (pv / pv.cummax() - 1) * 100
        ax.fill_between(pv.index, dd, 0, alpha=0.2, color=col)
        ax.plot(pv.index, dd, color=col, lw=1.5, label=lbl)
    ax.set_title("Drawdown", fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Top 25 vs Top 50 scatter per year
    ax = axes[1, 1]
    common_years = sorted(set(_years(results_25)) & set(_years(results_50)))
    r25 = results_25.loc[common_years, "return"].values * 100
    r50 = results_50.loc[common_years, "return"].values * 100
    sc = ax.scatter(r50, r25, c=common_years, cmap="viridis", s=60, zorder=3)
    for yr, x, y in zip(common_years, r50, r25):
        ax.annotate(str(yr), (x, y), fontsize=7, ha="left", va="bottom")
    lim = max(abs(r25).max(), abs(r50).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "--", color="gray", lw=0.8, label="Equal")
    ax.set_xlabel("Top 50 Return (%)")
    ax.set_ylabel("Top 25 Return (%)")
    ax.set_title("Top 25 vs Top 50 Each Year", fontweight="bold")
    plt.colorbar(sc, ax=ax, label="Year")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "trending_value.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Chart → {path}")
    plt.show()


# ── Append to strategies_compared ─────────────────────────────────────────────

def append_to_compared(results, n):
    csv_path = os.path.join(RESULTS_DIR, f"trending_value_top{n}_annual.csv")
    results.to_csv(csv_path)
    print(f"  Annual CSV → {csv_path}")

    try:
        import subprocess
        subprocess.run(
            [sys.executable, "strategies_compared.py",
             "--add", f"TrendingValue_Top{n}",
             "--csv", csv_path, "--no-plot"],
            check=True
        )
    except Exception as e:
        print(f"  (Could not auto-append to strategies_compared: {e})")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Trending Value Strategy Backtest")
    p.add_argument("--n",       type=int,  default=0,
                   help="Run only this portfolio size (25 or 50). Default: run both.")
    p.add_argument("--current", action="store_true", help="Show today's picks and exit")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    print("╔══════════════════════════════════════════════════╗")
    print("║    O'SHAUGHNESSY TRENDING VALUE STRATEGY         ║")
    print("║    VC2 (6 factors) + 6-Month Momentum           ║")
    print("╚══════════════════════════════════════════════════╝\n")

    prices, fund_by_year, cik_to_ticker = load_all(START_YEAR, END_YEAR)

    if args.current:
        for n in ([args.n] if args.n else [25, 50]):
            print_current(prices, fund_by_year, cik_to_ticker, n)
        return

    ns = [args.n] if args.n in [25, 50] else [25, 50]
    results_by_n = {}

    for n in ns:
        results, holdings = run_backtest(prices, fund_by_year, cik_to_ticker, n)
        if results.empty:
            print(f"No results for n={n}")
            continue
        results_by_n[n] = (results, holdings)
        spy = spy_annual(results.index.min(), results.index.max())
        print_report(results, holdings, n, spy)
        print_current(prices, fund_by_year, cik_to_ticker, n)
        append_to_compared(results, n)

    if not args.no_plot and 25 in results_by_n and 50 in results_by_n:
        spy = spy_annual(
            results_by_n[25][0].index.min(),
            results_by_n[25][0].index.max()
        )
        plot_results(results_by_n[25][0], results_by_n[50][0], spy)
    elif not args.no_plot and results_by_n:
        n = list(results_by_n.keys())[0]
        print(f"  (Only one portfolio size run — skipping comparison chart)")


if __name__ == "__main__":
    main()
