#!/Users/johnmacke/ai_trader/backtester/venv/bin/python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         O'SHAUGHNESSY STRATEGIES — 2026 YTD REPORT                          ║
║                                                                              ║
║  Shows how each major WWOWS strategy would have performed                   ║
║  if you invested $10,000 on January 2, 2026.                                ║
║                                                                              ║
║  Strategies covered:                                                         ║
║    Value    : EBITDA/EV, P/E, P/S, P/B, Shareholder Yield, VC1, VC2        ║
║    Momentum : 12-1 Month Momentum                                            ║
║    Combo    : Trending Value (Top 25 & 50), Cornerstone Growth              ║
║    Benchmark: S&P 500 (SPY)                                                  ║
║                                                                              ║
║  Usage:                                                                      ║
║    python3 ytd_2026.py               # summary table + all holdings          ║
║    python3 ytd_2026.py --summary     # summary table only                   ║
║    python3 ytd_2026.py --strategy "Trending Value 25"  # one strategy only  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

from data_edgar import load_all
from strategy_trending_value import compute_vc2, compute_momentum_6m, MIN_POOL_MULTIPLE

INVEST      = 10_000        # hypothetical starting investment
START_DATE  = pd.Timestamp("2026-01-02")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
MIN_CAP     = 200_000_000
N_STOCKS    = 50


# ── Helpers ────────────────────────────────────────────────────────────────────

def safe_div(a, b):
    return a / b.replace(0, np.nan)


def ytd_return(prices, ticker):
    try:
        s = prices[ticker].loc[START_DATE:].dropna()
        return float(s.iloc[-1] / s.iloc[0] - 1) if len(s) >= 2 else np.nan
    except Exception:
        return np.nan


def build_snap(prices, fund_by_year, cik_to_ticker, date=START_DATE, fund_year=2025):
    if fund_year not in fund_by_year:
        return pd.DataFrame()
    fund = fund_by_year[fund_year].copy()
    fund.index = fund.index.map(cik_to_ticker)
    fund = fund[fund.index.notna()].copy()
    fund.index.name = "ticker"
    snap          = fund.copy()
    snap["price"] = prices.loc[:date].iloc[-1].reindex(snap.index)
    snap["shares"] = fund["shares"]
    snap["market_cap"] = snap["price"] * snap["shares"]
    snap = snap.dropna(subset=["price"]).query("market_cap > @MIN_CAP")
    return snap


def portfolio_return(prices, tickers):
    rets = [ytd_return(prices, t) for t in tickers]
    rets = [r for r in rets if not np.isnan(r)]
    return np.mean(rets) if rets else np.nan


# ── Factor functions ───────────────────────────────────────────────────────────

def f_pe(snap):
    eps = safe_div(snap["net_income"], snap["shares"])
    pe  = safe_div(snap["price"], eps)
    return pe.where(pe > 0)


def f_ps(snap):
    rps = safe_div(snap["revenue"], snap["shares"])
    return safe_div(snap["price"], rps).where(rps > 0)


def f_pb(snap):
    bvps = safe_div(snap["equity"], snap["shares"])
    return safe_div(snap["price"], bvps).where(bvps > 0)


def f_ebitda_ev(snap):
    ebitda = snap["op_income"].fillna(0) + snap["da"].fillna(0)
    debt   = snap["lt_debt"].fillna(0) + snap["st_debt"].fillna(0)
    ev     = snap["market_cap"] + debt - snap["cash"].fillna(0)
    return safe_div(ebitda, ev).where((ebitda > 0) & (ev > 0))


def f_shareholder_yield(snap):
    div     = snap.get("dividends_paid", pd.Series(0, index=snap.index)).fillna(0).abs()
    buyback = snap.get("buybacks",       pd.Series(0, index=snap.index)).fillna(0).abs()
    return safe_div(div + buyback, snap["market_cap"]).where(snap["market_cap"] > 0)


def f_vc1(snap):
    factors = {"P/B": f_pb(snap), "P/E": f_pe(snap),
               "P/S": f_ps(snap), "EV/EBITDA": 1 / f_ebitda_ev(snap).replace(0, np.nan)}
    ranks = pd.DataFrame({k: v.rank(pct=True) for k, v in factors.items()})
    return ranks[ranks.notna().sum(axis=1) >= 3].mean(axis=1)


def f_vc2(snap):
    vc1 = f_vc1(snap)
    sy_rank = 1 - f_shareholder_yield(snap).rank(pct=True)
    return pd.concat([vc1, sy_rank], axis=1).mean(axis=1)


# ── Strategy definitions ───────────────────────────────────────────────────────

def strat_bottom_n(factor_series, n, ascending=True):
    """Cheapest N (ascending=True) or highest N (ascending=False)."""
    s = factor_series.dropna()
    return s.sort_values(ascending=ascending).head(n).index.tolist()


def get_picks(name, snap, prices, n=N_STOCKS):
    if name == "Lowest P/E":
        return strat_bottom_n(f_pe(snap), n)

    if name == "Lowest P/S":
        return strat_bottom_n(f_ps(snap), n)

    if name == "Lowest P/B":
        return strat_bottom_n(f_pb(snap), n)

    if name == "Highest EBITDA/EV":
        return strat_bottom_n(f_ebitda_ev(snap), n, ascending=False)

    if name == "Highest Shareholder Yield":
        return strat_bottom_n(f_shareholder_yield(snap), n, ascending=False)

    if name == "Value Composite 1":
        return strat_bottom_n(f_vc1(snap), n)

    if name == "Value Composite 2":
        return strat_bottom_n(f_vc2(snap), n)

    if name == "12M Momentum":
        mom = compute_momentum_6m(prices, START_DATE, snap.index.tolist())
        # Use full 12M momentum (lookback 252 days)
        from strategy_trending_value import compute_momentum_6m as m6
        start = START_DATE - pd.Timedelta(days=252)
        end   = START_DATE - pd.Timedelta(days=21)
        def _ret(t):
            try:
                s = prices[t].loc[start:end].dropna()
                return s.iloc[-1]/s.iloc[0]-1 if len(s)>=20 else np.nan
            except: return np.nan
        mom12 = pd.Series({t: _ret(t) for t in snap.index}).dropna()
        return mom12.nlargest(n).index.tolist()

    if name == "Trending Value 25":
        vc2, _ = compute_vc2(snap)
        for pct in [0.10, 0.15, 0.20, 0.25]:
            pool = vc2[vc2 <= vc2.quantile(pct)].index.tolist()
            if len(pool) >= MIN_POOL_MULTIPLE * 25: break
        mom = compute_momentum_6m(prices, START_DATE, pool)
        return mom.dropna().nlargest(25).index.tolist()

    if name == "Trending Value 50":
        vc2, _ = compute_vc2(snap)
        for pct in [0.10, 0.15, 0.20, 0.25]:
            pool = vc2[vc2 <= vc2.quantile(pct)].index.tolist()
            if len(pool) >= MIN_POOL_MULTIPLE * 50: break
        mom = compute_momentum_6m(prices, START_DATE, pool)
        return mom.dropna().nlargest(50).index.tolist()

    if name == "Cornerstone Growth":
        ps = f_ps(snap)
        cheap = snap[ps.reindex(snap.index) < 1.5]
        cheap = cheap[cheap["net_income"].fillna(0) > 0]
        mom = compute_momentum_6m(prices, START_DATE, cheap.index.tolist())
        all_mom = compute_momentum_6m(prices, START_DATE, snap.index.tolist())
        threshold = all_mom.quantile(0.50)
        filtered  = mom[mom >= threshold]
        return filtered.nlargest(n).index.tolist()

    if name == "Market Leaders":
        profitable = snap[snap["net_income"].fillna(0) > 0]
        return profitable.nlargest(n, "market_cap").index.tolist()

    return []


# ── Main report ────────────────────────────────────────────────────────────────

STRATEGIES = [
    # Name                      n
    ("Highest EBITDA/EV",       50),
    ("Lowest P/E",              50),
    ("Lowest P/S",              50),
    ("Lowest P/B",              50),
    ("Highest Shareholder Yield", 50),
    ("Value Composite 1",       50),
    ("Value Composite 2",       50),
    ("12M Momentum",            50),
    ("Trending Value 25",       25),
    ("Trending Value 50",       50),
    ("Cornerstone Growth",      50),
    ("Market Leaders",          50),
]


def spy_ytd():
    try:
        raw = yf.download("SPY", start="2026-01-02", progress=False, auto_adjust=True)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        return float(close.iloc[-1] / close.iloc[0] - 1)
    except Exception:
        return np.nan


def run_all(prices, snap, args):
    today = prices.index.max()
    spy   = spy_ytd()

    results = []
    holdings_map = {}

    for name, n in STRATEGIES:
        if args.strategy and args.strategy.lower() not in name.lower():
            continue
        try:
            picks = get_picks(name, snap, prices, n)
            rets  = {t: ytd_return(prices, t) for t in picks}
            rets  = {t: r for t, r in rets.items() if not np.isnan(r)}
            port_ret = np.mean(list(rets.values())) if rets else np.nan
            value    = INVEST * (1 + port_ret) if not np.isnan(port_ret) else np.nan
            results.append({
                "Strategy":    name,
                "N":           n,
                "Return":      port_ret,
                "Value ($10k)": value,
                "vs SPY":      port_ret - spy if not np.isnan(port_ret) else np.nan,
                "Winners":     sum(1 for r in rets.values() if r > 0),
                "Losers":      sum(1 for r in rets.values() if r <= 0),
                "Best":        max(rets, key=rets.get) if rets else "",
                "Best Ret":    max(rets.values()) if rets else np.nan,
                "Worst":       min(rets, key=rets.get) if rets else "",
                "Worst Ret":   min(rets.values()) if rets else np.nan,
            })
            holdings_map[name] = rets
        except Exception as e:
            print(f"  {name}: ERROR — {e}")

    return pd.DataFrame(results), holdings_map, spy, today


def print_summary(df, spy, today):
    df_sorted = df.sort_values("Return", ascending=False)

    print(f"\n{'═'*90}")
    print(f"  O'SHAUGHNESSY STRATEGIES — 2026 YTD  "
          f"({START_DATE.date()} → {today.date()})")
    print(f"  Hypothetical $10,000 invested per strategy on Jan 2, 2026")
    print(f"{'═'*90}")
    print(f"  {'Strategy':<26} {'N':>4}  {'Return':>8}  {'$10k→':>8}  "
          f"{'vs SPY':>8}  {'W/L':>5}  {'Best stock':>12}  {'Worst stock':>12}")
    print(f"  {'─'*88}")

    for _, row in df_sorted.iterrows():
        ret_str  = f"{row['Return']:>+8.1%}" if not np.isnan(row["Return"]) else "     n/a"
        val_str  = f"${row['Value ($10k)']:>7,.0f}" if not np.isnan(row["Value ($10k)"]) else "    n/a"
        vs_str   = f"{row['vs SPY']:>+8.1%}" if not np.isnan(row["vs SPY"]) else "     n/a"
        wl_str   = f"{int(row['Winners'])}/{int(row['Losers'])}"
        best_str = f"{row['Best']} ({row['Best Ret']:+.0%})" if row["Best"] else ""
        wrst_str = f"{row['Worst']} ({row['Worst Ret']:+.0%})" if row["Worst"] else ""
        print(f"  {row['Strategy']:<26} {int(row['N']):>4}  {ret_str}  {val_str}  "
              f"{vs_str}  {wl_str:>5}  {best_str:<14}  {wrst_str}")

    print(f"  {'─'*88}")
    spy_val = INVEST * (1 + spy) if not np.isnan(spy) else np.nan
    print(f"  {'S&P 500 (SPY)':<26} {'—':>4}  {spy:>+8.1%}  ${spy_val:>7,.0f}  "
          f"{'0.0%':>8}  {'—':>5}")
    print(f"{'═'*90}\n")


def print_holdings(name, rets):
    print(f"\n  ── {name} ──────────────────────────────────────")
    sorted_rets = sorted(rets.items(), key=lambda x: x[1], reverse=True)
    for ticker, r in sorted_rets:
        bar   = "█" * min(40, max(0, int(r * 40))) if r > 0 else "░" * min(40, max(0, int(abs(r) * 40)))
        sign  = "+" if r >= 0 else ""
        per_stock_val = INVEST / len(rets) * (1 + r)
        print(f"    {ticker:<8} {sign}{r:.1%}  ${per_stock_val:>7,.0f}  {bar}")
    port_ret = np.mean(list(rets.values()))
    print(f"    {'TOTAL':<8} {port_ret:+.1%}  ${INVEST*(1+port_ret):>7,.0f}")


def save_csv(df, holdings_map):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(RESULTS_DIR, "ytd_2026_summary.csv"), index=False)

    rows = []
    for strat, rets in holdings_map.items():
        for ticker, ret in rets.items():
            rows.append({"strategy": strat, "ticker": ticker, "ytd_return": ret})
    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS_DIR, "ytd_2026_holdings.csv"), index=False
    )
    print(f"  Saved → results/ytd_2026_summary.csv & results/ytd_2026_holdings.csv\n")


def parse_args():
    p = argparse.ArgumentParser(description="2026 YTD strategy comparison")
    p.add_argument("--summary",  action="store_true", help="Print summary table only")
    p.add_argument("--strategy", type=str, default=None,
                   help='Show detail for one strategy, e.g. --strategy "Trending Value 25"')
    return p.parse_args()


def main():
    args = parse_args()

    print("╔══════════════════════════════════════════════════╗")
    print("║    O'SHAUGHNESSY STRATEGIES — 2026 YTD REPORT    ║")
    print("╚══════════════════════════════════════════════════╝\n")

    prices, fund_by_year, cik_to_ticker = load_all(2009, 2026)
    snap = build_snap(prices, fund_by_year, cik_to_ticker)
    print(f"  Universe: {len(snap)} stocks with $200M+ market cap\n")

    df, holdings_map, spy, today = run_all(prices, snap, args)

    print_summary(df, spy, today)

    if not args.summary:
        print("  ── HOLDINGS DETAIL ─────────────────────────────────────────────────\n")
        for name, rets in holdings_map.items():
            if rets:
                print_holdings(name, rets)

    save_csv(df, holdings_map)


if __name__ == "__main__":
    main()
