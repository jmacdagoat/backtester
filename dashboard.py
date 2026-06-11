"""
O'Shaughnessy Strategy Dashboard
Run with: /usr/bin/python3 -m streamlit run dashboard.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="O'Shaughnessy Strategies",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

# ── Strategy metadata ──────────────────────────────────────────────────────────

STRATEGY_INFO = {
    "Highest EBITDA/EV": {
        "short":   "Buy the 50 stocks generating the most earnings per dollar of enterprise value. The inverse of EV/EBITDA — the cleanest single value metric.",
        "long":    "Enterprise Value (EV) is what you'd pay to buy the whole company outright (market cap + debt − cash). EBITDA is operating earnings before accounting adjustments. A high EBITDA/EV means you're getting a lot of earnings for your money — classic deep value.",
        "works":   "🟢 **Recessions & early recoveries** — cheap cash-generating companies bounce hardest when sentiment turns.",
        "avoid":   "🔴 **Speculative growth rallies** — unprofitable momentum stocks dominate and value lags.",
        "risk": "Medium", "style": "Deep Value", "n": 50, "color": "#2ecc71",
        "csv": "ebitda_ev_free_annual.csv",
    },
    "Trending Value 25": {
        "short":   "O'Shaughnessy's flagship. Screens for the 10% of stocks cheapest across 6 value factors, then buys the 25 with the strongest 6-month momentum.",
        "long":    "Step 1: rank every stock on P/B, P/E, P/S, EBITDA/EV, P/CF and Shareholder Yield simultaneously. Keep only the cheapest 10% (the 'value pool'). Step 2: within that pool, buy the 25 with the highest 6-month price momentum. The idea: value stocks the market is starting to notice — not cheap-and-getting-cheaper.",
        "works":   "🟢 **Mid-cycle bull markets & recoveries** — value gets re-rated while momentum confirms the move.",
        "avoid":   "🔴 **Speculative bubbles** — expensive growth stocks dominate, and the value filter excludes them.",
        "risk": "Medium-High", "style": "Value + Momentum", "n": 25, "color": "#e74c3c",
        "csv": "trending_value_top25_annual.csv",
    },
    "Trending Value 50": {
        "short":   "Same as Trending Value 25 but holds 50 stocks. More diversified, slightly lower returns, smaller drawdowns.",
        "long":    "Identical methodology to TV25 but takes the top 50 momentum stocks from the value pool instead of 25. More diversification reduces single-stock risk at the cost of some return concentration.",
        "works":   "🟢 **Same conditions as TV25** — mid-cycle recoveries and value-friendly markets.",
        "avoid":   "🔴 **Same weaknesses as TV25**, but drawdowns are modestly smaller.",
        "risk": "Medium", "style": "Value + Momentum", "n": 50, "color": "#e67e22",
        "csv": "trending_value_top50_annual.csv",
    },
    "Lowest P/S": {
        "short":   "Buy the 50 stocks with the lowest Price-to-Sales ratio. O'Shaughnessy's favourite single factor — revenue is harder to manipulate than earnings.",
        "long":    "Price-to-Sales compares market cap to annual revenue. Unlike P/E, it works even for companies with no earnings. Companies with very low P/S are priced as if their revenue is worthless — which creates a setup for explosive upside if margins recover.",
        "works":   "🟢 **Early cycle & deep value environments** — depressed-margin companies with low P/S rerate sharply in recoveries.",
        "avoid":   "🔴 **Quality/growth markets** — markets that reward high-margin revenue growth and exclude cheap revenue.",
        "risk": "Medium-High", "style": "Deep Value", "n": 50, "color": "#3498db",
        "csv": None,
    },
    "Lowest P/E": {
        "short":   "The classic — buy the 50 most profitable stocks by Price-to-Earnings. Simple, well-tested, works over long periods.",
        "long":    "Filters to only profitable companies (positive earnings) and buys the cheapest 50 by P/E. Benjamin Graham's core idea. Works because markets systematically overpay for glamour and underpay for boring profitable businesses.",
        "works":   "🟢 **Early and mid-cycle recoveries** — cheap profitable companies rerate as earnings expectations improve.",
        "avoid":   "🔴 **Late cycle** — companies with low P/E can have earnings about to collapse.",
        "risk": "Medium", "style": "Classic Value", "n": 50, "color": "#9b59b6",
        "csv": None,
    },
    "Lowest P/B": {
        "short":   "Buy the 50 stocks closest to (or below) book value. Works best for asset-heavy industries like banking, energy and industrials.",
        "long":    "Price-to-Book compares market cap to net assets (equity on the balance sheet). Stocks below book value trade as if their assets are worth less than stated — a classic distressed value signal made famous by Graham and Dodd.",
        "works":   "🟢 **Post-crash recoveries & banking cycles** — asset-heavy companies (banks, industrials, energy) bounce from distressed book values.",
        "avoid":   "🔴 **Tech-heavy bull markets** — intangible-asset businesses (software, pharma) have meaningless book values.",
        "risk": "Medium", "style": "Classic Value", "n": 50, "color": "#1abc9c",
        "csv": None,
    },
    "Highest Shareholder Yield": {
        "short":   "Buy the 50 stocks returning the most cash to shareholders via dividends and buybacks as a % of market cap.",
        "long":    "Shareholder Yield = (Dividends Paid + Share Buybacks) / Market Cap. A company returning 10% of its market cap annually in cash is essentially paying you to hold it. Combines dividend yield with buyback yield for a more complete picture than dividends alone.",
        "works":   "🟢 **Mature bull markets & defensive periods** — high cash return provides downside cushion and attracts income-oriented investors.",
        "avoid":   "🔴 **Early-stage growth rallies** — high-yield stocks are often slow-growth businesses that lag in risk-on environments.",
        "risk": "Low-Medium", "style": "Income / Yield", "n": 50, "color": "#f1c40f",
        "csv": None,
    },
    "Value Composite 1": {
        "short":   "Average percentile rank across P/B, P/E, P/S and EBITDA/EV. A stock that scores well on ALL four is genuinely cheap.",
        "long":    "Instead of betting on one ratio, VC1 ranks every stock simultaneously on four different value metrics and averages the ranks. A stock in the cheapest 10% on all four is a much stronger signal than one cheap on just one. Eliminates stocks that look cheap on one metric for a reason (e.g. high debt inflating EV/EBITDA).",
        "works":   "🟢 **Consistent across cycles** — composite factors are more robust and less prone to factor-specific failure.",
        "avoid":   "🔴 **Extended growth/momentum markets** — like all value strategies, suffers when the market ignores fundamentals.",
        "risk": "Medium", "style": "Composite Value", "n": 50, "color": "#e91e63",
        "csv": None,
    },
    "Value Composite 2": {
        "short":   "VC1 plus Shareholder Yield. O'Shaughnessy's most complete pure-value score — cheap AND returning cash.",
        "long":    "Adds Shareholder Yield as a sixth factor to VC1's four. Companies that are cheap across all five metrics and also paying dividends/buybacks are doubly attractive. Often finds mature, cash-generative businesses trading at a discount.",
        "works":   "🟢 **Defensive and late-cycle markets** — high yield provides cushion; composite value avoids obvious traps.",
        "avoid":   "🔴 **Early-cycle risk-on rallies** — mature cash-return companies lag when investors chase growth.",
        "risk": "Medium", "style": "Composite Value + Yield", "n": 50, "color": "#00bcd4",
        "csv": None,
    },
    "12M Momentum": {
        "short":   "Buy the 50 stocks with the highest 12-month trailing return (skipping the last month). Winners keep winning — for a while.",
        "long":    "One of the most well-documented factors in academic finance. Stocks that have performed well over the past 12 months (but not the last month, to avoid short-term reversal) tend to continue performing well over the next 6–12 months. The mechanism: slow diffusion of information and investor herding.",
        "works":   "🟢 **Trending bull markets** — momentum compounds when market themes persist for 12+ months.",
        "avoid":   "🔴 **Sharp reversals & rotations** — momentum crashes hard when market leadership flips suddenly (e.g. March 2020).",
        "risk": "High", "style": "Momentum", "n": 50, "color": "#f39c12",
        "csv": None,
    },
    "Cornerstone Growth": {
        "short":   "P/S below 1.5 + positive earnings + top-half 1-year relative strength. Growth at a reasonable price.",
        "long":    "Three filters applied in sequence: (1) P/S < 1.5 — not overpriced on revenue; (2) positive net income — actually profitable; (3) 1-year relative strength in the top 50% — the market is noticing. Finds overlooked profitable companies beginning to get attention.",
        "works":   "🟢 **Mid-cycle bull markets** — finds reasonably-priced companies with improving fundamentals and growing market recognition.",
        "avoid":   "🔴 **Deep recessions** (earnings go negative, cutting the universe) **and speculative bubbles** (P/S filter excludes high-multiple names).",
        "risk": "Medium-High", "style": "GARP", "n": 50, "color": "#4caf50",
        "csv": None,
    },
    "Market Leaders": {
        "short":   "Simply buy the 50 largest profitable US companies. The closest thing to a passive mega-cap strategy.",
        "long":    "Filters to profitable companies only (positive net income) and buys the 50 with the largest market capitalisation. Natural tilt to mega-caps — Apple, Microsoft, Nvidia, etc. Low turnover, low friction, easy to execute.",
        "works":   "🟢 **Late bull markets & flight-to-quality** — large caps attract defensive money when investors get nervous.",
        "avoid":   "🔴 **Early recoveries & small-cap rallies** — smaller stocks lead when risk appetite is high.",
        "risk": "Low-Medium", "style": "Large Cap / Quality", "n": 50, "color": "#607d8b",
        "csv": None,
    },
}

STRAT_NAMES = list(STRATEGY_INFO.keys())


# ── Data loaders (cached) ──────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading market data…")
def load_prices_and_funds():
    from data_edgar import load_all as edgar_load
    prices, fund_by_year, cik_to_ticker = edgar_load(2009, 2026)
    return prices, fund_by_year, cik_to_ticker

@st.cache_data(show_spinner=False)
def load_edgar_company_names():
    """Load company names directly from SEC ticker list — always available, no extra fetch needed."""
    import json
    tickers_path = os.path.join(os.path.dirname(__file__), "data", "edgar", "tickers.json")
    if not os.path.exists(tickers_path):
        return {}
    with open(tickers_path) as f:
        rows = json.load(f)
    # rows is a list of {cik, ticker, title}
    return {r["ticker"]: r["title"].title() for r in rows}


@st.cache_data(show_spinner=False)
def load_historical():
    p = os.path.join(RESULTS_DIR, "historical_returns.csv")
    if os.path.exists(p):
        return pd.read_csv(p, index_col="year")
    return pd.DataFrame()


@st.cache_data(show_spinner=False, ttl=3600)
def load_ticker_info():
    path = os.path.join(RESULTS_DIR, "ticker_info.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, index_col="ticker")
    df["sector"]   = df["sector"].replace("Unknown", "—")
    df["industry"] = df["industry"].replace("Unknown", "—")
    return df


@st.cache_data(show_spinner=False)
def load_ytd():
    p = os.path.join(RESULTS_DIR, "ytd_2026_summary.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_ytd_holdings():
    p = os.path.join(RESULTS_DIR, "ytd_2026_holdings.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_annual_csv(name):
    fname = STRATEGY_INFO[name].get("csv")
    if not fname:
        return None
    p = os.path.join(RESULTS_DIR, fname)
    return pd.read_csv(p, index_col=0) if os.path.exists(p) else None


@st.cache_data(show_spinner=False)
def get_spy_ytd():
    import yfinance as yf
    try:
        raw = yf.download("SPY", start="2026-01-02", progress=False, auto_adjust=True)
        c = raw["Close"]
        if isinstance(c, pd.DataFrame): c = c.iloc[:, 0]
        return float(c.iloc[-1] / c.iloc[0] - 1)
    except:
        return np.nan


@st.cache_data(show_spinner=False)
def get_spy_annual(start_year, end_year):
    import yfinance as yf
    try:
        raw = yf.download("SPY", start=f"{start_year-1}-06-01",
                          end=f"{end_year+1}-06-01", auto_adjust=True, progress=False)
        c = raw["Close"]
        if isinstance(c, pd.DataFrame): c = c.iloc[:, 0]
        ret = c.resample("YS").first().pct_change().dropna()
        ret.index = ret.index.year - 1
        return ret.astype(float)
    except:
        return pd.Series(dtype=float)


@st.cache_data(show_spinner="Computing current picks…")
def get_current_picks_cached(strat_name, _prices, _fund_by_year, _cik_to_ticker):
    from ytd_2026 import build_snap, get_picks
    today = _prices.index.max()
    snap  = build_snap(_prices, _fund_by_year, _cik_to_ticker,
                       date=today, fund_year=today.year - 1)
    n     = STRATEGY_INFO[strat_name]["n"]
    picks = get_picks(strat_name, snap, _prices, n)
    return picks, snap, today


# ── Helpers ────────────────────────────────────────────────────────────────────

def fmt(val, pct=True, plus=True, decimals=1):
    if pd.isna(val): return "—"
    if pct:
        return f"{'+' if plus and val>=0 else ''}{val:.{decimals}%}"
    return f"{val:.{decimals}f}"

def color_ret(val):
    if pd.isna(val): return "#888"
    return "#27ae60" if val >= 0 else "#e74c3c"

def ret_bar_chart(years, values, name, color, spy_series=None, height=320):
    fig = go.Figure()
    fig.add_bar(
        x=[str(y) for y in years],
        y=[v*100 for v in values],
        marker_color=[color_ret(v) for v in values],
        text=[fmt(v) for v in values],
        textposition="outside",
        name=name,
        showlegend=True,
    )
    if spy_series is not None:
        spy_al = spy_series.reindex(years)
        fig.add_scatter(
            x=[str(y) for y in years],
            y=spy_al.values * 100,
            mode="lines+markers",
            name="S&P 500",
            line=dict(color="#3498db", dash="dot", width=2),
            marker=dict(size=5),
        )
    fig.update_layout(
        yaxis_title="Return (%)", height=height,
        margin=dict(t=15, b=10, l=5, r=5),
        legend=dict(orientation="h", y=1.05),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(tickangle=-35),
    )
    return fig

def equity_curve_chart(years, values, name, color, height=240):
    pv = np.cumprod([1 + v for v in values])
    fig = go.Figure()
    fig.add_scatter(
        x=[str(y) for y in years], y=pv,
        fill="tozeroy", fillcolor="rgba(46,204,113,0.12)",
        line=dict(color=color, width=2.5), name=name,
        text=[f"${v:.2f}" for v in pv], hovertemplate="%{x}: %{text}<extra></extra>",
    )
    fig.update_layout(
        yaxis_title="$ (started at $1)", height=height,
        margin=dict(t=10, b=10, l=5, r=5),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

def compute_ytd_from_prices(prices, ticker):
    """Compute YTD return from Jan 2, 2026 to latest price."""
    try:
        start = pd.Timestamp("2026-01-02")
        if ticker not in prices.columns:
            return np.nan
        s = prices[ticker].loc[start:].dropna()
        if len(s) < 2:
            return np.nan
        return float(s.iloc[-1] / s.iloc[0] - 1)
    except Exception:
        return np.nan


def enrich_picks(picks, snap, ticker_info, ytd_holdings, strat_name, edgar_names, prices):
    """Build a display DataFrame for current picks with name, sector, YTD."""
    # Pre-built YTD map from saved file
    ytd_map = {}
    if not ytd_holdings.empty:
        rows = ytd_holdings[ytd_holdings["strategy"] == strat_name]
        ytd_map = dict(zip(rows["ticker"], rows["ytd_return"]))

    out = []
    for ticker in picks:
        yf_row   = ticker_info.loc[ticker] if (not ticker_info.empty and ticker in ticker_info.index) else None
        name     = (yf_row.get("name")     if isinstance(yf_row, pd.Series) else None) or edgar_names.get(ticker) or ticker
        sector   = (yf_row.get("sector")   if isinstance(yf_row, pd.Series) else None) or "—"
        industry = (yf_row.get("industry") if isinstance(yf_row, pd.Series) else None) or "—"

        snap_row = snap.loc[ticker] if ticker in snap.index else {}
        mkt_cap  = snap_row.get("market_cap", np.nan) if isinstance(snap_row, pd.Series) else np.nan

        # YTD: use saved value if available, otherwise compute live from prices
        ytd_r = ytd_map.get(ticker, np.nan)
        if pd.isna(ytd_r):
            ytd_r = compute_ytd_from_prices(prices, ticker)

        out.append({
            "Ticker":   ticker,
            "Company":  name,
            "Sector":   sector,
            "Industry": industry,
            "Mkt Cap":  f"${mkt_cap/1e9:.1f}B" if not pd.isna(mkt_cap) else "—",
            "2026 YTD": fmt(ytd_r) if not pd.isna(ytd_r) else "—",
        })
    return pd.DataFrame(out)


# ── Pages ──────────────────────────────────────────────────────────────────────

def page_overview():
    st.title("📈 O'Shaughnessy Strategy Dashboard")
    st.caption("*What Works on Wall Street* (4th ed.) · Data: SEC EDGAR + Yahoo Finance · Free")

    ytd_df  = load_ytd()
    hist_df = load_historical()
    spy_ytd = get_spy_ytd()

    # ── 2026 YTD ──────────────────────────────────────────────────────────────
    st.subheader("2026 Year-to-Date Performance")

    if not ytd_df.empty:
        ytd_s = ytd_df.sort_values("Return", ascending=False).reset_index(drop=True)
        fig = go.Figure()
        fig.add_bar(
            x=ytd_s["Strategy"], y=ytd_s["Return"]*100,
            marker_color=[color_ret(r) for r in ytd_s["Return"]],
            text=[fmt(r) for r in ytd_s["Return"]], textposition="outside",
        )
        fig.add_hline(y=spy_ytd*100, line_dash="dash", line_color="#3498db",
                      annotation_text=f"S&P 500 {fmt(spy_ytd)}")
        fig.update_layout(height=360, margin=dict(t=15,b=5),
                          yaxis_title="YTD Return (%)", xaxis_tickangle=-30,
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        cols = ["Strategy","N","Return","Value ($10k)","vs SPY","Winners","Losers","Best","Worst"]
        disp = ytd_s[[c for c in cols if c in ytd_s.columns]].copy()
        for col in ["Return","vs SPY"]:
            if col in disp: disp[col] = disp[col].map(fmt)
        if "Value ($10k)" in disp:
            disp["Value ($10k)"] = disp["Value ($10k)"].map(lambda x: f"${x:,.0f}" if not pd.isna(x) else "—")
        st.dataframe(disp, use_container_width=True, hide_index=True)
    else:
        st.warning("Run `python3 ytd_2026.py --summary` to generate 2026 YTD data.")

    st.divider()

    # ── 15-year historical ─────────────────────────────────────────────────────
    st.subheader("15-Year Historical Backtests (2011–2025)")

    if hist_df.empty:
        st.warning("Run `python3 precompute.py` to generate historical data.")
        return

    ret_cols = [c for c in hist_df.columns if "__pv" not in c]
    hist_rets = hist_df[ret_cols].copy()

    # Summary stats table
    spy_ann = get_spy_annual(hist_rets.index.min(), hist_rets.index.max())
    summary_rows = []
    for strat in ret_cols:
        ar = hist_rets[strat].dropna()
        pv = (1 + ar).cumprod()
        n  = len(ar)
        if n == 0: continue
        cagr   = pv.iloc[-1] ** (1/n) - 1
        sharpe = ar.mean() / ar.std() if ar.std() > 0 else np.nan
        maxdd  = (pv / pv.cummax() - 1).min()
        spy_al = spy_ann.reindex(ar.index)
        spy_cagr = (1 + spy_al.fillna(0)).prod() ** (1/n) - 1 if n else np.nan
        summary_rows.append({
            "Strategy":   strat,
            "Years":      n,
            "CAGR":       fmt(cagr),
            "vs S&P CAGR":fmt(cagr - spy_cagr),
            "Sharpe":     f"{sharpe:.2f}" if not pd.isna(sharpe) else "—",
            "Max DD":     fmt(maxdd),
            "Win Rate":   fmt((ar>0).mean(), decimals=0),
            "$1 grew to": f"${pv.iloc[-1]:.2f}",
        })
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # All-strategy equity curves
    st.subheader("Equity Curves — All Strategies")
    fig2 = go.Figure()
    colors = [STRATEGY_INFO.get(s, {}).get("color", "#888") for s in ret_cols]
    for strat, col in zip(ret_cols, colors):
        ar = hist_rets[strat].dropna()
        if ar.empty: continue
        pv = (1 + ar).cumprod()
        fig2.add_scatter(
            x=[str(y) for y in pv.index], y=pv.values,
            name=strat, line=dict(color=col, width=2), mode="lines",
        )
    # SPY
    spy_pv = (1 + spy_ann.reindex(hist_rets.index).fillna(0)).cumprod()
    fig2.add_scatter(
        x=[str(y) for y in spy_pv.index], y=spy_pv.values,
        name="S&P 500", line=dict(color="#3498db", dash="dot", width=2),
    )
    fig2.update_layout(
        height=420, yaxis_title="$ (started at $1)",
        margin=dict(t=15,b=10), legend=dict(orientation="h", y=-0.3, x=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig2, use_container_width=True)


def page_strategy(name, prices, fund_by_year, cik_to_ticker):
    info      = STRATEGY_INFO[name]
    color     = info["color"]
    hist_df   = load_historical()
    ticker_info = load_ticker_info()
    ytd_h     = load_ytd_holdings()
    spy_ann   = get_spy_annual(2011, 2025)

    # ── Header ────────────────────────────────────────────────────────────────
    st.title(f"📈 {name}")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"**{info['short']}**")
        st.markdown(info["long"])
    with c2:
        st.info(info["works"])
        st.error(info["avoid"])
        st.caption(f"**Style:** {info['style']}  ·  **Risk:** {info['risk']}  ·  **Stocks held:** {info['n']}  ·  **Rebalance:** Annual (January)")

    st.divider()

    # ── Historical returns ────────────────────────────────────────────────────
    st.subheader("Historical Annual Returns (2011–2025)")

    # Try saved CSV first, fall back to precomputed hist_df
    annual_df = load_annual_csv(name)
    ret_col   = None
    years_arr = None
    rets_arr  = None

    if annual_df is not None:
        ret_col = next((c for c in annual_df.columns if "return" in c.lower()
                        and "best" not in c.lower() and "worst" not in c.lower()
                        and "annual" not in c.lower()), None)
        if ret_col:
            ar = annual_df[ret_col].dropna()
            years_arr = ar.index.astype(int).tolist()
            rets_arr  = ar.values.tolist()

    elif not hist_df.empty and name in hist_df.columns:
        ar = hist_df[name].dropna()
        years_arr = ar.index.astype(int).tolist()
        rets_arr  = ar.values.tolist()

    if years_arr:
        spy_al = spy_ann.reindex(years_arr)
        st.plotly_chart(
            ret_bar_chart(years_arr, rets_arr, name, color, spy_al),
            use_container_width=True,
        )

        # Key stats
        ar_s = pd.Series(rets_arr, index=years_arr)
        pv_s = (1 + ar_s).cumprod()
        n    = len(ar_s)
        cagr   = pv_s.iloc[-1] ** (1/n) - 1 if n else np.nan
        sharpe = ar_s.mean() / ar_s.std() if ar_s.std() > 0 else np.nan
        maxdd  = (pv_s / pv_s.cummax() - 1).min()
        spy_cagr = float((1 + spy_al.fillna(0)).prod() ** (1/n) - 1) if n else np.nan

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("CAGR",         fmt(cagr))
        m2.metric("vs S&P CAGR",  fmt(cagr - spy_cagr))
        m3.metric("Sharpe",       f"{sharpe:.2f}" if not pd.isna(sharpe) else "—")
        m4.metric("Max Drawdown", fmt(maxdd))
        m5.metric("Win Rate",     fmt((ar_s > 0).mean(), decimals=0))
        m6.metric("$1 grew to",   f"${pv_s.iloc[-1]:.2f}")

        st.subheader("Equity Curve")
        st.plotly_chart(
            equity_curve_chart(years_arr, rets_arr, name, color),
            use_container_width=True,
        )

        # Year-by-year table
        with st.expander("Year-by-year detail"):
            tbl_rows = []
            cum = 1.0
            for yr, r in zip(years_arr, rets_arr):
                cum *= (1 + r)
                spy_r = float(spy_al.get(yr, np.nan)) if yr in spy_al.index else np.nan
                tbl_rows.append({
                    "Year": yr,
                    "Return": fmt(r),
                    "Cumulative $": f"${cum:.2f}",
                    "vs S&P 500": fmt(r - spy_r) if not pd.isna(spy_r) else "—",
                    "S&P 500": fmt(spy_r) if not pd.isna(spy_r) else "—",
                })
            st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Run `python3 precompute.py` to generate historical data for this strategy.")

    st.divider()

    # ── Current portfolio ─────────────────────────────────────────────────────
    st.subheader(f"📋 Current Portfolio — What to Buy Right Now")
    st.caption(f"Stocks this strategy would hold if you started today, based on the latest available fundamentals.")

    edgar_names = load_edgar_company_names()
    with st.spinner("Computing picks…"):
        try:
            picks, snap, today = get_current_picks_cached(
                name, prices, fund_by_year, cik_to_ticker
            )
            tbl = enrich_picks(picks, snap, ticker_info, ytd_h, name, edgar_names, prices)

            st.success(f"**{len(picks)} stocks** as of {today.date()}")

            # Sector breakdown
            if "Sector" in tbl.columns and not tbl["Sector"].eq("—").all():
                sec_counts = tbl["Sector"].value_counts()
                fig_sec = go.Figure(go.Pie(
                    labels=sec_counts.index, values=sec_counts.values,
                    hole=0.4, textinfo="label+percent",
                ))
                fig_sec.update_layout(
                    height=260, margin=dict(t=10,b=10,l=10,r=10),
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                cc1, cc2 = st.columns([2, 1])
                with cc1:
                    st.dataframe(tbl, use_container_width=True, hide_index=True)
                with cc2:
                    st.caption("Sector breakdown")
                    st.plotly_chart(fig_sec, use_container_width=True)
            else:
                st.dataframe(tbl, use_container_width=True, hide_index=True)

            # Trade instructions
            st.subheader("Trade Instructions")
            invest = st.number_input(
                "How much are you investing? ($)",
                min_value=500, value=10000, step=500, key=f"invest_{name}"
            )
            per_stock = invest / len(picks)
            st.write(f"Buy **equal dollar amounts** — **${per_stock:,.0f} per stock**")
            st.code(", ".join(picks), language=None)
            st.caption("Copy these tickers into Robinhood → search each → buy $"
                       f"{per_stock:,.0f} of each.")

        except Exception as e:
            st.error(f"Could not compute picks: {e}")


# ── Sidebar + routing ──────────────────────────────────────────────────────────

def main():
    with st.sidebar:
        st.markdown("## 📈 WWOWS Dashboard")
        st.caption("O'Shaughnessy · *What Works on Wall Street*")
        st.divider()
        page = st.radio(
            "Navigate",
            ["📊 All Strategies Overview"] + STRAT_NAMES,
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("🔄 Refresh Cache"):
            st.cache_data.clear()
            st.rerun()
        st.caption(
            "**Data:** SEC EDGAR XBRL + Yahoo Finance *(free)*  \n"
            "**Universe:** US stocks ≥ $200M market cap  \n"
            "**Rebalance:** Annual, January"
        )

    if page == "📊 All Strategies Overview":
        page_overview()
    else:
        with st.spinner("Loading market data…"):
            prices, fund_by_year, cik_to_ticker = load_prices_and_funds()
        page_strategy(page, prices, fund_by_year, cik_to_ticker)


if __name__ == "__main__":
    main()
