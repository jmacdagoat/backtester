"""
Free data layer: SEC EDGAR XBRL (fundamentals) + yfinance (prices).

Sources:
  Fundamentals : SEC EDGAR XBRL frames API — official, free, no key needed
                 https://data.sec.gov/api/xbrl/frames/
  Prices        : yfinance — free Yahoo Finance wrapper

Coverage:
  Fundamentals back to ~2009 (when XBRL was mandated for US public companies)
  Prices back to early 1990s for most tickers

Survivorship bias note:
  Both sources only carry CURRENTLY listed tickers, so returns will be
  slightly overstated vs. a full-universe backtest. This affects all free sources.

Cache layout (data/edgar/):
  tickers.json                — SEC CIK↔ticker mapping
  frames/<year>_<metric>.parquet  — cross-sectional fundamental data per year
  prices.parquet              — all daily close prices (Date × Ticker)
"""

import os, json, time, warnings
import urllib.request
import pandas as pd
import numpy as np
import yfinance as yf

warnings.filterwarnings("ignore")

CACHE_DIR     = os.path.join(os.path.dirname(__file__), "data", "edgar")
FRAMES_DIR    = os.path.join(CACHE_DIR, "frames")
PRICES_PATH   = os.path.join(CACHE_DIR, "prices.parquet")
TICKERS_PATH  = os.path.join(CACHE_DIR, "tickers.json")
SEC_UA        = "backtester contact@example.com"   # SEC requires User-Agent

# XBRL concepts.
# "period"  = income/CF items  → use CY{year}       URL (full year)
# "instant" = balance sheet    → use CY{year}Q4I    URL (end-of-year snapshot)
# "unit"    = USD for $ values, "shares" for share counts
XBRL_METRICS = {
    # Income statement — annual period, USD
    "op_income":  {"tags": ["OperatingIncomeLoss"],                                    "type": "period",  "unit": "USD"},
    "da":         {"tags": ["DepreciationDepletionAndAmortization",
                            "DepreciationAndAmortization"],                             "type": "period",  "unit": "USD"},
    "net_income": {"tags": ["NetIncomeLoss"],                                          "type": "period",  "unit": "USD"},
    "revenue":    {"tags": ["Revenues",
                            "RevenueFromContractWithCustomerExcludingAssessedTax",
                            "SalesRevenueNet"],                                         "type": "period",  "unit": "USD"},
    # Balance sheet — Q4 instantaneous snapshot, USD
    "lt_debt":    {"tags": ["LongTermDebt", "LongTermDebtNoncurrent"],                 "type": "instant", "unit": "USD"},
    "st_debt":    {"tags": ["ShortTermBorrowings", "NotesPayableCurrent",
                            "DebtCurrent"],                                             "type": "instant", "unit": "USD"},
    "cash":       {"tags": ["CashAndCashEquivalentsAtCarryingValue",
                            "CashCashEquivalentsAndShortTermInvestments"],             "type": "instant", "unit": "USD"},
    "equity":     {"tags": ["StockholdersEquity",
                            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
                                                                                       "type": "instant", "unit": "USD"},
    # Shares outstanding — Q4 instantaneous, shares unit
    "shares":     {"tags": ["CommonStockSharesOutstanding",
                            "CommonStockSharesIssued"],                                "type": "instant", "unit": "shares"},
    # Cash flow statement — for P/CF and Shareholder Yield
    "operating_cf":   {"tags": ["NetCashProvidedByUsedInOperatingActivities"],         "type": "period",  "unit": "USD"},
    "dividends_paid": {"tags": ["PaymentsOfDividends",
                                "PaymentsOfDividendsCommonStock"],                     "type": "period",  "unit": "USD"},
    "buybacks":       {"tags": ["PaymentsForRepurchaseOfCommonStock",
                                "PaymentsForRepurchaseOfEquity"],                      "type": "period",  "unit": "USD"},
}


# ── Utilities ──────────────────────────────────────────────────────────────────

def _sec_get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": SEC_UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def _ensure_dirs():
    os.makedirs(FRAMES_DIR, exist_ok=True)


# ── Ticker ↔ CIK mapping ───────────────────────────────────────────────────────

def load_ticker_map(refresh: bool = False) -> pd.DataFrame:
    """
    Returns DataFrame with columns [cik, ticker, title].
    CIK is the SEC identifier; we need it to cross-reference EDGAR data.
    """
    if not os.path.exists(TICKERS_PATH) or refresh:
        print("  Downloading SEC ticker list…")
        _ensure_dirs()
        data = _sec_get("https://www.sec.gov/files/company_tickers.json")
        rows = [{"cik": v["cik_str"], "ticker": v["ticker"], "title": v["title"]}
                for v in data.values()]
        df = pd.DataFrame(rows)
        df.to_json(TICKERS_PATH, orient="records")
    else:
        df = pd.read_json(TICKERS_PATH)
    return df


# ── XBRL frame downloader ──────────────────────────────────────────────────────

def _fetch_frame(tag: str, year: int, frame_type: str = "period", unit: str = "USD"):
    """
    Fetch one XBRL concept for one year.
    frame_type="period"  → CY{year}     (income statement / full-year flows)
    frame_type="instant" → CY{year}Q4I  (balance sheet / end-of-year stock)
    """
    period = f"CY{year}" if frame_type == "period" else f"CY{year}Q4I"
    url = f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/{unit}/{period}.json"
    try:
        data = _sec_get(url)
        rows = data.get("data", [])
        if not rows:
            return None
        df = pd.DataFrame(rows)
        # Columns vary: always has cik and val; may have end or filed
        if "val" not in df.columns or "cik" not in df.columns:
            return None
        df = df[["cik", "val"]].copy()
        df.columns = ["cik", "value"]
        # One entry per CIK (keep last if duplicates)
        df = df.groupby("cik").last().reset_index()
        return df
    except Exception:
        return None


def _download_year_fundamentals(year: int, quiet: bool = False) -> pd.DataFrame:
    """
    Download all XBRL metrics for one year. Returns DataFrame indexed by CIK.
    Uses cache if already downloaded.
    """
    cache_path = os.path.join(FRAMES_DIR, f"{year}.parquet")
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    if not quiet:
        print(f"  Downloading EDGAR fundamentals for {year}…", end=" ", flush=True)

    cik_data = {}

    for metric, cfg in XBRL_METRICS.items():
        tags       = cfg["tags"]
        frame_type = cfg["type"]
        unit       = cfg["unit"]
        merged     = None

        for tag in tags:
            df = _fetch_frame(tag, year, frame_type, unit)
            time.sleep(0.12)   # SEC rate limit: 10 req/sec max
            if df is not None:
                if merged is None:
                    merged = df.rename(columns={"value": metric})
                else:
                    alt = df.rename(columns={"value": f"_alt"})
                    merged = merged.merge(alt, on="cik", how="outer")
                    merged[metric] = merged[metric].fillna(merged.pop("_alt"))

        if merged is not None:
            cik_data[metric] = merged.set_index("cik")[metric]

    result = pd.DataFrame(cik_data)
    result.index.name = "cik"

    if not result.empty:
        result.to_parquet(cache_path)
        if not quiet:
            print(f"{len(result)} companies, {result.notna().sum().to_dict()}")
    else:
        if not quiet:
            print("no data")

    return result


# ── Price downloader ───────────────────────────────────────────────────────────

def download_prices(tickers, start: str = "2008-01-01") -> pd.DataFrame:
    """
    Batch download daily close prices for all tickers via yfinance.
    Returns wide DataFrame: index=Date, columns=Ticker.
    Saves to parquet cache.
    """
    if os.path.exists(PRICES_PATH):
        print("  Loading cached prices…")
        prices = pd.read_parquet(PRICES_PATH)
        # Check for missing tickers and download them
        missing = [t for t in tickers if t not in prices.columns]
        if missing:
            print(f"  Fetching {len(missing)} new tickers…")
            new = _batch_download(missing, start)
            prices = pd.concat([prices, new], axis=1)
            prices.to_parquet(PRICES_PATH)
        return prices

    print(f"  Downloading prices for {len(tickers)} tickers (this takes a few minutes)…")
    prices = _batch_download(tickers, start)
    prices.to_parquet(PRICES_PATH)
    return prices


def _batch_download(tickers, start: str, batch_size: int = 200) -> pd.DataFrame:
    frames = []
    total = len(tickers)
    for i in range(0, total, batch_size):
        batch = tickers[i: i + batch_size]
        pct   = min(i + batch_size, total)
        print(f"    {pct}/{total}", end="\r", flush=True)
        try:
            raw = yf.download(
                batch, start=start, auto_adjust=True,
                progress=False, threads=True
            )
            if "Close" in raw.columns:
                close = raw["Close"]
            elif isinstance(raw.columns, pd.MultiIndex):
                close = raw.xs("Close", axis=1, level=0)
            else:
                close = raw
            frames.append(close)
        except Exception as e:
            print(f"\n    batch {i//batch_size} failed: {e}")
        time.sleep(0.5)

    print()
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()


# ── Universe snapshot ──────────────────────────────────────────────────────────

def build_snapshot(
    date: pd.Timestamp,
    prices: pd.DataFrame,
    fundamentals_by_year: dict[int, pd.DataFrame],
    cik_to_ticker: dict[int, str],
    min_market_cap: float = 200_000_000,
) -> pd.DataFrame:
    """
    Point-in-time snapshot at `date`.

    Uses fundamental data from year = date.year - 1 (i.e., data published
    BEFORE this rebalance date — conservative 12-month lag avoids look-ahead).
    """
    fund_year = date.year - 1

    if fund_year not in fundamentals_by_year:
        return pd.DataFrame()

    fund = fundamentals_by_year[fund_year].copy()

    # Map CIK → ticker
    fund.index = fund.index.map(cik_to_ticker)
    fund = fund[fund.index.notna()].copy()
    fund.index.name = "ticker"

    # Latest price on or before `date`
    p = prices.loc[:date]
    if p.empty:
        return pd.DataFrame()
    latest_price = p.iloc[-1]

    # Shares outstanding: use fundamental data or derive from market cap
    # yfinance doesn't give shares in the bulk download, so we get them per-ticker
    # As an approximation use shares from EDGAR fundamentals
    shares = fund["shares"] if "shares" in fund.columns else None

    snap = fund.copy()
    snap["price"] = latest_price.reindex(snap.index)
    snap["shares"] = shares if shares is not None else np.nan
    snap["market_cap"] = snap["price"] * snap["shares"]

    # Filter
    snap = snap.dropna(subset=["price"])
    snap = snap[snap["market_cap"] > min_market_cap]

    return snap


# ── Master load function ───────────────────────────────────────────────────────

def load_all(start_year=2009, end_year=2025):
    """
    Download and cache all EDGAR fundamentals + yfinance prices.
    Returns (prices DataFrame, {year: fundamentals DataFrame}, cik_to_ticker dict).
    """
    _ensure_dirs()

    # 1. Ticker ↔ CIK map
    ticker_map = load_ticker_map()
    cik_to_ticker = dict(zip(ticker_map["cik"], ticker_map["ticker"]))
    all_tickers = ticker_map["ticker"].tolist()
    print(f"  {len(all_tickers)} US tickers from SEC")

    # 2. Fundamentals by year
    fund_by_year = {}
    print(f"  Downloading EDGAR fundamentals {start_year}–{end_year}…")
    for year in range(start_year, end_year + 1):
        df = _download_year_fundamentals(year)
        if not df.empty:
            fund_by_year[year] = df

    # 3. Prices
    prices = download_prices(all_tickers, start=f"{start_year - 1}-01-01")

    print(f"\n  Data ready: {len(fund_by_year)} years of fundamentals, "
          f"{len(prices.columns)} tickers with prices")

    return prices, fund_by_year, cik_to_ticker


if __name__ == "__main__":
    print("Downloading all data (first run takes ~10 minutes)…\n")
    prices, fund_by_year, cik_to_ticker = load_all()
    print("\nDone. Re-run strategy files to use this data.")
