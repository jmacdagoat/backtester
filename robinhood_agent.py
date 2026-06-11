#!/Users/johnmacke/ai_trader/backtester/venv/bin/python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   TRENDING VALUE — ROBINHOOD MONTHLY REBALANCE AGENT                        ║
║                                                                              ║
║  What it does each run:                                                      ║
║    1. Logs into Robinhood                                                    ║
║    2. Gets your current positions                                            ║
║    3. Runs Trending Value strategy (VC2 + 6M momentum, top 25)              ║
║    4. Figures out what to SELL (no longer in top 25)                         ║
║    5. Figures out what to BUY (new entrants, equal-weighted from cash)       ║
║    6. Shows you the full trade plan and asks for confirmation                ║
║    7. Executes trades only after you type "yes"                              ║
║                                                                              ║
║  ⚠️  SAFETY:                                                                  ║
║    • DRY RUN by default — pass --execute to actually trade                   ║
║    • Always shows trade plan and asks confirmation before executing          ║
║    • Sells before buys to free up cash                                       ║
║    • Uses market orders (can change to --limit for limit orders)             ║
║                                                                              ║
║  ⚠️  RISK WARNING:                                                            ║
║    • robin_stocks uses an unofficial Robinhood API                           ║
║    • Robinhood may restrict accounts that use automated trading              ║
║    • This agent trades real money — review every trade plan carefully        ║
║                                                                              ║
║  Usage:                                                                      ║
║    python3 robinhood_agent.py              # dry run — shows trades only     ║
║    python3 robinhood_agent.py --execute    # actually trade (asks confirm)   ║
║    python3 robinhood_agent.py --status     # show current positions only     ║
╚══════════════════════════════════════════════════════════════════════════════╝

Credentials: set these environment variables (never hardcode them):
    export RH_USERNAME=your@email.com
    export RH_PASSWORD=yourpassword

Or create a .env file in this directory:
    RH_USERNAME=your@email.com
    RH_PASSWORD=yourpassword
"""

import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

import robin_stocks.robinhood as rh
from data_edgar import load_all
from strategy_trending_value import (
    build_snapshot, compute_vc2, compute_momentum_6m,
    MIN_MARKET_CAP, MIN_POOL_MULTIPLE
)

RUN_RECORD_PATH = os.path.join(os.path.dirname(__file__), "results", "last_rebalance.txt")


def is_market_day():
    """Return True if today is a weekday (Mon–Fri). Does not check holidays."""
    return pd.Timestamp.today().dayofweek < 5   # 0=Mon … 4=Fri


def already_ran_this_month():
    """Return True if we already rebalanced this calendar month."""
    if not os.path.exists(RUN_RECORD_PATH):
        return False
    with open(RUN_RECORD_PATH) as f:
        last = f.read().strip()
    if not last:
        return False
    last_dt = pd.Timestamp(last)
    now     = pd.Timestamp.today()
    return last_dt.year == now.year and last_dt.month == now.month


def record_run():
    os.makedirs(os.path.dirname(RUN_RECORD_PATH), exist_ok=True)
    with open(RUN_RECORD_PATH, "w") as f:
        f.write(str(pd.Timestamp.today().date()))

LOG_PATH = os.path.join(os.path.dirname(__file__), "results", "rebalance_log.csv")


# ── Robinhood login ────────────────────────────────────────────────────────────

def login():
    username = os.environ.get("RH_USERNAME")
    password = os.environ.get("RH_PASSWORD")

    if not username or not password:
        print("\n⚠  Robinhood credentials not set.")
        print("   Create a .env file in the backtester folder with:")
        print("     RH_USERNAME=your@email.com")
        print("     RH_PASSWORD=yourpassword")
        print("   Then re-run.\n")
        sys.exit(1)

    print("  Logging into Robinhood…")
    rh.login(username, password)
    print("  ✓ Logged in\n")


# ── Portfolio state ────────────────────────────────────────────────────────────

def get_positions():
    """Returns dict of {ticker: {'shares': float, 'avg_cost': float, 'value': float}}"""
    holdings = rh.account.build_holdings()
    result = {}
    for ticker, data in holdings.items():
        result[ticker] = {
            "shares":   float(data.get("quantity", 0)),
            "avg_cost": float(data.get("average_buy_price", 0)),
            "value":    float(data.get("equity", 0)),
        }
    return result


def get_cash():
    profile = rh.profiles.load_account_profile()
    return float(profile.get("portfolio_cash", 0) or 0)


def get_portfolio_value():
    profile = rh.profiles.load_portfolio_profile()
    return float(profile.get("equity", 0) or 0)


# ── Strategy: compute this month's top 25 ─────────────────────────────────────

def get_target_tickers(prices, fund_by_year, cik_to_ticker, n=25):
    today = prices.index.max()
    snap  = build_snapshot(today, prices, fund_by_year, cik_to_ticker)

    if len(snap) < 1000:
        print(f"  ⚠  Universe only {len(snap)} stocks — data may be stale")

    vc2, _ = compute_vc2(snap)
    for pct in [0.10, 0.15, 0.20, 0.25]:
        cut  = vc2.quantile(pct)
        pool = vc2[vc2 <= cut].index.tolist()
        if len(pool) >= MIN_POOL_MULTIPLE * n:
            break

    mom    = compute_momentum_6m(prices, today, pool)
    target = mom.dropna().nlargest(n).index.tolist()

    print(f"  Strategy: {len(pool)} stocks in value pool → top {n} by momentum")
    return target, pool, vc2, mom


# ── Trade plan ─────────────────────────────────────────────────────────────────

def build_trade_plan(current_positions, target_tickers, cash, portfolio_value):
    """
    Sell rule  : sell anything currently held that is NOT in target_tickers
    Buy rule   : buy new entrants using available cash (+ sell proceeds)
                 equal-weighted across all new positions
    No rebalance of existing winners.
    """
    current_tickers = set(current_positions.keys())
    target_set      = set(target_tickers)

    to_sell = [t for t in current_tickers if t not in target_set]
    already_held = [t for t in target_set if t in current_tickers]
    to_buy = [t for t in target_tickers if t not in current_tickers]

    # Estimate sell proceeds
    sell_proceeds = sum(current_positions[t]["value"] for t in to_sell)
    deployable_cash = cash + sell_proceeds

    # Equal-weight new buys
    n_buys = len(to_buy)
    per_position = deployable_cash / n_buys if n_buys > 0 else 0

    return {
        "to_sell":      to_sell,
        "to_buy":       to_buy,
        "already_held": already_held,
        "sell_proceeds": sell_proceeds,
        "deployable_cash": deployable_cash,
        "per_position": per_position,
        "n_buys": n_buys,
    }


def print_trade_plan(plan, current_positions, target_tickers, vc2, mom, dry_run):
    mode = "DRY RUN" if dry_run else "LIVE TRADE"
    print(f"\n{'═'*65}")
    print(f"  TRADE PLAN  [{mode}]")
    print(f"{'═'*65}")

    print(f"\n  KEEP ({len(plan['already_held'])} positions — no action):")
    for t in sorted(plan["already_held"]):
        print(f"    {t}")

    print(f"\n  SELL ({len(plan['to_sell'])} positions — no longer in top 25):")
    for t in sorted(plan["to_sell"]):
        pos = current_positions[t]
        print(f"    {t:<8}  {pos['shares']:.4f} shares  ~${pos['value']:,.0f}")

    print(f"\n  BUY ({plan['n_buys']} new positions — equal weight):")
    print(f"    Cash available: ${plan['deployable_cash']:,.0f}")
    print(f"    Per position  : ${plan['per_position']:,.0f}")
    for t in plan["to_buy"]:
        vc2_v = vc2.get(t, np.nan)
        mom_v = mom.get(t, np.nan)
        print(f"    {t:<8}  ${plan['per_position']:>8,.0f}  "
              f"VC2={vc2_v:.2f}  6M-mom={mom_v:+.1%}")

    print(f"\n{'═'*65}")


# ── Execute trades ─────────────────────────────────────────────────────────────

def execute_trades(plan, current_positions, order_type="market"):
    print("\n  Executing SELLS…")
    for ticker in plan["to_sell"]:
        shares = current_positions[ticker]["shares"]
        print(f"    SELL {shares:.4f} × {ticker}…", end=" ", flush=True)
        try:
            if order_type == "market":
                result = rh.orders.order_sell_market(ticker, shares)
            else:
                price = float(rh.stocks.get_latest_price(ticker)[0])
                limit = round(price * 0.99, 2)   # 1% below market
                result = rh.orders.order_sell_limit(ticker, shares, limit)
            print(f"✓  (id: {result.get('id','?')[:8]})")
        except Exception as e:
            print(f"✗  ERROR: {e}")
        time.sleep(0.5)

    # Wait for sell orders to process before buying
    if plan["to_sell"]:
        print("  Waiting 10s for sell orders to settle…")
        time.sleep(10)

    print("\n  Executing BUYS…")
    for ticker in plan["to_buy"]:
        dollars = plan["per_position"]
        print(f"    BUY ${dollars:,.0f} of {ticker}…", end=" ", flush=True)
        try:
            result = rh.orders.order_buy_fractional_by_price(ticker, dollars)
            print(f"✓  (id: {result.get('id','?')[:8]})")
        except Exception as e:
            print(f"✗  ERROR: {e}")
        time.sleep(0.5)


# ── Logging ───────────────────────────────────────────────────────────────────

def log_rebalance(plan, portfolio_value, dry_run):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    rows = []
    today = pd.Timestamp.today().date()
    for t in plan["to_sell"]:
        rows.append({"date": today, "action": "SELL", "ticker": t,
                     "amount": None, "dry_run": dry_run,
                     "portfolio_value": portfolio_value})
    for t in plan["to_buy"]:
        rows.append({"date": today, "action": "BUY", "ticker": t,
                     "amount": plan["per_position"], "dry_run": dry_run,
                     "portfolio_value": portfolio_value})

    df = pd.DataFrame(rows)
    if os.path.exists(LOG_PATH):
        df = pd.concat([pd.read_csv(LOG_PATH), df])
    df.to_csv(LOG_PATH, index=False)
    print(f"\n  Trade log → {LOG_PATH}")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Trending Value Robinhood Agent")
    p.add_argument("--execute", action="store_true",
                   help="Actually execute trades (default: dry run)")
    p.add_argument("--status",  action="store_true",
                   help="Show current Robinhood positions and exit")
    p.add_argument("--n",       type=int, default=25,
                   help="Portfolio size (default 25)")
    p.add_argument("--limit",   action="store_true",
                   help="Use limit orders instead of market orders")
    return p.parse_args()


def main():
    args = parse_args()
    dry_run = not args.execute

    # Guard: skip if not a market day or already ran this month
    if not args.status and not args.execute is False:
        if not is_market_day():
            print(f"  Today ({pd.Timestamp.today().date()}) is not a trading day — skipping.")
            return
        if already_ran_this_month() and not args.execute:
            print(f"  Already rebalanced this month — skipping. (Delete {RUN_RECORD_PATH} to force.)")
            return

    print("╔══════════════════════════════════════════════════════╗")
    print("║   TRENDING VALUE — ROBINHOOD REBALANCE AGENT         ║")
    if dry_run:
        print("║   MODE: DRY RUN (pass --execute to trade for real)   ║")
    else:
        print("║   MODE: ⚠  LIVE TRADING — REAL MONEY                 ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    login()

    # ── Status only ──────────────────────────────────────────────────────────
    if args.status:
        positions = get_positions()
        cash      = get_cash()
        pv        = get_portfolio_value()
        print(f"  Portfolio value : ${pv:,.2f}")
        print(f"  Cash            : ${cash:,.2f}")
        print(f"  Positions ({len(positions)}):")
        for t, p in sorted(positions.items()):
            print(f"    {t:<8}  {p['shares']:.4f} shares  ${p['value']:>8,.2f}")
        return

    # ── Load strategy data ───────────────────────────────────────────────────
    print("  Loading market data…")
    prices, fund_by_year, cik_to_ticker = load_all(2009, 2026)

    # ── Get current state ────────────────────────────────────────────────────
    current_positions = get_positions()
    cash              = get_cash()
    portfolio_value   = get_portfolio_value()

    print(f"  Portfolio value : ${portfolio_value:,.2f}")
    print(f"  Cash            : ${cash:,.2f}")
    print(f"  Current positions: {list(current_positions.keys())}\n")

    # ── Compute target ───────────────────────────────────────────────────────
    target_tickers, pool, vc2, mom = get_target_tickers(
        prices, fund_by_year, cik_to_ticker, args.n
    )

    # ── Build trade plan ─────────────────────────────────────────────────────
    plan = build_trade_plan(current_positions, target_tickers, cash, portfolio_value)
    print_trade_plan(plan, current_positions, target_tickers, vc2, mom, dry_run)

    if plan["n_buys"] == 0 and len(plan["to_sell"]) == 0:
        print("  ✓ Portfolio already matches strategy — no trades needed.")
        return

    # ── Log the plan ─────────────────────────────────────────────────────────
    log_rebalance(plan, portfolio_value, dry_run)

    # ── Execute ──────────────────────────────────────────────────────────────
    if dry_run:
        print("\n  This was a DRY RUN. To execute these trades, run:")
        print("  python3 robinhood_agent.py --execute\n")
        return

    # Require explicit typed confirmation
    print("\n  ⚠  You are about to execute REAL trades with REAL money.")
    print(f"  Selling {len(plan['to_sell'])} positions, buying {plan['n_buys']} positions.")
    confirm = input("  Type 'yes' to confirm, anything else to cancel: ").strip().lower()
    if confirm != "yes":
        print("  Cancelled.")
        return

    order_type = "limit" if args.limit else "market"
    execute_trades(plan, current_positions, order_type)
    record_run()
    print("\n  ✓ Rebalance complete.")


if __name__ == "__main__":
    main()
