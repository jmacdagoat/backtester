#!/Users/johnmacke/ai_trader/backtester/venv/bin/python3
"""
Strategies Compared — master tracker.

Run after any strategy backtest to append its results here:
    python3 strategies_compared.py --add <name> --csv results/<file>.csv

Or just view the current comparison:
    python3 strategies_compared.py
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import warnings; warnings.filterwarnings("ignore")

COMPARED_PATH = os.path.join(os.path.dirname(__file__), "results", "strategies_compared.csv")
RESULTS_DIR   = os.path.join(os.path.dirname(__file__), "results")


def load_compared() -> pd.DataFrame:
    if os.path.exists(COMPARED_PATH):
        return pd.read_csv(COMPARED_PATH, index_col="strategy")
    return pd.DataFrame()


def save_compared(df: pd.DataFrame):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(COMPARED_PATH, index_label="strategy")


def add_strategy(name: str, annual_csv: str):
    """Read an annual returns CSV and compute summary stats, then append."""
    df = pd.read_csv(annual_csv, index_col=0)

    # Normalise column names (different strategy files may vary slightly)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    ret_col = next((c for c in df.columns if "return" in c and "annual" not in c
                    and "best" not in c and "worst" not in c), None)
    if ret_col is None:
        ret_col = df.columns[0]

    ar = df[ret_col].dropna()
    pv_col = next((c for c in df.columns if "portfolio_value" in c or "cumul" in c), None)
    pv = df[pv_col].dropna() if pv_col else (1 + ar).cumprod()

    n_yr   = len(ar)
    cagr   = pv.iloc[-1] ** (1 / n_yr) - 1 if n_yr > 0 else np.nan
    sharpe = ar.mean() / ar.std() if ar.std() > 0 else np.nan
    maxdd  = (pv / pv.cummax() - 1).min()
    win    = (ar > 0).mean()

    row = {
        "years":        n_yr,
        "start_year":   int(df.index[0]),
        "end_year":     int(df.index[-1]),
        "cagr":         round(cagr, 4),
        "avg_annual":   round(ar.mean(), 4),
        "volatility":   round(ar.std(), 4),
        "sharpe":       round(sharpe, 4),
        "max_drawdown": round(maxdd, 4),
        "win_rate":     round(win, 4),
        "final_value":  round(pv.iloc[-1], 2),
        "best_year":    f"{ar.idxmax()} ({ar.max():+.1%})",
        "worst_year":   f"{ar.idxmin()} ({ar.min():+.1%})",
    }

    compared = load_compared()
    new_row = pd.DataFrame([row], index=pd.Index([name], name="strategy"))
    if compared.empty:
        compared = new_row
    else:
        compared = pd.concat([compared[~compared.index.isin([name])], new_row])
    save_compared(compared)
    print(f"  Added '{name}' → {COMPARED_PATH}")
    return compared


def print_table(df: pd.DataFrame):
    if df.empty:
        print("No strategies recorded yet.")
        return

    # Sort by CAGR descending
    df = df.sort_values("cagr", ascending=False)

    print("\n" + "═" * 100)
    print("  STRATEGIES COMPARED")
    print("═" * 100)
    header = f"  {'Strategy':<28} {'Yrs':>4}  {'CAGR':>7}  {'Avg Ret':>7}  {'Vol':>6}  {'Sharpe':>7}  {'MaxDD':>7}  {'WinRate':>8}  {'$1→':>7}  Best / Worst"
    print(header)
    print("─" * 100)
    for strat, row in df.iterrows():
        print(
            f"  {strat:<28} {int(row['years']):>4}  "
            f"{row['cagr']:>+7.1%}  "
            f"{row['avg_annual']:>+7.1%}  "
            f"{row['volatility']:>6.1%}  "
            f"{row['sharpe']:>7.2f}  "
            f"{row['max_drawdown']:>7.1%}  "
            f"{row['win_rate']:>8.1%}  "
            f"${row['final_value']:>6.2f}  "
            f"{row['best_year']}  /  {row['worst_year']}"
        )
    print("═" * 100)
    print(f"\n  {len(df)} strategies on file — {COMPARED_PATH}")


def plot_compared(df: pd.DataFrame):
    if df.empty or len(df) < 2:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_sorted = df.sort_values("cagr", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, len(df) * 0.5 + 2)))
    fig.suptitle("Strategies Compared", fontsize=14, fontweight="bold")

    # CAGR bar chart
    ax = axes[0]
    colors = ["#2ecc71" if v >= 0.10 else "#f39c12" if v >= 0 else "#e74c3c"
              for v in df_sorted["cagr"]]
    bars = ax.barh(df_sorted.index, df_sorted["cagr"] * 100, color=colors, alpha=0.85)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("CAGR (%)")
    ax.set_title("CAGR by Strategy", fontweight="bold")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    for bar, val in zip(bars, df_sorted["cagr"]):
        ax.text(val * 100 + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val:+.1%}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    # Sharpe vs MaxDD scatter
    ax = axes[1]
    for strat, row in df.iterrows():
        ax.scatter(row["max_drawdown"] * 100, row["sharpe"],
                   s=row["final_value"] * 8, alpha=0.7)
        ax.annotate(strat, (row["max_drawdown"] * 100, row["sharpe"]),
                    fontsize=7, ha="left", va="bottom")
    ax.set_xlabel("Max Drawdown (%)")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Risk/Return Profile\n(bubble = final portfolio value)", fontweight="bold")
    ax.axhline(1, color="#2ecc71", lw=0.8, ls="--", label="Sharpe=1")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "strategies_compared.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\n  Chart → {path}")
    plt.show()


def parse_args():
    p = argparse.ArgumentParser(description="Strategy comparison tracker")
    p.add_argument("--add",     type=str, help="Strategy name to add")
    p.add_argument("--csv",     type=str, help="Path to annual CSV for --add")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.add:
        if not args.csv:
            print("ERROR: --add requires --csv <path>")
            sys.exit(1)
        if not os.path.exists(args.csv):
            print(f"ERROR: file not found: {args.csv}")
            sys.exit(1)
        compared = add_strategy(args.add, args.csv)
    else:
        compared = load_compared()

    print_table(compared)
    if not args.no_plot:
        plot_compared(compared)


if __name__ == "__main__":
    main()
