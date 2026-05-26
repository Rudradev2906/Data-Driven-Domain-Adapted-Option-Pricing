import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.expanduser(
    "~/Documents/MSc Thesis/Code/Formal Code/Datasets/"
)
FILE_N50     = os.path.join(BASE_DIR, "master_NIFTY_CE.csv")
FILE_BNF     = os.path.join(BASE_DIR, "master_BANKNIFTY_CE.csv")
OUTPUT_DIR   = "./qq_plot_output/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# DATE SPLITS
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_START         = pd.Timestamp("2015-01-01")
TRAIN_END           = pd.Timestamp("2019-08-31")
TYPICAL_TEST_START  = pd.Timestamp("2019-09-01")
TYPICAL_TEST_END    = pd.Timestamp("2019-12-31")
ATYPICAL_TEST_START = pd.Timestamp("2020-01-01")
ATYPICAL_TEST_END   = pd.Timestamp("2020-04-30")


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_spot_series(filepath: str, symbol: str) -> pd.Series:
    """
    Load the raw options CSV and extract the daily closing spot price.
    Returns a Series indexed by date with name=symbol.
    """
    df = pd.read_csv(filepath, parse_dates=["TIMESTAMP"])
    df.columns = df.columns.str.strip().str.upper()
    df = df[df["SYMBOL"] == symbol].copy()

    if len(df) == 0:
        raise ValueError(f"No rows for symbol '{symbol}' in {filepath}")

    spot = (df.groupby("TIMESTAMP")["SPOT_PR"]
              .mean()
              .sort_index()
              .rename(symbol))
    print(f"  [{symbol}] spot series: {len(spot)} days  "
          f"{spot.index[0].date()} → {spot.index[-1].date()}")
    return spot


def log_returns(spot: pd.Series) -> pd.Series:
    """Daily log returns of a spot price series."""
    return np.log(spot / spot.shift(1)).dropna()


def split_returns(ret: pd.Series) -> dict:
    """Split a return series into train / typical-test / atypical-test."""
    return {
        "train":    ret[(ret.index >= TRAIN_START)         & (ret.index <= TRAIN_END)],
        "typical":  ret[(ret.index >= TYPICAL_TEST_START)  & (ret.index <= TYPICAL_TEST_END)],
        "atypical": ret[(ret.index >= ATYPICAL_TEST_START) & (ret.index <= ATYPICAL_TEST_END)],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Q-Q PLOT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

# Colour palette matching the reference figures
RED_OUTLIER  = "#c0392b"   # red dots (tail observations)
GREY_BODY    = "#555555"   # dark-grey body dots
GREEN_REF    = "#27ae60"   # dashed 45° reference line
THRESH_PCT   = 5           # percentile cut-off for red vs grey colouring


def _rug(ax, values, axis="x", alpha=0.25, lw=0.6):
    """Minimal rug plot along the specified axis."""
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    if axis == "x":
        for v in values:
            ax.axvline(v, ymin=0, ymax=0.04, color="black",
                       alpha=alpha, lw=lw)
    else:
        for v in values:
            ax.axhline(v, xmin=0, xmax=0.04, color="black",
                       alpha=alpha, lw=lw)


def qq_plot(ax,
            x_quantiles: np.ndarray,
            y_quantiles: np.ndarray,
            x_raw: np.ndarray,
            y_raw: np.ndarray,
            xlabel: str,
            ylabel: str,
            title: str = ""):
    """
    Draw a single Q-Q panel.

    Parameters
    ----------
    ax          : matplotlib Axes object
    x_quantiles : sorted quantiles from the reference (x-axis) distribution
    y_quantiles : sorted quantiles from the comparison (y-axis) distribution
    x_raw       : raw observations used for the rug along x
    y_raw       : raw observations used for the rug along y
    xlabel / ylabel : axis labels (include dataset period description)
    title       : subplot title (unused for top-level figures)
    """
    n = len(x_quantiles)

    # Colour: red for observations in the outer THRESH_PCT% tails
    lo_x = np.percentile(x_quantiles, THRESH_PCT)
    hi_x = np.percentile(x_quantiles, 100 - THRESH_PCT)
    is_tail = (x_quantiles < lo_x) | (x_quantiles > hi_x)

    # Body (grey) first, then tails (red) on top
    ax.scatter(x_quantiles[~is_tail], y_quantiles[~is_tail],
               s=10, color=GREY_BODY, alpha=0.7, linewidths=0, zorder=2)
    ax.scatter(x_quantiles[is_tail],  y_quantiles[is_tail],
               s=18, color=RED_OUTLIER, alpha=0.85, linewidths=0, zorder=3)

    # 45° reference line through the [5%, 95%] range
    ref_lo = min(x_quantiles.min(), y_quantiles.min())
    ref_hi = max(x_quantiles.max(), y_quantiles.max())
    ax.plot([ref_lo, ref_hi], [ref_lo, ref_hi],
            color=GREEN_REF, linestyle="--", lw=1.2, zorder=1)

    # Rug plots
    _rug(ax, x_raw, axis="x")
    _rug(ax, y_raw, axis="y")

    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    if title:
        ax.set_title(title, fontsize=9)

    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def compute_quantiles(a: np.ndarray, b: np.ndarray):
    """
    Compute paired quantiles at n = min(len(a), len(b)) equally spaced
    probability points, matching the shorter series to the longer.
    """
    n     = min(len(a), len(b))
    probs = np.linspace(0, 100, n)
    q_a   = np.percentile(a, probs)
    q_b   = np.percentile(b, probs)
    return q_a, q_b


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE FACTORIES
# ─────────────────────────────────────────────────────────────────────────────

def fig2_bnf_vs_n50_train(ret_n50: dict, ret_bnf: dict) -> str:
    """
    Figure 2 — Q-Q plot: BNF (y) vs N50 (x), training period only.
    Single panel, same layout as the reference image.
    """
    x_raw = ret_n50["train"].values
    y_raw = ret_bnf["train"].values

    q_x, q_y = compute_quantiles(x_raw, y_raw)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    qq_plot(
        ax, q_x, q_y, x_raw, y_raw,
        xlabel="NIFTY50 Index - training",
        ylabel="BNF Index - training",
    )
    fig.suptitle(
        "Q-Q plot for the log return distributions of the\n"
        "\"Close\" prices of the BANKNIFTY and NIFTY50 indices\n"
        "for training dataset from January 01, 2015 to August 31, 2019",
        fontsize=8, y=1.01
    )
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "figure2_bnf_vs_n50_train.pdf")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")
    return path


def fig3_n50_train_vs_test(ret_n50: dict) -> str:
    """
    Figure 3 — Two panels side by side:
      (A) N50 train vs N50 typical test
      (B) N50 train vs N50 atypical test
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

    # Panel A
    x_a = ret_n50["train"].values
    y_a = ret_n50["typical"].values
    q_xa, q_ya = compute_quantiles(x_a, y_a)
    qq_plot(axes[0], q_xa, q_ya, x_a, y_a,
            xlabel="NIFTY50 Index  training",
            ylabel="NIFTY50 Index - typical testing")

    # Panel B
    x_b = ret_n50["train"].values
    y_b = ret_n50["atypical"].values
    q_xb, q_yb = compute_quantiles(x_b, y_b)
    qq_plot(axes[1], q_xb, q_yb, x_b, y_b,
            xlabel="NIFTY50 Index  training",
            ylabel="NIFTY50 Index - atypical testing")

    # Sub-captions
    axes[0].set_title("(A) Train vs Typical test data", fontsize=8, pad=6)
    axes[1].set_title("(B) Train vs Atypical test data", fontsize=8, pad=6)

    fig.suptitle(
        "Q-Q plot for the log return distributions of the \"Close\" prices "
        "of\nNIFTY50 in training and testing data",
        fontsize=8.5, y=1.01
    )
    plt.tight_layout(w_pad=3)
    path = os.path.join(OUTPUT_DIR, "figure3_n50_train_vs_test.pdf")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")
    return path


def fig4_bnf_train_vs_test(ret_bnf: dict) -> str:
    """
    Figure 4 — Two panels side by side:
      (A) BNF train vs BNF typical test
      (B) BNF train vs BNF atypical test
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

    # Panel A
    x_a = ret_bnf["train"].values
    y_a = ret_bnf["typical"].values
    q_xa, q_ya = compute_quantiles(x_a, y_a)
    qq_plot(axes[0], q_xa, q_ya, x_a, y_a,
            xlabel="BANKNIFTY Index  training",
            ylabel="BANKNIFTY Index - typical testing")

    # Panel B
    x_b = ret_bnf["train"].values
    y_b = ret_bnf["atypical"].values
    q_xb, q_yb = compute_quantiles(x_b, y_b)
    qq_plot(axes[1], q_xb, q_yb, x_b, y_b,
            xlabel="BANKNIFTY Index  training",
            ylabel="BANKNIFTY Index - atypical testing")

    axes[0].set_title("(A) Train vs Typical test data", fontsize=8, pad=6)
    axes[1].set_title("(B) Train vs Atypical test data", fontsize=8, pad=6)

    fig.suptitle(
        "Q-Q plot for the log return distributions of the \"Close\" prices "
        "of\nBANKNIFTY in training and testing data",
        fontsize=8.5, y=1.01
    )
    plt.tight_layout(w_pad=3)
    path = os.path.join(OUTPUT_DIR, "figure4_bnf_train_vs_test.pdf")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Loading spot price series …")
    spot_n50 = load_spot_series(FILE_N50, "NIFTY")
    spot_bnf = load_spot_series(FILE_BNF, "BANKNIFTY")

    print("\nComputing log returns …")
    ret_n50 = split_returns(log_returns(spot_n50))
    ret_bnf = split_returns(log_returns(spot_bnf))

    for sym, splits in [("NIFTY50", ret_n50), ("BANKNIFTY", ret_bnf)]:
        for period, s in splits.items():
            print(f"  [{sym}] {period:10s}: {len(s)} observations  "
                  f"mean={s.mean():.5f}  std={s.std():.5f}")

    print("\nGenerating figures …")
    fig2_bnf_vs_n50_train(ret_n50, ret_bnf)
    fig3_n50_train_vs_test(ret_n50)
    fig4_bnf_train_vs_test(ret_bnf)

    print(f"\nAll figures saved to  {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
