"""
Ridge-regression pipeline for predicting Risk-Neutral Density (RND) curves
extracted from NSE options data (NIFTY and BANKNIFTY).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, norm as scipy_norm, kurtosis, skew
from scipy.optimize import brentq
from scipy.interpolate import PchipInterpolator
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.integrate import trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
import os
warnings.filterwarnings("ignore")


# ── Output directory ──────────────────────────────────────────────────────────
OUTPUT_DIR = "./updated_regression_output_latest/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Moneyness grid (analysis domain) ─────────────────────────────────────────
MONEYNESS_LOW  = 0.70
MONEYNESS_HIGH = 1.30
N_GRID         = 30
M_GRID         = np.linspace(MONEYNESS_LOW, MONEYNESS_HIGH, N_GRID)
DELTA_M        = (MONEYNESS_HIGH - MONEYNESS_LOW) / (N_GRID - 1)   # ≈ 0.02069

# ── Extended grid: padded on each side ──────────────────────────────
EXT_LOW    = MONEYNESS_LOW  - 2 * DELTA_M
EXT_HIGH   = MONEYNESS_HIGH + 2 * DELTA_M
M_GRID_EXT = np.arange(EXT_LOW, EXT_HIGH + DELTA_M * 0.5, DELTA_M)
_EXT_IDX   = np.array([np.argmin(np.abs(M_GRID_EXT - m)) for m in M_GRID])

# ── Model / data hyper-parameters ────────────────────────────────────────────
TAU_TARGET     = 30          # target days to expiry
LOOKBACK_P     = 10          # AR lag order for Ridge
RISK_FREE_RATE = 0.065

# ── Date splits ───────────────────────────────────────────────────────────────
TRAIN_START         = pd.Timestamp("2015-01-01")
TRAIN_END           = pd.Timestamp("2019-08-31")
TYPICAL_TEST_START  = pd.Timestamp("2019-09-01")
TYPICAL_TEST_END    = pd.Timestamp("2019-12-31")
ATYPICAL_TEST_START = pd.Timestamp("2020-01-01")
ATYPICAL_TEST_END   = pd.Timestamp("2020-04-30")

SYM_N50 = "NIFTY"
SYM_BNF = "BANKNIFTY"

# ── Historical-volatility benchmark hyper-parameter ──────────────────────────
HV_WINDOW = 30

# ── Kernel smoothing hyper-parameter ─────────────────────────────────────────
KS_BANDWIDTH  = 0.04
KS_DENSE_PTS  = 200          # resolution of the intermediate smoothed grid

# ── Gauss-Laguerre hyper-parameter ───────────────────────────────────────────
GL_NODES = 32                # 32 nodes gives machine-precision for smooth ρ

print(f"Analysis grid : {N_GRID} pts, m ∈ [{MONEYNESS_LOW}, {MONEYNESS_HIGH}], "
      f"Δm = {DELTA_M:.6f}")
print(f"Extended grid : {len(M_GRID_EXT)} pts, m ∈ "
      f"[{M_GRID_EXT[0]:.4f}, {M_GRID_EXT[-1]:.4f}]")


# ════════════════════════════════════════════════════════════════════════════
# DATA LOADING & FILTERING
# ════════════════════════════════════════════════════════════════════════════

def load_data(filepath: str, symbol: str) -> pd.DataFrame:
    """
    Load the NSE options CSV, filter to the requested symbol,
    and compute tau (days to expiry) and moneyness (K/S).
    """
    df = pd.read_csv(filepath, parse_dates=["TIMESTAMP", "EXPIRY_DT"])
    df.columns = df.columns.str.strip().str.upper()
    df = df[df["SYMBOL"] == symbol].copy()

    if len(df) == 0:
        raise ValueError(f"No rows found for symbol='{symbol}' in {filepath}")

    # Prefer CLOSE; fall back to SETTLE_PR
    df["phi"] = np.where(
        (df["CLOSE"].isna()) | (df["CLOSE"] <= 0),
        df["SETTLE_PR"], df["CLOSE"]
    )
    df["tau"]       = (df["EXPIRY_DT"] - df["TIMESTAMP"]).dt.days
    df["moneyness"] = df["STRIKE_PR"] / df["SPOT_PR"]
    df = df.dropna(subset=["phi", "SPOT_PR", "tau", "moneyness"])
    df = df[(df["phi"] > 0) & (df["SPOT_PR"] > 0)]

    print(f"  [{symbol}] Loaded {len(df):,} rows  "
          f"{df['TIMESTAMP'].min().date()} → {df['TIMESTAMP'].max().date()}")
    return df


def filter_tau(df: pd.DataFrame,
               tau_target: int = TAU_TARGET,
               tau_tol: int = 3) -> pd.DataFrame:
    """Keep the expiry closest to tau_target (±tau_tol days) for each date."""
    results = []
    for date, grp in df.groupby("TIMESTAMP"):
        expiry_taus = grp.groupby("EXPIRY_DT")["tau"].first()
        best_expiry = (expiry_taus - tau_target).abs().idxmin()
        if abs(expiry_taus[best_expiry] - tau_target) <= tau_tol:
            results.append(grp[grp["EXPIRY_DT"] == best_expiry])

    filtered = pd.concat(results)
    sym = df["SYMBOL"].iloc[0]
    print(f"  [{sym}] τ ~ {tau_target} filter: {len(filtered):,} rows, "
          f"{filtered['TIMESTAMP'].nunique()} trading days")
    return filtered


def split_dates(rho_df: pd.DataFrame) -> dict:
    """Split a rho DataFrame into train / typical-test / atypical-test."""
    idx = rho_df.index
    return {
        "train":    rho_df[(idx >= TRAIN_START)         & (idx <= TRAIN_END)],
        "typical":  rho_df[(idx >= TYPICAL_TEST_START)  & (idx <= TYPICAL_TEST_END)],
        "atypical": rho_df[(idx >= ATYPICAL_TEST_START) & (idx <= ATYPICAL_TEST_END)],
    }


# ════════════════════════════════════════════════════════════════════════════
# BLACK-SCHOLES UTILITIES
# ════════════════════════════════════════════════════════════════════════════

def bs_call_price(S: float, K: float, T: float,
                  r: float, sigma: float) -> float:
    """Black-Scholes European call price."""
    if T <= 0 or sigma <= 1e-6:
        return float(np.maximum(S - K, 0.0))
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def calculate_implied_vol(market_price: float, S: float, K: float,
                           T: float, r: float) -> float:
    """BS implied volatility via Brent's method; NaN on failure."""
    intrinsic = float(np.maximum(S - K, 0.0))
    if market_price < intrinsic:
        return np.nan
    try:
        return brentq(
            lambda sigma: bs_call_price(S, K, T, r, sigma) - market_price,
            1e-3, 3.0
        )
    except ValueError:
        return np.nan


# ════════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 1 — GAUSSIAN KERNEL SMOOTHING OF THE IV SMILE
# ════════════════════════════════════════════════════════════════════════════

def gaussian_kernel_smooth(x_data: np.ndarray,
                            y_data: np.ndarray,
                            eval_grid: np.ndarray,
                            bandwidth: float = KS_BANDWIDTH) -> np.ndarray:
    """
    Nadaraya-Watson kernel regression with a Gaussian kernel.

    Parameters
    ----------
    x_data    : observed moneyness values (irregular spacing is fine)
    y_data    : observed IV values at those moneyness values
    eval_grid : dense moneyness grid on which to evaluate the smooth curve
    bandwidth : h in the formula above (moneyness units); larger → smoother
    """
    smoothed = np.zeros(len(eval_grid))
    for i, m in enumerate(eval_grid):
        # Gaussian weights — points far from m contribute negligibly
        weights = np.exp(-0.5 * ((x_data - m) / bandwidth) ** 2)
        w_sum = weights.sum()
        if w_sum < 1e-12:
            # Fall back to nearest neighbour if no data nearby
            smoothed[i] = y_data[np.argmin(np.abs(x_data - m))]
        else:
            smoothed[i] = np.dot(weights, y_data) / w_sum
    return smoothed


# ════════════════════════════════════════════════════════════════════════════
# PHI GRID (EXTENDED) CONSTRUCTION  — with kernel smoothing
# ════════════════════════════════════════════════════════════════════════════

def build_phi_grid_extended(grp: pd.DataFrame,
                             r: float = RISK_FREE_RATE) -> np.ndarray | None:
    """
    Extract IV smile → bin moneyness → Gaussian kernel smoothing →
    PCHIP interpolation on the smoothed curve → flat-wing extrapolation →
    reprice on M_GRID_EXT.

    τ is converted to years via /365.
    """
    grp = grp.sort_values("moneyness").drop_duplicates(subset="moneyness")
    if len(grp) < 4:
        return None

    S = grp["SPOT_PR"].iloc[0]
    T = grp["tau"].iloc[0] / 365.0

    grp = grp.copy()
    grp["IV"] = grp.apply(
        lambda row: calculate_implied_vol(row["phi"], S, row["STRIKE_PR"], T, r),
        axis=1
    )
    grp = grp.dropna(subset=["IV"])
    if len(grp) < 4:
        return None

    # ── Bin strikes by moneyness (2 decimal places) ───────────────────────
    grp["moneyness_bin"] = np.round(grp["moneyness"], 2)
    smile = (grp.groupby("moneyness_bin")["IV"]
               .mean().reset_index()
               .rename(columns={"moneyness_bin": "moneyness"})
               .sort_values("moneyness"))

    x_data = smile["moneyness"].values
    y_data = smile["IV"].values

    sort_idx = np.argsort(x_data)
    x_data   = x_data[sort_idx]
    y_data   = y_data[sort_idx]

    if len(x_data) < 4:
        return None

    # ── Gaussian kernel smoothing ──────────────────────────
    eval_dense   = np.linspace(x_data[0], x_data[-1], KS_DENSE_PTS)
    iv_smoothed  = gaussian_kernel_smooth(x_data, y_data, eval_dense,
                                          bandwidth=KS_BANDWIDTH)
    iv_smoothed  = np.maximum(iv_smoothed, 1e-4)   # keep IV strictly positive

    pchip_spline  = PchipInterpolator(eval_dense, iv_smoothed)
    iv_spline_raw = pchip_spline(M_GRID_EXT)

    # ── Flat-wing extrapolation beyond observed data ───────────────────────
    iv_ext_flat = np.where(M_GRID_EXT < x_data[0],  iv_smoothed[0],  iv_spline_raw)
    iv_ext_flat = np.where(M_GRID_EXT > x_data[-1], iv_smoothed[-1], iv_ext_flat)
    iv_ext      = np.maximum(iv_ext_flat, 1e-4)

    # ── Reprice on the extended grid ──────────────────────────────────────
    K_ext   = M_GRID_EXT * S
    phi_ext = np.array([
        bs_call_price(S, K, T, r, sigma)
        for K, sigma in zip(K_ext, iv_ext)
    ])

    if np.any(phi_ext < 0) or np.any(np.isnan(phi_ext)):
        return None

    return phi_ext


# ════════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 2 — RICHARDSON'S EXTRAPOLATION FOR THE B-L DENSITY
# ════════════════════════════════════════════════════════════════════════════

def compute_rho(phi_ext: np.ndarray,
                S_t: float,
                tau: float,
                r: float = RISK_FREE_RATE) -> np.ndarray:
    """
    Breeden-Litzenberger second derivative estimated via Richardson's
    Extrapolation
    """
    tau_years = tau / 365.0
    scale     = 1.0 / (S_t * np.exp(-r * tau_years))
    dm2       = DELTA_M ** 2

    rho = np.zeros(N_GRID)
    for local_i, ext_i in enumerate(_EXT_IDX):

        # Fine step h = Δm  (neighbours at ±1 index)
        d2_h = (phi_ext[ext_i + 1]
                - 2.0 * phi_ext[ext_i]
                + phi_ext[ext_i - 1]) / dm2

        # Coarse step 2h = 2Δm  (neighbours at ±2 indices)
        d2_2h = (phi_ext[ext_i + 2]
                 - 2.0 * phi_ext[ext_i]
                 + phi_ext[ext_i - 2]) / (4.0 * dm2)

        # Richardson combination: h^2 error cancels exactly
        d2_rich = (4.0 * d2_h - d2_2h) / 3.0

        rho[local_i] = scale * d2_rich

    return rho


# ════════════════════════════════════════════════════════════════════════════
# DENSITY ENFORCEMENT & DAILY RHO GRID
# ════════════════════════════════════════════════════════════════════════════

def enforce_density(rho: np.ndarray) -> np.ndarray | None:
    """
    Returns None for degenerate days (mass ≈ 0 after clipping).
    """
    rho_c = np.maximum(rho, 0.0)
    mass  = trapezoid(rho_c, M_GRID)
    if mass < 1e-6:
        return None
    return rho_c / mass


def build_daily_rho(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Apply (extended phi grid → FD → clipping/normalisation) for every
    trading day and collect into a (T x 30) DataFrame indexed by date.
    """
    records, n_fail = {}, 0

    for date, grp in df.groupby("TIMESTAMP"):
        S_t     = grp["SPOT_PR"].iloc[0]
        tau     = grp["tau"].iloc[0]
        phi_ext = build_phi_grid_extended(grp)

        if phi_ext is None:
            n_fail += 1
            continue

        rho_raw = compute_rho(phi_ext, S_t, tau)
        rho_t   = enforce_density(rho_raw)

        if rho_t is None:
            n_fail += 1
            continue

        records[date] = rho_t

    rho_df = pd.DataFrame.from_dict(
        records, orient="index",
        columns=[f"m_{i}" for i in range(N_GRID)]
    )
    rho_df.index = pd.to_datetime(rho_df.index)
    rho_df.sort_index(inplace=True)

    print(f"  [{symbol}] ρ grid: {len(rho_df)} days  "
          f"({n_fail} skipped)")
    return rho_df


# ════════════════════════════════════════════════════════════════════════════
# FEATURE / TARGET CONSTRUCTION
# ════════════════════════════════════════════════════════════════════════════

def build_features_targets(rho_df: pd.DataFrame,
                            p: int = LOOKBACK_P):
    """
    Joint (30 × p) → 30 formulation.

    Returns
    -------
    X    : (T - p - 1,  N_GRID * p)  float64 array of flattened feature blocks
    Y    : (T - p - 1,  N_GRID)      float64 array of target density vectors
    meta : DataFrame with columns [date, target_date] — one row per sample
    """
    rho_vals = rho_df.values          # (T, 30)
    dates    = rho_df.index
    T        = len(rho_vals)

    X_list, Y_list, meta_list = [], [], []

    for t in range(p, T - 1):
        # Block of the last p density curves, shape (p, 30), oldest row first
        block = rho_vals[t - p : t, :]        # rows t-p … t-1
        x_flat = block.flatten()               # (300,)

        # Target: the density curve on day t+1
        # (using t+1 here preserves the original indexing convention;
        #  conceptually this is "predict day t using info up to day t-1")
        y_vec = rho_vals[t + 1, :]            # (30,)

        # Skip any day where data is non-finite anywhere in the block or target
        if not (np.isfinite(x_flat).all() and np.isfinite(y_vec).all()):
            continue

        X_list.append(x_flat)
        Y_list.append(y_vec)
        meta_list.append({
            "date":        dates[t],
            "target_date": dates[t + 1],
        })

    X    = np.array(X_list)           # (n_samples, 300)
    Y    = np.array(Y_list)           # (n_samples, 30)
    meta = pd.DataFrame(meta_list)
    print(f"    Joint feature matrix: X={X.shape}, Y={Y.shape}  "
          f"[{N_GRID} moneyness pts × {p} lags → {N_GRID * p} features]")
    return X, Y, meta


# ════════════════════════════════════════════════════════════════════════════
# RIDGE REGRESSION TRAINING
# ════════════════════════════════════════════════════════════════════════════

# Candidate α values for the grid search.  The range spans four orders of
# magnitude, which is appropriate given the feature dimension (300) is
# comparable to the number of training observations (~360 for N50).  The
# optimal α is expected to be in the moderate-to-high range precisely
# because of this near-collinear, high-dimensional regime.
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def select_alpha(X: np.ndarray,
                 Y: np.ndarray,
                 alpha_grid: list = ALPHA_GRID,
                 val_frac: float = 0.20) -> tuple[float, dict]:
    """
    Select the Ridge regularisation parameter α by time-series cross-
    validation on a held-out validation tail.

    Parameters
    ----------
    X          : (n_samples, N_GRID * p) feature matrix, unscaled
    Y          : (n_samples, N_GRID)     target matrix
    alpha_grid : list of α candidates to search over
    val_frac   : fraction of X/Y to reserve as the validation tail

    Returns
    -------
    best_alpha  : the α with the lowest validation ρ-RMSE
    search_log  : dict mapping each α → its validation ρ-RMSE (for printing)
    """
    n_val     = max(10, int(val_frac * len(X)))
    X_tr, X_val = X[:-n_val], X[-n_val:]
    Y_tr, Y_val = Y[:-n_val], Y[-n_val:]

    search_log  = {}
    best_alpha  = alpha_grid[0]
    best_rmse   = float("inf")

    for alpha in alpha_grid:
        scaler = StandardScaler()
        model  = Ridge(alpha=alpha)
        model.fit(scaler.fit_transform(X_tr), Y_tr)

        Y_pred        = model.predict(scaler.transform(X_val))  # (n_val, 30)
        # Mean squared error per grid point, then average across grid points
        rmse_per_grid = np.sqrt(np.mean((Y_val - Y_pred) ** 2, axis=0))
        val_rmse      = float(np.mean(rmse_per_grid))

        search_log[alpha] = val_rmse
        if val_rmse < best_rmse:
            best_rmse  = val_rmse
            best_alpha = alpha

    log_str = "  ".join(
        f"α={a}: {v:.6f}{'  ←' if a == best_alpha else ''}"
        for a, v in search_log.items()
    )
    print(f"    α grid search  |  val ρ-RMSE  →  {log_str}")
    print(f"    Selected α = {best_alpha}")

    return best_alpha, search_log


def train_ridge_models(rho_train: pd.DataFrame,
                        p: int = LOOKBACK_P) -> dict:
    """
    Train a SINGLE multi-output Ridge regression model on the joint
    (N_GRID × p) → N_GRID formulation, with automatic α selection via
    a temporal grid search (see select_alpha above).

    Architecture
    ------------
    One Ridge model with a 300-dim feature vector (30 moneyness points ×
    10 lags, flattened, oldest first) and a 30-dim target vector (the full
    density curve on the next day).  The single coefficient matrix
    B ∈ ℝ^{30 × 300} jointly learns how every past density value influences
    every future density value, capturing cross-moneyness dynamics.

    Training protocol
    -----------------
    1. Build the full (X, Y) feature/target matrices.
    2. Call select_alpha on the same temporal split to find the best α.
    3. Refit the production model on the FULL training set using best_alpha,
       with a freshly fitted StandardScaler.

    Step 3 refits on the full set (not just the 80% training sub-split) so
    that the production model benefits from all available training data.
    The validation set used in step 2 is internal to select_alpha and is
    never used for anything other than α selection.

    Returns
    -------
    results   : dict with key "joint" → {"model", "scaler", "rmse", "alpha"}
    X, Y, meta: as returned by build_features_targets (for diagnostics)
    """
    X, Y, meta = build_features_targets(rho_train, p)

    if len(X) == 0:
        raise ValueError("Training feature matrix is empty.")

    # ── Step 1: Hyperparameter selection ─────────────────────────────────
    print(f"    Running α grid search over {ALPHA_GRID} ...")
    best_alpha, search_log = select_alpha(X, Y)

    # ── Step 2: Production model on FULL training set with best_alpha ─────
    scaler_full = StandardScaler()
    model_full  = Ridge(alpha=best_alpha)
    model_full.fit(scaler_full.fit_transform(X), Y)

    # Report the validation RMSE of the chosen α as the diagnostic figure
    best_val_rmse = search_log[best_alpha]

    print(f"    Joint Ridge model trained  |  feature dim={X.shape[1]}  "
          f"samples={len(X)}  best_α={best_alpha}  "
          f"val ρ-RMSE={best_val_rmse:.6f}")

    results = {
        "joint": {
            "model":  model_full,
            "scaler": scaler_full,
            "rmse":   best_val_rmse,
            "alpha":  best_alpha,        # stored for logging / reporting
        }
    }
    return results, X, Y, meta


# ════════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 3 — GAUSS-LAGUERRE QUADRATURE FOR THE PRICING INTEGRAL
# ════════════════════════════════════════════════════════════════════════════

def normalised_option_price(rho: np.ndarray,
                             m0: float = 1.0,
                             n_nodes: int = GL_NODES) -> float:
    """
    Normalised call price at moneyness m₀:

    Parameters
    ----------
    rho     : 30-vector of density values on M_GRID
    m0      : strike moneyness (1.0 = ATM)
    n_nodes : number of GL quadrature nodes (32 is more than sufficient)
    """
    # ── Build a smooth density interpolant ───────────────────────────────
    rho_interp = PchipInterpolator(M_GRID, rho, extrapolate=False)

    def rho_at(m_array: np.ndarray) -> np.ndarray:
        """Evaluate density; return 0 outside [MONEYNESS_LOW, MONEYNESS_HIGH]."""
        vals = rho_interp(m_array)
        return np.where(np.isnan(vals), 0.0, np.maximum(vals, 0.0))

    # ── Choose scale of ρ over M_GRID ────────────────────────
    mean_m = float(np.trapezoid(M_GRID * rho, M_GRID))
    var_m  = float(np.trapezoid((M_GRID - mean_m) ** 2 * rho, M_GRID))
    lam    = max(np.sqrt(max(var_m, 0.0)), 1e-3)   # floor avoids div-by-zero

    # ── Gauss-Laguerre nodes and weights ─────────────────────────────────
    nodes, weights = np.polynomial.laguerre.laggauss(n_nodes)

    # ── Evaluate f(u) at each node ────────────
    m_nodes = m0 + lam * nodes                       # actual moneyness values
    f_vals  = nodes * rho_at(m_nodes) * np.exp(nodes)

    # ── Quadrature sum ────────────────────────────────────────────────────
    integral = lam ** 2 * float(np.dot(weights, f_vals))

    # Multiply by 100 to match the scale convention used elsewhere
    return max(integral, 0.0) * 100.0


# ════════════════════════════════════════════════════════════════════════════
# ROLLING PREDICTION & EVALUATION
# ════════════════════════════════════════════════════════════════════════════

def predict_rho_on_date(models: dict,
                         rho_full: pd.DataFrame,
                         target_date: pd.Timestamp,
                         p: int = LOOKBACK_P) -> np.ndarray | None:
    """
    Predict the full density curve ρ_{target_date} using the last p
    density curves strictly before target_date from rho_full.

    The joint model receives a single 300-dim feature vector (the flattened
    p x 30 block of past densities, oldest first) and outputs a 30-dim
    predicted density vector in one forward pass.

    Returns a 30-vector, or None if there is insufficient history.
    """
    past = rho_full[rho_full.index < target_date]
    if len(past) < p:
        return None

    # Build the joint feature vector: last p rows, oldest first, flattened
    block  = past.iloc[-p:, :].values          # (p, 30), oldest row first
    x_flat = block.flatten().reshape(1, -1)     # (1, 300)

    info      = models["joint"]
    rho_pred  = info["model"].predict(
        info["scaler"].transform(x_flat)
    )[0]                                        # (30,)

    if np.any(np.isnan(rho_pred)):
        return None

    return rho_pred


def evaluate_ridge(models: dict,
                   rho_full: pd.DataFrame,
                   rho_test: pd.DataFrame,
                   label: str,
                   p: int = LOOKBACK_P) -> pd.DataFrame:
    """
    Rolling one-step-ahead evaluation on rho_test.

    For each date in rho_test:
      1. Predict rho_hat using all rho_full history strictly before that date.
      2. Compute normalised ATM price via Gauss-Laguerre for both rho-hat and rho.
      3. Record actual, predicted, and error.
    """
    records = []

    for date in rho_test.index:
        rho_hat = predict_rho_on_date(models, rho_full, date, p)
        if rho_hat is None:
            continue

        rho_actual = rho_test.loc[date].values

        act_price  = normalised_option_price(rho_actual, m0=1.0)
        pred_price = normalised_option_price(rho_hat,   m0=1.0)

        records.append({
            "date":                 date,
            "actual_norm_price":    act_price,
            "predicted_norm_price": pred_price,
            "error":                act_price - pred_price,
            "rho_actual":           rho_actual,
            "rho_pred":             rho_hat
        })

    df_out = pd.DataFrame(records)

    if len(df_out) == 0:
        print(f"    {label:<55} N=   0  RMSE=  N/A")
        return df_out

    rmse = float(np.sqrt(mean_squared_error(
        df_out["actual_norm_price"], df_out["predicted_norm_price"]
    )))
    print(f"    {label:<55} N={len(df_out):>4}  RMSE={rmse:.4f}")
    return df_out


# ════════════════════════════════════════════════════════════════════════════
# TRUE BLACK-SCHOLES HISTORICAL VOLATILITY BENCHMARK
# ════════════════════════════════════════════════════════════════════════════

def build_spot_series(df_raw: pd.DataFrame) -> pd.Series:
    """
    Extract a daily spot price series from the raw options DataFrame.
    Each row already carries SPOT_PR; we take one observation per day
    (the first available, after sorting by TIMESTAMP).
    """
    spot = (df_raw.groupby("TIMESTAMP")["SPOT_PR"]
                  .first()
                  .sort_index())
    spot.name = "SPOT_PR"
    return spot


def compute_historical_vol(spot: pd.Series,
                            target_date: pd.Timestamp,
                            window: int = HV_WINDOW) -> float:
    """
    Compute the rolling historical volatility as of target_date using the
    most recent `window` trading days of log-returns strictly before that date.
    """
    past_spots = spot[spot.index < target_date]

    if len(past_spots) < window + 1:
        return float("nan")

    # Take the most recent `window` log-returns
    recent = past_spots.iloc[-(window + 1):]
    log_returns = np.log(recent.values[1:] / recent.values[:-1])

    # Annualise: sqrt(252) × sample std of daily log-returns
    return float(np.std(log_returns, ddof=1) * np.sqrt(252))


def bs_lognormal_rho(sigma: float,
                     tau_years: float,
                     r: float = RISK_FREE_RATE) -> np.ndarray:
    """
    Construct the Black-Scholes lognormal Risk-Neutral Density on M_GRID.

    Parameters
    ----------
    sigma     : annualised historical volatility (e.g. 0.18 for 18%)
    tau_years : time to maturity in years
    r         : continuously compounded risk-free rate
    """
    if sigma <= 1e-6 or tau_years <= 0:
        # Degenerate: spike at m=1; return uniform as a safe fallback
        return np.ones(N_GRID) / (N_GRID * DELTA_M)

    # Risk-neutral drift of log(m) under Q
    mu = (r - 0.5 * sigma ** 2) * tau_years
    vol_sqrt_tau = sigma * np.sqrt(tau_years)

    # Lognormal density evaluated at each moneyness grid point
    rho = np.zeros(N_GRID)
    for i, m in enumerate(M_GRID):
        if m <= 0:
            continue
        z = (np.log(m) - mu) / vol_sqrt_tau
        rho[i] = np.exp(-0.5 * z ** 2) / (m * vol_sqrt_tau * np.sqrt(2 * np.pi))

    # Normalise on [MONEYNESS_LOW, MONEYNESS_HIGH] for consistency with the
    # enforce_density step — the truncated tails shift the integral away from 1.
    mass = trapezoid(rho, M_GRID)
    if mass < 1e-8:
        return np.ones(N_GRID) / (N_GRID * DELTA_M)
    return rho / mass


def evaluate_bshv_benchmark(spot_series: pd.Series,
                              rho_test: pd.DataFrame,
                              label: str,
                              window: int = HV_WINDOW,
                              tau: int = TAU_TARGET,
                              r: float = RISK_FREE_RATE) -> float:
    """
    Black-Scholes Historical Volatility (BS-HV) benchmark.

    Parameters
    ----------
    spot_series : daily spot price series (from build_spot_series)
    rho_test    : DataFrame of actual ρ_t on test dates
    label       : string for printing
    window      : lookback window in trading days for σ_hist
    tau         : option maturity in calendar days
    r           : risk-free rate
    """
    tau_years = tau / 365.0
    actuals, preds = [], []

    for date in rho_test.index:
        # Step 1: estimate historical volatility
        sigma_hist = compute_historical_vol(spot_series, date, window)
        if np.isnan(sigma_hist):
            continue

        # Step 2: build the BS lognormal RND
        rho_bs = bs_lognormal_rho(sigma_hist, tau_years, r)

        # Step 3: price the ATM normalised call under the BS RND
        pred_price   = normalised_option_price(rho_bs, m0=1.0)

        # Step 4: actual price from the market-extracted ρ
        rho_actual   = rho_test.loc[date].values
        actual_price = normalised_option_price(rho_actual, m0=1.0)

        actuals.append(actual_price)
        preds.append(pred_price)

    if len(actuals) == 0:
        print(f"    BS-HV benchmark  {label:<35} N=   0  RMSE=  N/A")
        return float("nan")

    rmse = float(np.sqrt(mean_squared_error(actuals, preds)))
    print(f"    BS-HV benchmark  {label:<35} N={len(actuals):>4}  RMSE={rmse:.4f}")
    return rmse


def rmse_scalar(df: pd.DataFrame) -> float:
    if df is None or len(df) == 0:
        return float("nan")
    return float(np.sqrt(mean_squared_error(
        df["actual_norm_price"], df["predicted_norm_price"]
    )))


# ════════════════════════════════════════════════════════════════════════════
# RMSE TABLE CONSTRUCTION & PRINTING
# ════════════════════════════════════════════════════════════════════════════

def build_rmse_table(rmse_results: dict) -> pd.DataFrame:
    col_order  = ["n50_typ", "n50_atyp", "bnf_typ", "bnf_atyp"]
    col_labels = {
        "n50_typ":  ("Test - N50",  "Typical"),
        "n50_atyp": ("Test - N50",  "Atypical"),
        "bnf_typ":  ("Test - BNF",  "Typical"),
        "bnf_atyp": ("Test - BNF",  "Atypical"),
    }
    row_order  = ["bshv", "n50", "bnf", "n50_bnf"]
    row_labels = {
        "bshv":      ("-",       "Benchmark – BS (Hist. Vol)"),
        "n50":       ("N50",     "Joint Ridge (AR)"),
        "bnf":       ("BNF",     "Joint Ridge (AR)"),
        "n50_bnf":   ("N50+BNF", "Joint Ridge (AR)"),
    }

    rows = []
    for rk in row_order:
        sym_lbl, approach_lbl = row_labels[rk]
        row = {
            "Symbol(s) of Training data": sym_lbl,
            "Approach": approach_lbl,
        }
        for ck in col_order:
            val = rmse_results.get(rk, {}).get(ck, float("nan"))
            row[col_labels[ck]] = round(val, 4) if np.isfinite(val) else "N/A"
        rows.append(row)

    df = pd.DataFrame(rows)
    df.set_index(["Symbol(s) of Training data", "Approach"], inplace=True)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def print_rmse_table(df_table: pd.DataFrame):
    print("\n" + "=" * 72)
    print("  RMSEs of normalised option price prediction — Ridge Regression")
    print("=" * 72)
    print(df_table.to_string())
    print("=" * 72)


# ════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC PLOTS
# ════════════════════════════════════════════════════════════════════════════

def plot_rnd_diagnostics(rho_df: pd.DataFrame, symbol: str):
    """ρ heatmap + mean±std + ATM time series for one symbol."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"RND Diagnostics — {symbol}", fontsize=13)

    ax = axes[0]
    im = ax.imshow(rho_df.values.T, aspect="auto", origin="lower",
                   cmap="RdBu_r",
                   extent=[0, len(rho_df), MONEYNESS_LOW, MONEYNESS_HIGH])
    plt.colorbar(im, ax=ax, label="ρ_t(m)")
    ax.set_title("ρ_t(m) heatmap")
    ax.set_xlabel("Trading day index")
    ax.set_ylabel("Moneyness m")

    ax = axes[1]
    mean_rho = rho_df.mean(axis=0).values
    std_rho  = rho_df.std(axis=0).values
    ax.plot(M_GRID, mean_rho, color="steelblue", label="Mean ρ(m)")
    ax.fill_between(M_GRID, mean_rho - std_rho, mean_rho + std_rho,
                    alpha=0.3, color="steelblue", label="±1 std")
    ax.axvline(1.0, color="gray", linestyle="--", alpha=0.5, label="ATM")
    ax.axhline(0,   color="black", linewidth=0.6, alpha=0.3)
    ax.set_title("Mean ρ(m) ± 1 std")
    ax.set_xlabel("Moneyness m")
    ax.set_ylabel("ρ(m)")
    ax.legend(fontsize=8)

    atm_idx = np.argmin(np.abs(M_GRID - 1.0))
    ax = axes[2]
    ax.plot(rho_df.index, rho_df.iloc[:, atm_idx],
            color="seagreen", linewidth=0.8)
    ax.set_title(f"ATM ρ_t (m≈{M_GRID[atm_idx]:.3f}) over time")
    ax.set_xlabel("Date")
    ax.set_ylabel("ρ_t(m≈1)")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"rnd_diagnostics_{symbol.lower()}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_result_diagnostics(sym: str,
                             train_label: str,
                             typ_df: pd.DataFrame,
                             atyp_df: pd.DataFrame):
    """
    Actual vs predicted normalised price scatter + error distribution.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Ridge Prediction Diagnostics — {sym} "
                 f"(trained on {train_label})", fontsize=12)

    ax = axes[0]
    for label, df, c in [("Typical",  typ_df,  "steelblue"),
                          ("Atypical", atyp_df, "firebrick")]:
        if df is None or len(df) == 0:
            continue
        ax.scatter(df["actual_norm_price"], df["predicted_norm_price"],
                   s=10, alpha=0.5, color=c, label=label)
    lims = ax.get_xlim()
    ax.plot(lims, lims, "k--", linewidth=0.8, label="Perfect")
    ax.set_xlabel("Actual normalised price")
    ax.set_ylabel("Predicted normalised price")
    ax.set_title("Actual vs Predicted")
    ax.legend(fontsize=8)

    ax = axes[1]
    for label, df, c in [("Typical",  typ_df,  "steelblue"),
                          ("Atypical", atyp_df, "firebrick")]:
        if df is None or len(df) == 0:
            continue
        errors = df["error"].dropna().values
        ax.hist(errors, bins=30, alpha=0.5, color=c,
                label=f"{label} (σ={errors.std():.4f})", density=True)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Actual − Predicted")
    ax.set_ylabel("Density")
    ax.set_title("Error Distribution")
    ax.legend(fontsize=8)

    plt.tight_layout()
    fname = (f"result_diagnostics_{sym.lower()}_"
             f"train{train_label.replace('+','')}.png")
    path = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")

def plot_rho_regression_diagnostics(sym: str,
                                    train_label: str,
                                    typ_df: pd.DataFrame,
                                    atyp_df: pd.DataFrame):
    """
    Plots the target density (ρ) level diagnostics:
      1. Histogram of deviations (Actual ρ - Predicted ρ)
      2. Scatter of Predicted ρ vs Actual ρ
    """
    act_list = []
    pred_list = []
    
    if typ_df is not None and not typ_df.empty:
        act_list.append(np.concatenate(typ_df["rho_actual"].values))
        pred_list.append(np.concatenate(typ_df["rho_pred"].values))
        
    if atyp_df is not None and not atyp_df.empty:
        act_list.append(np.concatenate(atyp_df["rho_actual"].values))
        pred_list.append(np.concatenate(atyp_df["rho_pred"].values))
        
    if not act_list:
        return
        
    act = np.concatenate(act_list)
    pred = np.concatenate(pred_list)
    errors = act - pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Regression Fit Diagnostics (Target: ρ) — {sym} (trained on {train_label})", fontsize=13)
    
    # 1. Histogram of deviations
    ax = axes[0]
    ax.hist(errors, bins=40, alpha=0.65, color="purple", density=True, edgecolor="white")
    ax.axvline(0, color="black", linestyle="--", alpha=0.7)
    
    # Overlay normal distribution
    mean_err, std_err = np.mean(errors), np.std(errors)
    x_range = np.linspace(errors.min(), errors.max(), 200)
    ax.plot(x_range, scipy_norm.pdf(x_range, mean_err, std_err), "k--", linewidth=1.5, 
            label=f"Normal Fit (μ={mean_err:.4f}, σ={std_err:.4f})")
    
    ax.set_title("Histogram of ρ Deviations (Actual - Predicted)")
    ax.set_xlabel("Deviation")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    
    # 2. Predicted vs Actual Scatter
    ax = axes[1]
    ax.scatter(act, pred, alpha=0.25, s=10, color="teal", edgecolors="none")
    
    # 45-degree reference line
    min_v = min(act.min(), pred.min())
    max_v = max(act.max(), pred.max())
    ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.5, label="Perfect Predictor (45° Line)")
    
    ax.set_title("Regression Predicted ρ vs Actual ρ Data")
    ax.set_xlabel("Actual ρ")
    ax.set_ylabel("Predicted ρ")
    ax.legend(fontsize=9)
    
    plt.tight_layout()
    fname = f"rho_regression_fit_{sym.lower()}_train{train_label.replace('+','')}.png"
    path = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved ρ fit diagnostics → {path}")
# ════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def run_ridge_pipeline(filepath_n50: str, filepath_bnf: str):
    sep = "=" * 65

    # ── Stage 1: Load both symbols ────────────────────────────────────────
    print(f"\n{sep}\nSTAGE 1: Loading data\n{sep}")
    df_n50_raw = load_data(filepath_n50, SYM_N50)
    df_bnf_raw = load_data(filepath_bnf, SYM_BNF)
    df_n50     = filter_tau(df_n50_raw)
    df_bnf     = filter_tau(df_bnf_raw)

    # Build daily spot price series from the FULL (unfiltered) datasets so
    # the HV lookback window always has enough history even at the start of
    # the test period.
    spot_n50 = build_spot_series(df_n50_raw)
    spot_bnf = build_spot_series(df_bnf_raw)
    print(f"  Spot series — N50: {len(spot_n50)} days, "
          f"BNF: {len(spot_bnf)} days")

    # ── Stage 2 & 3: Build ρ grids ────────────────────────────────────────
    print(f"\n{sep}\nSTAGE 2 & 3: Extended phi grid → ρ_t\n{sep}")
    rho_df_n50 = build_daily_rho(df_n50, SYM_N50)
    rho_df_bnf = build_daily_rho(df_bnf, SYM_BNF)

    rho_df_n50.to_csv(os.path.join(OUTPUT_DIR, "rho_grid_n50.csv"))
    rho_df_bnf.to_csv(os.path.join(OUTPUT_DIR, "rho_grid_bnf.csv"))
    print("  Saved rho_grid_n50.csv + rho_grid_bnf.csv")

    # ── Stage 4: Date splits ──────────────────────────────────────────────
    print(f"\n{sep}\nSTAGE 4: Date splits\n{sep}")
    splits_n50 = split_dates(rho_df_n50)
    splits_bnf = split_dates(rho_df_bnf)

    for sym, splits in [(SYM_N50, splits_n50), (SYM_BNF, splits_bnf)]:
        for period, df in splits.items():
            print(f"  [{sym}] {period:10s}: {len(df)} days  "
                  f"{df.index[0].date() if len(df) > 0 else 'N/A'} → "
                  f"{df.index[-1].date() if len(df) > 0 else 'N/A'}")

    # ── Stage 5 & 6: Three training configurations ────────────────────────
    print(f"\n{sep}\nSTAGE 5 & 6: Training configurations + Evaluation\n{sep}")

    # carry_fwd = old persistence benchmark (retained for comparison)
    # bshv      = new true Black-Scholes historical-volatility benchmark
    rmse_results   = {"bshv": {}, "n50": {}, "bnf": {}, "n50_bnf": {}}
    all_result_dfs = {}   # keyed by (train_label, test_sym, test_period)

    for train_label, train_n50_df, train_bnf_df in [
        ("N50",     splits_n50["train"], None),
        ("BNF",     None,                splits_bnf["train"]),
        ("N50+BNF", splits_n50["train"], splits_bnf["train"]),
    ]:
        print(f"\n{sep}")
        print(f"TRAINING CONFIGURATION: {train_label}")
        print(sep)

        # Assemble training ρ matrix
        if train_label == "N50":
            rho_train_df = splits_n50["train"]
        elif train_label == "BNF":
            rho_train_df = splits_bnf["train"]
        else:
            rho_train_df = pd.concat(
                [splits_n50["train"], splits_bnf["train"]]
            ).sort_index()

        print(f"\n  Training on {len(rho_train_df)} day-curves ({train_label})")

        print(f"\n  STAGE 5: Training Joint Ridge model (with α grid search)")
        models, X_tr, Y_tr, meta_tr = train_ridge_models(rho_train_df)
        print(f"  Selected α = {models['joint']['alpha']}")

        rho_hist_n50 = rho_df_n50
        rho_hist_bnf = rho_df_bnf

        def _run_eval(test_rho_df, rho_hist, sym_label, period_label):
            lbl = (f"train={train_label} → "
                   f"test={sym_label} {period_label}")
            return evaluate_ridge(models, rho_hist, test_rho_df, lbl)

        print(f"\n  STAGE 6: Normalised price RMSE")
        r_n50_typ  = _run_eval(splits_n50["typical"],  rho_hist_n50,
                                SYM_N50, "typical")
        r_n50_atyp = _run_eval(splits_n50["atypical"], rho_hist_n50,
                                SYM_N50, "atypical")
        r_bnf_typ  = _run_eval(splits_bnf["typical"],  rho_hist_bnf,
                                SYM_BNF, "typical")
        r_bnf_atyp = _run_eval(splits_bnf["atypical"], rho_hist_bnf,
                                SYM_BNF, "atypical")

        rkey = {"N50": "n50", "BNF": "bnf", "N50+BNF": "n50_bnf"}[train_label]
        rmse_results[rkey] = {
            "n50_typ":  rmse_scalar(r_n50_typ),
            "n50_atyp": rmse_scalar(r_n50_atyp),
            "bnf_typ":  rmse_scalar(r_bnf_typ),
            "bnf_atyp": rmse_scalar(r_bnf_atyp),
        }

        for lbl, df_res in [
            (f"{rkey}_n50_typical",  r_n50_typ),
            (f"{rkey}_n50_atypical", r_n50_atyp),
            (f"{rkey}_bnf_typical",  r_bnf_typ),
            (f"{rkey}_bnf_atypical", r_bnf_atyp),
        ]:
            if df_res is not None and len(df_res) > 0:
                df_to_save = df_res.drop(columns=["rho_actual", "rho_pred"], errors="ignore")
                df_to_save.to_csv(
                    os.path.join(OUTPUT_DIR, f"results_{lbl}.csv"),
                    index=False
                )

        all_result_dfs[(train_label, SYM_N50, "typical")]  = r_n50_typ
        all_result_dfs[(train_label, SYM_N50, "atypical")] = r_n50_atyp
        all_result_dfs[(train_label, SYM_BNF, "typical")]  = r_bnf_typ
        all_result_dfs[(train_label, SYM_BNF, "atypical")] = r_bnf_atyp

    # ── Black-Scholes Historical Volatility benchmark ────────────────
    print(f"\n{sep}\nBLACK-SCHOLES HISTORICAL VOLATILITY BENCHMARK "
          f"(window={HV_WINDOW} days)\n{sep}")
    rmse_results["bshv"] = {
        "n50_typ":  evaluate_bshv_benchmark(
            spot_n50, splits_n50["typical"],  "N50 typical"),
        "n50_atyp": evaluate_bshv_benchmark(
            spot_n50, splits_n50["atypical"], "N50 atypical"),
        "bnf_typ":  evaluate_bshv_benchmark(
            spot_bnf, splits_bnf["typical"],  "BNF typical"),
        "bnf_atyp": evaluate_bshv_benchmark(
            spot_bnf, splits_bnf["atypical"], "BNF atypical"),
    }

    # ── RMSE table ────────────────────────────────────────────────────────
    df_table = build_rmse_table(rmse_results)
    print_rmse_table(df_table)
    df_table.to_csv(os.path.join(OUTPUT_DIR, "rmse_table_ridge.csv"))

    # ── Diagnostic plots ──────────────────────────────────────────────────
    print(f"\n{sep}\nDIAGNOSTIC PLOTS\n{sep}")
    plot_rnd_diagnostics(rho_df_n50, SYM_N50)
    plot_rnd_diagnostics(rho_df_bnf, SYM_BNF)

    for train_label in ["N50", "BNF", "N50+BNF"]:
        for sym in [SYM_N50, SYM_BNF]:
            typ_df  = all_result_dfs.get((train_label, sym, "typical"),
                                          pd.DataFrame())
            atyp_df = all_result_dfs.get((train_label, sym, "atypical"),
                                          pd.DataFrame())
            if len(typ_df) > 0 and len(atyp_df) > 0:
                plot_result_diagnostics(sym, train_label, typ_df, atyp_df)
                plot_rho_regression_diagnostics(sym, train_label, typ_df, atyp_df)

    return df_table, rmse_results


# ════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    BASE         = "~/Documents/MSc Thesis/Code/Formal Code/Datasets/"
    filepath_n50 = BASE + "master_NIFTY_CE.csv"
    filepath_bnf = BASE + "master_BANKNIFTY_CE.csv"

    df_table, rmse_results = run_ridge_pipeline(filepath_n50, filepath_bnf)
    print(f"\nDone!  All outputs saved to {OUTPUT_DIR}")
