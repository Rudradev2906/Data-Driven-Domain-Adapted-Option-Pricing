"""
Functional Data Analysis (FDA) Pipeline for NIFTY & BANKNIFTY Options
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.interpolate import interp1d, BSpline, make_lsq_spline
from sklearn.metrics import mean_squared_error
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator
import warnings
import os
warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
OUTPUT_DIR = "./fda_complete_outputs/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Grid & domain configuration ───────────────────────────────────────────────
MONEYNESS_LOW   = 0.70
MONEYNESS_HIGH  = 1.30
N_GRID          = 30
M_GRID          = np.linspace(MONEYNESS_LOW, MONEYNESS_HIGH, N_GRID)
DELTA_M         = M_GRID[1] - M_GRID[0]

# B-spline parameters (Step 1 of the PDF)
BSPLINE_ORDER   = 4          # cubic splines (order = degree + 1)
N_BSPLINE_BASIS = 15         # number of basis functions; controls flexibility
# Smoothing parameter lambda for the roughness penalty.  A moderate value
# ensures the B-spline is smooth enough for stable second-derivative
# computation while still tracking the smile faithfully.
SMOOTH_LAMBDA   = 1e-3

# FPCA parameters
K_COMPONENTS    = 3         # number of FPC components to retain (Steps 4-7)
# In practice we would choose K by the proportion-of-variance-explained (PVE)
# criterion; 5 components typically capture >95% of RND variation.
PVE_THRESHOLD   = 0.95       # alternative automatic selection criterion

# VAR forecast parameters (Step 7)
VAR_LAGS        = 5          # lookback p for the VAR(p) on score vectors

# Gauss-Laguerre quadrature nodes for the pricing integral (Step 8)
GL_NODES        = 32

# Market parameters
TAU_TARGET      = 30
RISK_FREE_RATE  = 0.065
TRADING_DAYS    = 252

# ── Date boundaries ───────────────────────────────────────────────────────────
TRAIN_START         = pd.Timestamp("2015-01-01")
TRAIN_END           = pd.Timestamp("2019-08-31")
TYPICAL_TEST_START  = pd.Timestamp("2019-09-01")
TYPICAL_TEST_END    = pd.Timestamp("2019-12-31")
ATYPICAL_TEST_START = pd.Timestamp("2020-01-01")
ATYPICAL_TEST_END   = pd.Timestamp("2020-04-30")

SYM_N50 = "NIFTY"
SYM_BNF = "BANKNIFTY"

print(f"FDA grid: {N_GRID} points, m ∈ [{MONEYNESS_LOW}, {MONEYNESS_HIGH}], "
      f"Δm = {DELTA_M:.6f}")
print(f"B-spline: order={BSPLINE_ORDER}, n_basis={N_BSPLINE_BASIS}, λ={SMOOTH_LAMBDA}")
print(f"FPCA: K={K_COMPONENTS} components, VAR lags={VAR_LAGS}")


# ════════════════════════════════════════════════════════════════════════════
# STAGE 1: DATA LOADING & FILTERING
# ════════════════════════════════════════════════════════════════════════════

def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 1e-6:
        return float(np.maximum(S - K, 0.0))
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def calculate_implied_vol(market_price: float, S: float, K: float,
                           T: float, r: float) -> float:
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


def load_data(filepath: str, symbol: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, parse_dates=["TIMESTAMP", "EXPIRY_DT"])
    df.columns = df.columns.str.strip().str.upper()
    df = df[df["SYMBOL"] == symbol].copy()
    if len(df) == 0:
        raise ValueError(f"No rows found for symbol='{symbol}' in {filepath}")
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
    results = []
    for date, grp in df.groupby("TIMESTAMP"):
        expiry_taus = grp.groupby("EXPIRY_DT")["tau"].first()
        best_expiry = (expiry_taus - tau_target).abs().idxmin()
        if abs(expiry_taus[best_expiry] - tau_target) <= tau_tol:
            results.append(grp[grp["EXPIRY_DT"] == best_expiry])
    filtered = pd.concat(results)
    sym = df["SYMBOL"].iloc[0]
    print(f"  [{sym}] tau≈{tau_target} filter: {len(filtered):,} rows, "
          f"{filtered['TIMESTAMP'].nunique()} trading days")
    return filtered


# ════════════════════════════════════════════════════════════════════════════
# STEP 1: B-SPLINE SMOOTHING IN IV SPACE → ANALYTICAL rho_t
# ════════════════════════════════════════════════════════════════════════════

def _build_bspline_basis_matrix(m_obs: np.ndarray,
                                 m_eval: np.ndarray,
                                 n_basis: int = N_BSPLINE_BASIS,
                                 order: int = BSPLINE_ORDER):
    """
    Build the design matrix Phi (len(m_obs) × n_basis) and evaluation matrix
    Phi_eval (len(m_eval) × n_basis) for a B-spline basis with interior knots
    placed at uniform quantiles of m_obs.

    Returns (Phi_obs, Phi_eval, Phi_eval_d2, t_knots) where Phi_eval_d2 is
    the matrix of second derivatives evaluated on m_eval — this is B"(m)
    needed to recover rho analytically.
    """
    n_interior = n_basis - order          # number of interior knot spans
    # Knots: clamped (repeated boundary knots) + interior quantile knots
    interior_knots = np.quantile(
        m_obs, np.linspace(0, 1, n_interior + 2)[1:-1]
    ) if n_interior > 0 else np.array([])
    t_knots = np.concatenate([
        np.repeat(MONEYNESS_LOW,  order),
        interior_knots,
        np.repeat(MONEYNESS_HIGH, order),
    ])

    # Evaluate each basis function and its 2nd derivative on the grids
    Phi_obs  = np.zeros((len(m_obs),  n_basis))
    Phi_eval = np.zeros((len(m_eval), n_basis))
    Phi_d2   = np.zeros((len(m_eval), n_basis))

    for ell in range(n_basis):
        # Coefficient vector: 1 at position ell, 0 elsewhere
        c = np.zeros(n_basis)
        c[ell] = 1.0
        spl    = BSpline(t_knots, c, order - 1)   # scipy BSpline (0-indexed degree)
        spl_d2 = spl.derivative(2)
        Phi_obs[:, ell]  = spl(m_obs)
        Phi_eval[:, ell] = spl(m_eval)
        Phi_d2[:, ell]   = spl_d2(m_eval)

    return Phi_obs, Phi_eval, Phi_d2, t_knots


def _penalty_matrix(t_knots: np.ndarray,
                     n_basis: int,
                     order: int,
                     m_fine: np.ndarray) -> np.ndarray:
    """
    Build the roughness penalty matrix Omega (n_basis x n_basis) with
    Omega_{ll'} = integral_T B"_l(m) B"_l'(m) dm, approximated by
    the trapezoid rule on a fine grid.
    """
    # Evaluate all second derivatives on the fine grid
    Phi_d2_fine = np.zeros((len(m_fine), n_basis))
    for ell in range(n_basis):
        c = np.zeros(n_basis)
        c[ell] = 1.0
        spl    = BSpline(t_knots, c, order - 1)
        spl_d2 = spl.derivative(2)
        Phi_d2_fine[:, ell] = spl_d2(m_fine)
    # Omega = integral B''(m) B''(m)^T dm  ≈  Phi_d2^T diag(dm) Phi_d2
    dm_fine = np.diff(m_fine)
    # trapezoid: (f[i] + f[i+1])/2 * dm
    mid = 0.5 * (Phi_d2_fine[:-1] + Phi_d2_fine[1:])  # (n_fine-1, n_basis)
    Omega = (mid * dm_fine[:, None]).T @ mid           # (n_basis, n_basis)
    return Omega


def build_rho_bspline(grp: pd.DataFrame,
                       r: float = RISK_FREE_RATE,
                       lam: float = SMOOTH_LAMBDA,
                       n_basis: int = N_BSPLINE_BASIS,
                       order: int = BSPLINE_ORDER) -> np.ndarray | None:
    """
    Step 1 — for a single day's option chain `grp`:

    (a) Compute implied vols for all observed strikes.
    (b) Fit a penalised B-spline to the IV smile in moneyness space.
    (c) Reprice at the 30 grid points to get phi_hat(m).
    (d) Fit a second penalised B-spline to phi_hat on the grid.
    (e) Recover rho_t analytically via the second derivative:
            rho_t(m) = (1 / (S * e^{-r*tau})) * c_hat^T B''(m)

    Returns the 30-vector rho_t evaluated at M_GRID, or None on failure.
    """
    grp = grp.sort_values("moneyness").drop_duplicates(subset="moneyness")
    if len(grp) < max(order + 2, 6):
        return None

    S   = grp["SPOT_PR"].iloc[0]
    tau = grp["tau"].iloc[0]
    T   = tau / 365.0
    phi = np.where(
        (grp["CLOSE"].isna()) | (grp["CLOSE"] <= 0),
        grp["SETTLE_PR"], grp["CLOSE"]
    )

    # ── (a) IV extraction ────────────────────────────────────────────────────
    grp = grp.copy()
    grp["IV"] = [
        calculate_implied_vol(p, S, K, T, r)
        for p, K in zip(phi, grp["STRIKE_PR"])
    ]
    grp = grp.dropna(subset=["IV"])
    if len(grp) < max(order + 2, 6):
        return None

    # ── (b) B-spline on IV smile ─────────────────────────────────────────────
    m_obs = grp["moneyness"].values
    iv_obs = grp["IV"].values

    # Clamp observed moneyness to grid range to avoid extrapolation issues
    valid = (m_obs >= MONEYNESS_LOW) & (m_obs <= MONEYNESS_HIGH)
    m_obs, iv_obs = m_obs[valid], iv_obs[valid]
    if len(m_obs) < max(order + 2, 6):
        return None

    try:
        m_fine = np.linspace(MONEYNESS_LOW, MONEYNESS_HIGH, 200)
        Phi_obs, Phi_eval, _, t_knots = _build_bspline_basis_matrix(
            m_obs, m_fine, n_basis, order
        )
        Omega  = _penalty_matrix(t_knots, n_basis, order, m_fine)

        # Penalised least squares: c_hat = (Phi^T Phi + lambda*Omega)^{-1} Phi^T y
        A      = Phi_obs.T @ Phi_obs + lam * Omega
        b_vec  = Phi_obs.T @ iv_obs
        c_iv   = np.linalg.solve(A, b_vec)

        # ── (c) Reprice at M_GRID via the smooth IV surface ──────────────────
        _, Phi_grid, _, _ = _build_bspline_basis_matrix(
            m_obs, M_GRID, n_basis, order
        )
        iv_grid = Phi_grid @ c_iv
        iv_grid = np.maximum(iv_grid, 1e-4)      # floor at near-zero

        phi_grid = np.array([
            bs_call_price(S, m * S, T, r, sig)
            for m, sig in zip(M_GRID, iv_grid)
        ])
        if np.any(phi_grid < 0) or np.any(~np.isfinite(phi_grid)):
            return None

        # ── (d) B-spline on repriced call prices on M_GRID ───────────────────
        # We now fit the smooth phi_hat(m) curve via B-spline on M_GRID itself.
        Phi_grid_sq, Phi_eval_grid, Phi_d2_grid, t_knots2 = \
            _build_bspline_basis_matrix(M_GRID, M_GRID, n_basis, order)
        Omega2  = _penalty_matrix(t_knots2, n_basis, order,
                                   np.linspace(MONEYNESS_LOW, MONEYNESS_HIGH, 200))
        A2      = Phi_grid_sq.T @ Phi_grid_sq + lam * Omega2
        b2      = Phi_grid_sq.T @ phi_grid
        c_phi   = np.linalg.solve(A2, b2)

        # ── (e) Analytical second derivative → rho_t ─────────────────────────
        # phi_hat(m) = c_phi^T B(m), so d^2 phi_hat/dm^2 = c_phi^T B''(m)
        d2_phi  = Phi_d2_grid @ c_phi       # shape (N_GRID,)

        tau_years = tau / TRADING_DAYS
        scale     = 1.0 / (S * np.exp(-r * tau_years))
        rho_t     = scale * d2_phi

    except (np.linalg.LinAlgError, ValueError):
        return None

    if np.any(~np.isfinite(rho_t)):
        return None

    return rho_t


def build_daily_rho_bspline(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Apply build_rho_bspline to every trading day and collect results into
    a (T x 30) DataFrame indexed by date — the functional data sample
    {rho_1, ..., rho_T}.
    """
    records = {}
    n_fail  = 0
    for date, grp in df.groupby("TIMESTAMP"):
        rho_t = build_rho_bspline(grp)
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
    print(f"  [{symbol}] B-spline rho: {len(rho_df)} days "
          f"({n_fail} failed / skipped)")
    return rho_df


# ════════════════════════════════════════════════════════════════════════════
# STEPS 2–3: MEAN FUNCTION & COVARIANCE OPERATOR
# ════════════════════════════════════════════════════════════════════════════

def compute_mean_function(rho_train: np.ndarray) -> np.ndarray:
    """
    Step 2: mu_hat(m) = (1/T) sum_t rho_t(m).
    rho_train has shape (T_train, N_GRID).
    Returns mu_hat of shape (N_GRID,).
    """
    return rho_train.mean(axis=0)


def compute_covariance_operator(rho_train: np.ndarray,
                                 mu_hat: np.ndarray) -> np.ndarray:
    """
    Step 3: K_hat(m, m') = (1/T) sum_t [rho_t(m) - mu(m)][rho_t(m') - mu(m')].
    Returns K_hat of shape (N_GRID, N_GRID) — the discretised covariance
    operator, analogous to the sample covariance matrix in multivariate PCA.
    """
    centred = rho_train - mu_hat           # (T, N_GRID)
    K_hat   = (centred.T @ centred) / len(rho_train)
    return K_hat


# ════════════════════════════════════════════════════════════════════════════
# STEP 5: FPCA — SOLVE THE 30x30 EIGENVALUE PROBLEM
# ════════════════════════════════════════════════════════════════════════════

def run_fpca(K_hat: np.ndarray,
             k_components: int = K_COMPONENTS,
             pve_threshold: float = PVE_THRESHOLD):
    """
    Step 5: solve the eigenvalue problem for K_hat (N_GRID x N_GRID).

    Since K_hat is symmetric positive semi-definite, we use numpy's
    eigh (symmetric solver) which returns real eigenvalues sorted ascending.
    We reverse to get descending order (lambda_1 >= lambda_2 >= ...).

    Also selects K automatically by PVE if k_components would explain
    less than pve_threshold of total variance — takes the max of the
    two criteria so that at least k_components are always kept.

    Returns:
        eigenvalues  : (K,) array, lambda_1 >= ... >= lambda_K
        eigenfunctions: (N_GRID, K) array, columns are phi_1, ..., phi_K
        pve          : proportion of variance explained by K components
        k_auto       : automatically selected K from PVE criterion
    """
    eigenvalues_all, eigenvectors_all = np.linalg.eigh(K_hat)

    # Reverse: largest eigenvalue first
    idx            = np.argsort(eigenvalues_all)[::-1]
    eigenvalues_all = eigenvalues_all[idx]
    eigenvectors_all = eigenvectors_all[:, idx]

    # Clip near-zero or negative eigenvalues (numerical noise)
    eigenvalues_all = np.maximum(eigenvalues_all, 0.0)

    total_var  = eigenvalues_all.sum()
    cum_pve    = np.cumsum(eigenvalues_all) / (total_var + 1e-15)
    k_auto     = int(np.searchsorted(cum_pve, pve_threshold)) + 1
    k_use      = max(k_components, k_auto)
    k_use      = min(k_use, N_GRID)

    eigenvalues    = eigenvalues_all[:k_use]
    eigenfunctions = eigenvectors_all[:, :k_use]   # (N_GRID, K)
    pve            = float(eigenvalues.sum() / (total_var + 1e-15))

    print(f"    FPCA: using K={k_use} components "
          f"(manual={k_components}, PVE-auto={k_auto}), "
          f"PVE={pve:.4f}")
    for k in range(k_use):
        print(f"      λ_{k+1} = {eigenvalues[k]:.6f}  "
              f"(cumPVE={cum_pve[k]:.4f})")

    return eigenvalues, eigenfunctions, pve, k_use


# ════════════════════════════════════════════════════════════════════════════
# STEP 6: COMPUTE FPC SCORES
# ════════════════════════════════════════════════════════════════════════════

def compute_scores(rho_matrix: np.ndarray,
                   mu_hat: np.ndarray,
                   eigenfunctions: np.ndarray) -> np.ndarray:
    """
    Step 6: xi_{tk} = <rho_t - mu_hat, phi_k>
                        ≈ sum_j (rho_t(m_j) - mu(m_j)) * phi_k(m_j) * Delta_m

    Approximated by the trapezoid rule on M_GRID.
    rho_matrix has shape (T, N_GRID); eigenfunctions has shape (N_GRID, K).
    Returns scores of shape (T, K).
    """
    centred = rho_matrix - mu_hat          # (T, N_GRID)
    # Trapezoid weights (Delta_m is uniform here so weights = Delta_m except
    # half-weight at the two endpoints — standard trapezoid rule)
    weights = np.ones(N_GRID) * DELTA_M
    weights[0]  *= 0.5
    weights[-1] *= 0.5                     # (N_GRID,)

    # xi_{tk} = sum_j centred_{tj} * phi_k(m_j) * w_j
    # = (centred * weights) @ eigenfunctions
    scores = (centred * weights) @ eigenfunctions   # (T, K)
    return scores


# ════════════════════════════════════════════════════════════════════════════
# STEP 7: VAR(p) FORECAST OF SCORE VECTORS
# ════════════════════════════════════════════════════════════════════════════

def fit_var(scores: np.ndarray, lags: int = VAR_LAGS):
    """
    Fit a Vector AutoRegression VAR(p) model to the K-dimensional score
    time series xi_1, ..., xi_T.

    The VAR(p) model is:
        xi_t = A_1 xi_{t-1} + ... + A_p xi_{t-p} + epsilon_t

    We stack the lagged predictors into a design matrix and solve via OLS
    (ridge-stabilised to handle near-collinearity among scores).

    Returns the fitted coefficient matrix B of shape (K*lags + 1, K) and 
    the companion form needed for one-step-ahead forecasting.
    """
    T, K = scores.shape
    X_rows, Y_rows = [], []
    
    # X[t] = [1, xi_{t-1}, ..., xi_{t-p}]
    # Y[t] = xi_t
    for t in range(lags, T):
        lag_block = scores[t - lags : t][::-1].ravel()  # most recent (t-1) first
        X_rows.append(np.concatenate([[1.0], lag_block]))
        Y_rows.append(scores[t])

    X_mat = np.array(X_rows)    # (T - lags,  1 + K*lags)
    Y_mat = np.array(Y_rows)    # (T - lags,  K)

    # Ridge-stabilised OLS: B = (X^T X + delta I)^{-1} X^T Y
    delta = 1e-6
    A     = X_mat.T @ X_mat + delta * np.eye(X_mat.shape[1])
    B     = np.linalg.solve(A, X_mat.T @ Y_mat)    # (1 + K*lags, K)

    return B, lags


def forecast_scores_one_step(scores: np.ndarray,
                               B: np.ndarray,
                               lags: int) -> np.ndarray:
    """
    Given fitted VAR coefficients B and the most recent `lags` score vectors
    (up to t-1), produce the forecast for today (xi_t).
    """
    lag_block = scores[-lags:][::-1].ravel()         # (K*lags,)
    x_new     = np.concatenate([[1.0], lag_block])   # (1 + K*lags,)
    return x_new @ B                                 # (K,)


def forecast_scores_rolling(scores_all: np.ndarray,
                              train_mask: np.ndarray,
                              test_dates: np.ndarray,
                              all_dates: np.ndarray,
                              lags: int = VAR_LAGS) -> dict:
    """
    Rolling one-step-ahead forecast: for each day t in the test set, the
    VAR is fitted on all data up to day t-1 (expanding window from training
    end), and then used to forecast the scores for day t.

    Returns a dict mapping date -> forecasted score vector (K-dim).
    """
    forecasts   = {}
    all_dates_t = pd.DatetimeIndex(all_dates)

    for test_date in test_dates:
        # All dates strictly before this test date
        past_mask = all_dates_t < pd.Timestamp(test_date)
        scores_past = scores_all[past_mask]

        if len(scores_past) < lags + 2:
            continue
        try:
            B, _ = fit_var(scores_past, lags=lags)
            xi_hat = forecast_scores_one_step(scores_past, B, lags)
            forecasts[pd.Timestamp(test_date)] = xi_hat
        except (np.linalg.LinAlgError, ValueError):
            continue

    return forecasts


# ════════════════════════════════════════════════════════════════════════════
# STEP 8: RECONSTRUCT RND & COMPUTE NORMALISED OPTION PRICE
# ════════════════════════════════════════════════════════════════════════════

def reconstruct_rho(xi_hat: np.ndarray,
                     mu_hat: np.ndarray,
                     eigenfunctions: np.ndarray) -> np.ndarray:
    """
    Step 7 reconstruction:
        rho_hat_{t}(m) = mu_hat(m) + sum_k xi_{t,k} * phi_k(m)
    """
    return mu_hat + eigenfunctions @ xi_hat      # (N_GRID,)


def normalised_option_price(rho: np.ndarray,
                             m0: float = 1.0,
                             n_nodes: int = GL_NODES) -> float:
    """
    Step 8: normalised ATM call price via Gauss-Laguerre quadrature.
    """
    # ── PCHIP interpolant of ρ; NaN outside domain → zero ───────────────
    rho_interp = PchipInterpolator(M_GRID, rho, extrapolate=False)

    def rho_at(m_arr: np.ndarray) -> np.ndarray:
        vals = rho_interp(m_arr)
        return np.where(np.isnan(vals), 0.0, np.maximum(vals, 0.0))

    # ── Scale std-dev of ρ over M_GRID ───────────────────────────────
    # np.trapz is adequate here — we only need a rough location/scale estimate.
    mean_m = float(np.trapezoid(M_GRID * rho, M_GRID))
    var_m  = float(np.trapezoid((M_GRID - mean_m) ** 2 * rho, M_GRID))
    lam    = max(np.sqrt(max(var_m, 0.0)), 1e-3)

    # ── Gauss-Laguerre nodes and weights ─────────────────────────────────
    nodes, weights = np.polynomial.laguerre.laggauss(n_nodes)

    # ── Evaluate f(u) at GL nodes ─────────────
    m_nodes = m0 + lam * nodes
    f_vals  = nodes * rho_at(m_nodes) * np.exp(nodes)

    # ── Quadrature sum and scale-back ─────────────────────────────────────
    integral = lam ** 2 * float(np.dot(weights, f_vals))

    return max(integral, 0.0) * 100.0


# ════════════════════════════════════════════════════════════════════════════
# FULL EVALUATION PIPELINE FOR ONE SYMBOL PAIR
# ════════════════════════════════════════════════════════════════════════════

def _date_mask(dates: pd.DatetimeIndex,
               start: pd.Timestamp,
               end: pd.Timestamp) -> np.ndarray:
    return (dates >= start) & (dates <= end)


def evaluate_fda(rho_df_train_source: pd.DataFrame,
                  rho_df_test_source:  pd.DataFrame,
                  mu_hat:              np.ndarray,
                  eigenfunctions:      np.ndarray,
                  k_use:               int,
                  scores_all:          np.ndarray,
                  all_dates:           pd.DatetimeIndex,
                  label:               str) -> pd.DataFrame:
    """
    For each date in the test window (derived from rho_df_test_source), produce:
      1. The rolling one-step-ahead VAR forecast of xi_t from all past data.
      2. Reconstruct rho_hat(t) via the KL expansion.
      3. Compute both the actual and predicted normalised option prices.
      4. Return a day-level DataFrame with actual, predicted, and error columns.

    The 'actual' normalised price is computed from rho_df_test_source directly
    (the observed rho on that test day), so it is always symbol-specific.
    """
    test_dates = rho_df_test_source.index
    records    = []

    # Precompute actual normalised prices for all test dates
    for date in test_dates:
        rho_actual = rho_df_test_source.loc[date].values

        xi_hat = None
        # Rolling forecast: use all data strictly before this date
        past_mask    = all_dates < date
        scores_past  = scores_all[past_mask]

        if len(scores_past) < VAR_LAGS + 2:
            continue
        try:
            B_fit, _ = fit_var(scores_past, lags=VAR_LAGS)
            xi_hat   = forecast_scores_one_step(scores_past, B_fit, VAR_LAGS)
        except (np.linalg.LinAlgError, ValueError):
            continue

        if xi_hat is None:
            continue

        rho_pred = reconstruct_rho(xi_hat, mu_hat, eigenfunctions)

        actual_price    = normalised_option_price(rho_actual)
        predicted_price = normalised_option_price(rho_pred)

        records.append({
            "date":                 date,
            "actual_norm_price":    actual_price,
            "predicted_norm_price": predicted_price,
            "error":                actual_price - predicted_price,
        })

    df_out = pd.DataFrame(records)
    if len(df_out) == 0:
        print(f"    [{label}] No complete days found.")
        return df_out

    rmse = float(np.sqrt(mean_squared_error(df_out["actual_norm_price"],
                                             df_out["predicted_norm_price"])))
    print(f"    {label:<55} N={len(df_out):>4}  RMSE={rmse:.4f}")
    return df_out


def rmse_scalar(df: pd.DataFrame) -> float:
    if df is None or len(df) == 0:
        return float("nan")
    return float(np.sqrt(mean_squared_error(df["actual_norm_price"],
                                             df["predicted_norm_price"])))


# ════════════════════════════════════════════════════════════════════════════
# RMSE TABLE
# ════════════════════════════════════════════════════════════════════════════

def build_rmse_table(rmse_results: dict) -> pd.DataFrame:
    """
    RMSE table mirroring the paper's 4-column layout.
    rmse_results keys: "bsm", "n50", "bnf", "n50_bnf"
    Each maps to a dict with keys: "n50_typ", "n50_atyp", "bnf_typ", "bnf_atyp"
    """
    col_order  = ["n50_typ", "n50_atyp", "bnf_typ", "bnf_atyp"]
    col_multi  = {
        "n50_typ":  ("Test - N50", "Typical"),
        "n50_atyp": ("Test - N50", "Atypical"),
        "bnf_typ":  ("Test - BNF", "Typical"),
        "bnf_atyp": ("Test - BNF", "Atypical"),
    }
    row_order  = ["n50", "bnf", "n50_bnf"]
    row_labels = {
        "n50":     ("N50",     "FDA (VAR)"),
        "bnf":     ("BNF",     "FDA (VAR)"),
        "n50_bnf": ("N50+BNF", "FDA (VAR)"),
    }
    rows = []
    for rk in row_order:
        sym_lbl, approach_lbl = row_labels[rk]
        row = {"Symbol(s) of Training data": sym_lbl, "Approach": approach_lbl}
        for ck in col_order:
            val = rmse_results.get(rk, {}).get(ck, float("nan"))
            row[col_multi[ck]] = round(val, 4) if np.isfinite(val) else "N/A"
        rows.append(row)

    df = pd.DataFrame(rows)
    df.set_index(["Symbol(s) of Training data", "Approach"], inplace=True)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def print_rmse_table(df_table: pd.DataFrame):
    print("\n" + "="*72)
    print("  RMSEs of normalised option price prediction — FDA (VAR on FPC scores)")
    print("="*72)
    print(df_table.to_string())
    print("="*72)


def save_latex_table(df_table: pd.DataFrame, path: str):
    latex = df_table.to_latex(
        multicolumn=True, multirow=True,
        float_format="%.4f",
        caption=(
            "RMSEs of normalised option price prediction models "
            "using Functional Data Analysis (VAR on FPC scores)"
        ),
        label="tab:fda_rmse"
    )
    with open(path, "w") as f:
        f.write(latex)
    print(f"  LaTeX table saved → {path}")


# ════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC PLOTS
# ════════════════════════════════════════════════════════════════════════════

def plot_fpca_diagnostics(eigenvalues: np.ndarray,
                           eigenfunctions: np.ndarray,
                           mu_hat: np.ndarray,
                           rho_train: np.ndarray,
                           symbol: str,
                           train_label: str):
    """
    FDA-specific diagnostic: plots the mean function, the first K eigenfunctions
    (which represent modes of RND variation), and the PVE scree plot.
    """
    import matplotlib.pyplot as plt

    K = eigenfunctions.shape[1]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"FPCA Diagnostics — trained on {train_label}, tested on {symbol}",
        fontsize=13
    )

    # ── Mean function + ±1 std band ───────────────────────────────────────────
    ax = axes[0]
    rho_std = rho_train.std(axis=0)
    ax.plot(M_GRID, mu_hat, color="steelblue", linewidth=2, label="Mean ρ(m)")
    ax.fill_between(M_GRID, mu_hat - rho_std, mu_hat + rho_std,
                    alpha=0.25, color="steelblue", label="±1 std")
    ax.set_title("Mean Function μ̂(m)")
    ax.set_xlabel("Moneyness m")
    ax.set_ylabel("ρ(m)")
    ax.axvline(1.0, color="gray", linestyle="--", alpha=0.5, label="ATM")
    ax.legend(fontsize=8)

    # ── First min(K, 4) eigenfunctions ────────────────────────────────────────
    ax = axes[1]
    colors = ["steelblue", "firebrick", "seagreen", "darkorange", "purple"]
    for k in range(min(K, 5)):
        lv = eigenvalues[k]
        pve_k = lv / (eigenvalues.sum() + 1e-15)
        ax.plot(M_GRID, eigenfunctions[:, k],
                color=colors[k % len(colors)], linewidth=1.5,
                label=f"φ_{k+1}  (PVE={pve_k:.3f})")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(1.0, color="gray", linestyle=":", alpha=0.5)
    ax.set_title(f"First {min(K, 5)} Eigenfunctions")
    ax.set_xlabel("Moneyness m")
    ax.set_ylabel("φ_k(m)")
    ax.legend(fontsize=7)

    # ── PVE scree plot ────────────────────────────────────────────────────────
    ax = axes[2]
    cum_pve = np.cumsum(eigenvalues) / (eigenvalues.sum() + 1e-15)
    ax.bar(range(1, K + 1), eigenvalues / (eigenvalues.sum() + 1e-15),
           color="steelblue", alpha=0.7, label="Individual PVE")
    ax2 = ax.twinx()
    ax2.plot(range(1, K + 1), cum_pve, color="firebrick",
             marker="o", linewidth=1.5, markersize=4, label="Cumulative PVE")
    ax2.axhline(PVE_THRESHOLD, color="firebrick", linestyle="--",
                linewidth=0.8, alpha=0.6)
    ax2.set_ylabel("Cumulative PVE", color="firebrick")
    ax2.set_ylim(0, 1.05)
    ax.set_title("Scree Plot — Eigenvalue / PVE")
    ax.set_xlabel("Component k")
    ax.set_ylabel("Individual PVE")
    ax.legend(loc="upper left",  fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fname    = f"fpca_diagnostics_{train_label}_{symbol}.png".replace("+", "_")
    out_path = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved FPCA diagnostics → {out_path}")


def plot_result_diagnostics(symbol: str,
                             train_df: pd.DataFrame,
                             typical_df: pd.DataFrame,
                             atypical_df: pd.DataFrame,
                             train_label: str):
    """
    Three-panel plot matching the Ridge_Implementation.py layout:
      1. Q-Q: train vs typical test (actual normalised price)
      2. Q-Q: train vs atypical test (actual normalised price)
      3. Distribution of (actual − predicted) normalised price — both test sets
    """
    import matplotlib.pyplot as plt
    from scipy.stats import kurtosis, skew, norm as scipy_norm

    if len(train_df) == 0 or len(typical_df) == 0 or len(atypical_df) == 0:
        print(f"  Skipping result diagnostics for {symbol} (empty set)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"FDA Diagnostics — trained on {train_label}, tested on {symbol}",
        fontsize=13
    )

    probs   = np.linspace(0, 1, 100)
    train_q = np.quantile(train_df["actual_norm_price"].dropna().values, probs)

    # ── Q-Q: train vs typical ─────────────────────────────────────────────────
    ax = axes[0]
    typ_q = np.quantile(typical_df["actual_norm_price"].dropna().values, probs)
    ax.scatter(train_q, typ_q, s=20, color="steelblue", alpha=0.8,
               label="Quantile pairs")
    lo = min(train_q.min(), typ_q.min())
    hi = max(train_q.max(), typ_q.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="45° line")
    ax.set_title("Q-Q: Train vs Typical Test\n(Normalised Option Price)")
    ax.set_xlabel("Train quantiles")
    ax.set_ylabel("Typical test quantiles")
    ax.legend(fontsize=8)

    # ── Q-Q: train vs atypical ────────────────────────────────────────────────
    ax = axes[1]
    atyp_q = np.quantile(atypical_df["actual_norm_price"].dropna().values, probs)
    ax.scatter(train_q, atyp_q, s=20, color="darkorange", alpha=0.8,
               label="Quantile pairs")
    lo = min(train_q.min(), atyp_q.min())
    hi = max(train_q.max(), atyp_q.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="45° line")
    ax.set_title("Q-Q: Train vs Atypical Test\n(Normalised Option Price)")
    ax.set_xlabel("Train quantiles")
    ax.set_ylabel("Atypical test quantiles")
    ax.legend(fontsize=8)

    # ── Error distribution ────────────────────────────────────────────────────
    ax = axes[2]
    typ_err  = typical_df["error"].dropna().values
    atyp_err = atypical_df["error"].dropna().values

    if len(typ_err) == 0 or len(atyp_err) == 0:
        ax.set_title("Insufficient data for error distribution")
    else:
        bound = np.percentile(np.abs(np.concatenate([typ_err, atyp_err])), 99) * 1.2
        bins  = np.linspace(-bound, bound, 60)

        ax.hist(typ_err,  bins=bins, density=True, alpha=0.55, color="steelblue",
                edgecolor="white", linewidth=0.3,
                label=f"Typical (n={len(typ_err)})")
        ax.hist(atyp_err, bins=bins, density=True, alpha=0.55, color="darkorange",
                edgecolor="white", linewidth=0.3,
                label=f"Atypical (n={len(atyp_err)})")

        x_range = np.linspace(-bound, bound, 300)
        for errs, col in [(typ_err, "steelblue"), (atyp_err, "darkorange")]:
            ax.plot(x_range,
                    scipy_norm.pdf(x_range, errs.mean(), errs.std()),
                    color=col, linewidth=1.5, linestyle="--")

        ax.set_title(
            "Actual − Predicted Normalised Price\n"
            f"Typical:  Kurt={kurtosis(typ_err, fisher=True):.2f}, "
            f"Skew={skew(typ_err):.2f}\n"
            f"Atypical: Kurt={kurtosis(atyp_err, fisher=True):.2f}, "
            f"Skew={skew(atyp_err):.2f}",
            fontsize=9
        )
        ax.set_xlabel("Actual − Predicted normalised option price")
        ax.set_ylabel("Density")
        ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlim(-bound, bound)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fname    = f"fda_result_diagnostics_{train_label}_{symbol}.png".replace("+", "_")
    out_path = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved result diagnostics → {out_path}")


# ════════════════════════════════════════════════════════════════════════════
# HELPER: TRAIN-SET ACTUAL PRICES (for Q-Q reference)
# ════════════════════════════════════════════════════════════════════════════

def compute_train_actuals(rho_df_train: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the actual normalised prices for training days.
    Used as the reference distribution for the Q-Q plots.
    """
    records = []
    for date in rho_df_train.index:
        rho_t = rho_df_train.loc[date].values
        records.append({
            "date":              date,
            "actual_norm_price": normalised_option_price(rho_t),
        })
    return pd.DataFrame(records)


# ════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def run_fda_pipeline(filepath_n50: str, filepath_bnf: str):
    """
    Full FDA pipeline for all three training
    configurations (N50, BNF, N50+BNF) and evaluating on all four test sets.

    Parameters
    ----------
    filepath_n50 : path to the NIFTY CE CSV
    filepath_bnf : path to the BANKNIFTY CE CSV
    """

    # ── Stage 1: Load & filter ────────────────────────────────────────────────
    print("\n" + "="*65)
    print("STAGE 1: Loading & filtering data")
    print("="*65)
    df_n50 = filter_tau(load_data(filepath_n50, SYM_N50))
    df_bnf = filter_tau(load_data(filepath_bnf, SYM_BNF))

    # ── Step 1: B-spline smoothing → daily rho grids ───────────────────
    print("\n" + "="*65)
    print("STEP 1 (PDF): B-spline smoothing → analytical rho_t(m)")
    print("="*65)
    rho_df_n50 = build_daily_rho_bspline(df_n50, SYM_N50)
    rho_df_bnf = build_daily_rho_bspline(df_bnf, SYM_BNF)

    rho_df_n50.to_csv(os.path.join(OUTPUT_DIR, "rho_bspline_n50.csv"))
    rho_df_bnf.to_csv(os.path.join(OUTPUT_DIR, "rho_bspline_bnf.csv"))

    # ── Date masks ────────────────────────────────────────────────────────────
    def split_rho(rho_df: pd.DataFrame):
        idx = rho_df.index
        return {
            "train":    rho_df[_date_mask(idx, TRAIN_START,         TRAIN_END)],
            "typical":  rho_df[_date_mask(idx, TYPICAL_TEST_START,  TYPICAL_TEST_END)],
            "atypical": rho_df[_date_mask(idx, ATYPICAL_TEST_START, ATYPICAL_TEST_END)],
        }

    splits_n50 = split_rho(rho_df_n50)
    splits_bnf = split_rho(rho_df_bnf)

    for sym, sp in [("N50", splits_n50), ("BNF", splits_bnf)]:
        for name, sub in sp.items():
            print(f"  [{sym}] {name:<10}: {len(sub):>4} days")

    # ════════════════════════════════════════════════════════════════════════
    # Run all three training configurations
    # ════════════════════════════════════════════════════════════════════════

    rmse_results = {"n50": {}, "bnf": {}, "n50_bnf": {}}
    all_result_dfs = {}   # keyed by (train_label, test_sym, test_period)

    for train_label, train_n50_df, train_bnf_df in [
        ("N50",     splits_n50["train"], None),
        ("BNF",     None,                splits_bnf["train"]),
        ("N50+BNF", splits_n50["train"], splits_bnf["train"]),
    ]:
        print("\n" + "="*65)
        print(f"TRAINING CONFIGURATION: {train_label}")
        print("="*65)

        # ── Steps 2–3: mean & covariance of the training curves ────────
        if train_label == "N50":
            rho_train_all = train_n50_df.values
        elif train_label == "BNF":
            rho_train_all = train_bnf_df.values
        else:
            # Pooled: concatenate N50 and BNF training curves.
            rho_train_all = np.vstack([train_n50_df.values, train_bnf_df.values])

        print(f"\n  STEP 2 & 3: Mean function & covariance operator "
              f"({len(rho_train_all)} training curves)")
        mu_hat = compute_mean_function(rho_train_all)
        K_hat  = compute_covariance_operator(rho_train_all, mu_hat)

        # ── Steps 4–5: KL truncation & FPCA ────────────────────────────
        print(f"\n  STEP 4 & 5: FPCA on the {N_GRID}×{N_GRID} covariance operator")
        eigenvalues, eigenfunctions, pve, k_use = run_fpca(K_hat)

        # ── Step 6: score vectors for ALL days (train + test) ──────────
        print(f"\n  STEP 6: Computing FPC scores")

        if train_label == "N50":
            full_rho_df_for_scores = rho_df_n50
        elif train_label == "BNF":
            full_rho_df_for_scores = rho_df_bnf
        else:
            # For N50+BNF, we need scores for both symbols.
            # We compute them separately; each test evaluation uses the
            # symbol-appropriate scores for the rolling VAR.
            full_rho_df_for_scores = None   # handled per-symbol below

        def _get_scores_and_dates(rho_df: pd.DataFrame) -> tuple:
            """Project the given rho_df onto the shared eigenfunctions."""
            sc = compute_scores(rho_df.values, mu_hat, eigenfunctions)
            return sc, rho_df.index

        if full_rho_df_for_scores is not None:
            scores_all, all_dates = _get_scores_and_dates(full_rho_df_for_scores)
            print(f"    Score matrix shape: {scores_all.shape}")
        else:
            # Pooled: we'll compute per-symbol scores below
            scores_n50_full, dates_n50_full = _get_scores_and_dates(rho_df_n50)
            scores_bnf_full, dates_bnf_full = _get_scores_and_dates(rho_df_bnf)
            print(f"    N50 score matrix: {scores_n50_full.shape}")
            print(f"    BNF score matrix: {scores_bnf_full.shape}")

        # ── FPCA diagnostic plots ──────────────────────────────────────────────
        # Show mean function, eigenfunctions, and scree plot for this configuration
        sym_for_plot = (SYM_N50 if train_label in ("N50", "N50+BNF") else SYM_BNF)
        plot_fpca_diagnostics(eigenvalues, eigenfunctions, mu_hat,
                               rho_train_all, sym_for_plot, train_label)

        # ── Steps 7–8: Rolling VAR forecast → normalised price RMSE ────
        print(f"\n  STEP 7 & 8: Rolling VAR forecast + normalised price RMSE")

        def _run_eval(test_rho_df, sym_label, period_label, s_all, d_all):
            lbl = f"train={train_label} → test={sym_label} {period_label}"
            return evaluate_fda(
                rho_df_train_source=None,
                rho_df_test_source=test_rho_df,
                mu_hat=mu_hat,
                eigenfunctions=eigenfunctions,
                k_use=k_use,
                scores_all=s_all,
                all_dates=d_all,
                label=lbl
            )

        if train_label == "N50":
            s_n50, d_n50 = scores_all, all_dates
            s_bnf, d_bnf = scores_all, all_dates   # same model applied to BNF
        elif train_label == "BNF":
            s_n50, d_n50 = scores_all, all_dates
            s_bnf, d_bnf = scores_all, all_dates
        else:
            # Pooled: use N50 scores for N50 test, BNF scores for BNF test
            s_n50, d_n50 = scores_n50_full, dates_n50_full
            s_bnf, d_bnf = scores_bnf_full, dates_bnf_full

        r_n50_typ  = _run_eval(splits_n50["typical"],  SYM_N50, "typical",  s_n50, d_n50)
        r_n50_atyp = _run_eval(splits_n50["atypical"], SYM_N50, "atypical", s_n50, d_n50)
        r_bnf_typ  = _run_eval(splits_bnf["typical"],  SYM_BNF, "typical",  s_bnf, d_bnf)
        r_bnf_atyp = _run_eval(splits_bnf["atypical"], SYM_BNF, "atypical", s_bnf, d_bnf)

        # Store RMSE scalars in the results dict
        rkey = {"N50": "n50", "BNF": "bnf", "N50+BNF": "n50_bnf"}[train_label]
        rmse_results[rkey] = {
            "n50_typ":  rmse_scalar(r_n50_typ),
            "n50_atyp": rmse_scalar(r_n50_atyp),
            "bnf_typ":  rmse_scalar(r_bnf_typ),
            "bnf_atyp": rmse_scalar(r_bnf_atyp),
        }

        # Save per-run CSVs
        for lbl, df_res in [
            (f"{rkey}_n50_typical",   r_n50_typ),
            (f"{rkey}_n50_atypical",  r_n50_atyp),
            (f"{rkey}_bnf_typical",   r_bnf_typ),
            (f"{rkey}_bnf_atypical",  r_bnf_atyp),
        ]:
            if df_res is not None and len(df_res) > 0:
                df_res.to_csv(os.path.join(OUTPUT_DIR, f"results_{lbl}.csv"), index=False)

        # Cache for diagnostic plots
        all_result_dfs[(train_label, SYM_N50, "typical")]  = r_n50_typ
        all_result_dfs[(train_label, SYM_N50, "atypical")] = r_n50_atyp
        all_result_dfs[(train_label, SYM_BNF, "typical")]  = r_bnf_typ
        all_result_dfs[(train_label, SYM_BNF, "atypical")] = r_bnf_atyp


    # ── RMSE table ────────────────────────────────────────────────────────────
    df_table = build_rmse_table(rmse_results)
    print_rmse_table(df_table)
    df_table.to_csv(os.path.join(OUTPUT_DIR, "rmse_table_fda.csv"))
    save_latex_table(df_table, os.path.join(OUTPUT_DIR, "rmse_table_fda.tex"))

    # ── Result diagnostic plots ───────────────────────────────────────────────
    print("\n" + "="*65)
    print("DIAGNOSTIC PLOTS")
    print("="*65)

    for train_label in ["N50", "BNF", "N50+BNF"]:
        for sym in [SYM_N50, SYM_BNF]:
            # Use the relevant train-split actual prices as QQ reference
            if sym == SYM_N50:
                train_actuals_df = compute_train_actuals(splits_n50["train"])
            else:
                train_actuals_df = compute_train_actuals(splits_bnf["train"])

            typ_df  = all_result_dfs.get((train_label, sym, "typical"),  pd.DataFrame())
            atyp_df = all_result_dfs.get((train_label, sym, "atypical"), pd.DataFrame())

            if len(typ_df) > 0 and len(atyp_df) > 0:
                plot_result_diagnostics(sym, train_actuals_df, typ_df, atyp_df,
                                         train_label=train_label)

    return df_table, rmse_results


# ════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    BASE         = "~/Documents/MSc Thesis/Code/Formal Code/Datasets/"
    filepath_n50 = BASE + "master_NIFTY_CE.csv"
    filepath_bnf = BASE + "master_BANKNIFTY_CE.csv"

    df_table, rmse_results = run_fda_pipeline(filepath_n50, filepath_bnf)
    print(f"\nDone! All outputs saved to {OUTPUT_DIR}")
