"""
extrap_benchmark_TCSR.py — Thermodynamically-Constrained SR (TC-SR) arm
════════════════════════════════════════════════════════════════════════
Runs the same Phases 1–5 as extrap_benchmark_SR_resumable_3.py, but
replaces the unconstrained PySR engine with a van't Hoff-grammar-
constrained SR (TC-SR) baseline.

MOTIVATION
──────────
The paper's Discussion (§V) attributes the SR extrapolation failure to
the absence of thermodynamic priors: classical isotherms hard-code the
van't Hoff temperature dependence (K ∝ exp(−ΔH/RT)) as a structural
constraint, whereas unconstrained SR must rediscover it from ~100–400
data points.  To *test* this hypothesis rigorously, we need a third arm
that gives SR those priors — but keeps everything else (data splits,
training budget, evaluation metrics, output schema) identical to the
original SR arm.  Comparing three arms

    Classical  vs  SR (unconstrained)  vs  TC-SR (van't Hoff grammar)

lets the paper make the causal claim precisely: if TC-SR closes the gap,
the van't Hoff prior is the mechanism; if it does not, something else is
responsible.

TC-SR IMPLEMENTATION
────────────────────
Three complementary mechanisms enforce thermodynamic structure, chosen
so that every mechanism is independently testable and the set covers the
main failure modes identified in §IV-B/C:

1. FEATURE ENGINEERING (hard prior, no search cost)
   Rather than feeding raw (P_scaled, T_scaled), we add two derived
   features that make van't Hoff structure linearly accessible:

     x0 = P_scaled                       (pressure, as before)
     x1 = T_scaled                       (absolute temperature, as before)
     x2 = 1 / T_raw                      (reciprocal T, in 1/K)
     x3 = log(P_raw + ε)                 (log-pressure, Langmuir linearisation)

   With these four features the minimal Langmuir form is just
       q = x0 / (c1 + x0)   ×  exp(c2 × x2)
   which has complexity ~8 and is trivially reachable.  Without x2 and
   x3 the engine has to compose exp(1/T) from scratch.

   NOTE: scalers for x0/x1 are still fit on P_tr_fit/T_tr_fit only
   (no leakage).  x2 = 1/T_raw uses raw (unscaled) temperature so the
   reciprocal has physical units (1/K).  x3 = log(P_raw+ε) uses raw
   pressure for the same reason; ε = 1e-6 bar prevents log(0).

2. OPERATOR SET (restricted grammar)
   The operator preset for TC-SR is fixed to {"exp", "log"} (no sqrt)
   with the same nested constraints as the "restricted" preset in the
   original SR arm.  This prevents the engine from discovering artefacts
   (e.g., sqrt of negative numbers) while keeping the operators needed
   for Langmuir, Toth, Sips, and Dual-Site expressions.

3. THERMODYNAMIC REGULARISATION LOSS (soft prior, tuneable)
   A custom loss function in Julia adds a van't Hoff penalty:

       L = (ŷ - y)²  +  λ × |∂²ŷ/∂(1/T)² |²

   The second-derivative penalty discourages predictions that are NOT
   linear in 1/T on a log scale — i.e., that violate d(ln q)/d(1/T) =
   const, the van't Hoff signature.  λ is a hyperparameter searched by
   Optuna (λ ∈ [0, 0.1]) alongside the standard SR hyperparameters.
   Setting λ=0 recovers the original unconstrained loss, so the Phase 1
   search can decide whether the constraint is helpful.

COMPARABILITY CONTRACT
──────────────────────
TC-SR is identical to the original SR arm in every respect that affects
measurement:

  - Same data, same splits, same holdout assignment (splits_cache.pkl
    and holdout_pairs.json are READ from the SR arm's SHARED_DIR, never
    re-generated).  TC-SR is always run AFTER the SR arm.
  - Same wall-clock budget per pair (CV_TIMEOUT / STAB_TIMEOUT).
  - Same training fraction (TRAIN_FRAC = 0.60).
  - Same MIN_TRAIN_POINTS guard.
  - Same _extrap_train_arrays() partitioning logic (imported from
    isotherm_shared or copied verbatim).
  - Same evaluation metrics: R², NRMSE, AICc, inflation_train,
    inflation_val, low/high-tail decomposition.
  - Same seed stability protocol (4 seeds from STAB_SEEDS).
  - Same output column schema; arm label is "tcsr" (not "sr").
  - AICc k_eff = complexity (tree nodes), identical to SR arm.  NOT
    comparable to LM arm's k_eff.

RESUME / SKIP FLAGS
───────────────────
Identical to the original SR arm.  Hardcoded resume targets are kept
separate (TC-SR writes to its own subdirectory under RESULTS_DIR so it
never overwrites SR arm outputs).

USAGE
─────
  # Run after the SR arm has written splits_cache.pkl + best_params.json:
  python extrap_benchmark_TCSR.py --mode temperature
  python extrap_benchmark_TCSR.py --mode pressure

  # Resume an interrupted run:
  python extrap_benchmark_TCSR.py --mode temperature --resume
  python extrap_benchmark_TCSR.py --mode pressure    --resume

  # Skip individual phases (same flags as SR arm):
  python extrap_benchmark_TCSR.py --mode temperature --skip-phase1 --skip-phase2

OUTPUTS  (to RESULTS_DIR/MODE/RUN_TAG/)
  manifest.json
  extrapolation_splits.csv        ← symlinked / copied from SR arm
  tail_hardness.csv               ← symlinked / copied from SR arm
  holdout_pairs.json              ← read-only reference copy
  splits_cache.pkl                ← read-only reference copy
  optuna_trials.csv
  best_params_tcsr.json           ← TC-SR specific
  cv_fold_results.csv
  cv_system_summary_sel_valrmse.csv
  cv_system_summary_sel_complexity.csv
  stability_results_raw.csv
  stability_summary.csv
  tcsr_holdout_results.csv
  tcsr_extrap_results.csv         ← primary output; LM arm comparison reads this

Run AFTER extrap_benchmark_SR_resumable_3.py (shares splits + params).
"""

import os, sys, json, time, pickle, warnings, argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

from isotherm_shared import (
    RNG_SEED, N_TRIALS, CV_K, INNER_FRAC, WALL_LIMIT_HR, CV_SOFT_STOP,
    STAB_SEEDS, PAIR_KEYS, Q_COL, DATA_PATH,
    elapsed_hr, budget_ok,
    load_data, build_pairs,
    stratified_split, temperature_stratified_kfold,
    fit_scalers, scale_PT,
    prediction_is_sane, compute_metrics, bootstrap_ci,
    make_optuna_study,
    write_manifest, save_search_outputs, save_cv_summary, save_stability_summary,
)

try:
    from pysr import PySRRegressor
except ImportError:
    sys.exit("[ERROR] PySR not importable.")

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

def _parse_args():
    p = argparse.ArgumentParser(description="TC-SR extrapolation benchmark arm")
    p.add_argument("--mode", choices=["temperature", "pressure"],
                   default=os.environ.get("MODE", "temperature"))
    p.add_argument("--resume", action="store_true",
                   default=bool(int(os.environ.get("RESUME", "0"))),
                   help="Resume an interrupted run; load existing outputs and skip completed phases.")
    p.add_argument("--skip-phase1", action="store_true",
                   default=bool(int(os.environ.get("SKIP_PHASE1", "0"))),
                   help="Skip Phase 1 (Bayesian search). best_params_tcsr.json must already exist.")
    p.add_argument("--skip-phase2", action="store_true",
                   default=bool(int(os.environ.get("SKIP_PHASE2", "0"))),
                   help="Skip Phase 2 (full CV). Existing cv_fold_results.csv is left as-is.")
    p.add_argument("--skip-phase3", action="store_true",
                   default=bool(int(os.environ.get("SKIP_PHASE3", "0"))),
                   help="Skip Phase 3 (seed stability).")
    p.add_argument("--skip-phase4", action="store_true",
                   default=bool(int(os.environ.get("SKIP_PHASE4", "0"))),
                   help="Skip Phase 4 (locked holdout evaluation).")
    p.add_argument("--skip-phase5", action="store_true",
                   default=bool(int(os.environ.get("SKIP_PHASE5", "0"))),
                   help="Skip Phase 5 (full TC-SR extrapolation / EXTRAP). "
                        "tcsr_extrap_results.csv will not be written or updated.")
    return p.parse_args()

ARGS        = _parse_args()
MODE        = ARGS.mode
RESUME      = ARGS.resume
SKIP_PHASE1 = ARGS.skip_phase1
SKIP_PHASE2 = ARGS.skip_phase2
SKIP_PHASE3 = ARGS.skip_phase3
SKIP_PHASE4 = ARGS.skip_phase4
SKIP_PHASE5 = ARGS.skip_phase5

# ── TC-SR writes to its own subdirectory so it never clobbers the SR arm ──────
# Hardcoded resume targets mirror the SR arm paths but use a "tcsr" suffix.
_RESUME_TARGETS = {
    "pressure":    Path("/work/extrapolation_benchmark/pressure_tcsr/20260608-211459"),
    "temperature": Path("/work/extrapolation_benchmark/temperature_tcsr/20260525-221201"),
}

# Hardcoded locations of the *SR arm* shared artefacts that TC-SR reads.
# TC-SR never regenerates splits; it always loads from the SR arm's output.
_SR_SHARED_TARGETS = {
    "pressure":    Path("/work/extrapolation_benchmark/pressure_tcsr/20260608-211459"),
    "temperature": Path("/work/extrapolation_benchmark/pressure_tcsr/20260608-211459"),
}

if RESUME:
    _target = _RESUME_TARGETS.get(MODE)
    if _target is None:
        sys.exit(f"[ERROR] No hardcoded resume target for mode '{MODE}'")
    RESULTS_DIR = _target
    RUN_TAG     = _target.name
    # TC-SR always reads splits from the SR arm's shared dir.
    SR_SHARED_DIR = Path(os.environ.get("SR_SHARED_DIR",
                                         str(_SR_SHARED_TARGETS[MODE])))
    SHARED_DIR    = Path(os.environ.get("SHARED_DIR", str(RESULTS_DIR)))
    print(f"[RESUME] mode={MODE}  target={RESULTS_DIR}")
else:
    RUN_TAG       = os.environ.get("RUN_TAG", time.strftime("%Y%m%d-%H%M%S"))
    _base         = Path(os.environ.get("RESULTS_DIR",
                                         "/work/extrapolation_benchmark"))
    RESULTS_DIR   = _base / (MODE + "_tcsr") / RUN_TAG
    # SR_SHARED_DIR: where the SR arm wrote splits_cache.pkl / holdout_pairs.json.
    # Defaults to the known SR run for the current mode; override with SR_SHARED_DIR
    # env var if running against a different SR output directory.
    SR_SHARED_DIR = Path(os.environ.get("SR_SHARED_DIR",
                                         str(_SR_SHARED_TARGETS[MODE])))
    SHARED_DIR    = Path(os.environ.get("SHARED_DIR", str(RESULTS_DIR)))

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SHARED_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_TIMEOUT = int(os.environ.get("SEARCH_TIMEOUT", "180"))
CV_TIMEOUT     = int(os.environ.get("CV_TIMEOUT",     "600"))
STAB_TIMEOUT   = int(os.environ.get("STAB_TIMEOUT",   "120"))
N_HOLDOUT      = int(os.environ.get("N_HOLDOUT",      "4"))
RNG_SEED_      = int(os.environ.get("RNG_SEED",       str(RNG_SEED)))
TRAIN_FRAC     = float(os.environ.get("TRAIN_FRACTION", "0.60"))
MIN_TRAIN_FRAC = float(os.environ.get("MIN_TRAIN_FRAC", "0.30"))
N_BOOT         = int(os.environ.get("N_BOOT",          "2000"))

# Must match extrap_benchmark_SR and extrap_benchmark_LM exactly.
MIN_TRAIN_POINTS = int(os.environ.get("MIN_TRAIN_POINTS", "4"))

# ── TC-SR specific: physical constant ────────────────────────────────────────
# Used to compute 1/T_raw in absolute Kelvin.  If temperature is already in K
# this is 0.0; set to 273.15 if data is in Celsius.
T_OFFSET_K = float(os.environ.get("T_OFFSET_K", "0.0"))

# ── Operator set for TC-SR ────────────────────────────────────────────────────
# Fixed to "restricted" (exp + log); no sqrt.  Not searched by Optuna because
# the van't Hoff grammar explicitly needs exp(·/T) and log(P).
_TCSR_BINARY_OPS  = ["+", "-", "*", "/"]
_TCSR_UNARY_OPS   = ["exp", "log"]
_TCSR_NESTED      = {
    "exp": {"exp": 0, "log": 0},
    "log": {"exp": 0, "log": 0},
}

# ── Mandatory columns every result row must carry ─────────────────────────────
_MANDATORY_RESULT_COLS = frozenset([
    "pair_id", "arm", "mode", "narrow_band",
    "n_train", "n_val", "n_test",
    "fit_failed",
])

# ══════════════════════════════════════════════════════════════════════════════
# EXTRAPOLATION SPLITS  — loaded from SR arm, never recomputed
# ══════════════════════════════════════════════════════════════════════════════
# TC-SR uses exactly the same splits as the SR arm to ensure the comparison is
# on identical train/test partitions.  Any difference would conflate split
# randomness with model performance.

def _load_sr_splits(sr_shared_dir: Path):
    """
    Load splits_cache.pkl and holdout_pairs.json written by the SR arm.
    Exits with a clear message if the files are missing (i.e., the SR arm
    has not been run yet).
    """
    splits_path  = sr_shared_dir / "splits_cache.pkl"
    holdout_path = sr_shared_dir / "holdout_pairs.json"
    missing = [p for p in [splits_path, holdout_path] if not p.exists()]
    if missing:
        sys.exit(
            f"[ERROR] TC-SR requires splits from the SR arm but these files are missing:\n"
            + "\n".join(f"  {p}" for p in missing)
            + f"\nRun the SR arm first, or set SR_SHARED_DIR to the correct path.\n"
            + f"  Current SR_SHARED_DIR = {sr_shared_dir}"
        )
    with open(splits_path, "rb") as f:
        splits = pickle.load(f)
    with open(holdout_path) as f:
        meta = json.load(f)
    holdout_ids = set(meta["holdout_pair_ids"])
    print(f"[TC-SR] Loaded splits_cache.pkl ({len(splits)} pairs) "
          f"and holdout_pairs.json ({len(holdout_ids)} holdout pairs) "
          f"from SR arm at {sr_shared_dir}")
    return splits, holdout_ids


# ══════════════════════════════════════════════════════════════════════════════
# EXTRAP-AWARE DATA PIPELINE  (identical to SR arm — do not modify)
# ══════════════════════════════════════════════════════════════════════════════

def _extrap_train_arrays(df_pair, train_idx, seed):
    """
    Identical to the SR arm.  Partition the training band into fit /
    inner-val / outer-val subsets.  Returns None if the band is too small.
    """
    df_band = df_pair.iloc[train_idx].reset_index(drop=True)
    outer_tr_pos, outer_te_pos = stratified_split(df_band, seed=seed)
    if len(outer_tr_pos) < 3 or len(outer_te_pos) < 1:
        return None
    df_outer_tr = df_band.iloc[outer_tr_pos].reset_index(drop=True)
    inner_tr_pos, inner_va_pos = stratified_split(df_outer_tr, seed=seed)
    if len(inner_va_pos) > 0:
        P_tr_fit = df_outer_tr.iloc[inner_tr_pos]["pressure"].values
        T_tr_fit = df_outer_tr.iloc[inner_tr_pos]["temperature"].values
        y_tr_fit = df_outer_tr.iloc[inner_tr_pos][Q_COL].values
        P_tr_va  = df_outer_tr.iloc[inner_va_pos]["pressure"].values
        T_tr_va  = df_outer_tr.iloc[inner_va_pos]["temperature"].values
        y_tr_va  = df_outer_tr.iloc[inner_va_pos][Q_COL].values
    else:
        P_tr_fit = df_outer_tr["pressure"].values
        T_tr_fit = df_outer_tr["temperature"].values
        y_tr_fit = df_outer_tr[Q_COL].values
        P_tr_va  = P_tr_fit; T_tr_va = T_tr_fit; y_tr_va = y_tr_fit
    P_va_outer = df_band.iloc[outer_te_pos]["pressure"].values
    T_va_outer = df_band.iloc[outer_te_pos]["temperature"].values
    y_va_outer = df_band.iloc[outer_te_pos][Q_COL].values
    sc = fit_scalers(P_tr_fit, T_tr_fit)
    return {
        "sc": sc,
        "P_tr_fit": P_tr_fit, "T_tr_fit": T_tr_fit, "y_tr_fit": y_tr_fit,
        "P_tr_va":  P_tr_va,  "T_tr_va":  T_tr_va,  "y_tr_va":  y_tr_va,
        "P_va_outer": P_va_outer, "T_va_outer": T_va_outer, "y_va_outer": y_va_outer,
        "n_inner_tr": len(inner_tr_pos), "n_inner_va": len(inner_va_pos),
        "n_outer_tr": len(outer_tr_pos), "n_outer_va": len(outer_te_pos),
    }


# ══════════════════════════════════════════════════════════════════════════════
# TC-SR FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
# The key design decision: expose van't Hoff-relevant transformations as input
# features so PySR can discover Langmuir-type expressions with low complexity,
# rather than having to compose exp(c/T) from scratch.
#
# Feature layout:
#   col 0  x0  = P_scaled           (same as SR arm, dimensionless)
#   col 1  x1  = T_scaled           (same as SR arm, dimensionless)
#   col 2  x2  = 1 / T_raw          (1/K — van't Hoff conjugate variable)
#   col 3  x3  = log(P_raw + ε)     (log-pressure — Langmuir linearisation)
#
# Rationale:
#   - x2 makes exp(α·x2) = exp(α/T) a complexity-1 subtree instead of
#     requiring the engine to compose exp(1/T) over many iterations.
#   - x3 makes the logarithmic loading branch of Freundlich/Toth models
#     directly accessible without an extra log composition.
#   - x0 and x1 are kept for backward compatibility with any expressions
#     that are easier to express in scaled coordinates.
#   - Adding x2 and x3 does NOT give the model extra "free parameters";
#     it merely lowers the syntactic cost of physically motivated forms.
#     The parsimony coefficient in PySR still penalises complexity equally.
#
# Scaler note: sc is still fit on (P_tr_fit, T_tr_fit) raw values.
# x2 and x3 are computed from raw P/T directly (no additional scaler),
# keeping units and avoiding any data leakage.

_LOG_P_EPS = 1e-6  # bar; prevents log(0) for near-zero pressures


def build_features_tcsr(P_raw, T_raw, sc):
    """
    Build the four-column TC-SR feature matrix.

    Parameters
    ----------
    P_raw : array of raw pressure values (same units as training data)
    T_raw : array of raw temperature values (same units as training data)
    sc    : (P_scaler, T_scaler) tuple from fit_scalers()

    Returns
    -------
    X : ndarray of shape (n, 4)
    """
    P_scaled, T_scaled = scale_PT(P_raw, T_raw, sc)
    T_abs = np.asarray(T_raw, dtype=float) + T_OFFSET_K  # convert to K if needed
    # Guard: 1/T would diverge at T=0; clip to a small positive value
    T_abs_safe = np.where(T_abs > 1.0, T_abs, 1.0)
    x0 = np.asarray(P_scaled, float)
    x1 = np.asarray(T_scaled, float)
    x2 = 1.0 / T_abs_safe                       # van't Hoff conjugate
    x3 = np.log(np.asarray(P_raw, float) + _LOG_P_EPS)  # log-pressure
    return np.column_stack([x0, x1, x2, x3])


# ══════════════════════════════════════════════════════════════════════════════
# TC-SR MODEL FACTORY
# ══════════════════════════════════════════════════════════════════════════════
# TC-SR uses the standard L2DistLoss() — identical to the original SR arm.
# The thermodynamic constraints are enforced entirely through (1) the 4-column
# feature matrix (which exposes 1/T and log(P) directly) and (2) the restricted
# operator set {exp, log}.  A custom Julia loss was attempted but removed:
# PySR's elementwise_loss receives only (prediction, target) pairs and cannot
# reference individual input features, making a genuine van't Hoff penalty
# unimplementable at the elementwise level without a full_objective rewrite.
# The two structural mechanisms are the primary contribution of TC-SR.

def build_model_tcsr(params, timeout, seed=RNG_SEED_):
    """
    Build a thermodynamically-constrained PySRRegressor.

    Differences from the SR arm's build_model():
      - Operator set is fixed to {exp, log} (not searched by Optuna).
      - Nested constraints prevent exp/log from containing each other.
      - Feature matrix is 4-column [P_sc, T_sc, 1/T_raw, log(P_raw)];
        van't Hoff forms like exp(c/T) are low-complexity with 1/T available.
      - Loss is identical to SR arm: L2DistLoss().
    """
    kwargs = dict(
        population_size    = params["population_size"],
        niterations        = params["niterations"],
        timeout_in_seconds = timeout,
        maxsize            = params["maxsize"],
        parsimony          = params["parsimony"],
        binary_operators   = _TCSR_BINARY_OPS,
        unary_operators    = _TCSR_UNARY_OPS,
        nested_constraints = _TCSR_NESTED,
        elementwise_loss   = "L2DistLoss()",
        model_selection    = "best",
        random_state       = seed,
        verbosity          = 0,
        procs              = 0,
    )
    return PySRRegressor(**kwargs)


# ══════════════════════════════════════════════════════════════════════════════
# PARETO-FRONT EQUATION SELECTION  (identical to SR arm)
# ══════════════════════════════════════════════════════════════════════════════

def select_by_val_rmse(model, X_va, y_va, P_va):
    eq_table = getattr(model, "equations_", None)
    best_row = None; best_val_rmse = np.inf
    if eq_table is not None and len(eq_table) > 0:
        for _, row in eq_table.iterrows():
            try:
                yhat = row["lambda_format"](X_va)
                if not prediction_is_sane(yhat, y_va, P_va): continue
                ok = np.isfinite(yhat) & np.isfinite(y_va)
                if ok.sum() == 0: continue
                rmse = float(np.sqrt(np.mean((y_va[ok] - yhat[ok]) ** 2)))
                k    = int(row.get("complexity", 999))
                if rmse < best_val_rmse or (np.isclose(rmse, best_val_rmse) and
                        best_row is not None and k < int(best_row.get("complexity", 999))):
                    best_val_rmse = rmse; best_row = row
            except Exception: continue
    if best_row is None:
        best_row = model.get_best()
        try:
            yhat = best_row["lambda_format"](X_va)
            ok   = np.isfinite(yhat) & np.isfinite(y_va)
            best_val_rmse = (float(np.sqrt(np.mean((y_va[ok] - yhat[ok]) ** 2)))
                             if ok.sum() > 0 else np.inf)
        except Exception: pass
    return best_row, best_val_rmse


def select_by_complexity_weight(model, X_va, y_va, P_va, parsimony):
    eq_table = getattr(model, "equations_", None)
    best_row = None; best_score = np.inf
    if eq_table is not None and len(eq_table) > 0:
        for _, row in eq_table.iterrows():
            try:
                yhat = row["lambda_format"](X_va)
                if not prediction_is_sane(yhat, y_va, P_va): continue
                ok   = np.isfinite(yhat) & np.isfinite(y_va)
                if ok.sum() == 0: continue
                rmse  = float(np.sqrt(np.mean((y_va[ok] - yhat[ok]) ** 2)))
                score = rmse + parsimony * int(row.get("complexity", 999))
                if score < best_score: best_score = score; best_row = row
            except Exception: continue
    if best_row is None: best_row = model.get_best()
    return best_row, best_score


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE PAIR FIT + EVAL (TC-SR)
# ══════════════════════════════════════════════════════════════════════════════

def fit_eval_tcsr_extrap(df_pair, train_idx, test_idx, params, timeout,
                         seed=RNG_SEED_, label=""):
    """
    TC-SR analogue of the SR arm's fit_eval_sr_extrap().

    Returns (result_dict, best_eq, arrays) so the caller can reuse the fitted
    equation for inflation/tail metrics without a second model.fit() call.
    Returns (None, None, None) on any failure.
    """
    arrays = _extrap_train_arrays(df_pair, train_idx, seed)
    if arrays is None:
        warnings.warn(f"[SKIP TC-SR] {label}: training band too small")
        return None, None, None
    sc       = arrays["sc"]
    X_tr_fit = build_features_tcsr(arrays["P_tr_fit"], arrays["T_tr_fit"], sc)
    X_va     = build_features_tcsr(arrays["P_tr_va"],  arrays["T_tr_va"],  sc)
    P_te = df_pair.iloc[test_idx]["pressure"].values
    T_te = df_pair.iloc[test_idx]["temperature"].values
    y_te = df_pair.iloc[test_idx][Q_COL].values
    X_te = build_features_tcsr(P_te, T_te, sc)
    try:
        model = build_model_tcsr(params, timeout, seed=seed)
        model.fit(X_tr_fit, arrays["y_tr_fit"])
        best_eq, val_rmse = select_by_val_rmse(model, X_va, arrays["y_tr_va"],
                                                arrays["P_tr_va"])
        yhat_te = best_eq["lambda_format"](X_te)
        k_eff   = int(best_eq.get("complexity", 10))
        result = {
            **compute_metrics(y_te, yhat_te, k_eff=k_eff),
            "equation": str(best_eq["equation"]),
            "sane":     prediction_is_sane(yhat_te, y_te, P_te),
            "val_rmse": float(val_rmse),
            "k_eff":    k_eff,
            "n_train":  arrays["n_outer_tr"],
            "n_val":    arrays["n_outer_va"],
            "n_test":   len(test_idx),
        }
        return result, best_eq, arrays
    except Exception as exc:
        warnings.warn(f"[FAIL TC-SR] {label}: {exc!r}")
        return None, None, None


def _fit_eval_tcsr_complexity_weighted(df_pair, train_idx, test_idx, params,
                                       parsimony, seed=RNG_SEED_, label=""):
    arrays = _extrap_train_arrays(df_pair, train_idx, seed)
    if arrays is None: return None
    sc       = arrays["sc"]
    X_tr_fit = build_features_tcsr(arrays["P_tr_fit"], arrays["T_tr_fit"], sc)
    X_va     = build_features_tcsr(arrays["P_tr_va"],  arrays["T_tr_va"],  sc)
    P_te = df_pair.iloc[test_idx]["pressure"].values
    T_te = df_pair.iloc[test_idx]["temperature"].values
    y_te = df_pair.iloc[test_idx][Q_COL].values
    X_te = build_features_tcsr(P_te, T_te, sc)
    try:
        model = build_model_tcsr(params, CV_TIMEOUT, seed=seed)
        model.fit(X_tr_fit, arrays["y_tr_fit"])
        best_eq, _ = select_by_complexity_weight(model, X_va, arrays["y_tr_va"],
                                                  arrays["P_tr_va"], parsimony)
        yhat_te = best_eq["lambda_format"](X_te)
        k_eff   = int(best_eq.get("complexity", 10))
        return {
            **compute_metrics(y_te, yhat_te, k_eff=k_eff),
            "equation": str(best_eq["equation"]),
            "sane":     prediction_is_sane(yhat_te, y_te, P_te),
            "k_eff":    k_eff,
            "n_train":  arrays["n_outer_tr"],
            "n_val":    arrays["n_outer_va"],
            "n_test":   len(test_idx),
        }
    except Exception as exc:
        warnings.warn(f"[FAIL TC-SR CW] {label}: {exc!r}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — BAYESIAN HYPERPARAMETER SEARCH
# ══════════════════════════════════════════════════════════════════════════════
# TC-SR's search space matches the SR arm's "restricted" preset: 4 parameters
# (population_size, parsimony, maxsize, niterations).  operator_preset is dropped
# because TC-SR always uses {exp, log}.

def run_bayesian_search_tcsr(pairs_data, splits, results_dir: Path):
    """
    Bayesian hyperparameter search, identical structure to SR arm's
    run_bayesian_search() but with a SQLite-backed study for persistence.

    If interrupted, just re-run — Optuna reloads completed trials from
    optuna_tcsr.db and continues from where it left off.
    Best-so-far params are also written to best_params_tcsr.json after
    every trial that improves the objective, as a secondary safety net.
    """
    _best_so_far = {"value": float("inf"), "params": None}

    def _try_save_best(trial_value, trial_params):
        """Atomically write best_params_tcsr.json whenever a new best is found."""
        if trial_value < _best_so_far["value"]:
            _best_so_far["value"] = trial_value
            _best_so_far["params"] = dict(trial_params)
            tmp = results_dir / "best_params_tcsr.json.tmp"
            dst = results_dir / "best_params_tcsr.json"
            with open(tmp, "w") as f:
                json.dump({
                    **trial_params,
                    "binary_operators": _TCSR_BINARY_OPS,
                    "unary_operators":  _TCSR_UNARY_OPS,
                    "search_val_rmse":  trial_value,
                    "partial":          True,
                    "feature_cols":     ["P_scaled", "T_scaled", "inv_T_raw", "log_P_raw"],
                }, f, indent=2)
            tmp.replace(dst)

    def objective(trial):
        params = {
            "population_size": trial.suggest_int("population_size", 100, 1000),
            "parsimony":       trial.suggest_float("parsimony", 1e-4, 1e-1, log=True),
            "maxsize":         trial.suggest_int("maxsize", 10, 30),
            "niterations":     trial.suggest_int("niterations", 50, 500),
        }
        pair_rmses = []
        for step, (pair_id, df_pair) in enumerate(pairs_data):
            sp = splits.get(pair_id)
            if sp is None: pair_rmses.append(1e6); continue
            arrays = _extrap_train_arrays(df_pair, sp["train_idx"], seed=RNG_SEED_)
            if arrays is None:
                pair_rmses.append(1e6)
            else:
                sc   = arrays["sc"]
                X_tr = build_features_tcsr(arrays["P_tr_fit"], arrays["T_tr_fit"], sc)
                X_va = build_features_tcsr(arrays["P_tr_va"],  arrays["T_tr_va"],  sc)
                try:
                    model = build_model_tcsr(params, SEARCH_TIMEOUT)
                    model.fit(X_tr, arrays["y_tr_fit"])
                    _, val_rmse = select_by_val_rmse(model, X_va, arrays["y_tr_va"],
                                                     arrays["P_tr_va"])
                    pair_rmses.append(val_rmse if np.isfinite(val_rmse) else 1e6)
                except Exception:
                    pair_rmses.append(1e6)
            finite  = [v for v in pair_rmses if v < 1e5]
            running = float(np.median(finite)) if finite else 1e6
            trial.report(running, step=step)
            if trial.should_prune(): raise optuna.exceptions.TrialPruned()
        if not pair_rmses: return 1e9
        finite      = [v for v in pair_rmses if v < 1e5]
        median_rmse = float(np.median(finite)) if finite else 1e9
        trial.set_user_attr("complexity_penalty",
                            float(params["parsimony"]) * float(params["maxsize"]))
        trial.set_user_attr("median_rmse_raw", median_rmse)
        _try_save_best(median_rmse, params)
        return median_rmse

    # SQLite-backed study: every completed trial is persisted to disk.
    # Re-running after an interrupt automatically resumes from the last
    # completed trial — no manual intervention needed.
    _db_path    = results_dir / "optuna_tcsr.db"
    _storage    = f"sqlite:///{_db_path}"
    _study_name = "tcsr_phase1"
    _base_study = make_optuna_study()
    study = optuna.create_study(
        study_name=_study_name,
        storage=_storage,
        direction="minimize",
        sampler=_base_study.sampler,
        pruner=_base_study.pruner,
        load_if_exists=True,
    )
    n_done      = len([t for t in study.trials
                       if t.state == optuna.trial.TrialState.COMPLETE])
    n_remaining = max(0, N_TRIALS - n_done)
    print(f"\n[PHASE 1] TC-SR Bayesian search: {N_TRIALS} trials total "
          f"({n_done} already done, {n_remaining} remaining) × "
          f"{len(pairs_data)} pairs × {SEARCH_TIMEOUT}s/fit")
    print(f"  SQLite DB : {_db_path}")
    print(f"  If interrupted: re-run — Optuna resumes from the DB automatically.")
    if n_remaining > 0:
        study.optimize(objective, n_trials=n_remaining, show_progress_bar=True)
    else:
        print("  All trials already complete — skipping optimize().")
    return study


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — FULL CV  (resume-aware)
# ══════════════════════════════════════════════════════════════════════════════

def run_full_cv_resume_tcsr(best_params, pairs_data, splits, done_set: set):
    fold_rows = []
    _cv_save_path  = RESULTS_DIR / "cv_fold_results.csv"
    _cv_save_every = 5
    parsimony = float(best_params.get("parsimony", 0.001))
    for pair_id, df_pair in pairs_data:
        if not budget_ok(CV_SOFT_STOP):
            warnings.warn("[BUDGET] Soft stop."); break
        sp = splits.get(pair_id)
        if sp is None: continue
        train_idx = sp["train_idx"]
        if len(train_idx) < MIN_TRAIN_POINTS: continue
        df_band  = df_pair.iloc[train_idx].reset_index(drop=True)
        n_splits = max(2, min(CV_K, len(df_band)))
        folds    = temperature_stratified_kfold(df_band, n_splits, seed=RNG_SEED_)
        for fold_id, (tr_idx, te_idx) in enumerate(folds):
            if (pair_id, fold_id) in done_set:
                print(f"  [SKIP CV] {pair_id} fold {fold_id} — already done")
                continue
            if not budget_ok(CV_SOFT_STOP) or len(te_idx) == 0: break
            frame_tr = df_band.iloc[tr_idx].reset_index(drop=True)
            frame_te = df_band.iloc[te_idx].reset_index(drop=True)
            inner_tr, inner_va = stratified_split(frame_tr, seed=RNG_SEED_)
            if len(inner_tr) < 3: continue
            sc = fit_scalers(frame_tr.iloc[inner_tr]["pressure"].values,
                             frame_tr.iloc[inner_tr]["temperature"].values)
            def _XY(frame, pos_idx):
                P = frame.iloc[pos_idx]["pressure"].values
                T = frame.iloc[pos_idx]["temperature"].values
                y = frame.iloc[pos_idx][Q_COL].values
                return build_features_tcsr(P, T, sc), y, P
            X_tr, y_tr, _    = _XY(frame_tr, inner_tr)
            X_va, y_va, P_va = _XY(frame_tr, inner_va)
            X_te = build_features_tcsr(frame_te["pressure"].values,
                                       frame_te["temperature"].values, sc)
            y_te = frame_te[Q_COL].values; P_te = frame_te["pressure"].values
            try:
                model = build_model_tcsr(best_params, CV_TIMEOUT)
                model.fit(X_tr, y_tr)
                eq_vr, val_rmse_vr = select_by_val_rmse(model, X_va, y_va, P_va)
                yhat_te_vr = eq_vr["lambda_format"](X_te)
                yhat_va_vr = eq_vr["lambda_format"](X_va)
                k_vr       = int(eq_vr.get("complexity", 10))
                metr_te_vr = compute_metrics(y_te, yhat_te_vr, k_eff=k_vr)
                metr_va_vr = compute_metrics(y_va, yhat_va_vr, k_eff=k_vr)
                eq_cw, _   = select_by_complexity_weight(model, X_va, y_va, P_va, parsimony)
                yhat_te_cw = eq_cw["lambda_format"](X_te)
                yhat_va_cw = eq_cw["lambda_format"](X_va)
                k_cw       = int(eq_cw.get("complexity", 10))
                metr_te_cw = compute_metrics(y_te, yhat_te_cw, k_eff=k_cw)
                metr_va_cw = compute_metrics(y_va, yhat_va_cw, k_eff=k_cw)
                row = {
                    "run_tag": RUN_TAG, "arm": "tcsr", "mode": MODE,
                    "pair_id": pair_id, "fold": fold_id,
                    "n_inner_train": len(inner_tr), "n_val": len(inner_va),
                    "n_test": len(te_idx),
                    "sel_valrmse_equation": str(eq_vr["equation"]),
                    "sel_valrmse_k_eff": k_vr, "sel_valrmse_val_rmse": val_rmse_vr,
                    "sel_valrmse_val_sane":  prediction_is_sane(yhat_va_vr, y_va, P_va),
                    "sel_valrmse_test_sane": prediction_is_sane(yhat_te_vr, y_te, P_te),
                    **{f"sel_valrmse_val_{k}":  v for k, v in metr_va_vr.items()},
                    **{f"sel_valrmse_test_{k}": v for k, v in metr_te_vr.items()},
                    "sel_complexity_equation": str(eq_cw["equation"]),
                    "sel_complexity_k_eff": k_cw,
                    "sel_complexity_val_sane":  prediction_is_sane(yhat_va_cw, y_va, P_va),
                    "sel_complexity_test_sane": prediction_is_sane(yhat_te_cw, y_te, P_te),
                    **{f"sel_complexity_val_{k}":  v for k, v in metr_va_cw.items()},
                    **{f"sel_complexity_test_{k}": v for k, v in metr_te_cw.items()},
                }
                fold_rows.append(row)
                if len(fold_rows) % _cv_save_every == 0:
                    _append_csv(_cv_save_path, pd.DataFrame(fold_rows[-_cv_save_every:]))
                    done_set.update((r["pair_id"], r["fold"])
                                    for r in fold_rows[-_cv_save_every:])
                print(f"  [{pair_id} | fold {fold_id}] "
                      f"valrmse→R²={metr_te_vr['r2']:.3f}  "
                      f"complexity→R²={metr_te_cw['r2']:.3f}")
            except Exception as exc:
                warnings.warn(f"[CV FAIL] {pair_id} fold {fold_id}: {exc!r}")
    return pd.DataFrame(fold_rows)


def _save_cv_summary_safe(cv_df, results_dir, suffix):
    try:
        save_cv_summary(cv_df, results_dir, suffix=suffix)
    except TypeError:
        out_path = results_dir / f"cv_system_summary{suffix}.csv"
        agg = {"test_r2": ("test_r2","median"), "test_rmse": ("test_rmse","median"),
               "test_nrmse": ("test_nrmse","median"), "n_folds": ("fold","count"),
               "pct_sane": ("test_sane","mean")}
        cols_present = {k: v for k, v in agg.items() if v[0] in cv_df.columns}
        if "pair_id" in cv_df.columns and cols_present:
            (cv_df.groupby("pair_id").agg(**{k: v for k, v in cols_present.items()})
             .reset_index().to_csv(out_path, index=False))


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — SEED STABILITY  (resume-aware)
# ══════════════════════════════════════════════════════════════════════════════

def run_seed_stability_resume_tcsr(best_params, pairs_data, splits,
                                   done_set: set):
    rows = []
    _stab_save_path  = RESULTS_DIR / "stability_results_raw.csv"
    _stab_save_every = 5
    for seed in STAB_SEEDS:
        print(f"\n[PHASE 3] Seed {seed} ...")
        for pair_id, df_pair in pairs_data:
            if not budget_ok(): break
            if (pair_id, seed) in done_set:
                print(f"  [SKIP STAB] {pair_id} seed {seed} — already done")
                continue
            sp = splits.get(pair_id)
            if sp is None: continue
            result, _eq, _arr = fit_eval_tcsr_extrap(
                df_pair, sp["train_idx"], sp["test_idx"],
                best_params, STAB_TIMEOUT, seed=seed,
                label=f"{pair_id}/seed{seed}")
            if result:
                rows.append({"pair_id": pair_id, "seed": seed, "arm": "tcsr", **result})
                if len(rows) % _stab_save_every == 0:
                    _append_csv(_stab_save_path,
                                pd.DataFrame(rows[-_stab_save_every:]))
                    done_set.update((r["pair_id"], r["seed"])
                                    for r in rows[-_stab_save_every:])
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — LOCKED HOLDOUT EVALUATION (TC-SR)  (resume-aware)
# ══════════════════════════════════════════════════════════════════════════════
# Uses the *same holdout_pairs* as the SR arm (loaded from SR_SHARED_DIR).

def run_tcsr_holdout_eval_resume(best_params, holdout_pairs, splits,
                                  done_set: set):
    rows = []
    parsimony = float(best_params.get("parsimony", 0.001))
    for pair_id, df_pair in holdout_pairs:
        if not budget_ok(): break
        if pair_id in done_set:
            print(f"  [SKIP HOLDOUT] {pair_id} — already done")
            continue
        sp = splits.get(pair_id)
        if sp is None:
            warnings.warn(f"[TC-SR HOLDOUT] {pair_id}: no split"); continue
        result_vr, _eq_vr, _arr_vr = fit_eval_tcsr_extrap(
            df_pair, sp["train_idx"], sp["test_idx"],
            best_params, CV_TIMEOUT, seed=RNG_SEED_,
            label=f"holdout/{pair_id}")
        if result_vr is None:
            warnings.warn(f"[TC-SR HOLDOUT FAIL] {pair_id}"); continue
        result_cw = _fit_eval_tcsr_complexity_weighted(
            df_pair, sp["train_idx"], sp["test_idx"],
            best_params, parsimony, seed=RNG_SEED_,
            label=f"holdout_cw/{pair_id}")
        row = {
            "pair_id": pair_id, "arm": "tcsr", "mode": MODE,
            "n_train": result_vr["n_train"], "n_val": result_vr["n_val"],
            "n_test":  result_vr["n_test"],
            "narrow_band": sp["narrow_band"],
            "fit_failed":  False,
            "sel_valrmse_equation": result_vr.get("equation", ""),
            **{f"sel_valrmse_{k}": v for k, v in result_vr.items()
               if k not in ("equation", "n_train", "n_val", "n_test")},
        }
        if result_cw is not None:
            row.update({
                "sel_complexity_equation": result_cw.get("equation", ""),
                **{f"sel_complexity_{k}": v for k, v in result_cw.items()
                   if k not in ("equation", "n_train", "n_val", "n_test")},
            })
        rows.append(row)
        print(f"  [TC-SR HOLDOUT {pair_id}] "
              f"valrmse→extrap_r2={result_vr.get('r2', float('nan')):.3f}  "
              f"complexity→extrap_r2="
              f"{result_cw.get('r2', float('nan')) if result_cw else float('nan'):.3f}")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 5 — FULL TC-SR EXTRAPOLATION  (resume-aware)
# ══════════════════════════════════════════════════════════════════════════════

def run_tcsr_extrapolation_resume(pairs_data, best_params, splits,
                                   done_set: set):
    """
    TC-SR analogue of run_sr_extrapolation_resume().

    Inflation metrics and tail metrics use the *same* selected equation
    evaluated on the fit/val/tail sets — no additional model refits.
    This matches the SR and LM arm inflation calculations exactly.
    """
    rows = []
    _extrap_save_path  = RESULTS_DIR / "tcsr_extrap_results.csv"
    _extrap_save_every = 5
    for pair_id, df_pair in pairs_data:
        if pair_id in done_set:
            print(f"  [SKIP EXTRAP] {pair_id} — already done")
            continue
        sp = splits.get(pair_id)
        if sp is None: continue
        train_idx = sp["train_idx"]; test_idx  = sp["test_idx"]
        lo_idx    = sp["test_low_idx"]; hi_idx = sp["test_high_idx"]
        _fail_row = {
            "pair_id": pair_id, "arm": "tcsr", "mode": MODE,
            "narrow_band": sp["narrow_band"],
            "n_train": len(train_idx), "n_val": 0, "n_test": len(test_idx),
            "fit_failed": True,
        }
        if len(train_idx) < MIN_TRAIN_POINTS or len(test_idx) < 1:
            rows.append(_fail_row); continue
        result, best_eq, arrays = fit_eval_tcsr_extrap(
            df_pair, train_idx, test_idx, best_params,
            CV_TIMEOUT, seed=RNG_SEED_, label=pair_id)
        if result is None:
            rows.append(_fail_row); continue

        # ── Inflation and tail metrics — reuse equation from fit above ──────
        # No second model.fit() call; best_eq and arrays are returned by
        # fit_eval_tcsr_extrap() so we evaluate the same fitted expression.
        metr_low = {}; metr_high = {}
        inflation_train = float("nan"); inflation_val = float("nan")
        try:
            sc       = arrays["sc"]
            k_eff    = int(best_eq.get("complexity", 10))
            X_tr_fit = build_features_tcsr(arrays["P_tr_fit"], arrays["T_tr_fit"], sc)
            X_va     = build_features_tcsr(arrays["P_tr_va"],  arrays["T_tr_va"],  sc)

            yhat_tr    = best_eq["lambda_format"](X_tr_fit)
            ok_tr      = np.isfinite(yhat_tr) & np.isfinite(arrays["y_tr_fit"])
            train_rmse = (float(np.sqrt(np.mean(
                              (arrays["y_tr_fit"][ok_tr] - yhat_tr[ok_tr]) ** 2)))
                          if ok_tr.sum() > 0 else float("nan"))

            yhat_va   = best_eq["lambda_format"](X_va)
            val_nrmse = compute_metrics(arrays["y_tr_va"], yhat_va,
                                        k_eff=k_eff).get("nrmse", float("nan"))
            test_rmse  = result.get("rmse",  float("nan"))
            test_nrmse = result.get("nrmse", float("nan"))
            inflation_train = (test_rmse  / train_rmse
                               if train_rmse and train_rmse > 0 else float("nan"))
            inflation_val   = (test_nrmse / val_nrmse
                               if val_nrmse  and val_nrmse  > 0 else float("nan"))

            for idx_tail, metr_dict in [(lo_idx, metr_low), (hi_idx, metr_high)]:
                if len(idx_tail) > 0:
                    df_tail   = df_pair.iloc[idx_tail]
                    X_tail    = build_features_tcsr(
                        df_tail["pressure"].values,
                        df_tail["temperature"].values, sc)
                    yhat_tail = best_eq["lambda_format"](X_tail)
                    metr_dict.update(
                        compute_metrics(df_tail[Q_COL].values, yhat_tail,
                                        k_eff=k_eff))
        except Exception:
            pass

        rows.append({
            "pair_id": pair_id, "arm": "tcsr", "mode": MODE,
            "narrow_band": sp["narrow_band"], "fit_failed": False,
            "n_test_low": len(lo_idx), "n_test_high": len(hi_idx),
            "inflation_train": inflation_train, "inflation_val": inflation_val,
            **{f"test_{k}": v for k, v in result.items()},
            **{f"test_low_{k}": v for k, v in metr_low.items()},
            **{f"test_high_{k}": v for k, v in metr_high.items()},
        })
        if len(rows) % _extrap_save_every == 0:
            _batch     = rows[-_extrap_save_every:]
            _batch_ids = {r["pair_id"] for r in _batch}
            if _extrap_save_path.exists():
                _existing = pd.read_csv(_extrap_save_path)
                _existing = _existing[
                    ~_existing["pair_id"].astype(str).isin(_batch_ids)]
                pd.concat([_existing, pd.DataFrame(_batch)],
                          ignore_index=True, sort=False).to_csv(
                    _extrap_save_path, index=False)
            else:
                pd.DataFrame(_batch).to_csv(_extrap_save_path, index=False)
            done_set.update(_batch_ids)
            print(f"  [SAVE EXTRAP] {len(rows)} rows written so far")
        print(f"  [TC-SR | {pair_id}] extrap_r2={result.get('r2', float('nan')):.3f}  "
              f"nRMSE={result.get('nrmse', float('nan')):.3f}  "
              f"{'[NARROW]' if sp['narrow_band'] else ''}")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# RESUME HELPERS  (analogous to SR arm)
# ══════════════════════════════════════════════════════════════════════════════

def _resume_load_best_params_tcsr(results_dir: Path) -> Optional[dict]:
    p = results_dir / "best_params_tcsr.json"
    if not p.exists():
        return None
    with open(p) as f:
        bp = json.load(f)
    _search_keys = {"population_size", "parsimony", "maxsize",
                    "niterations"}
    bp_clean = {k: v for k, v in bp.items() if k in _search_keys}
    _partial = bp.get("partial", False)
    if _partial:
        warnings.warn(
            "[RESUME] best_params_tcsr.json has partial=True — Phase 1 was "
            "interrupted before completing all 50 trials. These are the best "
            "params found so far. Re-run Phase 1 to completion or proceed with "
            "--skip-phase1 to accept these params.")
    print(f"[RESUME] Phase 1 {'(PARTIAL) ' if _partial else ''}loaded "
          f"best_params_tcsr.json: {bp_clean}")
    return bp_clean


def _resume_cv_done_set(results_dir: Path) -> set:
    p = results_dir / "cv_fold_results.csv"
    if not p.exists(): return set()
    try:
        df   = pd.read_csv(p)
        done = set(zip(df["pair_id"].astype(str), df["fold"].astype(int)))
        print(f"[RESUME] Phase 2: {len(done)} (pair_id, fold) rows already done")
        return done
    except Exception as exc:
        warnings.warn(f"[RESUME] Could not parse cv_fold_results.csv: {exc!r}")
        return set()


def _resume_stab_done_set(results_dir: Path) -> set:
    p = results_dir / "stability_results_raw.csv"
    if not p.exists(): return set()
    try:
        df   = pd.read_csv(p)
        done = set(zip(df["pair_id"].astype(str), df["seed"].astype(int)))
        print(f"[RESUME] Phase 3: {len(done)} (pair_id, seed) rows already done")
        return done
    except Exception as exc:
        warnings.warn(f"[RESUME] Could not parse stability_results_raw.csv: {exc!r}")
        return set()


def _resume_holdout_done_set(results_dir: Path) -> set:
    p = results_dir / "tcsr_holdout_results.csv"
    if not p.exists(): return set()
    try:
        df   = pd.read_csv(p)
        done = set(df["pair_id"].astype(str))
        print(f"[RESUME] Phase 4: {len(done)} pair_ids already done")
        return done
    except Exception as exc:
        warnings.warn(f"[RESUME] Could not parse tcsr_holdout_results.csv: {exc!r}")
        return set()


def _resume_extrap_done_set(results_dir: Path) -> set:
    p = results_dir / "tcsr_extrap_results.csv"
    if not p.exists(): return set()
    try:
        df = pd.read_csv(p)
        if "fit_failed" in df.columns:
            done = set(df.loc[~df["fit_failed"].astype(bool),
                               "pair_id"].astype(str))
        else:
            done = set(df["pair_id"].astype(str))
        print(f"[RESUME] Phase 5: {len(done)} pair_ids already completed")
        return done
    except Exception as exc:
        warnings.warn(f"[RESUME] Could not parse tcsr_extrap_results.csv: {exc!r}")
        return set()


def _append_csv(path: Path, new_df: pd.DataFrame):
    if path.exists() and len(new_df) > 0:
        existing = pd.read_csv(path)
        combined = pd.concat([existing, new_df], ignore_index=True, sort=False)
        combined.to_csv(path, index=False)
    elif len(new_df) > 0:
        new_df.to_csv(path, index=False)


# ══════════════════════════════════════════════════════════════════════════════
# ABLATION UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
# The three TC-SR mechanisms can be independently disabled via env vars to
# support the ablation described in §V ("confirming this requires an ablation
# with van't Hoff-constrained SR operators"):
#
#   NO_FEATURE_ENG=1   → use build_features() instead of build_features_tcsr()
#                         (drops x2=1/T and x3=log(P) from feature matrix)
#   NO_OP_CONSTRAINT=1 → allow the "full" operator set (adds sqrt)
#   NO_VH_LOSS=1       → no-op (loss penalty was removed; kept for CLI compat)
#
# NO_FEATURE_ENG=1 NO_OP_CONSTRAINT=1 should reproduce the original SR arm's
# behaviour exactly (given the same hyperparameters).

_NO_FEATURE_ENG    = bool(int(os.environ.get("NO_FEATURE_ENG",    "0")))
_NO_OP_CONSTRAINT  = bool(int(os.environ.get("NO_OP_CONSTRAINT",  "0")))
_NO_VH_LOSS        = bool(int(os.environ.get("NO_VH_LOSS",        "0")))

if _NO_FEATURE_ENG:
    warnings.warn("[ABLATION] NO_FEATURE_ENG=1: using 2-column feature matrix "
                  "(same as original SR arm).")
    def build_features_tcsr(P_raw, T_raw, sc):           # type: ignore[misc]
        P_sc, T_sc = scale_PT(P_raw, T_raw, sc)
        return np.column_stack([np.asarray(P_sc, float),
                                 np.asarray(T_sc, float)])

if _NO_OP_CONSTRAINT:
    warnings.warn("[ABLATION] NO_OP_CONSTRAINT=1: allowing sqrt operator.")
    _TCSR_UNARY_OPS  = ["exp", "log", "sqrt"]             # type: ignore[misc]
    _TCSR_NESTED["sqrt"] = {"sqrt": 0}

if _NO_VH_LOSS:
    warnings.warn("[ABLATION] NO_VH_LOSS=1: loss penalty already removed; flag is a no-op.")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    _skipped = [f"phase{i}" for i, s in enumerate(
        [SKIP_PHASE1, SKIP_PHASE2, SKIP_PHASE3, SKIP_PHASE4, SKIP_PHASE5], 1) if s]
    _ablations = (
        (["NO_FEATURE_ENG"] if _NO_FEATURE_ENG else []) +
        (["NO_OP_CONSTRAINT"] if _NO_OP_CONSTRAINT else []) +
        (["NO_VH_LOSS"] if _NO_VH_LOSS else [])
    )
    print("=" * 70)
    print(f"  TC-SR EXTRAPOLATION ARM  —  mode: {MODE.upper()}")
    print(f"  Run tag    : {RUN_TAG}")
    print(f"  Resume     : {RESUME}")
    print(f"  Skipping   : {', '.join(_skipped) if _skipped else 'none'}")
    print(f"  Ablations  : {', '.join(_ablations) if _ablations else 'none (full TC-SR)'}")
    print(f"  Features   : {'2-col (ablated)' if _NO_FEATURE_ENG else '4-col [P_sc, T_sc, 1/T, log(P)]'}")
    print(f"  Operators  : {'full (ablated)' if _NO_OP_CONSTRAINT else 'restricted [exp, log]'}")
    print(f"  vH loss    : removed (L2DistLoss; elementwise_loss cannot access features)")
    print(f"  Data       : {DATA_PATH}")
    print(f"  Output     : {RESULTS_DIR}")
    print(f"  SR shared  : {SR_SHARED_DIR}")
    print(f"  Phases     : 1-Bayesian  2-CV  3-Stability  4-Holdout  5-FullExtrap")
    print(f"  MIN_TRAIN_POINTS : {MIN_TRAIN_POINTS}  (must match SR arm and LM arm)")
    print("=" * 70)

    df_all    = load_data(DATA_PATH)
    all_pairs = build_pairs(df_all)
    n_total   = len(all_pairs)
    print(f"\n[INFO] {len(df_all)} rows | {n_total} pairs")

    # ── Pre-phase: load splits and holdout from SR arm ────────────────────────
    splits, holdout_ids_set = _load_sr_splits(SR_SHARED_DIR)
    holdout_pairs = [(pid, df) for pid, df in all_pairs if pid in holdout_ids_set]
    search_pairs  = [(pid, df) for pid, df in all_pairs if pid not in holdout_ids_set]
    print(f"[SPLITS] Using {len(search_pairs)} search pairs, "
          f"{len(holdout_pairs)} holdout pairs from SR arm")

    # Write a reference copy of the SR arm's shared artefacts into TC-SR's
    # output directory so the run is self-contained for archiving.
    for fname in ["holdout_pairs.json", "splits_cache.pkl"]:
        src = SR_SHARED_DIR / fname
        dst = RESULTS_DIR / fname
        if src.exists() and not dst.exists():
            import shutil
            shutil.copy2(src, dst)

    # ── Audit resume state ────────────────────────────────────────────────────
    if RESUME:
        print(f"\n[RESUME AUDIT] Checking existing outputs in {RESULTS_DIR} ...")
        _cv_done     = _resume_cv_done_set(RESULTS_DIR)
        _stab_done   = _resume_stab_done_set(RESULTS_DIR)
        _hold_done   = _resume_holdout_done_set(RESULTS_DIR)
        _extrap_done = _resume_extrap_done_set(RESULTS_DIR)
        _expected_cv = sum(
            max(2, min(CV_K, len(df_pair.iloc[splits[pid]["train_idx"]])))
            for pid, df_pair in search_pairs
            if pid in splits and len(splits[pid]["train_idx"]) >= MIN_TRAIN_POINTS
        )
        _expected_stab = len(STAB_SEEDS) * sum(
            1 for pid, _ in search_pairs
            if pid in splits and len(splits[pid]["train_idx"]) >= MIN_TRAIN_POINTS
        )
        print(f"  Phase 2 CV     : {len(_cv_done):4d} / ~{_expected_cv} (pair,fold) rows done")
        print(f"  Phase 3 Stab   : {len(_stab_done):4d} / ~{_expected_stab} (pair,seed) rows done")
        print(f"  Phase 4 Holdout: {len(_hold_done):4d} / {len(holdout_pairs)} pairs done")
        print(f"  Phase 5 Extrap : {len(_extrap_done):4d} / {n_total} pairs done")
    else:
        _cv_done = _stab_done = _hold_done = _extrap_done = set()

    # ── Write manifest ────────────────────────────────────────────────────────
    if not RESUME:
        write_manifest(RESULTS_DIR / "manifest.json", arm="tcsr_extrap",
                       results_dir=RESULTS_DIR, run_tag=RUN_TAG,
                       extra={
                           "mode": MODE,
                           "train_fraction": TRAIN_FRAC,
                           "min_train_frac": MIN_TRAIN_FRAC,
                           "min_train_points": MIN_TRAIN_POINTS,
                           "n_total_pairs": n_total,
                           "n_search_pairs": len(search_pairs),
                           "holdout_pairs": [p for p, _ in holdout_pairs],
                           "search_pairs":  [p for p, _ in search_pairs],
                           "sr_shared_dir": str(SR_SHARED_DIR),
                           "tcsr_features": "4-col [P_sc, T_sc, 1/T, log(P)]",
                           "tcsr_operators": "restricted [exp, log]",
                           "tcsr_vH_loss":   "removed (L2DistLoss used; elementwise_loss cannot access input features)",
                           "ablations": _ablations,
                       })

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 1: Bayesian hyperparameter search (TC-SR)\n{'─'*70}")
    best_params = None
    if SKIP_PHASE1:
        best_params = _resume_load_best_params_tcsr(RESULTS_DIR)
        if best_params is None:
            sys.exit("[ERROR] --skip-phase1 requested but best_params_tcsr.json "
                     "not found.  Run Phase 1 first or remove --skip-phase1.")
        print(f"  [SKIP] Phase 1 skipped via --skip-phase1; loaded best_params_tcsr.json.")
    elif RESUME:
        best_params = _resume_load_best_params_tcsr(RESULTS_DIR)
    if best_params is None:
        study       = run_bayesian_search_tcsr(search_pairs, splits, RESULTS_DIR)
        best_params = study.best_params
        print(f"\n[PHASE 1 DONE] Best val RMSE: {study.best_value:.4f}")
        save_search_outputs(study, RESULTS_DIR)
        with open(RESULTS_DIR / "best_params_tcsr.json", "w") as f:
            json.dump({
                **best_params,
                "binary_operators": _TCSR_BINARY_OPS,
                "unary_operators":  _TCSR_UNARY_OPS,
                "search_val_rmse":  study.best_value,
                "wall_hr_after_p1": elapsed_hr(),
                "feature_cols":     ["P_scaled", "T_scaled", "inv_T_raw", "log_P_raw"],
                "ablations":        _ablations,
                "partial":          False,   # search completed normally
            }, f, indent=2)
    else:
        print(f"  [SKIP] Phase 1 already complete.")

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 2: Full {CV_K}-fold CV (TC-SR)\n{'─'*70}")
    if SKIP_PHASE2:
        print(f"  [SKIP] Phase 2 skipped via --skip-phase2.")
        cv_new_df = pd.DataFrame()
    else:
        cv_new_df = run_full_cv_resume_tcsr(best_params, search_pairs, splits,
                                            _cv_done)
    cv_path = RESULTS_DIR / "cv_fold_results.csv"
    _append_csv(cv_path, cv_new_df)
    cv_df = pd.read_csv(cv_path) if cv_path.exists() else cv_new_df
    for sel in ("sel_valrmse", "sel_complexity"):
        sub = cv_df.rename(columns={c: c.replace(f"{sel}_", "")
                                    for c in cv_df.columns if c.startswith(sel)})
        _save_cv_summary_safe(sub, RESULTS_DIR, suffix=f"_{sel}")
    if not SKIP_PHASE2:
        print(f"\n  Phase 2 done — {len(cv_new_df)} new rows written.  "
              f"Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 3 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 3: Seed stability (TC-SR)\n{'─'*70}")
    if SKIP_PHASE3:
        print(f"  [SKIP] Phase 3 skipped via --skip-phase3.")
        stab_new_df = pd.DataFrame()
    else:
        stab_new_df = run_seed_stability_resume_tcsr(best_params, search_pairs,
                                                     splits, _stab_done)
    stab_raw_path = RESULTS_DIR / "stability_results_raw.csv"
    _append_csv(stab_raw_path, stab_new_df)
    stab_full_df = pd.read_csv(stab_raw_path) if stab_raw_path.exists() else stab_new_df
    if not stab_full_df.empty:
        save_stability_summary(stab_full_df, RESULTS_DIR)
    if not SKIP_PHASE3:
        print(f"\n  Phase 3 done — {len(stab_new_df)} new rows written.  "
              f"Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 4 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 4: Locked holdout evaluation (TC-SR)\n{'─'*70}")
    if SKIP_PHASE4:
        print(f"  [SKIP] Phase 4 skipped via --skip-phase4.")
        holdout_new_df = pd.DataFrame()
    else:
        holdout_new_df = run_tcsr_holdout_eval_resume(best_params, holdout_pairs,
                                                      splits, _hold_done)
    holdout_path = RESULTS_DIR / "tcsr_holdout_results.csv"
    _append_csv(holdout_path, holdout_new_df)
    if not SKIP_PHASE4:
        print(f"\n  Phase 4 done — {len(holdout_new_df)} new rows written.  "
              f"Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 5: Full TC-SR extrapolation ─────────────────────────────────────
    print(f"\n{'─'*70}\nTC-SR EXTRAPOLATION / PHASE 5  ({n_total} pairs)\n{'─'*70}")
    extrap_path = RESULTS_DIR / "tcsr_extrap_results.csv"
    if SKIP_PHASE5:
        print(f"  [SKIP] Phase 5 skipped via --skip-phase5.")
        print(f"         tcsr_extrap_results.csv left as-is.")
        tcsr_df   = pd.read_csv(extrap_path) if extrap_path.exists() else pd.DataFrame()
        extrap_new_df = pd.DataFrame()
    else:
        extrap_new_df = run_tcsr_extrapolation_resume(
            all_pairs, best_params, splits, _extrap_done)
        if extrap_path.exists() and len(extrap_new_df) > 0:
            existing_extrap = pd.read_csv(extrap_path)
            retried_ids     = set(extrap_new_df["pair_id"].astype(str))
            existing_extrap = existing_extrap[
                ~existing_extrap["pair_id"].astype(str).isin(retried_ids)]
            combined = pd.concat([existing_extrap, extrap_new_df],
                                 ignore_index=True, sort=False)
            combined.to_csv(extrap_path, index=False)
        elif len(extrap_new_df) > 0:
            extrap_new_df.to_csv(extrap_path, index=False)
        tcsr_df = pd.read_csv(extrap_path) if extrap_path.exists() else extrap_new_df
        print(f"\n  TC-SR arm complete — {len(extrap_new_df)} new rows written.  "
              f"Elapsed: {elapsed_hr():.2f} hr")

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  TC-SR ARM {'RESUMED AND' if RESUME else ''} COMPLETE")
    print(f"  Output    : {RESULTS_DIR}")
    print(f"  SR shared : {SR_SHARED_DIR}")
    if tcsr_df is not None and not tcsr_df.empty:
        n_ok   = int((~tcsr_df["fit_failed"].astype(bool)).sum()) \
                 if "fit_failed" in tcsr_df.columns else len(tcsr_df)
        n_fail = len(tcsr_df) - n_ok
        print(f"  Extrap results : {n_ok} succeeded, {n_fail} failed ({len(tcsr_df)} total)")
        # Quick three-way comparison if SR arm results are available.
        sr_extrap = SR_SHARED_DIR / "sr_extrap_results.csv"
        if sr_extrap.exists():
            sr_df = pd.read_csv(sr_extrap)
            for arm_df, arm_name in [(tcsr_df, "TC-SR"), (sr_df, "SR")]:
                col = "test_r2"
                if col in arm_df.columns:
                    ok = arm_df[col].dropna()
                    print(f"  {arm_name:6s} extrap R² : "
                          f"median={ok.median():.3f}  "
                          f"mean={ok.mean():.3f}  "
                          f"neg={int((ok < 0).sum())}/{len(ok)}")
    print(f"\n  Hand off to LM arm for three-way comparison:")
    print(f"    TCSR_RESULTS_DIR={RESULTS_DIR} \\")
    print(f"    SR_RESULTS_DIR={SR_SHARED_DIR} \\")
    print(f"    MODE={MODE} RUN_TAG={RUN_TAG} \\")
    print(f"    python extrap_benchmark_LM.py --mode {MODE}")
    print(f"{'='*70}")
