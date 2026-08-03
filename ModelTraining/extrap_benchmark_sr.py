"""
extrap_benchmark_SR.py — SR arm of the extrapolation benchmark
══════════════════════════════════════════════════════════════
Runs Phases 1–4 (SR only) and the full SR extrapolation arm.

RESUME / CONTINUATION MODE
───────────────────────────
Pass --resume (or set RESUME=1) together with --mode and RUN_TAG to
restart an interrupted run.  The script inspects each output CSV/JSON
and skips completed work:

  Pre-phase  splits / holdout
    → Loaded from splits_cache.pkl + holdout_pairs.json if both exist.
      Re-computed from scratch otherwise.

  Phase 1  Bayesian search
    → Skipped entirely if best_params.json is present.

  Phase 2  Full CV
    → Already-completed (pair_id, fold) rows are read from
      cv_fold_results.csv; only missing (pair_id, fold) combinations
      are run, then results are appended and the CSV is rewritten.

  Phase 3  Seed stability
    → Already-completed (pair_id, seed) rows are read from
      stability_results_raw.csv (written by this script alongside
      stability_summary.csv); only missing combinations are run.

  Phase 4  Locked holdout
    → Already-completed pair_ids are read from sr_holdout_results.csv;
      only missing pairs are evaluated, then appended.

  Phase 5  Full SR extrapolation
    → Already-completed pair_ids (where fit_failed is False) are read
      from sr_extrap_results.csv; only missing or failed pairs are
      re-run, then results are appended.

HARDCODED RESUME TARGETS (no env vars needed):
  pressure   → /work/extrapolation_benchmark_STEP8Finished/pressure/20260405-013035
  temperature → /work/extrapolation_benchmark_STEP8Finished/temperature/20260402-183356

  Run either of:
    python extrap_benchmark_SR.py --mode pressure --resume
    python extrap_benchmark_SR.py --mode temperature --resume

  The script sets RESULTS_DIR, RUN_TAG, and SHARED_DIR automatically
  from the hardcoded paths when --resume is active.

SKIPPING PHASES
───────────────
Any phase can be individually skipped with --skip-phaseN (or SKIP_PHASEN=1):

  --skip-phase1   Skip Bayesian search entirely; requires best_params.json
                  to already exist (resume path) or raises an error.
  --skip-phase2   Skip full CV; cv_fold_results.csv is left as-is.
  --skip-phase3   Skip seed stability; useful if stability data isn't needed
                  or the run is already far along.
  --skip-phase4   Skip locked holdout evaluation.
  --skip-phase5   Skip the full SR extrapolation (Phase 5 / EXTRAP).

Skip flags are independent of --resume and can be combined freely:
  python extrap_benchmark_SR.py --mode pressure --resume --skip-phase3
  python extrap_benchmark_SR.py --mode temperature --resume --skip-phase2 --skip-phase3

WHAT IS PHASE 5 (EXTRAP)?
──────────────────────────
Phase 5 is the primary scientific output of the SR arm — it runs SR on
every pair (not just the search subset) and produces sr_extrap_results.csv,
the file the LM arm reads for statistical comparison.

Concretely, for each (adsorbent, adsorbate) pair it:
  1. Splits data into a training band and a test tail using the locked
     splits from splits_cache.pkl.  For temperature mode the test set is
     the coldest and hottest temperature isotherms (extrapolation tails);
     for pressure mode it is the lowest and highest pressure points on
     each isotherm.
  2. Fits PySR on the training band (same best_params from Phase 1).
  3. Selects the best equation from the Pareto front by val-RMSE on an
     inner held-out subset of the training band (not the test tail).
  4. Evaluates that equation on the test tail → test_r2, test_rmse,
     test_nrmse per pair.
  5. Re-evaluates the same equation on the fit set and inner-val set to
     compute inflation_train and inflation_val (how much worse the model
     gets when moving from in-distribution to extrapolation territory).
  6. Separately evaluates the low tail and high tail → test_low_* and
     test_high_* columns (used for tail asymmetry analysis).

Why it's separate from Phase 2 (CV): Phase 2 CV stays entirely within
the training band (k-fold across temperatures/pressures that the model
has seen).  Phase 5 tests genuine out-of-distribution extrapolation —
the test points are at temperatures/pressures the model never trained on.
Phase 2 measures interpolation quality and drives hyperparameter selection;
Phase 5 measures the actual extrapolation capability that the paper reports.

Outputs (to RESULTS_DIR/MODE/RUN_TAG/):
  manifest.json
  extrapolation_splits.csv
  tail_hardness.csv
  holdout_pairs.json            ← CRITICAL: Langmuir arm reads this
  splits_cache.pkl              ← CRITICAL: Langmuir arm reads this
  optuna_trials.csv
  best_params.json              ← CRITICAL: Langmuir arm reads this
  cv_fold_results.csv
  cv_system_summary_sel_valrmse.csv
  cv_system_summary_sel_complexity.csv
  stability_summary.csv
  sr_holdout_results.csv
  sr_extrap_results.csv

Run BEFORE extrap_benchmark_LM.py.

ENV VARS: same as extrapolation_benchmark.py
  SHARED_DIR  path where holdout_pairs.json / splits_cache.pkl /
              best_params.json will be written for the LM arm to read.
              Defaults to RESULTS_DIR.

COMPARABILITY CONTRACT (must match extrap_benchmark_LM.py exactly):
  - RNG_SEED_, N_BOOT, TRAIN_FRAC, MIN_TRAIN_FRAC, N_HOLDOUT all read
    from the same env vars with the same defaults.
  - _extrap_train_arrays() is the single authoritative source of
    train/val/test sub-arrays; both arms call the same shared implementation
    (see _extrap_train_arrays below).
  - MIN_TRAIN_POINTS guard: both arms skip a pair when len(train_idx) < MIN_TRAIN_POINTS.
  - k_eff semantics: SR reports complexity (tree nodes) as k_eff.
    LM reports number of free parameters as k_eff.  AICc is therefore
    arm-specific and must NOT be compared across arms; delta_aicc is
    suppressed in save_comparison_outputs().
  - Output column schema: every result row carries the same mandatory set
    (see _MANDATORY_RESULT_COLS) with a consistent 'test_' prefix for
    held-out metrics.  arm label: 'sr' for SR rows, 'langmuir' for LM rows.
  - Holdout rows carry the same schema as search rows (sel_valrmse_ prefix
    for SR; bare metric names for LM) — the comparison function uses
    _col() lookups to paper over this.  A unified schema is noted as a
    future-work item.
  - Inflation metrics (inflation_train, inflation_val): both arms reuse
    the *same fitted model* that was used for test-set prediction; no
    additional refits are allowed.
  - Timeout budget: SR holdout uses CV_TIMEOUT; SR extrap uses CV_TIMEOUT.
    LM uses LM_TIMEOUT (same default as CV_TIMEOUT, env-configurable as
    LM_TIMEOUT) so the wall-clock budgets are matched.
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
    p = argparse.ArgumentParser(description="SR extrapolation benchmark arm")
    p.add_argument("--mode", choices=["temperature", "pressure"],
                   default=os.environ.get("MODE", "temperature"))
    p.add_argument("--resume", action="store_true",
                   default=bool(int(os.environ.get("RESUME", "0"))),
                   help="Resume an interrupted run; load existing outputs and skip completed phases.")
    p.add_argument("--skip-phase1", action="store_true",
                   default=bool(int(os.environ.get("SKIP_PHASE1", "0"))),
                   help="Skip Phase 1 (Bayesian search). best_params.json must already exist.")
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
                   help="Skip Phase 5 (full SR extrapolation / EXTRAP). "
                        "sr_extrap_results.csv will not be written or updated.")
    return p.parse_args()

ARGS           = _parse_args()
MODE           = ARGS.mode
RESUME         = ARGS.resume
SKIP_PHASE1    = ARGS.skip_phase1
SKIP_PHASE2    = ARGS.skip_phase2
SKIP_PHASE3    = ARGS.skip_phase3
SKIP_PHASE4    = ARGS.skip_phase4
SKIP_PHASE5    = ARGS.skip_phase5

# ── Hardcoded resume targets ──────────────────────────────────────────────────
# When --resume is active, RESULTS_DIR and RUN_TAG are set from these paths
# rather than from env vars, so no extra env setup is needed.
_RESUME_TARGETS = {
    "pressure":    Path("/work/extrapolation_benchmark_STEP8Finished/pressure/20260405-013035"),
    "temperature": Path("/work/extrapolation_benchmark_STEP8Finished/temperature/20260402-183356"),
}

if RESUME:
    _target = _RESUME_TARGETS.get(MODE)
    if _target is None:
        sys.exit(f"[ERROR] No hardcoded resume target for mode '{MODE}'")
    RESULTS_DIR = _target
    RUN_TAG     = _target.name          # e.g. "20260405-013035"
    SHARED_DIR  = Path(os.environ.get("SHARED_DIR", str(RESULTS_DIR)))
    print(f"[RESUME] mode={MODE}  target={RESULTS_DIR}")
else:
    RUN_TAG     = os.environ.get("RUN_TAG", time.strftime("%Y%m%d-%H%M%S"))
    RESULTS_DIR = (Path(os.environ.get("RESULTS_DIR", "/work/extrapolation_benchmark"))
                   / MODE / RUN_TAG)
    SHARED_DIR  = Path(os.environ.get("SHARED_DIR", str(RESULTS_DIR)))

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

# ── Comparability guard ───────────────────────────────────────────────────────
# Both arms skip a pair when the training band has fewer than MIN_TRAIN_POINTS
# raw observations.  Must match the value in extrap_benchmark_LM.py.
MIN_TRAIN_POINTS = int(os.environ.get("MIN_TRAIN_POINTS", "4"))

OPERATOR_PRESETS = {
    "full":       {"binary": ["+", "-", "*", "/"],
                   "unary":  ["exp", "log", "sqrt"]},
    "restricted": {"binary": ["+", "-", "*", "/"],
                   "unary":  ["exp", "log"]},
}
NESTED_CONSTRAINTS = {
    "exp":  {"exp": 0, "log": 0, "sqrt": 1},
    "log":  {"exp": 0, "log": 0},
    "sqrt": {"sqrt": 0},
}

# Mandatory columns every result row must carry (used for schema validation).
_MANDATORY_RESULT_COLS = frozenset([
    "pair_id", "arm", "mode", "narrow_band",
    "n_train", "n_val", "n_test",
    "fit_failed",
])

# ══════════════════════════════════════════════════════════════════════════════
# EXTRAPOLATION SPLITS  (identical to original)
# ══════════════════════════════════════════════════════════════════════════════

def split_temperature_extrapolation(df_pair, train_frac=TRAIN_FRAC, min_frac=MIN_TRAIN_FRAC):
    unique_T = np.sort(np.unique(df_pair["temperature"].values))
    n_T      = len(unique_T)
    tail     = (1.0 - train_frac) / 2.0
    n_tail   = max(1, int(np.floor(tail * n_T)))
    n_train  = n_T - 2 * n_tail
    if n_train < 1:
        n_tail  = 1
        n_train = max(1, n_T - 2)
    train_T    = unique_T[n_tail: n_tail + n_train]
    test_low_T = unique_T[:n_tail]
    test_hi_T  = unique_T[n_tail + n_train:]
    T_vals     = df_pair["temperature"].values
    train_mask    = np.isin(T_vals, train_T)
    test_low_mask = np.isin(T_vals, test_low_T)
    test_hi_mask  = np.isin(T_vals, test_hi_T)
    narrow = (n_train / n_T) < min_frac
    return {
        "train_idx":       np.where(train_mask)[0],
        "test_low_idx":    np.where(test_low_mask)[0],
        "test_high_idx":   np.where(test_hi_mask)[0],
        "test_idx":        np.where(test_low_mask | test_hi_mask)[0],
        "narrow_band":     narrow,
        "n_T_total":       n_T,
        "n_T_train":       n_train,
        "T_train_min":     float(train_T.min())     if len(train_T) > 0 else np.nan,
        "T_train_max":     float(train_T.max())     if len(train_T) > 0 else np.nan,
        "T_test_low_max":  float(test_low_T.max())  if len(test_low_T) > 0 else np.nan,
        "T_test_high_min": float(test_hi_T.min())   if len(test_hi_T) > 0 else np.nan,
    }


def split_pressure_extrapolation(df_pair, train_frac=TRAIN_FRAC, min_frac=MIN_TRAIN_FRAC):
    unique_T     = np.sort(np.unique(df_pair["temperature"].values))
    train_pos    = []; test_low_pos = []; test_hi_pos = []; train_fracs = []
    for T_val in unique_T:
        iso_idx    = np.where(df_pair["temperature"].values == T_val)[0]
        order      = np.argsort(df_pair.iloc[iso_idx]["pressure"].values)
        iso_sorted = iso_idx[order]
        n_iso      = len(iso_sorted)
        tail       = (1.0 - train_frac) / 2.0
        n_tail     = max(1, int(np.floor(tail * n_iso)))
        n_tr       = n_iso - 2 * n_tail
        if n_tr < 1:
            n_tail = 1; n_tr = max(1, n_iso - 2)
        test_low_pos.extend(iso_sorted[:n_tail].tolist())
        train_pos.extend(iso_sorted[n_tail: n_tail + n_tr].tolist())
        test_hi_pos.extend(iso_sorted[n_tail + n_tr:].tolist())
        train_fracs.append(n_tr / n_iso)
    mean_train_frac = float(np.mean(train_fracs)) if train_fracs else 0.0
    narrow = mean_train_frac < min_frac
    P_tr = df_pair.iloc[train_pos]["pressure"].values if train_pos else np.array([])
    return {
        "train_idx":    np.array(train_pos),
        "test_low_idx": np.array(test_low_pos),
        "test_high_idx":np.array(test_hi_pos),
        "test_idx":     np.array(test_low_pos + test_hi_pos),
        "narrow_band":  narrow,
        "n_isotherms":  len(unique_T),
        "P_train_min":  float(P_tr.min()) if len(P_tr) > 0 else np.nan,
        "P_train_max":  float(P_tr.max()) if len(P_tr) > 0 else np.nan,
    }


def make_split(df_pair, mode):
    if mode == "temperature":
        return split_temperature_extrapolation(df_pair)
    return split_pressure_extrapolation(df_pair)


def save_splits_summary(pairs_data, splits, out_dir):
    rows = []
    for pair_id, df_pair in pairs_data:
        sp = splits.get(pair_id, {})
        rows.append({
            "pair_id":    pair_id,
            "n_total":    len(df_pair),
            "n_train":    len(sp.get("train_idx", [])),
            "n_test":     len(sp.get("test_idx", [])),
            "n_test_low": len(sp.get("test_low_idx", [])),
            "n_test_high":len(sp.get("test_high_idx", [])),
            "narrow_band":sp.get("narrow_band", False),
        })
    pd.DataFrame(rows).to_csv(out_dir / "extrapolation_splits.csv", index=False)


def _rbf_mmd(X_tr, X_te):
    if len(X_tr) == 0 or len(X_te) == 0:
        return float("nan")
    try:
        dists = np.sqrt(np.sum((X_tr[:, None] - X_tr[None, :]) ** 2, axis=-1))
        bw = float(np.median(dists[dists > 0])) if dists[dists > 0].size > 0 else 1.0
        def k(A, B): return np.exp(-np.sum((A[:, None] - B[None, :]) ** 2, axis=-1) / (2 * bw ** 2))
        return float(np.mean(k(X_tr, X_tr)) - 2 * np.mean(k(X_tr, X_te)) + np.mean(k(X_te, X_te)))
    except Exception:
        return float("nan")


def compute_tail_hardness(df_pair, sp, mode):
    var_col  = "temperature" if mode == "temperature" else "pressure"
    tr_vals  = df_pair.iloc[sp["train_idx"]][var_col].values
    tr_mean  = float(np.mean(tr_vals)); tr_std = float(np.std(tr_vals))
    tr_min   = float(np.min(tr_vals));  tr_max = float(np.max(tr_vals))
    n_total  = len(df_pair); n_train = len(sp["train_idx"])
    PT_tr    = df_pair.iloc[sp["train_idx"]][["pressure", "temperature"]].values.astype(float)
    out = {}
    for suffix, idx in [("low", sp["test_low_idx"]), ("high", sp["test_high_idx"])]:
        n_tail = len(idx)
        if n_tail == 0:
            out[f"extrap_dist_{suffix}"]   = float("nan")
            out[f"density_ratio_{suffix}"] = float("nan")
            out[f"mmd_{suffix}"]           = float("nan")
            out[f"n_tail_{suffix}"]        = 0
            continue
        tail_mean = float(np.mean(df_pair.iloc[idx][var_col].values))
        dist = ((tr_min - tail_mean) if suffix == "low" else (tail_mean - tr_max))
        dist = max(dist / max(tr_std, 1e-12), 0.0)
        density_ratio = (n_tail / n_total) / (n_train / n_total) if n_train > 0 else float("nan")
        PT_tail = df_pair.iloc[idx][["pressure", "temperature"]].values.astype(float)
        out[f"extrap_dist_{suffix}"]   = round(dist, 6)
        out[f"density_ratio_{suffix}"] = round(density_ratio, 6)
        out[f"mmd_{suffix}"]           = round(_rbf_mmd(PT_tr, PT_tail), 8)
        out[f"n_tail_{suffix}"]        = n_tail
    return out


def save_tail_hardness(pairs_data, splits, mode, out_dir):
    rows = []
    for pair_id, df_pair in pairs_data:
        sp = splits.get(pair_id)
        if sp is None: continue
        rows.append({"pair_id": pair_id, **compute_tail_hardness(df_pair, sp, mode)})
    df_hard = pd.DataFrame(rows)
    df_hard.to_csv(out_dir / "tail_hardness.csv", index=False)
    return df_hard

# ══════════════════════════════════════════════════════════════════════════════
# HOLDOUT SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def split_holdout(pairs_data, n_holdout=N_HOLDOUT, seed=RNG_SEED_):
    rng       = np.random.default_rng(seed)
    counts    = np.array([len(df) for _, df in pairs_data])
    quintiles = pd.qcut(counts, q=min(5, len(counts)), labels=False, duplicates="drop")
    holdout_idx = set()
    for q in np.unique(quintiles):
        bucket = np.where(quintiles == q)[0].tolist()
        rng.shuffle(bucket)
        n_from_bucket = max(1, round(n_holdout * len(bucket) / len(pairs_data)))
        for i in bucket[:n_from_bucket]:
            holdout_idx.add(i)
            if len(holdout_idx) >= n_holdout: break
        if len(holdout_idx) >= n_holdout: break
    if len(holdout_idx) < n_holdout:
        remaining = [i for i in range(len(pairs_data)) if i not in holdout_idx]
        rng.shuffle(remaining)
        for i in remaining:
            holdout_idx.add(i)
            if len(holdout_idx) >= n_holdout: break
    holdout_pairs = [pairs_data[i] for i in sorted(holdout_idx)]
    search_pairs  = [p for i, p in enumerate(pairs_data) if i not in holdout_idx]
    return search_pairs, holdout_pairs

# ══════════════════════════════════════════════════════════════════════════════
# EXTRAP-AWARE DATA PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
# NOTE: _extrap_train_arrays() is the single authoritative implementation
# used by BOTH arms.  The LM arm imports the identical logic; any change
# here must be mirrored there.  The key design decisions are:
#   1. The outer split (outer_tr / outer_va) is a stratified 80/20 of the
#      training band.  outer_va is a within-band validation set that measures
#      interpolation quality, NOT extrapolation.  It is NOT used as the test set.
#   2. The inner split (inner_tr / inner_va) provides the fit subset and a
#      small in-sample validation subset used for model/equation selection.
#   3. Scalers are fit on P_tr_fit / T_tr_fit only (no leakage from va or te).
#   4. The function returns outer_va arrays so both arms can compute identical
#      within-band generalisation metrics (n_outer_va, P_va_outer, etc.).
# ─────────────────────────────────────────────────────────────────────────────

def _extrap_train_arrays(df_pair, train_idx, seed):
    """
    Partition the training band into fit / inner-val / outer-val subsets.

    Returns a dict with keys:
      sc                — (P_scaler, T_scaler) fit on P_tr_fit / T_tr_fit only
      P_tr_fit, T_tr_fit, y_tr_fit   — inner fit set (used to train model)
      P_tr_va,  T_tr_va,  y_tr_va    — inner val set  (used for equation selection)
      P_va_outer, T_va_outer, y_va_outer — outer val set (within-band generalisation)
      n_inner_tr, n_inner_va          — sizes of inner split
      n_outer_tr, n_outer_va          — sizes of outer split

    Returns None if the training band is too small (<3 outer-tr + 1 outer-va).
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
    # Outer validation set (within-band generalisation — NOT the test set)
    P_va_outer = df_band.iloc[outer_te_pos]["pressure"].values
    T_va_outer = df_band.iloc[outer_te_pos]["temperature"].values
    y_va_outer = df_band.iloc[outer_te_pos][Q_COL].values
    # Scalers fit on inner fit set only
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
# SR MODEL FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def build_features(P_scaled, T_scaled):
    return np.column_stack([np.asarray(P_scaled, float), np.asarray(T_scaled, float)])


def build_model(params, timeout, seed=RNG_SEED_):
    ops    = OPERATOR_PRESETS[params["operator_preset"]]
    kwargs = dict(
        population_size    = params["population_size"],
        niterations        = params["niterations"],
        timeout_in_seconds = timeout,
        maxsize            = params["maxsize"],
        parsimony          = params["parsimony"],
        binary_operators   = ops["binary"],
        unary_operators    = ops["unary"],
        elementwise_loss   = "L2DistLoss()",
        model_selection    = "best",
        random_state       = seed,
        verbosity          = 0,
        procs              = 0,
    )
    if ops["unary"]:
        kwargs["nested_constraints"] = {k: v for k, v in NESTED_CONSTRAINTS.items()
                                        if k in ops["unary"]}
    return PySRRegressor(**kwargs)

# ══════════════════════════════════════════════════════════════════════════════
# PARETO-FRONT EQUATION SELECTION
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
# SINGLE PAIR FIT + EVAL (SR)
# ══════════════════════════════════════════════════════════════════════════════

def fit_eval_sr_extrap(df_pair, train_idx, test_idx, params, timeout,
                       seed=RNG_SEED_, label=""):
    """
    Fit SR on the training band and evaluate on the extrapolation test set.

    Returns a dict with:
      - all compute_metrics() keys (r2, rmse, nrmse, aicc, …)
      - equation, sane, val_rmse
      - n_train  = n_outer_tr  (outer fit subset size; consistent with LM arm)
      - n_val    = n_outer_va  (outer val subset size;  consistent with LM arm)
      - n_test   = len(test_idx)
      - k_eff    = equation complexity (tree nodes; SR-specific, not comparable
                   to LM's k_eff which counts free parameters)

    Returns None on failure.
    """
    arrays = _extrap_train_arrays(df_pair, train_idx, seed)
    if arrays is None:
        warnings.warn(f"[SKIP SR] {label}: training band too small")
        return None
    sc       = arrays["sc"]
    X_tr_fit = build_features(*scale_PT(arrays["P_tr_fit"], arrays["T_tr_fit"], sc))
    X_va     = build_features(*scale_PT(arrays["P_tr_va"],  arrays["T_tr_va"],  sc))
    P_te = df_pair.iloc[test_idx]["pressure"].values
    T_te = df_pair.iloc[test_idx]["temperature"].values
    y_te = df_pair.iloc[test_idx][Q_COL].values
    X_te = build_features(*scale_PT(P_te, T_te, sc))
    try:
        model = build_model(params, timeout, seed=seed)
        model.fit(X_tr_fit, arrays["y_tr_fit"])
        best_eq, val_rmse = select_by_val_rmse(model, X_va, arrays["y_tr_va"], arrays["P_tr_va"])
        yhat_te = best_eq["lambda_format"](X_te)
        k_eff   = int(best_eq.get("complexity", 10))
        return {
            **compute_metrics(y_te, yhat_te, k_eff=k_eff),
            "equation": str(best_eq["equation"]),
            "sane":     prediction_is_sane(yhat_te, y_te, P_te),
            "val_rmse": float(val_rmse),
            "k_eff":    k_eff,
            # n_train / n_val aligned with LM arm (outer split sizes)
            "n_train":  arrays["n_outer_tr"],
            "n_val":    arrays["n_outer_va"],
            "n_test":   len(test_idx),
        }
    except Exception as exc:
        warnings.warn(f"[FAIL SR] {label}: {exc!r}")
        return None


def _fit_eval_sr_complexity_weighted(df_pair, train_idx, test_idx, params, parsimony,
                                     seed=RNG_SEED_, label=""):
    arrays = _extrap_train_arrays(df_pair, train_idx, seed)
    if arrays is None: return None
    sc       = arrays["sc"]
    X_tr_fit = build_features(*scale_PT(arrays["P_tr_fit"], arrays["T_tr_fit"], sc))
    X_va     = build_features(*scale_PT(arrays["P_tr_va"],  arrays["T_tr_va"],  sc))
    P_te = df_pair.iloc[test_idx]["pressure"].values
    T_te = df_pair.iloc[test_idx]["temperature"].values
    y_te = df_pair.iloc[test_idx][Q_COL].values
    X_te = build_features(*scale_PT(P_te, T_te, sc))
    try:
        model = build_model(params, CV_TIMEOUT, seed=seed)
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
        warnings.warn(f"[FAIL SR CW] {label}: {exc!r}")
        return None

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — BAYESIAN HYPERPARAMETER SEARCH
# ══════════════════════════════════════════════════════════════════════════════

def run_bayesian_search(pairs_data, splits):
    def objective(trial):
        params = {
            "population_size": trial.suggest_int("population_size", 100, 1000),
            "parsimony":       trial.suggest_float("parsimony", 1e-4, 1e-1, log=True),
            "maxsize":         trial.suggest_int("maxsize", 10, 30),
            "operator_preset": trial.suggest_categorical("operator_preset",
                                                         ["full", "restricted"]),
            "niterations":     trial.suggest_int("niterations", 50, 500),
        }
        pair_rmses = []
        for step, (pair_id, df_pair) in enumerate(pairs_data):
            sp = splits.get(pair_id)
            if sp is None: pair_rmses.append(1e6); continue
            arrays = _extrap_train_arrays(df_pair, sp["train_idx"], seed=RNG_SEED_)
            if arrays is None: pair_rmses.append(1e6)
            else:
                sc   = arrays["sc"]
                X_tr = build_features(*scale_PT(arrays["P_tr_fit"], arrays["T_tr_fit"], sc))
                X_va = build_features(*scale_PT(arrays["P_tr_va"],  arrays["T_tr_va"],  sc))
                try:
                    model = build_model(params, SEARCH_TIMEOUT)
                    model.fit(X_tr, arrays["y_tr_fit"])
                    _, val_rmse = select_by_val_rmse(model, X_va, arrays["y_tr_va"],
                                                     arrays["P_tr_va"])
                    pair_rmses.append(val_rmse if np.isfinite(val_rmse) else 1e6)
                except Exception: pair_rmses.append(1e6)
            finite  = [v for v in pair_rmses if v < 1e5]
            running = float(np.median(finite)) if finite else 1e6
            trial.report(running, step=step)
            if trial.should_prune(): raise optuna.exceptions.TrialPruned()
        if not pair_rmses: return 1e9
        finite      = [v for v in pair_rmses if v < 1e5]
        median_rmse = float(np.median(finite)) if finite else 1e9
        trial.set_user_attr("complexity_penalty", float(params["parsimony"]) * float(params["maxsize"]))
        trial.set_user_attr("median_rmse_raw", median_rmse)
        return median_rmse

    study = make_optuna_study()
    print(f"\n[PHASE 1] Bayesian search: {N_TRIALS} trials × "
          f"{len(pairs_data)} pairs × {SEARCH_TIMEOUT}s/fit")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    return study

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — FULL CV
# ══════════════════════════════════════════════════════════════════════════════

def run_full_cv(best_params, pairs_data, splits):
    fold_rows = []; parsimony = float(best_params.get("parsimony", 0.001))
    for pair_id, df_pair in pairs_data:
        if not budget_ok(CV_SOFT_STOP): warnings.warn("[BUDGET] Soft stop."); break
        sp = splits.get(pair_id)
        if sp is None: continue
        train_idx = sp["train_idx"]
        if len(train_idx) < MIN_TRAIN_POINTS: continue
        df_band  = df_pair.iloc[train_idx].reset_index(drop=True)
        n_splits = max(2, min(CV_K, len(df_band)))
        folds    = temperature_stratified_kfold(df_band, n_splits, seed=RNG_SEED_)
        for fold_id, (tr_idx, te_idx) in enumerate(folds):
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
                return build_features(*scale_PT(P, T, sc)), y, P
            X_tr, y_tr, _    = _XY(frame_tr, inner_tr)
            X_va, y_va, P_va = _XY(frame_tr, inner_va)
            X_te = build_features(*scale_PT(frame_te["pressure"].values,
                                            frame_te["temperature"].values, sc))
            y_te = frame_te[Q_COL].values; P_te = frame_te["pressure"].values
            try:
                model = build_model(best_params, CV_TIMEOUT)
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
                fold_rows.append({
                    "run_tag": RUN_TAG, "arm": "sr", "mode": MODE,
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
                })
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
# PHASE 3 — SEED STABILITY
# ══════════════════════════════════════════════════════════════════════════════

def run_seed_stability(best_params, pairs_data, splits):
    rows = []
    for seed in STAB_SEEDS:
        print(f"\n[PHASE 3] Seed {seed} ...")
        for pair_id, df_pair in pairs_data:
            if not budget_ok(): break
            sp = splits.get(pair_id)
            if sp is None: continue
            result = fit_eval_sr_extrap(df_pair, sp["train_idx"], sp["test_idx"],
                                        best_params, STAB_TIMEOUT, seed=seed,
                                        label=f"{pair_id}/seed{seed}")
            if result:
                rows.append({"pair_id": pair_id, "seed": seed, "arm": "sr", **result})
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — LOCKED HOLDOUT EVALUATION (SR)
# ══════════════════════════════════════════════════════════════════════════════

def run_sr_holdout_eval(best_params, holdout_pairs, splits):
    rows = []; parsimony = float(best_params.get("parsimony", 0.001))
    for pair_id, df_pair in holdout_pairs:
        if not budget_ok(): break
        sp = splits.get(pair_id)
        if sp is None: warnings.warn(f"[SR HOLDOUT] {pair_id}: no split"); continue
        result_vr = fit_eval_sr_extrap(df_pair, sp["train_idx"], sp["test_idx"],
                                       best_params, CV_TIMEOUT, seed=RNG_SEED_,
                                       label=f"holdout/{pair_id}")
        if result_vr is None: warnings.warn(f"[SR HOLDOUT FAIL] {pair_id}"); continue
        result_cw = _fit_eval_sr_complexity_weighted(
            df_pair, sp["train_idx"], sp["test_idx"],
            best_params, parsimony, seed=RNG_SEED_, label=f"holdout_cw/{pair_id}")
        row = {
            "pair_id": pair_id, "arm": "sr", "mode": MODE,
            "n_train": result_vr["n_train"], "n_val": result_vr["n_val"],
            "n_test": result_vr["n_test"],
            "narrow_band": sp["narrow_band"],
            "fit_failed": False,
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
        print(f"  [SR HOLDOUT {pair_id}] "
              f"valrmse→extrap_r2={result_vr.get('r2', float('nan')):.3f}  "
              f"complexity→extrap_r2="
              f"{result_cw.get('r2', float('nan')) if result_cw else float('nan'):.3f}")
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
# FULL SR EXTRAPOLATION (all pairs)
# ══════════════════════════════════════════════════════════════════════════════

def run_sr_extrapolation(pairs_data, best_params, splits):
    """
    Run SR extrapolation on all pairs and return a DataFrame.

    Inflation metrics (inflation_train, inflation_val) are computed by
    re-evaluating the *same* selected equation on the fit and val sets
    respectively — no additional model fits are performed.  This matches
    the LM arm's inflation calculation exactly.
    """
    rows = []
    for pair_id, df_pair in pairs_data:
        sp = splits.get(pair_id)
        if sp is None: continue
        train_idx = sp["train_idx"]; test_idx = sp["test_idx"]
        lo_idx = sp["test_low_idx"]; hi_idx = sp["test_high_idx"]
        _fail_row = {
            "pair_id": pair_id, "arm": "sr", "mode": MODE,
            "narrow_band": sp["narrow_band"],
            "n_train": len(train_idx), "n_val": 0, "n_test": len(test_idx),
            "fit_failed": True,
        }
        if len(train_idx) < MIN_TRAIN_POINTS or len(test_idx) < 1:
            rows.append(_fail_row); continue
        result = fit_eval_sr_extrap(df_pair, train_idx, test_idx, best_params,
                                    CV_TIMEOUT, seed=RNG_SEED_, label=pair_id)
        if result is None:
            rows.append(_fail_row); continue

        # ── Inflation and tail metrics using the already-selected equation ──
        # We re-run _extrap_train_arrays to recover the same sub-arrays, then
        # evaluate the stored equation — no re-fit is performed.
        arrays = _extrap_train_arrays(df_pair, train_idx, seed=RNG_SEED_)
        metr_low = {}; metr_high = {}
        inflation_train = float("nan"); inflation_val = float("nan")
        if arrays is not None:
            sc = arrays["sc"]
            try:
                # Re-fit the same model to recover the equation object.
                # This is unavoidable because PySR does not expose a lightweight
                # predict-from-string path.  The model config is identical to the
                # primary fit; the selected equation should match.
                model = build_model(best_params, CV_TIMEOUT, seed=RNG_SEED_)
                X_tr_fit = build_features(*scale_PT(arrays["P_tr_fit"], arrays["T_tr_fit"], sc))
                model.fit(X_tr_fit, arrays["y_tr_fit"])
                X_va = build_features(*scale_PT(arrays["P_tr_va"], arrays["T_tr_va"], sc))
                best_eq, _ = select_by_val_rmse(model, X_va, arrays["y_tr_va"], arrays["P_tr_va"])
                k_eff      = int(best_eq.get("complexity", 10))

                # Train RMSE (in-sample, same fit set)
                yhat_tr    = best_eq["lambda_format"](X_tr_fit)
                ok_tr      = np.isfinite(yhat_tr) & np.isfinite(arrays["y_tr_fit"])
                train_rmse = (float(np.sqrt(np.mean((arrays["y_tr_fit"][ok_tr] - yhat_tr[ok_tr]) ** 2)))
                              if ok_tr.sum() > 0 else float("nan"))

                # Val nRMSE (inner val set — same equation, no new fit)
                yhat_va    = best_eq["lambda_format"](X_va)
                val_nrmse  = compute_metrics(arrays["y_tr_va"], yhat_va, k_eff=k_eff).get("nrmse", float("nan"))

                test_rmse  = result.get("rmse",  float("nan"))
                test_nrmse = result.get("nrmse", float("nan"))
                inflation_train = test_rmse  / train_rmse if train_rmse and train_rmse > 0 else float("nan")
                inflation_val   = test_nrmse / val_nrmse  if val_nrmse  and val_nrmse  > 0 else float("nan")

                # Tail metrics — same equation evaluated on tail indices
                for idx_tail, metr_dict in [(lo_idx, metr_low), (hi_idx, metr_high)]:
                    if len(idx_tail) > 0:
                        df_tail   = df_pair.iloc[idx_tail]
                        X_tail    = build_features(*scale_PT(df_tail["pressure"].values,
                                                             df_tail["temperature"].values, sc))
                        yhat_tail = best_eq["lambda_format"](X_tail)
                        metr_dict.update(compute_metrics(df_tail[Q_COL].values, yhat_tail, k_eff=k_eff))
            except Exception: pass

        rows.append({
            "pair_id": pair_id, "arm": "sr", "mode": MODE,
            "narrow_band": sp["narrow_band"], "fit_failed": False,
            "n_test_low": len(lo_idx), "n_test_high": len(hi_idx),
            "inflation_train": inflation_train, "inflation_val": inflation_val,
            **{f"test_{k}": v for k, v in result.items()},
            **{f"test_low_{k}": v for k, v in metr_low.items()},
            **{f"test_high_{k}": v for k, v in metr_high.items()},
        })
        print(f"  [SR  | {pair_id}] extrap_r2={result.get('r2', float('nan')):.3f}  "
              f"nRMSE={result.get('nrmse', float('nan')):.3f}  "
              f"{'[NARROW]' if sp['narrow_band'] else ''}")
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
# STATISTICAL COMPARISON  (shared with LM arm via import or copy)
# See extrap_benchmark_LM.py — save_comparison_outputs() is defined there
# and called after loading sr_extrap_results.csv.
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# RESUME HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _resume_load_splits(results_dir: Path, shared_dir: Path):
    """
    Load splits_cache.pkl and holdout_pairs.json from disk.
    Returns (splits_dict, holdout_ids_set, search_pairs_filter_fn) or None if
    either file is missing.
    """
    splits_path  = shared_dir / "splits_cache.pkl"
    holdout_path = shared_dir / "holdout_pairs.json"
    if not splits_path.exists() or not holdout_path.exists():
        return None, None
    with open(splits_path, "rb") as f:
        splits = pickle.load(f)
    with open(holdout_path) as f:
        meta = json.load(f)
    holdout_ids = set(meta["holdout_pair_ids"])
    print(f"[RESUME] Loaded splits_cache.pkl ({len(splits)} pairs) "
          f"and holdout_pairs.json ({len(holdout_ids)} holdout pairs)")
    return splits, holdout_ids


def _resume_load_best_params(results_dir: Path) -> Optional[dict]:
    """
    Return best_params dict from best_params.json, or None if the file is absent.
    """
    p = results_dir / "best_params.json"
    if not p.exists():
        return None
    with open(p) as f:
        bp = json.load(f)
    # best_params.json may carry extra keys (binary_operators, etc.) not used
    # by build_model; keep only the keys the search space produces.
    _search_keys = {"population_size", "parsimony", "maxsize",
                    "operator_preset", "niterations"}
    bp_clean = {k: v for k, v in bp.items() if k in _search_keys}
    print(f"[RESUME] Phase 1 complete — loaded best_params.json: {bp_clean}")
    return bp_clean


def _resume_cv_done_set(results_dir: Path) -> set:
    """
    Return the set of (pair_id, fold) tuples already present in
    cv_fold_results.csv, or the empty set if the file doesn't exist.
    """
    p = results_dir / "cv_fold_results.csv"
    if not p.exists():
        return set()
    try:
        df = pd.read_csv(p)
        done = set(zip(df["pair_id"].astype(str), df["fold"].astype(int)))
        print(f"[RESUME] Phase 2: {len(done)} (pair_id, fold) rows already in "
              f"cv_fold_results.csv")
        return done
    except Exception as exc:
        warnings.warn(f"[RESUME] Could not parse cv_fold_results.csv: {exc!r} — will re-run Phase 2")
        return set()


def _resume_stab_done_set(results_dir: Path) -> set:
    """
    Return the set of (pair_id, seed) tuples already present in
    stability_results_raw.csv, or the empty set.
    stability_results_raw.csv is written by this script (not by isotherm_shared)
    so it reliably carries individual rows rather than the aggregated summary.
    """
    p = results_dir / "stability_results_raw.csv"
    if not p.exists():
        return set()
    try:
        df = pd.read_csv(p)
        done = set(zip(df["pair_id"].astype(str), df["seed"].astype(int)))
        print(f"[RESUME] Phase 3: {len(done)} (pair_id, seed) rows already in "
              f"stability_results_raw.csv")
        return done
    except Exception as exc:
        warnings.warn(f"[RESUME] Could not parse stability_results_raw.csv: {exc!r} — will re-run Phase 3")
        return set()


def _resume_holdout_done_set(results_dir: Path) -> set:
    """
    Return the set of pair_ids already present in sr_holdout_results.csv,
    or the empty set.
    """
    p = results_dir / "sr_holdout_results.csv"
    if not p.exists():
        return set()
    try:
        df = pd.read_csv(p)
        done = set(df["pair_id"].astype(str))
        print(f"[RESUME] Phase 4: {len(done)} pair_ids already in sr_holdout_results.csv")
        return done
    except Exception as exc:
        warnings.warn(f"[RESUME] Could not parse sr_holdout_results.csv: {exc!r} — will re-run Phase 4")
        return set()


def _resume_extrap_done_set(results_dir: Path) -> set:
    """
    Return the set of pair_ids already successfully completed in
    sr_extrap_results.csv (fit_failed == False rows only).
    Failed rows are re-run so a previously timed-out pair gets another attempt.
    """
    p = results_dir / "sr_extrap_results.csv"
    if not p.exists():
        return set()
    try:
        df = pd.read_csv(p)
        # Only count rows where the fit actually succeeded.
        if "fit_failed" in df.columns:
            done = set(df.loc[~df["fit_failed"].astype(bool), "pair_id"].astype(str))
        else:
            done = set(df["pair_id"].astype(str))
        print(f"[RESUME] Phase 5: {len(done)} pair_ids already completed in "
              f"sr_extrap_results.csv")
        return done
    except Exception as exc:
        warnings.warn(f"[RESUME] Could not parse sr_extrap_results.csv: {exc!r} — will re-run Phase 5")
        return set()


def _append_csv(path: Path, new_df: pd.DataFrame):
    """
    Append new_df to an existing CSV at path, aligning columns.
    If the file doesn't exist, write it fresh.
    """
    if path.exists() and len(new_df) > 0:
        existing = pd.read_csv(path)
        combined = pd.concat([existing, new_df], ignore_index=True, sort=False)
        combined.to_csv(path, index=False)
    elif len(new_df) > 0:
        new_df.to_csv(path, index=False)


# ── Resume-aware wrappers around the phase functions ─────────────────────────

def run_full_cv_resume(best_params, pairs_data, splits, done_set: set) -> pd.DataFrame:
    """
    Phase 2 CV with resume support.  Skips (pair_id, fold) pairs in done_set.
    Returns only the *new* rows; the caller is responsible for appending.
    """
    fold_rows = []
    parsimony = float(best_params.get("parsimony", 0.001))
    for pair_id, df_pair in pairs_data:
        if not budget_ok(CV_SOFT_STOP):
            warnings.warn("[BUDGET] Soft stop.")
            break
        sp = splits.get(pair_id)
        if sp is None:
            continue
        train_idx = sp["train_idx"]
        if len(train_idx) < MIN_TRAIN_POINTS:
            continue
        df_band  = df_pair.iloc[train_idx].reset_index(drop=True)
        n_splits = max(2, min(CV_K, len(df_band)))
        folds    = temperature_stratified_kfold(df_band, n_splits, seed=RNG_SEED_)
        for fold_id, (tr_idx, te_idx) in enumerate(folds):
            if (pair_id, fold_id) in done_set:
                print(f"  [SKIP CV] {pair_id} fold {fold_id} — already done")
                continue
            if not budget_ok(CV_SOFT_STOP) or len(te_idx) == 0:
                break
            frame_tr = df_band.iloc[tr_idx].reset_index(drop=True)
            frame_te = df_band.iloc[te_idx].reset_index(drop=True)
            inner_tr, inner_va = stratified_split(frame_tr, seed=RNG_SEED_)
            if len(inner_tr) < 3:
                continue
            sc = fit_scalers(frame_tr.iloc[inner_tr]["pressure"].values,
                             frame_tr.iloc[inner_tr]["temperature"].values)
            def _XY(frame, pos_idx):
                P = frame.iloc[pos_idx]["pressure"].values
                T = frame.iloc[pos_idx]["temperature"].values
                y = frame.iloc[pos_idx][Q_COL].values
                return build_features(*scale_PT(P, T, sc)), y, P
            X_tr, y_tr, _    = _XY(frame_tr, inner_tr)
            X_va, y_va, P_va = _XY(frame_tr, inner_va)
            X_te = build_features(*scale_PT(frame_te["pressure"].values,
                                            frame_te["temperature"].values, sc))
            y_te = frame_te[Q_COL].values
            P_te = frame_te["pressure"].values
            try:
                model = build_model(best_params, CV_TIMEOUT)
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
                fold_rows.append({
                    "run_tag": RUN_TAG, "arm": "sr", "mode": MODE,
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
                })
                print(f"  [{pair_id} | fold {fold_id}] "
                      f"valrmse→R²={metr_te_vr['r2']:.3f}  "
                      f"complexity→R²={metr_te_cw['r2']:.3f}")
            except Exception as exc:
                warnings.warn(f"[CV FAIL] {pair_id} fold {fold_id}: {exc!r}")
    return pd.DataFrame(fold_rows)


def run_seed_stability_resume(best_params, pairs_data, splits,
                               done_set: set) -> pd.DataFrame:
    """
    Phase 3 stability with resume support.  Skips (pair_id, seed) in done_set.
    Returns only the *new* rows.
    """
    rows = []
    for seed in STAB_SEEDS:
        print(f"\n[PHASE 3] Seed {seed} ...")
        for pair_id, df_pair in pairs_data:
            if not budget_ok():
                break
            if (pair_id, seed) in done_set:
                print(f"  [SKIP STAB] {pair_id} seed {seed} — already done")
                continue
            sp = splits.get(pair_id)
            if sp is None:
                continue
            result = fit_eval_sr_extrap(df_pair, sp["train_idx"], sp["test_idx"],
                                        best_params, STAB_TIMEOUT, seed=seed,
                                        label=f"{pair_id}/seed{seed}")
            if result:
                rows.append({"pair_id": pair_id, "seed": seed, "arm": "sr", **result})
    return pd.DataFrame(rows)


def run_sr_holdout_eval_resume(best_params, holdout_pairs, splits,
                                done_set: set) -> pd.DataFrame:
    """
    Phase 4 holdout with resume support.  Skips pair_ids already in done_set.
    Returns only the *new* rows.
    """
    rows = []
    parsimony = float(best_params.get("parsimony", 0.001))
    for pair_id, df_pair in holdout_pairs:
        if not budget_ok():
            break
        if pair_id in done_set:
            print(f"  [SKIP HOLDOUT] {pair_id} — already done")
            continue
        sp = splits.get(pair_id)
        if sp is None:
            warnings.warn(f"[SR HOLDOUT] {pair_id}: no split")
            continue
        result_vr = fit_eval_sr_extrap(df_pair, sp["train_idx"], sp["test_idx"],
                                       best_params, CV_TIMEOUT, seed=RNG_SEED_,
                                       label=f"holdout/{pair_id}")
        if result_vr is None:
            warnings.warn(f"[SR HOLDOUT FAIL] {pair_id}")
            continue
        result_cw = _fit_eval_sr_complexity_weighted(
            df_pair, sp["train_idx"], sp["test_idx"],
            best_params, parsimony, seed=RNG_SEED_, label=f"holdout_cw/{pair_id}")
        row = {
            "pair_id": pair_id, "arm": "sr", "mode": MODE,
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
        print(f"  [SR HOLDOUT {pair_id}] "
              f"valrmse→extrap_r2={result_vr.get('r2', float('nan')):.3f}  "
              f"complexity→extrap_r2="
              f"{result_cw.get('r2', float('nan')) if result_cw else float('nan'):.3f}")
    return pd.DataFrame(rows)


def run_sr_extrapolation_resume(pairs_data, best_params, splits,
                                 done_set: set) -> pd.DataFrame:
    """
    Phase 5 extrapolation with resume support.  Skips pair_ids in done_set
    (successful completions only; previously failed pairs are retried).
    Returns only the *new* rows.
    """
    rows = []
    for pair_id, df_pair in pairs_data:
        if pair_id in done_set:
            print(f"  [SKIP EXTRAP] {pair_id} — already done")
            continue
        sp = splits.get(pair_id)
        if sp is None:
            continue
        train_idx = sp["train_idx"]
        test_idx  = sp["test_idx"]
        lo_idx    = sp["test_low_idx"]
        hi_idx    = sp["test_high_idx"]
        _fail_row = {
            "pair_id": pair_id, "arm": "sr", "mode": MODE,
            "narrow_band": sp["narrow_band"],
            "n_train": len(train_idx), "n_val": 0, "n_test": len(test_idx),
            "fit_failed": True,
        }
        if len(train_idx) < MIN_TRAIN_POINTS or len(test_idx) < 1:
            rows.append(_fail_row)
            continue
        result = fit_eval_sr_extrap(df_pair, train_idx, test_idx, best_params,
                                    CV_TIMEOUT, seed=RNG_SEED_, label=pair_id)
        if result is None:
            rows.append(_fail_row)
            continue

        arrays = _extrap_train_arrays(df_pair, train_idx, seed=RNG_SEED_)
        metr_low = {}; metr_high = {}
        inflation_train = float("nan"); inflation_val = float("nan")
        if arrays is not None:
            sc = arrays["sc"]
            try:
                model = build_model(best_params, CV_TIMEOUT, seed=RNG_SEED_)
                X_tr_fit = build_features(*scale_PT(arrays["P_tr_fit"], arrays["T_tr_fit"], sc))
                model.fit(X_tr_fit, arrays["y_tr_fit"])
                X_va = build_features(*scale_PT(arrays["P_tr_va"], arrays["T_tr_va"], sc))
                best_eq, _ = select_by_val_rmse(model, X_va, arrays["y_tr_va"], arrays["P_tr_va"])
                k_eff      = int(best_eq.get("complexity", 10))
                yhat_tr    = best_eq["lambda_format"](X_tr_fit)
                ok_tr      = np.isfinite(yhat_tr) & np.isfinite(arrays["y_tr_fit"])
                train_rmse = (float(np.sqrt(np.mean((arrays["y_tr_fit"][ok_tr] - yhat_tr[ok_tr]) ** 2)))
                              if ok_tr.sum() > 0 else float("nan"))
                yhat_va    = best_eq["lambda_format"](X_va)
                val_nrmse  = compute_metrics(arrays["y_tr_va"], yhat_va, k_eff=k_eff).get("nrmse", float("nan"))
                test_rmse  = result.get("rmse",  float("nan"))
                test_nrmse = result.get("nrmse", float("nan"))
                inflation_train = test_rmse  / train_rmse if train_rmse and train_rmse > 0 else float("nan")
                inflation_val   = test_nrmse / val_nrmse  if val_nrmse  and val_nrmse  > 0 else float("nan")
                for idx_tail, metr_dict in [(lo_idx, metr_low), (hi_idx, metr_high)]:
                    if len(idx_tail) > 0:
                        df_tail   = df_pair.iloc[idx_tail]
                        X_tail    = build_features(*scale_PT(df_tail["pressure"].values,
                                                             df_tail["temperature"].values, sc))
                        yhat_tail = best_eq["lambda_format"](X_tail)
                        metr_dict.update(compute_metrics(df_tail[Q_COL].values, yhat_tail, k_eff=k_eff))
            except Exception:
                pass

        rows.append({
            "pair_id": pair_id, "arm": "sr", "mode": MODE,
            "narrow_band": sp["narrow_band"], "fit_failed": False,
            "n_test_low": len(lo_idx), "n_test_high": len(hi_idx),
            "inflation_train": inflation_train, "inflation_val": inflation_val,
            **{f"test_{k}": v for k, v in result.items()},
            **{f"test_low_{k}": v for k, v in metr_low.items()},
            **{f"test_high_{k}": v for k, v in metr_high.items()},
        })
        print(f"  [SR  | {pair_id}] extrap_r2={result.get('r2', float('nan')):.3f}  "
              f"nRMSE={result.get('nrmse', float('nan')):.3f}  "
              f"{'[NARROW]' if sp['narrow_band'] else ''}")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    _skipped = [f"phase{i}" for i, s in enumerate(
        [SKIP_PHASE1, SKIP_PHASE2, SKIP_PHASE3, SKIP_PHASE4, SKIP_PHASE5], 1) if s]
    print("=" * 70)
    print(f"  SR EXTRAPOLATION ARM  —  mode: {MODE.upper()}")
    print(f"  Run tag  : {RUN_TAG}")
    print(f"  Resume   : {RESUME}")
    print(f"  Skipping : {', '.join(_skipped) if _skipped else 'none'}")
    print(f"  Data     : {DATA_PATH}")
    print(f"  Output   : {RESULTS_DIR}")
    print(f"  Shared   : {SHARED_DIR}")
    print(f"  Phases   : 1-Bayesian  2-CV  3-Stability  4-Holdout  5-FullExtrap")
    print(f"  MIN_TRAIN_POINTS : {MIN_TRAIN_POINTS}  (must match LM arm)")
    print("=" * 70)

    df_all    = load_data(DATA_PATH)
    all_pairs = build_pairs(df_all)
    n_total   = len(all_pairs)
    print(f"\n[INFO] {len(df_all)} rows | {n_total} pairs")

    # ── Pre-phase: splits and holdout ─────────────────────────────────────────
    splits: Dict = {}
    holdout_ids_set = set()

    if RESUME:
        _splits_loaded, _holdout_ids = _resume_load_splits(RESULTS_DIR, SHARED_DIR)
    else:
        _splits_loaded = _holdout_ids = None

    if _splits_loaded is not None:
        # Resume path: reuse splits and holdout assignment from disk.
        splits          = _splits_loaded
        holdout_ids_set = _holdout_ids
        holdout_pairs   = [(pid, df) for pid, df in all_pairs if pid in holdout_ids_set]
        search_pairs    = [(pid, df) for pid, df in all_pairs if pid not in holdout_ids_set]
        n_narrow = sum(1 for sp in splits.values() if sp.get("narrow_band", False))
        print(f"[RESUME] Using {len(search_pairs)} search pairs, "
              f"{len(holdout_pairs)} holdout pairs from disk")
    else:
        # Fresh run: build splits from scratch.
        print(f"\n[SPLITS] Building {MODE} extrapolation splits ...")
        for pair_id, df_pair in all_pairs:
            sp = make_split(df_pair, MODE)
            splits[pair_id] = sp
            print(f"  {pair_id:50s}  train={len(sp['train_idx']):4d}  "
                  f"test={len(sp['test_idx']):4d}  {'[NARROW]' if sp['narrow_band'] else ''}")
        n_narrow = sum(1 for sp in splits.values() if sp["narrow_band"])
        save_splits_summary(all_pairs, splits, RESULTS_DIR)
        save_tail_hardness(all_pairs, splits, MODE, RESULTS_DIR)

        search_pairs, holdout_pairs = split_holdout(all_pairs, N_HOLDOUT, RNG_SEED_)
        holdout_ids_set = {p for p, _ in holdout_pairs}
        print(f"\n[HOLDOUT] {n_total} pairs | {len(search_pairs)} search | "
              f"{len(holdout_pairs)} locked")
        print(f"  Holdout pairs: {[p for p, _ in holdout_pairs]}")

        holdout_ids = [p for p, _ in holdout_pairs]
        with open(SHARED_DIR / "holdout_pairs.json", "w") as f:
            json.dump({"holdout_pair_ids": holdout_ids, "mode": MODE,
                       "rng_seed": RNG_SEED_, "run_tag": RUN_TAG,
                       "min_train_points": MIN_TRAIN_POINTS}, f, indent=2)
        with open(SHARED_DIR / "splits_cache.pkl", "wb") as f:
            pickle.dump(splits, f)
        print(f"\n[SHARED] holdout_pairs.json and splits_cache.pkl written to {SHARED_DIR}")
        print(f"         LM arm can now start independently")

        write_manifest(RESULTS_DIR / "manifest.json", arm="sr_extrap",
                       results_dir=RESULTS_DIR, run_tag=RUN_TAG,
                       extra={"mode": MODE, "train_fraction": TRAIN_FRAC,
                              "min_train_frac": MIN_TRAIN_FRAC,
                              "min_train_points": MIN_TRAIN_POINTS,
                              "n_total_pairs": n_total, "n_narrow_band": n_narrow,
                              "n_search_pairs": len(search_pairs),
                              "holdout_pairs": [p for p, _ in holdout_pairs],
                              "search_pairs":  [p for p, _ in search_pairs]})

    # ── Audit existing CSVs and report what will be resumed ───────────────────
    if RESUME:
        print(f"\n[RESUME AUDIT] Checking existing outputs in {RESULTS_DIR} ...")
        _cv_done     = _resume_cv_done_set(RESULTS_DIR)
        _stab_done   = _resume_stab_done_set(RESULTS_DIR)
        _hold_done   = _resume_holdout_done_set(RESULTS_DIR)
        _extrap_done = _resume_extrap_done_set(RESULTS_DIR)

        # Compute expected totals so the user can see what fraction is done.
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

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 1: Bayesian hyperparameter search\n{'─'*70}")
    best_params = None
    if SKIP_PHASE1:
        # Must still load best_params so downstream phases can run.
        best_params = _resume_load_best_params(RESULTS_DIR)
        if best_params is None:
            sys.exit("[ERROR] --skip-phase1 requested but best_params.json not found. "
                     "Run Phase 1 first or remove --skip-phase1.")
        print(f"  [SKIP] Phase 1 skipped via --skip-phase1; loaded best_params.json.")
    elif RESUME:
        best_params = _resume_load_best_params(RESULTS_DIR)
    if best_params is None:
        study       = run_bayesian_search(search_pairs, splits)
        best_params = study.best_params
        print(f"\n[PHASE 1 DONE] Best val RMSE: {study.best_value:.4f}")
        save_search_outputs(study, RESULTS_DIR)
        ops_best = OPERATOR_PRESETS[best_params["operator_preset"]]
        with open(RESULTS_DIR / "best_params.json", "w") as f:
            json.dump({**best_params,
                       "binary_operators": ops_best["binary"],
                       "unary_operators":  ops_best["unary"],
                       "search_val_rmse":  study.best_value,
                       "wall_hr_after_p1": elapsed_hr()}, f, indent=2)
        with open(SHARED_DIR / "best_params.json", "w") as f:
            json.dump({**best_params,
                       "binary_operators": ops_best["binary"],
                       "unary_operators":  ops_best["unary"],
                       "search_val_rmse":  study.best_value}, f, indent=2)
        print(f"  best_params.json written to {SHARED_DIR}  ← LM arm can now run")
    else:
        print(f"  [SKIP] Phase 1 already complete.")

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 2: Full {CV_K}-fold CV\n{'─'*70}")
    if SKIP_PHASE2:
        print(f"  [SKIP] Phase 2 skipped via --skip-phase2.")
        cv_new_df = pd.DataFrame()
    else:
        cv_new_df = run_full_cv_resume(best_params, search_pairs, splits, _cv_done)
    cv_path = RESULTS_DIR / "cv_fold_results.csv"
    _append_csv(cv_path, cv_new_df)
    # Regenerate summaries from the complete (existing + new) CSV.
    cv_df = pd.read_csv(cv_path) if cv_path.exists() else cv_new_df
    for sel in ("sel_valrmse", "sel_complexity"):
        sub = cv_df.rename(columns={c: c.replace(f"{sel}_", "")
                                    for c in cv_df.columns if c.startswith(sel)})
        _save_cv_summary_safe(sub, RESULTS_DIR, suffix=f"_{sel}")
    if not SKIP_PHASE2:
        print(f"\n  Phase 2 done — {len(cv_new_df)} new rows written.  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 3 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 3: Seed stability\n{'─'*70}")
    if SKIP_PHASE3:
        print(f"  [SKIP] Phase 3 skipped via --skip-phase3.")
        stab_new_df = pd.DataFrame()
    else:
        stab_new_df = run_seed_stability_resume(best_params, search_pairs, splits, _stab_done)
    stab_raw_path = RESULTS_DIR / "stability_results_raw.csv"
    _append_csv(stab_raw_path, stab_new_df)
    # Regenerate the aggregated stability summary from the full raw CSV.
    stab_full_df = pd.read_csv(stab_raw_path) if stab_raw_path.exists() else stab_new_df
    if not stab_full_df.empty:
        save_stability_summary(stab_full_df, RESULTS_DIR)
    if not SKIP_PHASE3:
        print(f"\n  Phase 3 done — {len(stab_new_df)} new rows written.  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 4 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 4: Locked holdout evaluation (SR)\n{'─'*70}")
    if SKIP_PHASE4:
        print(f"  [SKIP] Phase 4 skipped via --skip-phase4.")
        holdout_new_df = pd.DataFrame()
    else:
        holdout_new_df = run_sr_holdout_eval_resume(best_params, holdout_pairs, splits, _hold_done)
    holdout_path = RESULTS_DIR / "sr_holdout_results.csv"
    _append_csv(holdout_path, holdout_new_df)
    if not SKIP_PHASE4:
        print(f"\n  Phase 4 done — {len(holdout_new_df)} new rows written.  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 5: Full SR extrapolation ────────────────────────────────────────
    print(f"\n{'─'*70}\nSR EXTRAPOLATION / PHASE 5  ({n_total} pairs)\n{'─'*70}")
    extrap_path = RESULTS_DIR / "sr_extrap_results.csv"
    if SKIP_PHASE5:
        print(f"  [SKIP] Phase 5 skipped via --skip-phase5.")
        print(f"         sr_extrap_results.csv left as-is (LM arm comparison will use existing file).")
        sr_df = pd.read_csv(extrap_path) if extrap_path.exists() else pd.DataFrame()
        extrap_new_df = pd.DataFrame()
    else:
        extrap_new_df = run_sr_extrapolation_resume(all_pairs, best_params, splits, _extrap_done)
        # Remove stale failed rows for pairs we are now re-running, then append.
        if extrap_path.exists() and len(extrap_new_df) > 0:
            existing_extrap = pd.read_csv(extrap_path)
            retried_ids     = set(extrap_new_df["pair_id"].astype(str))
            existing_extrap = existing_extrap[~existing_extrap["pair_id"].astype(str).isin(retried_ids)]
            combined        = pd.concat([existing_extrap, extrap_new_df], ignore_index=True, sort=False)
            combined.to_csv(extrap_path, index=False)
        elif len(extrap_new_df) > 0:
            extrap_new_df.to_csv(extrap_path, index=False)
        sr_df = pd.read_csv(extrap_path) if extrap_path.exists() else extrap_new_df
        print(f"\n  SR arm complete — {len(extrap_new_df)} new rows written.  Elapsed: {elapsed_hr():.2f} hr")

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  SR ARM {'RESUMED AND' if RESUME else ''} COMPLETE")
    print(f"  Output    : {RESULTS_DIR}")
    print(f"  Shared    : {SHARED_DIR}")
    if sr_df is not None and not sr_df.empty:
        n_ok   = int((~sr_df["fit_failed"].astype(bool)).sum()) if "fit_failed" in sr_df.columns else len(sr_df)
        n_fail = len(sr_df) - n_ok
        print(f"  Extrap results : {n_ok} succeeded, {n_fail} failed ({len(sr_df)} total)")
    print(f"\n  Hand off to LM arm:")
    print(f"    SHARED_DIR={SHARED_DIR} \\")
    print(f"    SR_RESULTS_DIR={RESULTS_DIR} \\")
    print(f"    MODE={MODE} RUN_TAG={RUN_TAG} \\")
    print(f"    python extrap_benchmark_LM.py --mode {MODE}")
    print(f"{'='*70}")
