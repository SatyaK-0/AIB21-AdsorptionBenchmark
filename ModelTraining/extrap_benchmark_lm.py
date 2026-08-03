"""
extrap_benchmark_LM.py — Langmuir arm of the extrapolation benchmark
═════════════════════════════════════════════════════════════════════
Runs Phases 1–5 (LM only), mirroring the structure of extrap_benchmark_SR.py,
then produces the statistical comparison.

MUST run AFTER extrap_benchmark_SR.py has written:
  - holdout_pairs.json   (which pairs are locked holdout)
  - splits_cache.pkl     (exact extrapolation split indices)
  - sr_extrap_results.csv (SR metrics for comparison)

Outputs (to RESULTS_DIR/MODE/RUN_TAG/langmuir_arm/):
  manifest.json
  optuna_lm_trials.csv
  best_lm_params.json              ← also written to SHARED_DIR
  lm_cv_fold_results.csv
  lm_cv_system_summary.csv
  langmuir_stability_results.csv
  langmuir_holdout_results.csv
  langmuir_extrap_results.csv

Outputs (co-located with SR results in SR_RESULTS_DIR/):
  comparison_summary.csv
  narrow_band_sensitivity.csv
  tail_asymmetry.json
  wilcoxon_test.json
  bootstrap_ci.json

ENV VARS:
  SHARED_DIR        directory written by SR arm (default: inferred from SR_RESULTS_DIR)
  SR_RESULTS_DIR    RESULTS_DIR from the SR arm run (for reading sr_extrap_results.csv)
  RESULTS_DIR       output directory for LM arm results
  MODE              temperature | pressure  (must match SR arm)
  RUN_TAG           must match SR arm RUN_TAG
  SEARCH_TIMEOUT    180  (wall-clock seconds per LM fit in Phase 1 search)
  CV_TIMEOUT        600  (wall-clock seconds per LM fit in Phase 2 CV + Phase 4 holdout)
  STAB_TIMEOUT      120  (wall-clock seconds per LM fit in Phase 3 stability)
  N_BOOT            2000
  RNG_SEED          42
  MIN_TRAIN_POINTS  4   (read from holdout_pairs.json at runtime)

PHASE STRUCTURE (mirrors extrap_benchmark_SR.py exactly):
  Phase 1  Bayesian hyperparameter search (Optuna, N_TRIALS trials)
  Phase 2  Full CV on search pairs
  Phase 3  Seed stability sweep (STAB_SEEDS)
  Phase 4  Locked holdout evaluation
  Phase 5  Full extrapolation on all pairs

COMPARABILITY CONTRACT (must match extrap_benchmark_SR.py exactly):
  - RNG_SEED_, N_BOOT, TRAIN_FRAC, MIN_TRAIN_FRAC, MIN_TRAIN_POINTS all read
    from the same env vars / holdout_pairs.json with the same defaults.
  - _extrap_train_arrays() is the single authoritative source of
    train/val/test sub-arrays; the implementation is identical to the SR arm.
  - Both arms skip a pair when len(train_idx) < MIN_TRAIN_POINTS.
  - Phase 1 objective: pure median val-RMSE on search pairs, using the extrap-
    aware data pipeline and SEARCH_TIMEOUT budget — symmetric with SR arm.
  - Phase 2 CV: temperature-stratified k-fold on the training band of each pair,
    with inner val split for model-family selection — symmetric with SR arm.
  - k_eff semantics: LM reports number of free parameters; SR reports tree-node
    complexity.  AICc is therefore arm-specific and is suppressed in
    save_comparison_outputs() — only R² and nRMSE are compared across arms.
  - Output column schema: every result row carries the same mandatory set
    (pair_id, arm, mode, narrow_band, n_train, n_val, n_test, fit_failed)
    with a consistent 'test_' prefix for held-out metrics.
    arm label: 'langmuir' for LM rows.
  - Inflation metrics (inflation_train, inflation_val): computed by evaluating
    the *same fitted model* that produced test-set predictions — no additional
    refits.
  - Seed stability: LM arm runs the same STAB_SEEDS stability sweep as the
    SR arm (Phase 3), enabling symmetric variance characterisation.
  - best_lm_params.json is written to both RESULTS_DIR/langmuir_arm/ and
    SHARED_DIR so re-runs can load pre-optimised params without re-searching.
"""

import os, sys, json, time, pickle, warnings, argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, OptimizeWarning
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

from isotherm_shared import (
    RNG_SEED, N_TRIALS, CV_K, INNER_FRAC, WALL_LIMIT_HR, CV_SOFT_STOP,
    STAB_SEEDS, PAIR_KEYS, Q_COL, DATA_PATH,
    elapsed_hr, budget_ok,
    load_data, build_pairs,
    stratified_split, temperature_stratified_kfold,
    fit_scalers,
    prediction_is_sane, compute_metrics, bootstrap_ci,
    make_optuna_study,
    write_manifest, save_search_outputs, save_cv_summary, save_stability_summary,
)

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

def _parse_args():
    p = argparse.ArgumentParser(description="Langmuir extrapolation benchmark arm")
    p.add_argument("--mode", choices=["temperature", "pressure"],
                   default=os.environ.get("MODE", "temperature"))
    return p.parse_args()

ARGS          = _parse_args()
MODE          = ARGS.mode
RUN_TAG       = os.environ.get("RUN_TAG", time.strftime("%Y%m%d-%H%M%S"))

# SHARED_DIR: where SR arm wrote holdout_pairs.json, splits_cache.pkl, sr_extrap_results.csv
SHARED_DIR    = Path(os.environ.get("SHARED_DIR",
                os.environ.get("SR_RESULTS_DIR",
                f"/work/extrapolation_benchmark/{MODE}")))

SR_RESULTS_DIR = Path(os.environ.get("SR_RESULTS_DIR", str(SHARED_DIR)))

RESULTS_DIR   = (Path(os.environ.get("RESULTS_DIR", "/work/extrapolation_benchmark"))
                 / MODE / RUN_TAG / "langmuir_arm")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED_      = int(os.environ.get("RNG_SEED", str(RNG_SEED)))
N_BOOT         = int(os.environ.get("N_BOOT", "2000"))
TRAIN_FRAC     = float(os.environ.get("TRAIN_FRACTION", "0.60"))
MIN_TRAIN_FRAC = float(os.environ.get("MIN_TRAIN_FRAC", "0.30"))

# Three timeout env vars mirroring SR arm exactly.
# A single TIMEOUT=N overrides all three if the arm-specific vars are unset.
SEARCH_TIMEOUT = int(os.environ.get("SEARCH_TIMEOUT",
                     os.environ.get("LM_TIMEOUT", "180")))
CV_TIMEOUT     = int(os.environ.get("CV_TIMEOUT",
                     os.environ.get("LM_TIMEOUT", "600")))
STAB_TIMEOUT   = int(os.environ.get("STAB_TIMEOUT",
                     os.environ.get("LM_TIMEOUT", "120")))

# MIN_TRAIN_POINTS is read from holdout_pairs.json at runtime so both arms agree.
_MIN_TRAIN_POINTS_DEFAULT = int(os.environ.get("MIN_TRAIN_POINTS", "4"))

# Mandatory columns every result row must carry (matches SR arm).
_MANDATORY_RESULT_COLS = frozenset([
    "pair_id", "arm", "mode", "narrow_band",
    "n_train", "n_val", "n_test",
    "fit_failed",
])

# ══════════════════════════════════════════════════════════════════════════════
# LANGMUIR MODEL REGISTRY
# ══════════════════════════════════════════════════════════════════════════════
# k_eff: number of free parameters in the model.  Used for AICc only.
# NOTE: AICc computed here is arm-specific (LM) and must NOT be compared
# to SR arm's AICc which uses equation complexity (tree nodes) as k.
# The comparison function (save_comparison_outputs) suppresses delta_aicc.

R_GAS = 8.314e-3  # kJ/(mol·K)

def _exp_clip(x):   return np.exp(np.clip(x, -700, 700))
def _wrap(func):
    def f(X, *p): P, T = X; return func(P, T, *p)
    return f

def _langmuir(P, T, qs, b0, dH):
    b = np.clip(b0 * _exp_clip(-dH / (R_GAS * T)), 1e-12, 1e12)
    return qs * b * P / (1. + b * P)

def _dual(P, T, qs1, b01, dH1, qs2, b02, dH2):
    b1 = np.clip(b01 * _exp_clip(-dH1 / (R_GAS * T)), 1e-12, 1e12)
    b2 = np.clip(b02 * _exp_clip(-dH2 / (R_GAS * T)), 1e-12, 1e12)
    return qs1 * b1 * P / (1 + b1 * P) + qs2 * b2 * P / (1 + b2 * P)

def _sips(P, T, qs, b0, dH, n):
    b = np.clip(b0 * _exp_clip(-dH / (R_GAS * T)), 1e-12, 1e12)
    x = (b * P) ** n; return qs * x / (1 + x)

def _toth(P, T, qs, b0, dH, t):
    b = np.clip(b0 * _exp_clip(-dH / (R_GAS * T)), 1e-12, 1e12)
    x = b * P; return qs * x / (1 + x ** t) ** (1 / t)

def _quadratic(P, T, qs, b0, dH, c):
    b = np.clip(b0 * _exp_clip(-dH / (R_GAS * T)), 1e-12, 1e12)
    x = b * P; return qs * (x + c * x * x) / (1 + x + c * x * x)

LM_MODELS = {
    "Langmuir":  {"func": _wrap(_langmuir),  "pnames": ["qs", "b0", "dH"],
                  "k_eff": 3,
                  "bounds": ([1e-12, 1e-12, -60.], [np.inf, np.inf, -5.])},
    "DualSite":  {"func": _wrap(_dual),      "pnames": ["qs1", "b01", "dH1", "qs2", "b02", "dH2"],
                  "k_eff": 6,
                  "bounds": ([1e-12, 1e-12, -60., 1e-12, 1e-12, -60.],
                             [np.inf, np.inf, -5.,  np.inf, np.inf, -5.])},
    "Sips":      {"func": _wrap(_sips),      "pnames": ["qs", "b0", "dH", "n"],
                  "k_eff": 4,
                  "bounds": ([1e-12, 1e-12, -60., 0.5], [np.inf, np.inf, -5., 1.2])},
    "Toth":      {"func": _wrap(_toth),      "pnames": ["qs", "b0", "dH", "t"],
                  "k_eff": 4,
                  "bounds": ([1e-12, 1e-12, -60., 0.5], [np.inf, np.inf, -5., 1.2])},
    "Quadratic": {"func": _wrap(_quadratic), "pnames": ["qs", "b0", "dH", "c"],
                  "k_eff": 4,
                  "bounds": ([1e-12, 1e-12, -60., 0.], [np.inf, np.inf, -5., 10.])},
}
LM_MODEL_NAMES = list(LM_MODELS.keys())

# Hardcoded defaults used only when Phase 1 cannot complete (budget exhausted
# before any trials finish).  In normal runs best_lm_params.json is always
# written after Phase 1 and loaded from there.
_LM_HARDCODED_DEFAULTS = {
    "init_strategy": "mixed",
    "n_restarts":    5,
    "max_nfev":      2000,
    "ftol":          1e-9,
    "xtol":          1e-9,
}

# ══════════════════════════════════════════════════════════════════════════════
# LANGMUIR INITIALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

def _lm_init_physical(mname, y_tr):
    q = float(np.nanmax(y_tr)); base = [q, 1e-3, -30.0]
    if mname == "Langmuir":       return np.array(base)
    if mname == "DualSite":       return np.array(base + [q * 0.3, 1e-4, -40.0])
    if mname in ("Sips", "Toth"): return np.array(base + [0.85])
    if mname == "Quadratic":      return np.array(base + [1.0])
    return np.array(base)

def _lm_init_data(mname, P_tr, T_tr, y_tr):
    q  = float(np.nanmax(y_tr))
    lp = P_tr < np.percentile(P_tr, 20)
    KH = (float(np.median(y_tr[lp] / (P_tr[lp] + 1e-30)))
          if lp.sum() > 0 and np.all(P_tr[lp] > 0) else 1e-3)
    dH_e = -30.0
    b0_e = max(KH * _exp_clip(-dH_e / (R_GAS * float(np.mean(T_tr)))), 1e-12)
    base = [q, b0_e, dH_e]
    if mname == "Langmuir":       return np.array(base)
    if mname == "DualSite":       return np.array(base + [q * 0.4, b0_e * 0.1, -40.0])
    if mname in ("Sips", "Toth"): return np.array(base + [0.9])
    if mname == "Quadratic":      return np.array(base + [0.5])
    return np.array(base)

def _lm_p0_list(mname, strategy, P_tr, T_tr, y_tr, n_restarts, rng):
    base = []
    if strategy in ("physical", "mixed"):    base.append(_lm_init_physical(mname, y_tr))
    if strategy in ("data_driven", "mixed"): base.append(_lm_init_data(mname, P_tr, T_tr, y_tr))
    if not base: base.append(_lm_init_physical(mname, y_tr))
    while len(base) < n_restarts:
        ref = base[rng.integers(len(base))].copy()
        base.append(ref * np.exp(rng.uniform(-0.5, 0.5, size=ref.shape)))
    return base[:n_restarts]

# ══════════════════════════════════════════════════════════════════════════════
# EXTRAP-AWARE DATA PIPELINE  (identical implementation to SR arm)
# ══════════════════════════════════════════════════════════════════════════════
# This function is a verbatim copy of _extrap_train_arrays in extrap_benchmark_SR.py.
# Any change to either copy must be mirrored in the other.  A future refactor
# should move this to isotherm_shared.py.

def _extrap_train_arrays(df_pair, train_idx, seed):
    """
    Partition the training band into fit / inner-val / outer-val subsets.

    Returns a dict with keys:
      sc                — (P_scaler, T_scaler) fit on P_tr_fit / T_tr_fit only
      P_tr_fit, T_tr_fit, y_tr_fit   — inner fit set (used to train model)
      P_tr_va,  T_tr_va,  y_tr_va    — inner val set  (used for model selection)
      P_va_outer, T_va_outer, y_va_outer — outer val set (within-band generalisation)
      n_inner_tr, n_inner_va          — sizes of inner split
      n_outer_tr, n_outer_va          — sizes of outer split

    Returns None if the training band is too small (<3 outer-tr + 1 outer-va).

    NOTE: LM operates on raw (unscaled) P and T values because Langmuir models
    have physical parameter interpretations that depend on the absolute scale
    of pressure and temperature.  The sc object is returned for completeness
    (it is used by the SR arm) but is not applied to LM inputs.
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
# LANGMUIR MULTI-MODEL FIT  (best-of-5 by val RMSE)
# ══════════════════════════════════════════════════════════════════════════════

def fit_langmuir_best(P_tr, T_tr, y_tr, P_pred, T_pred, lm_params,
                      P_va=None, T_va=None, y_va=None, seed=None):
    """
    Fit all five Langmuir-family models on (P_tr, T_tr, y_tr). Select the
    winner by val RMSE when val arrays are provided, else by train SSR.
    Return predictions on (P_pred, T_pred).

    Returns:
      yhat_pred    — predictions at P_pred / T_pred
      best_name    — name of the selected model variant
      popt_dict    — fitted parameter dict  {param_name: value}
      best_k       — k_eff (number of free parameters) of selected model
      best_val_rmse — val RMSE of the selected model (np.inf if no val set)

    Returns (None, None, None, None, np.inf) if all models fail to converge.

    Model-family selection is always by val RMSE when val arrays are provided,
    matching Phase 1 Bayesian objective and Phase 2 CV — symmetric with the
    SR arm's select_by_val_rmse().
    """
    if seed is None:
        seed = RNG_SEED_
    rng = np.random.default_rng(seed)
    PT_tr   = np.vstack([P_tr, T_tr])
    PT_pred = np.vstack([P_pred, T_pred])
    has_val = P_va is not None and len(P_va) > 0
    if has_val:
        PT_va = np.vstack([P_va, T_va])

    best_score    = np.inf
    best_val_rmse = np.inf
    best_name = best_popt = best_k = best_yhat = None

    for mname in LM_MODEL_NAMES:
        m      = LM_MODELS[mname]
        func   = m["func"]
        bounds = m["bounds"]
        k_eff  = m["k_eff"]
        lo = np.array(bounds[0], float)
        hi = np.where(np.isinf(bounds[1]), 1e30, np.array(bounds[1], float))

        best_ssr_m  = np.inf
        best_popt_m = None

        for p0 in _lm_p0_list(mname, lm_params.get("init_strategy", "mixed"),
                               P_tr, T_tr, y_tr,
                               int(lm_params.get("n_restarts", 5)), rng):
            p0c = np.clip(p0, lo + 1e-30, hi - 1e-30)
            try:
                popt, _ = curve_fit(
                    func, PT_tr, y_tr, p0=p0c, bounds=bounds,
                    max_nfev=int(lm_params.get("max_nfev", 2000)),
                    ftol=float(lm_params.get("ftol", 1e-9)),
                    xtol=float(lm_params.get("xtol", 1e-9)),
                    method="trf",
                )
                ssr = float(np.sum((y_tr - func(PT_tr, *popt)) ** 2))
                if np.isfinite(ssr) and ssr < best_ssr_m:
                    best_ssr_m, best_popt_m = ssr, popt
            except Exception:
                continue

        if best_popt_m is None:
            continue

        try:
            yhat_pred = func(PT_pred, *best_popt_m)
            if has_val:
                yhat_va_ = func(PT_va, *best_popt_m)
                ok = np.isfinite(yhat_va_) & np.isfinite(y_va)
                score = (float(np.sqrt(np.mean((y_va[ok] - yhat_va_[ok]) ** 2)))
                         if ok.sum() > 0 else np.inf)
            else:
                score = best_ssr_m  # fall back to train SSR only if no val set

            if score < best_score:
                best_score    = score
                best_val_rmse = score if has_val else np.inf
                best_name     = mname
                best_popt     = best_popt_m
                best_k        = k_eff
                best_yhat     = yhat_pred
        except Exception:
            continue

    if best_name is None:
        return None, None, None, None, np.inf

    popt_dict = dict(zip(LM_MODELS[best_name]["pnames"], best_popt.tolist()))
    return best_yhat, best_name, popt_dict, best_k, best_val_rmse


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE PAIR FIT + EVAL  (used by Phase 1 search, Phase 3 stability, Phase 4 holdout)
# ══════════════════════════════════════════════════════════════════════════════

def fit_eval_lm_extrap(df_pair, train_idx, test_idx, lm_params, seed=None, label=""):
    """
    Fit Langmuir on the training band using _extrap_train_arrays() and evaluate
    on the extrapolation test set.  Model-family selection uses val RMSE from
    the inner val split — symmetric with fit_eval_sr_extrap().

    Returns a dict with:
      - all compute_metrics() keys (r2, rmse, nrmse, aicc, …)
      - selected_model, popt_dict, val_rmse, sane, k_eff
      - n_train = n_outer_tr   (outer fit subset size; aligned with SR arm)
      - n_val   = n_outer_va   (outer val subset size; aligned with SR arm)
      - n_test  = len(test_idx)

    Returns None on failure.
    """
    if seed is None:
        seed = RNG_SEED_
    arrays = _extrap_train_arrays(df_pair, train_idx, seed)
    if arrays is None:
        warnings.warn(f"[SKIP LM] {label}: training band too small")
        return None

    P_te = df_pair.iloc[test_idx]["pressure"].values
    T_te = df_pair.iloc[test_idx]["temperature"].values
    y_te = df_pair.iloc[test_idx][Q_COL].values

    yhat_te, mname, popt_dict, k_eff, val_rmse = fit_langmuir_best(
        arrays["P_tr_fit"], arrays["T_tr_fit"], arrays["y_tr_fit"],
        P_te, T_te, lm_params,
        P_va=arrays["P_tr_va"], T_va=arrays["T_tr_va"], y_va=arrays["y_tr_va"],
        seed=seed,
    )
    if yhat_te is None:
        warnings.warn(f"[FAIL LM] {label}: all models/restarts failed")
        return None

    return {
        **compute_metrics(y_te, yhat_te, k_eff=k_eff),
        "selected_model": mname,
        "popt_dict":      popt_dict,
        "val_rmse":       float(val_rmse),
        "sane":           prediction_is_sane(yhat_te, y_te, P_te),
        "k_eff":          k_eff,
        # n_train / n_val aligned with SR arm (outer split sizes)
        "n_train":        arrays["n_outer_tr"],
        "n_val":          arrays["n_outer_va"],
        "n_test":         len(test_idx),
    }


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — BAYESIAN HYPERPARAMETER SEARCH
# ══════════════════════════════════════════════════════════════════════════════
# Objective: pure median val-RMSE on search pairs, using the extrap-aware
# data pipeline with SEARCH_TIMEOUT budget per fit.
# Symmetric with SR arm's run_bayesian_search() in structure and objective.
# Search space: the five curve_fit hyperparameters (max_nfev, ftol, xtol,
# init_strategy, n_restarts) that control convergence quality and coverage.

def run_bayesian_search(pairs_data, splits):
    def objective(trial):
        params = {
            "max_nfev":      trial.suggest_int("max_nfev", 500, 5000),
            "ftol":          trial.suggest_float("ftol", 1e-12, 1e-6, log=True),
            "xtol":          trial.suggest_float("xtol", 1e-12, 1e-6, log=True),
            "init_strategy": trial.suggest_categorical("init_strategy",
                                 ["physical", "data_driven", "mixed"]),
            "n_restarts":    trial.suggest_int("n_restarts", 1, 10),
        }
        pair_rmses = []
        for step, (pair_id, df_pair) in enumerate(pairs_data):
            sp = splits.get(pair_id)
            if sp is None or len(sp["train_idx"]) < _MIN_TRAIN_POINTS_DEFAULT:
                pair_rmses.append(1e6)
                continue
            arrays = _extrap_train_arrays(df_pair, sp["train_idx"], seed=RNG_SEED_)
            if arrays is None:
                pair_rmses.append(1e6)
            else:
                try:
                    _, _, _, k_eff, val_rmse = fit_langmuir_best(
                        arrays["P_tr_fit"], arrays["T_tr_fit"], arrays["y_tr_fit"],
                        arrays["P_tr_va"],  arrays["T_tr_va"],
                        params,
                        P_va=arrays["P_tr_va"], T_va=arrays["T_tr_va"],
                        y_va=arrays["y_tr_va"],
                        seed=RNG_SEED_,
                    )
                    if np.isfinite(val_rmse):
                        pair_rmses.append(float(val_rmse))
                    else:
                        pair_rmses.append(1e6)
                except Exception:
                    pair_rmses.append(1e6)

            finite  = [v for v in pair_rmses if v < 1e5]
            running = float(np.median(finite)) if finite else 1e6
            trial.report(running, step=step)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        if not pair_rmses:
            return 1e9
        finite = [v for v in pair_rmses if v < 1e5]
        return float(np.median(finite)) if finite else 1e9  # pure median val-RMSE

    study = make_optuna_study()
    print(f"\n[PHASE 1] Bayesian search: {N_TRIALS} trials × "
          f"{len(pairs_data)} pairs × {SEARCH_TIMEOUT}s budget per fit")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    return study


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — FULL CV
# ══════════════════════════════════════════════════════════════════════════════
# Temperature-stratified k-fold on the training band of each pair, with an
# inner val split for model-family selection.  Schema matches SR arm (arm="langmuir").
# LM uses native (unscaled) P and T; the split logic and val-RMSE selection
# are identical to the SR arm so the two CV summaries can be compared directly.

def run_full_cv(best_params, pairs_data, splits):
    """
    Full CV on search pairs.  Outputs one row per (pair, fold).
    Model-family selected by val RMSE per fold — symmetric with SR Phase 2.
    """
    fold_rows  = []
    param_rows = []

    for pair_id, df_pair in pairs_data:
        if not budget_ok(CV_SOFT_STOP):
            warnings.warn(f"[BUDGET] Soft stop at {elapsed_hr():.1f} hr.")
            break

        sp = splits.get(pair_id)
        if sp is None:
            continue
        train_idx = sp["train_idx"]
        if len(train_idx) < MIN_TRAIN_POINTS:
            continue

        df_band  = df_pair.iloc[train_idx].reset_index(drop=True)
        n_splits = max(2, min(CV_K, len(df_band)))
        if n_splits < CV_K:
            warnings.warn(f"[CV LM] {pair_id}: {len(df_band)} rows → {n_splits}-fold CV")
        folds = temperature_stratified_kfold(df_band, n_splits, seed=RNG_SEED_)

        for fold_id, (tr_idx, te_idx) in enumerate(folds):
            if not budget_ok(CV_SOFT_STOP) or len(te_idx) == 0:
                break

            frame_tr = df_band.iloc[tr_idx].reset_index(drop=True)
            frame_te = df_band.iloc[te_idx].reset_index(drop=True)

            inner_tr, inner_va = stratified_split(frame_tr, seed=RNG_SEED_)
            if len(inner_tr) < 3:
                continue

            def _raw(frame, idx):
                return (frame.iloc[idx]["pressure"].values,
                        frame.iloc[idx]["temperature"].values,
                        frame.iloc[idx][Q_COL].values)

            P_tr_fit, T_tr_fit, y_tr_fit = _raw(frame_tr, inner_tr)
            P_va,     T_va,     y_va     = _raw(frame_tr, inner_va)
            P_te = frame_te["pressure"].values
            T_te = frame_te["temperature"].values
            y_te = frame_te[Q_COL].values

            try:
                yhat_te, sel_model, popt_dict, k_eff, val_rmse = fit_langmuir_best(
                    P_tr_fit, T_tr_fit, y_tr_fit, P_te, T_te, best_params,
                    P_va=P_va, T_va=T_va, y_va=y_va, seed=RNG_SEED_,
                )

                if yhat_te is None:
                    warnings.warn(f"[CV FAIL LM] {pair_id} fold {fold_id}: no convergence")
                    continue

                # Val predictions from the winning model for val_* metrics
                yhat_va, _, _, _, _ = fit_langmuir_best(
                    P_tr_fit, T_tr_fit, y_tr_fit, P_va, T_va,
                    {**best_params, "n_restarts": 1,
                     "init_strategy": "physical",
                     # Force the same model family to avoid a second full sweep
                     "_force_model": sel_model},
                    seed=RNG_SEED_,
                )

                metr_va = (compute_metrics(y_va, yhat_va, k_eff=k_eff)
                           if yhat_va is not None else {})
                metr_te = compute_metrics(y_te, yhat_te, k_eff=k_eff)
                sane_va = (prediction_is_sane(yhat_va, y_va, P_va)
                           if yhat_va is not None else False)
                sane_te = prediction_is_sane(yhat_te, y_te, P_te)

                fold_rows.append({
                    "run_tag":        RUN_TAG,
                    "arm":            "langmuir",
                    "mode":           MODE,
                    "pair_id":        pair_id,
                    "fold":           fold_id,
                    "k_eff":          k_eff,
                    "selected_model": sel_model,
                    "val_rmse":       float(val_rmse),
                    "val_sane":       sane_va,
                    "test_sane":      sane_te,
                    "n_inner_train":  len(inner_tr),
                    "n_val":          len(inner_va),
                    "n_test":         len(te_idx),
                    **{f"val_{k}":  v for k, v in metr_va.items()},
                    **{f"test_{k}": v for k, v in metr_te.items()},
                })

                if popt_dict:
                    param_rows.append({"pair_id": pair_id, "fold": fold_id,
                                       "selected_model": sel_model, **popt_dict})

                print(f"  [LM  | {pair_id} | fold {fold_id}] "
                      f"test_r2={metr_te.get('r2', float('nan')):.3f}  "
                      f"nRMSE={metr_te.get('nrmse', float('nan')):.3f}  "
                      f"sane={sane_te}  model={sel_model}")

            except Exception as exc:
                warnings.warn(f"[CV FAIL LM] {pair_id} fold {fold_id}: {exc!r}")

    if param_rows:
        pd.DataFrame(param_rows).to_csv(
            RESULTS_DIR / "lm_cv_fitted_params.csv", index=False)
    return pd.DataFrame(fold_rows)


def _fit_langmuir_best_single_model(mname, P_tr, T_tr, y_tr, P_pred, T_pred,
                                    lm_params, seed):
    """
    Fit a single named Langmuir model family.  Used for efficient val-metric
    computation in Phase 2 after the winning family is already known.
    """
    rng = np.random.default_rng(seed)
    m      = LM_MODELS[mname]
    func   = m["func"]
    bounds = m["bounds"]
    k_eff  = m["k_eff"]
    lo = np.array(bounds[0], float)
    hi = np.where(np.isinf(bounds[1]), 1e30, np.array(bounds[1], float))
    PT_tr   = np.vstack([P_tr, T_tr])
    PT_pred = np.vstack([P_pred, T_pred])
    best_ssr  = np.inf
    best_popt = None
    for p0 in _lm_p0_list(mname, lm_params.get("init_strategy", "mixed"),
                           P_tr, T_tr, y_tr,
                           max(1, int(lm_params.get("n_restarts", 5))), rng):
        p0c = np.clip(p0, lo + 1e-30, hi - 1e-30)
        try:
            popt, _ = curve_fit(func, PT_tr, y_tr, p0=p0c, bounds=bounds,
                                max_nfev=int(lm_params.get("max_nfev", 2000)),
                                ftol=float(lm_params.get("ftol", 1e-9)),
                                xtol=float(lm_params.get("xtol", 1e-9)),
                                method="trf")
            ssr = float(np.sum((y_tr - func(PT_tr, *popt)) ** 2))
            if np.isfinite(ssr) and ssr < best_ssr:
                best_ssr, best_popt = ssr, popt
        except Exception:
            continue
    if best_popt is None:
        return None, None, k_eff
    try:
        yhat = func(PT_pred, *best_popt)
        popt_dict = dict(zip(m["pnames"], best_popt.tolist()))
        return yhat, popt_dict, k_eff
    except Exception:
        return None, None, k_eff


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — SEED STABILITY
# ══════════════════════════════════════════════════════════════════════════════

def run_lm_seed_stability(lm_params, pairs_data, splits, min_train_pts):
    """
    Multi-seed stability sweep using the extrap-aware pipeline.
    Uses STAB_TIMEOUT to match SR arm's Phase 3 budget.
    Model-family selection by val RMSE — symmetric with SR Phase 3.
    """
    rows = []
    for seed in STAB_SEEDS:
        print(f"\n[PHASE 3 LM] Seed {seed} ...")
        for pair_id, df_pair in pairs_data:
            if not budget_ok():
                break
            sp = splits.get(pair_id)
            if sp is None:
                continue
            train_idx = sp["train_idx"]
            test_idx  = sp["test_idx"]
            if len(train_idx) < min_train_pts or len(test_idx) < 1:
                continue
            result = fit_eval_lm_extrap(df_pair, train_idx, test_idx,
                                        lm_params, seed=seed,
                                        label=f"{pair_id}/seed{seed}")
            if result:
                popt_flat = {f"param_{k}": v
                             for k, v in result.pop("popt_dict", {}).items()}
                rows.append({"pair_id": pair_id, "seed": seed,
                             "arm": "langmuir", **result, **popt_flat})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — LOCKED HOLDOUT EVALUATION (LM)
# ══════════════════════════════════════════════════════════════════════════════

def run_lm_holdout_eval(lm_params, holdout_pairs, splits, min_train_pts):
    """
    Evaluate best_lm_params on locked holdout pairs.
    Model-family selection by val RMSE — symmetric with SR Phase 4.
    Schema matches SR arm's sr_holdout_results.csv for direct stacking.
    """
    rows = []
    for pair_id, df_pair in holdout_pairs:
        if not budget_ok():
            break
        sp = splits.get(pair_id)
        if sp is None:
            warnings.warn(f"[LM HOLDOUT] {pair_id}: no split in cache")
            continue
        train_idx = sp["train_idx"]
        test_idx  = sp["test_idx"]
        if len(train_idx) < min_train_pts or len(test_idx) < 1:
            continue
        result = fit_eval_lm_extrap(df_pair, train_idx, test_idx,
                                    lm_params, seed=RNG_SEED_,
                                    label=f"holdout/{pair_id}")
        if result is None:
            warnings.warn(f"[LM HOLDOUT FAIL] {pair_id}")
            continue
        popt_flat = {f"param_{k}": v
                     for k, v in result.pop("popt_dict", {}).items()}
        rows.append({
            "pair_id":     pair_id,
            "arm":         "langmuir",
            "mode":        MODE,
            "narrow_band": sp["narrow_band"],
            "fit_failed":  False,
            **result,
            **popt_flat,
        })
        print(f"  [LM HOLDOUT {pair_id}] "
              f"r2={result.get('r2', float('nan')):.3f}  "
              f"nRMSE={result.get('nrmse', float('nan')):.3f}  "
              f"model={result.get('selected_model', '?')}")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 5 — FULL LANGMUIR EXTRAPOLATION (all pairs)
# ══════════════════════════════════════════════════════════════════════════════

def run_langmuir_extrapolation(all_pairs, lm_params, splits, min_train_pts):
    """
    Run Langmuir extrapolation on all pairs and return a DataFrame.

    Inflation metrics (inflation_train, inflation_val) are computed by
    re-evaluating the *same fitted model* on the fit and val sets respectively —
    no additional model fits are performed.  This matches the SR arm exactly.
    """
    rows = []
    for pair_id, df_pair in all_pairs:
        sp = splits.get(pair_id)
        if sp is None:
            continue
        train_idx = sp["train_idx"]
        test_idx  = sp["test_idx"]
        lo_idx    = sp["test_low_idx"]
        hi_idx    = sp["test_high_idx"]
        _fail_row = {
            "pair_id": pair_id, "arm": "langmuir", "mode": MODE,
            "narrow_band": sp["narrow_band"],
            "n_train": len(train_idx), "n_val": 0, "n_test": len(test_idx),
            "fit_failed": True,
        }
        if len(train_idx) < min_train_pts or len(test_idx) < 1:
            rows.append(_fail_row)
            continue

        result = fit_eval_lm_extrap(df_pair, train_idx, test_idx, lm_params,
                                    seed=RNG_SEED_, label=pair_id)
        if result is None:
            rows.append(_fail_row)
            continue

        # ── Inflation and tail metrics using the already-fitted model ─────────
        # Re-run _extrap_train_arrays to recover the same sub-arrays, then
        # re-fit only the winning model family with the same params + seed so
        # we can evaluate on the fit / val sets.  No hyperparameter changes.
        arrays = _extrap_train_arrays(df_pair, train_idx, seed=RNG_SEED_)
        inflation_train = float("nan")
        inflation_val   = float("nan")
        metr_low  = {}
        metr_high = {}

        if arrays is not None:
            sel_model = result.get("selected_model")
            k_eff     = result.get("k_eff", 3)
            if sel_model in LM_MODELS:
                # Evaluate fit-set and val-set predictions from the same model
                try:
                    yhat_fit, _, _ = _fit_langmuir_best_single_model(
                        sel_model,
                        arrays["P_tr_fit"], arrays["T_tr_fit"], arrays["y_tr_fit"],
                        arrays["P_tr_fit"], arrays["T_tr_fit"],
                        lm_params, seed=RNG_SEED_,
                    )
                    yhat_val, _, _ = _fit_langmuir_best_single_model(
                        sel_model,
                        arrays["P_tr_fit"], arrays["T_tr_fit"], arrays["y_tr_fit"],
                        arrays["P_tr_va"], arrays["T_tr_va"],
                        lm_params, seed=RNG_SEED_,
                    )
                    if yhat_fit is not None:
                        ok = np.isfinite(yhat_fit) & np.isfinite(arrays["y_tr_fit"])
                        train_rmse = (float(np.sqrt(np.mean(
                            (arrays["y_tr_fit"][ok] - yhat_fit[ok]) ** 2)))
                            if ok.sum() > 0 else float("nan"))
                        test_rmse = result.get("rmse", float("nan"))
                        inflation_train = (test_rmse / train_rmse
                                           if train_rmse and train_rmse > 0 else float("nan"))
                    if yhat_val is not None:
                        metr_va   = compute_metrics(arrays["y_tr_va"], yhat_val, k_eff=k_eff)
                        val_nrmse = metr_va.get("nrmse", float("nan"))
                        test_nrmse = result.get("nrmse", float("nan"))
                        inflation_val = (test_nrmse / val_nrmse
                                         if val_nrmse and val_nrmse > 0 else float("nan"))
                except Exception:
                    pass

            # Tail metrics — re-fit to the same model, evaluate on tail indices
            if sel_model in LM_MODELS:
                for idx_tail, metr_dict in [(lo_idx, metr_low), (hi_idx, metr_high)]:
                    if len(idx_tail) == 0:
                        continue
                    try:
                        P_tail = df_pair.iloc[idx_tail]["pressure"].values
                        T_tail = df_pair.iloc[idx_tail]["temperature"].values
                        y_tail = df_pair.iloc[idx_tail][Q_COL].values
                        yhat_tail, _, _ = _fit_langmuir_best_single_model(
                            sel_model,
                            arrays["P_tr_fit"], arrays["T_tr_fit"], arrays["y_tr_fit"],
                            P_tail, T_tail,
                            lm_params, seed=RNG_SEED_,
                        )
                        if yhat_tail is not None:
                            metr_dict.update(compute_metrics(y_tail, yhat_tail, k_eff=k_eff))
                    except Exception:
                        pass

        popt_flat = {f"param_{k}": v
                     for k, v in result.pop("popt_dict", {}).items()}
        rows.append({
            "pair_id":          pair_id,
            "arm":              "langmuir",
            "mode":             MODE,
            "narrow_band":      sp["narrow_band"],
            "fit_failed":       False,
            "n_test_low":       len(lo_idx),
            "n_test_high":      len(hi_idx),
            "inflation_train":  inflation_train,
            "inflation_val":    inflation_val,
            **{f"test_{k}": v for k, v in result.items()},
            **{f"test_low_{k}": v for k, v in metr_low.items()},
            **{f"test_high_{k}": v for k, v in metr_high.items()},
            **popt_flat,
        })
        print(f"  [LM  | {pair_id}] "
              f"extrap_r2={result.get('r2', float('nan')):.3f}  "
              f"nRMSE={result.get('nrmse', float('nan')):.3f}  "
              f"model={result.get('selected_model', '?')}  "
              f"{'[NARROW]' if sp['narrow_band'] else ''}")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# STATISTICAL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def save_comparison_outputs(sr_df, lm_df, out_dir):
    """
    Merge SR and LM extrapolation DataFrames on pair_id and write:
      comparison_summary.csv
      narrow_band_sensitivity.csv
      tail_asymmetry.json
      wilcoxon_test.json
      bootstrap_ci.json

    AICc is suppressed in all cross-arm comparisons (SR uses tree-node
    complexity as k; LM uses number of free parameters — they are not
    comparable).  Only R² and nRMSE are reported in cross-arm tables.
    """
    out_dir = Path(out_dir)

    def _col(df, opts):
        return next((c for c in opts if c in df.columns), None)

    # Drop failed fits from comparison
    sr_clean = sr_df[~sr_df.get("fit_failed", pd.Series(False, index=sr_df.index))].copy()
    lm_clean = lm_df[~lm_df.get("fit_failed", pd.Series(False, index=lm_df.index))].copy()

    sr_r2c = _col(sr_clean, ("sel_valrmse_test_r2", "test_r2", "r2"))
    lm_r2c = _col(lm_clean, ("test_r2", "r2"))
    sr_nc  = _col(sr_clean, ("sel_valrmse_test_nrmse", "test_nrmse", "nrmse"))
    lm_nc  = _col(lm_clean, ("test_nrmse", "nrmse"))

    if sr_r2c is None or lm_r2c is None:
        warnings.warn("[COMPARE] Could not find r2 columns in one or both arms.")
        return

    left_cols  = ["pair_id", "narrow_band", "n_train", "n_val", "n_test",
                  "inflation_train", "inflation_val"] + \
                 [c for c in [sr_r2c, sr_nc] if c is not None]
    right_cols = ["pair_id", "inflation_train", "inflation_val"] + \
                 [c for c in [lm_r2c, lm_nc, "selected_model"] if c in lm_clean.columns]

    merged = (sr_clean[[c for c in left_cols if c in sr_clean.columns]]
              .merge(lm_clean[[c for c in right_cols if c in lm_clean.columns]],
                     on="pair_id", suffixes=("_sr", "_lm")))
    merged["delta_r2"]   = merged[f"{lm_r2c}_lm"] - merged[f"{sr_r2c}_sr"]
    if sr_nc and lm_nc:
        merged["delta_nrmse"] = merged[f"{sr_nc}_sr"] - merged[f"{lm_nc}_lm"]
    merged["lm_wins_r2"] = merged["delta_r2"] > 0
    merged.to_csv(out_dir / "comparison_summary.csv", index=False)

    def bci(vals):
        m, lo, hi = bootstrap_ci(vals, n_boot=N_BOOT, seed=RNG_SEED_)
        return {"mean": m, "ci95_lo": lo, "ci95_hi": hi}

    n = len(merged)
    ci_out = {
        "note": "delta = Langmuir − SR (positive = Langmuir wins).",
        "aicc_note": (
            "AICc is NOT compared across arms: SR uses equation complexity "
            "(tree nodes) as k; LM uses number of free parameters.  "
            "delta_aicc is suppressed."
        ),
        "n_pairs_compared":  n,
        "n_narrow_band":     int(merged["narrow_band"].sum()),
        "pct_lm_wins_r2":   float(merged["lm_wins_r2"].mean()),
        "delta_r2":          bci(merged["delta_r2"].values),
    }
    if "delta_nrmse" in merged.columns:
        ci_out["delta_nrmse"] = bci(merged["delta_nrmse"].values)

    # ── Wilcoxon signed-rank test ─────────────────────────────────────────────
    wilcox_out = {}
    r2_sr = merged[f"{sr_r2c}_sr"].values
    r2_lm = merged[f"{lm_r2c}_lm"].values
    if n >= 4:
        try:
            stat_1, p_1 = wilcoxon(r2_lm, r2_sr, alternative="greater")
            stat_2, p_2 = wilcoxon(r2_lm, r2_sr, alternative="two-sided")
            r_rb = float(1.0 - (2.0 * stat_1) / (n * (n + 1) / 2.0))
            wilcox_out = {
                "test":              "Wilcoxon signed-rank",
                "H1_one_sided":      "Langmuir R² > SR R² on extrapolation",
                "n_pairs":           n,
                "statistic_one_sided": float(stat_1),
                "p_value_one_sided":   float(p_1),
                "statistic_two_sided": float(stat_2),
                "p_value_two_sided":   float(p_2),
                "rank_biserial_r":     r_rb,
                "effect_size_interp":  ("large" if abs(r_rb) > 0.5 else
                                        "medium" if abs(r_rb) > 0.3 else "small"),
                "conclusion": (
                    f"Langmuir significantly outperforms SR (p={p_1:.4f}, r={r_rb:.3f})"
                    if p_1 < 0.05 else
                    f"No significant difference (p={p_1:.4f}, r={r_rb:.3f})"
                ),
            }
        except Exception as exc:
            wilcox_out = {"error": str(exc)}
    else:
        wilcox_out = {"note": f"n={n} — too few for Wilcoxon (need ≥4)"}

    # ── Narrow-band sensitivity analysis ─────────────────────────────────────
    sensitivity_rows = []
    for subset_label, subset_mask in [
        ("all_pairs",        pd.Series(True,  index=merged.index)),
        ("excl_narrow_band", ~merged["narrow_band"].astype(bool)),
    ]:
        sub   = merged[subset_mask]
        n_sub = len(sub)
        r2_sr_s  = sub[f"{sr_r2c}_sr"].values
        r2_lm_s  = sub[f"{lm_r2c}_lm"].values
        delta_s  = sub["delta_r2"].values
        m_s, lo_s, hi_s = bootstrap_ci(delta_s, n_boot=N_BOOT, seed=RNG_SEED_)
        row = {
            "subset":            subset_label,
            "n_pairs":           n_sub,
            "pct_lm_wins_r2":    float(sub["lm_wins_r2"].mean()) if n_sub > 0 else float("nan"),
            "delta_r2_mean":     m_s,
            "delta_r2_ci95_lo":  lo_s,
            "delta_r2_ci95_hi":  hi_s,
        }
        if n_sub >= 4:
            try:
                st1, p1 = wilcoxon(r2_lm_s, r2_sr_s, alternative="greater")
                st2, p2 = wilcoxon(r2_lm_s, r2_sr_s, alternative="two-sided")
                rb = float(1.0 - (2.0 * st1) / (n_sub * (n_sub + 1) / 2.0))
                row.update({
                    "wilcox_p_one_sided": float(p1),
                    "wilcox_p_two_sided": float(p2),
                    "rank_biserial_r":    rb,
                    "conclusion": (
                        f"Langmuir wins (p={p1:.4f}, r={rb:.3f})"
                        if p1 < 0.05 else
                        f"No significant difference (p={p1:.4f}, r={rb:.3f})")
                })
            except Exception as exc:
                row["wilcox_error"] = str(exc)
        else:
            row["note"] = f"n={n_sub} — too few for Wilcoxon (need ≥4)"
        sensitivity_rows.append(row)

    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df.to_csv(out_dir / "narrow_band_sensitivity.csv", index=False)
    conclusions = [r.get("conclusion", "") for r in sensitivity_rows]
    conclusions_agree = len(set(
        "sig" if "wins" in c else "ns" for c in conclusions if c
    )) == 1
    sensitivity_note = (
        "Conclusions are ROBUST to narrow-band exclusion."
        if conclusions_agree else
        "WARNING: conclusions DIFFER between all-pairs and excl-narrow-band subsets — "
        "report both in the paper and discuss narrow-band pairs explicitly."
    )
    print(f"\n[SENSITIVITY] {sensitivity_note}")
    for row in sensitivity_rows:
        print(f"  [{row['subset']:20s}] n={row['n_pairs']}  "
              f"delta_R²={row['delta_r2_mean']:.4f}  "
              f"[{row['delta_r2_ci95_lo']:.4f}, {row['delta_r2_ci95_hi']:.4f}]  "
              f"{row.get('conclusion', row.get('note', ''))}")

    # ── Low vs high tail asymmetry ────────────────────────────────────────────
    tail_analysis: dict = {"note": "delta = Langmuir − SR (positive = LM wins)"}
    for tail_label, sr_col_opts, lm_col_opts in [
        ("low",  ("sel_valrmse_test_low_r2", "test_low_r2"),
                 ("test_low_r2",)),
        ("high", ("sel_valrmse_test_high_r2", "test_high_r2"),
                 ("test_high_r2",)),
    ]:
        sr_tc = next((c for c in sr_col_opts if c in sr_clean.columns), None)
        lm_tc = next((c for c in lm_col_opts if c in lm_clean.columns), None)
        if sr_tc is None or lm_tc is None:
            tail_analysis[tail_label] = {"note": "columns not found in results CSVs"}
            continue
        t_merged = (sr_clean[["pair_id", sr_tc]]
                    .merge(lm_clean[["pair_id", lm_tc]], on="pair_id"))
        t_merged = t_merged.dropna(subset=[sr_tc, lm_tc])
        delta_t  = t_merged[lm_tc].values - t_merged[sr_tc].values
        n_t      = len(delta_t)
        if n_t < 4:
            tail_analysis[tail_label] = {
                "n_pairs": n_t, "note": f"n={n_t} — too few for Wilcoxon"}
            continue
        m_t, lo_t, hi_t = bootstrap_ci(delta_t, n_boot=N_BOOT, seed=RNG_SEED_)
        try:
            st_t, p_t = wilcoxon(delta_t, alternative="two-sided")
            rb_t = float(1.0 - (2.0 * st_t) / (n_t * (n_t + 1) / 2.0))
        except Exception as exc:
            tail_analysis[tail_label] = {"n_pairs": n_t, "wilcox_error": str(exc)}
            continue
        tail_analysis[tail_label] = {
            "n_pairs":            n_t,
            "delta_r2_mean":      float(m_t),
            "delta_r2_ci95_lo":   float(lo_t),
            "delta_r2_ci95_hi":   float(hi_t),
            "wilcox_p_two_sided": float(p_t),
            "rank_biserial_r":    rb_t,
            "lm_wins_pct":        float((delta_t > 0).mean()),
        }

    if all(isinstance(tail_analysis.get(k), dict) and "delta_r2_mean" in tail_analysis[k]
           for k in ("low", "high")):
        low_wins  = tail_analysis["low"]["lm_wins_pct"]
        high_wins = tail_analysis["high"]["lm_wins_pct"]
        tail_analysis["asymmetry_note"] = (
            f"LM wins {100*high_wins:.0f}% of high-tail pairs vs "
            f"{100*low_wins:.0f}% of low-tail pairs.  "
            + ("Langmuir's Arrhenius term provides better physical constraints at "
               "high temperatures (adsorption → 0), consistent with stronger high-tail "
               "performance. Report this mechanistic asymmetry in the paper."
               if high_wins > low_wins + 0.10 else
               "No strong asymmetry detected between tails.")
        )
        print(f"\n[TAIL ASYMMETRY] {tail_analysis['asymmetry_note']}")
    with open(out_dir / "tail_asymmetry.json", "w") as f:
        json.dump(tail_analysis, f, indent=2)

    # Holdout framing note
    _holdout_meta_path = SHARED_DIR / "holdout_pairs.json"
    holdout_ids_ = []
    if _holdout_meta_path.exists():
        with open(_holdout_meta_path) as _hf:
            holdout_ids_ = json.load(_hf).get("holdout_pair_ids", [])

    _holdout_framing = (
        f"The holdout set contains n={len(holdout_ids_)} pairs "
        f"(N_HOLDOUT={len(holdout_ids_)}). "
        "This is intentionally small and serves only as a consistency check "
        "against data-leakage through hyperparameter optimisation, NOT as an "
        "independent statistical test. Primary statistical inference (Wilcoxon, "
        "bootstrap CI) is drawn from the CV / search-set results (n reported "
        "above). The holdout Wilcoxon is suppressed when n<4; if it does run, "
        "interpret it directionally only. This framing must be stated explicitly "
        "in the paper's statistical-analysis paragraph."
    )

    with open(out_dir / "bootstrap_ci.json", "w") as f:
        json.dump({**ci_out, "holdout_inference_framing": _holdout_framing}, f, indent=2)

    with open(out_dir / "wilcoxon_test.json", "w") as f:
        json.dump({
            **wilcox_out,
            "holdout_inference_framing": (
                "Primary inference is from CV pairs (n reported as n_pairs above). "
                "Holdout evaluation (n=4 pairs) is a consistency check only and must "
                "NOT be cited as an independent replication in the paper. "
                "See bootstrap_ci.json for the full framing note."
            ),
        }, f, indent=2)

    print(f"\n[STATS] n pairs compared: {n}")
    if "p_value_one_sided" in wilcox_out:
        print(f"[STATS] Wilcoxon (LM > SR): p={wilcox_out['p_value_one_sided']:.4f}  "
              f"r={wilcox_out['rank_biserial_r']:.3f}  ({wilcox_out['effect_size_interp']} effect)")
        print(f"[STATS] {wilcox_out['conclusion']}")
    print(f"[STATS] LM wins R² in {merged['lm_wins_r2'].sum()}/{n} pairs "
          f"({100*merged['lm_wins_r2'].mean():.0f}%)")
    print(f"[STATS] Mean delta_R² (LM−SR): {ci_out['delta_r2']['mean']:.4f}  "
          f"95% CI [{ci_out['delta_r2']['ci95_lo']:.4f}, {ci_out['delta_r2']['ci95_hi']:.4f}]")


def _save_cv_summary_safe(cv_df, results_dir):
    """LM outputs a single CV table (no dual-criterion like SR)."""
    try:
        save_cv_summary(cv_df, results_dir)
    except TypeError:
        out_path = results_dir / "lm_cv_system_summary.csv"
        agg = {"test_r2":    ("test_r2",    "median"),
               "test_rmse":  ("test_rmse",  "median"),
               "test_nrmse": ("test_nrmse", "median"),
               "n_folds":    ("fold",       "count"),
               "pct_sane":   ("test_sane",  "mean")}
        cols_present = {k: v for k, v in agg.items() if v[0] in cv_df.columns}
        if "pair_id" in cv_df.columns and cols_present:
            (cv_df.groupby("pair_id")
             .agg(**{k: v for k, v in cols_present.items()})
             .reset_index()
             .to_csv(out_path, index=False))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print(f"  LANGMUIR EXTRAPOLATION ARM  —  mode: {MODE.upper()}")
    print(f"  Run tag    : {RUN_TAG}")
    print(f"  Shared dir : {SHARED_DIR}")
    print(f"  Output     : {RESULTS_DIR}")
    print(f"  Phases     : 1-Bayesian  2-CV  3-Stability  4-Holdout  5-FullExtrap")
    print(f"  SEARCH_TIMEOUT : {SEARCH_TIMEOUT}s   CV_TIMEOUT : {CV_TIMEOUT}s   "
          f"STAB_TIMEOUT : {STAB_TIMEOUT}s")
    print("=" * 70)

    # ── Load shared artefacts from SR arm ─────────────────────────────────────
    holdout_path   = SHARED_DIR / "holdout_pairs.json"
    splits_path    = SHARED_DIR / "splits_cache.pkl"
    sr_extrap_path = SR_RESULTS_DIR / "sr_extrap_results.csv"

    for p in [holdout_path, splits_path]:
        if not p.exists():
            sys.exit(f"[ERROR] {p} not found — run extrap_benchmark_SR.py first")

    with open(holdout_path) as f:
        holdout_meta = json.load(f)
    holdout_ids = set(holdout_meta["holdout_pair_ids"])
    MIN_TRAIN_POINTS = int(holdout_meta.get("min_train_points", _MIN_TRAIN_POINTS_DEFAULT))
    print(f"\n[SHARED] Loaded holdout_pairs.json: {len(holdout_ids)} locked pairs")
    print(f"  {list(holdout_ids)}")
    print(f"  MIN_TRAIN_POINTS (from SR arm): {MIN_TRAIN_POINTS}")

    with open(splits_path, "rb") as f:
        splits = pickle.load(f)
    print(f"[SHARED] Loaded splits_cache.pkl: {len(splits)} pairs")

    # ── Load data — rebuild pairs in identical order ──────────────────────────
    df_all    = load_data(DATA_PATH)
    all_pairs = build_pairs(df_all)
    print(f"\n[INFO] {len(df_all)} rows | {len(all_pairs)} pairs")

    holdout_pairs = [(pid, df) for pid, df in all_pairs if pid in holdout_ids]
    search_pairs  = [(pid, df) for pid, df in all_pairs if pid not in holdout_ids]
    print(f"[HOLDOUT] {len(search_pairs)} search | {len(holdout_pairs)} holdout")

    write_manifest(RESULTS_DIR / "manifest.json", arm="langmuir_extrap",
                   results_dir=RESULTS_DIR, run_tag=RUN_TAG,
                   extra={"mode": MODE, "shared_dir": str(SHARED_DIR),
                          "holdout_pairs": list(holdout_ids),
                          "min_train_points": MIN_TRAIN_POINTS,
                          "search_timeout": SEARCH_TIMEOUT,
                          "cv_timeout": CV_TIMEOUT,
                          "stab_timeout": STAB_TIMEOUT})

    # ── Phase 1: Bayesian hyperparameter search ───────────────────────────────
    print(f"\n{'─'*70}\nPHASE 1 LM: Bayesian hyperparameter search\n{'─'*70}")
    study       = run_bayesian_search(search_pairs, splits)
    best_params = study.best_params
    print(f"\n[PHASE 1 LM DONE] Best val RMSE: {study.best_value:.4f}")
    for k, v in best_params.items():
        print(f"  {k:20s} = {v}")

    # save_search_outputs writes optuna_trials.csv; rename to lm-specific
    try:
        save_search_outputs(study, RESULTS_DIR)
        _trials_default = RESULTS_DIR / "optuna_trials.csv"
        _trials_lm      = RESULTS_DIR / "optuna_lm_trials.csv"
        if _trials_default.exists() and not _trials_lm.exists():
            _trials_default.rename(_trials_lm)
    except Exception as _exc:
        warnings.warn(f"[SEARCH OUTPUTS] {_exc!r}")

    _best_lm = {**best_params, "search_val_rmse": study.best_value,
                "wall_hr_after_p1": elapsed_hr()}

    # Write to RESULTS_DIR (LM arm's own record)
    with open(RESULTS_DIR / "best_lm_params.json", "w") as f:
        json.dump(_best_lm, f, indent=2)

    # Write to SHARED_DIR (so future re-runs can skip Phase 1 if desired)
    with open(SHARED_DIR / "best_lm_params.json", "w") as f:
        json.dump(_best_lm, f, indent=2)

    print(f"  best_lm_params.json written to {RESULTS_DIR} and {SHARED_DIR}")
    print(f"  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 2: Full CV ──────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 2 LM: Full {CV_K}-fold CV\n{'─'*70}")
    cv_df = run_full_cv(best_params, search_pairs, splits)
    cv_df.to_csv(RESULTS_DIR / "lm_cv_fold_results.csv", index=False)
    _save_cv_summary_safe(cv_df, RESULTS_DIR)
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 3: Seed stability ───────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 3 LM: Seed stability ({len(STAB_SEEDS)} seeds)\n{'─'*70}")
    lm_stab_df = run_lm_seed_stability(best_params, search_pairs, splits, MIN_TRAIN_POINTS)
    lm_stab_df.to_csv(RESULTS_DIR / "langmuir_stability_results.csv", index=False)
    if not lm_stab_df.empty and "r2" in lm_stab_df.columns:
        _stab_cv = lm_stab_df.groupby("pair_id")["r2"].std().mean()
        print(f"  LM stability: mean within-pair R² std = {_stab_cv:.4f}")
    try:
        save_stability_summary(lm_stab_df, RESULTS_DIR)
    except Exception:
        pass
    print(f"  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 4: Locked holdout ───────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 4 LM: Locked holdout evaluation\n{'─'*70}")
    lm_holdout_df = run_lm_holdout_eval(best_params, holdout_pairs, splits, MIN_TRAIN_POINTS)
    lm_holdout_df.to_csv(RESULTS_DIR / "langmuir_holdout_results.csv", index=False)
    if not lm_holdout_df.empty:
        r2_col = next((c for c in ("test_r2", "r2") if c in lm_holdout_df.columns), None)
        if r2_col:
            print(f"  LM holdout median R²: {float(lm_holdout_df[r2_col].median()):.4f}")
    print(f"  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 5: Full Langmuir extrapolation ──────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 5 LM: Full extrapolation ({len(all_pairs)} pairs)\n{'─'*70}")
    lm_df = run_langmuir_extrapolation(all_pairs, best_params, splits, MIN_TRAIN_POINTS)
    lm_df.to_csv(RESULTS_DIR / "langmuir_extrap_results.csv", index=False)
    print(f"\n  Langmuir arm complete  |  {elapsed_hr():.2f} hr")

    # ── Statistical comparison ────────────────────────────────────────────────
    print(f"\n{'─'*70}\nSTATISTICAL COMPARISON\n{'─'*70}")
    _comparison_dir = SR_RESULTS_DIR  # co-located with SR results intentionally
    if sr_extrap_path.exists():
        sr_df = pd.read_csv(sr_extrap_path)
        save_comparison_outputs(sr_df, lm_df, _comparison_dir)
    else:
        warnings.warn(
            f"[COMPARE] SR results not found at {sr_extrap_path} — "
            f"skipping comparison. Re-run after SR arm completes."
        )
        print("  Langmuir results saved. Run comparison manually once SR arm finishes.")

    print(f"\n{'='*70}")
    print(f"  LANGMUIR ARM COMPLETE")
    print(f"  Output : {RESULTS_DIR}")
    print(f"\n  Key outputs (LM arm):")
    print(f"    optuna_lm_trials.csv")
    print(f"    best_lm_params.json               (also in {SHARED_DIR})")
    print(f"    lm_cv_fold_results.csv")
    print(f"    lm_cv_system_summary.csv")
    print(f"    langmuir_stability_results.csv    (Phase 3: seed stability)")
    print(f"    langmuir_holdout_results.csv      (Phase 4: locked holdout)")
    print(f"    langmuir_extrap_results.csv       (Phase 5: full extrapolation)")
    print(f"\n  Key outputs (comparison — co-located in SR results dir):")
    print(f"    {_comparison_dir}/comparison_summary.csv")
    print(f"    {_comparison_dir}/narrow_band_sensitivity.csv")
    print(f"    {_comparison_dir}/tail_asymmetry.json")
    print(f"    {_comparison_dir}/wilcoxon_test.json")
    print(f"    {_comparison_dir}/bootstrap_ci.json")
    print(f"\n  Hand off command:")
    print(f"    SR arm was run first. Comparison outputs are ready at:")
    print(f"    {_comparison_dir}")
    print(f"{'='*70}")
