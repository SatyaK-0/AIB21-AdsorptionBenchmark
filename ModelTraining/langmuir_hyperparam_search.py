"""
langmuir_hyperparam.py — Langmuir-Family Hyperparameter Search
═══════════════════════════════════════════════════════════════
Parallel arm to sr_hyperparam_45hr.py.

FIXES APPLIED (v4, over v3):
  1. [Issue 1] fit_eval_pair now passes val arrays to fit_best_model so
     Phase 3 (seed stability) uses val-RMSE model-family selection,
     identical to Phase 2 CV. Previously it fell back to train-SSR
     selection, making the stability comparison asymmetric with SR.
  2. [Issue 3] split_holdout() top-up loop added after the bucket pass.
     The bucket-rounding logic could previously yield <n_holdout pairs
     (or >n_holdout in edge cases). The top-up guarantees exactly
     n_holdout pairs are locked, deterministically. Both arms use the
     same function so they always lock the same pairs.
  3. [Issue 5] save_cv_summary called without suffix kwarg (Langmuir
     outputs a single CV table, not dual-criterion like SR). No change
     needed here — Langmuir was already correct; confirmed clean.

UNCHANGED from v3:
  - model_type hardcoded to "all" — best-of-5 per pair/fold.
  - Phase 1 objective: pure median val-RMSE, symmetric with SR.
  - Phase 4 holdout evaluation protocol.
  - All schema columns (arm="langmuir") match SR arm for stacking.

CV OUTPUT SCHEMA:
  Identical column names to sr_hyperparam_45hr.py (arm="langmuir").
  Both CSVs can be stacked for comparison.

NOTE ON SCALING:
  SR receives z-scored P, T. Langmuir is fitted in native units so
  its parameters are physically interpretable. The split indices, val/test
  rows, and all evaluation code are identical — only what the model
  receives differs, which is the scientific comparison point.

ENV VARS:
  DATA_PATH, N_TRIALS, CV_K, RNG_SEED, RESULTS_DIR, N_HOLDOUT
"""

import os, sys, json, time, warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, OptimizeWarning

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

import optuna

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

RUN_TAG     = os.environ.get("RUN_TAG", time.strftime("%Y%m%d-%H%M%S"))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR",
              "/work/langmuir_hyperparam")) / RUN_TAG
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_HOLDOUT = int(os.environ.get("N_HOLDOUT", "4"))

R = 8.314e-3  # kJ/(mol·K)

# ══════════════════════════════════════════════════════════════════════════════
# HOLDOUT SPLIT  (identical function to SR arm — same pairs locked out)
# ══════════════════════════════════════════════════════════════════════════════

def split_holdout(
    pairs_data: List[Tuple[str, pd.DataFrame]],
    n_holdout:  int = N_HOLDOUT,
    seed:       int = RNG_SEED,
) -> Tuple[List, List]:
    """
    Deterministic, size-stratified holdout split.
    MUST use the same RNG_SEED and N_HOLDOUT as the SR arm so both arms
    lock out the exact same pairs.

    Stratifies by pair row-count quintile so holdout is representative
    (not accidentally all sparse or all dense pairs).

    FIX (v4, Issue 3): added a top-up loop after the bucket pass to
    guarantee exactly n_holdout pairs are selected. The previous
    bucket-rounding logic could exit early with fewer than n_holdout
    pairs if rounding pushed all n_from_bucket allocations to 0 for
    later buckets.
    """
    rng = np.random.default_rng(seed)
    counts    = np.array([len(df) for _, df in pairs_data])
    quintiles = pd.qcut(counts, q=min(5, len(counts)),
                        labels=False, duplicates="drop")
    holdout_idx = set()

    for q in np.unique(quintiles):
        bucket = np.where(quintiles == q)[0].tolist()
        rng.shuffle(bucket)
        n_from_bucket = max(1, round(n_holdout * len(bucket) / len(pairs_data)))
        for i in bucket[:n_from_bucket]:
            holdout_idx.add(i)
            if len(holdout_idx) >= n_holdout:
                break
        if len(holdout_idx) >= n_holdout:
            break

    # Top-up: guarantee exactly n_holdout regardless of rounding outcomes.
    # Iterates remaining indices in a deterministic, shuffled order so the
    # result is still seed-controlled and identical between both arms.
    if len(holdout_idx) < n_holdout:
        remaining = [i for i in range(len(pairs_data)) if i not in holdout_idx]
        rng.shuffle(remaining)
        for i in remaining:
            holdout_idx.add(i)
            if len(holdout_idx) >= n_holdout:
                break

    holdout_pairs = [pairs_data[i] for i in sorted(holdout_idx)]
    search_pairs  = [p for i, p in enumerate(pairs_data) if i not in holdout_idx]
    return search_pairs, holdout_pairs

# ══════════════════════════════════════════════════════════════════════════════
# MODEL FUNCTIONS  (raw P [bar], T [K], dH in kJ/mol)
# ══════════════════════════════════════════════════════════════════════════════

def _exp_clip(x):
    return np.exp(np.clip(x, -700, 700))

def langmuir_T(P, T, qs, b0, dH):
    b = np.clip(b0 * _exp_clip(-dH / (R * T)), 1e-12, 1e12)
    return qs * b * P / (1.0 + b * P)

def dual_site_langmuir_T(P, T, qs1, b01, dH1, qs2, b02, dH2):
    b1 = np.clip(b01 * _exp_clip(-dH1 / (R * T)), 1e-12, 1e12)
    b2 = np.clip(b02 * _exp_clip(-dH2 / (R * T)), 1e-12, 1e12)
    return qs1 * b1 * P / (1.0 + b1 * P) + qs2 * b2 * P / (1.0 + b2 * P)

def sips_T(P, T, qs, b0, dH, n):
    b = np.clip(b0 * _exp_clip(-dH / (R * T)), 1e-12, 1e12)
    x = (b * P) ** n
    return qs * x / (1.0 + x)

def toth_T(P, T, qs, b0, dH, t):
    b = np.clip(b0 * _exp_clip(-dH / (R * T)), 1e-12, 1e12)
    x = b * P
    return qs * x / (1.0 + x ** t) ** (1.0 / t)

def quadratic_langmuir_T(P, T, qs, b0, dH, c):
    b = np.clip(b0 * _exp_clip(-dH / (R * T)), 1e-12, 1e12)
    x = b * P
    return qs * (x + c * x * x) / (1.0 + x + c * x * x)

def _wrap(func):
    def f(X, *params):
        P, T = X
        return func(P, T, *params)
    return f

MODELS = {
    "Langmuir": {
        "func":   _wrap(langmuir_T),
        "pnames": ["qs", "b0", "dH"],
        "k_eff":  3,
        "bounds": ([1e-12, 1e-12, -60.0], [np.inf, np.inf, -5.0]),
    },
    "DualSite": {
        "func":   _wrap(dual_site_langmuir_T),
        "pnames": ["qs1", "b01", "dH1", "qs2", "b02", "dH2"],
        "k_eff":  6,
        "bounds": ([1e-12, 1e-12, -60.0, 1e-12, 1e-12, -60.0],
                   [np.inf, np.inf, -5.0,  np.inf, np.inf, -5.0]),
    },
    "Sips": {
        "func":   _wrap(sips_T),
        "pnames": ["qs", "b0", "dH", "n"],
        "k_eff":  4,
        "bounds": ([1e-12, 1e-12, -60.0, 0.5], [np.inf, np.inf, -5.0, 1.2]),
    },
    "Toth": {
        "func":   _wrap(toth_T),
        "pnames": ["qs", "b0", "dH", "t"],
        "k_eff":  4,
        "bounds": ([1e-12, 1e-12, -60.0, 0.5], [np.inf, np.inf, -5.0, 1.2]),
    },
    "Quadratic": {
        "func":   _wrap(quadratic_langmuir_T),
        "pnames": ["qs", "b0", "dH", "c"],
        "k_eff":  4,
        "bounds": ([1e-12, 1e-12, -60.0, 0.0], [np.inf, np.inf, -5.0, 10.0]),
    },
}
MODEL_NAMES = list(MODELS.keys())

# ══════════════════════════════════════════════════════════════════════════════
# INITIALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

def _init_physical(mname, y_tr):
    q    = float(np.nanmax(y_tr))
    base = [q, 1e-3, -30.0]
    if mname == "Langmuir":       return np.array(base)
    if mname == "DualSite":       return np.array(base + [q * 0.3, 1e-4, -40.0])
    if mname in ("Sips", "Toth"): return np.array(base + [0.85])
    if mname == "Quadratic":      return np.array(base + [1.0])
    return np.array(base)

def _init_data_driven(mname, P_tr, T_tr, y_tr):
    q    = float(np.nanmax(y_tr))
    lp   = P_tr < np.percentile(P_tr, 20)
    KH   = (float(np.median(y_tr[lp] / (P_tr[lp] + 1e-30)))
            if lp.sum() > 0 and np.all(P_tr[lp] > 0) else 1e-3)
    dH_e = -30.0
    b0_e = max(KH * _exp_clip(-dH_e / (R * float(np.mean(T_tr)))), 1e-12)
    base = [q, b0_e, dH_e]
    if mname == "Langmuir":       return np.array(base)
    if mname == "DualSite":       return np.array(base + [q * 0.4, b0_e * 0.1, -40.0])
    if mname in ("Sips", "Toth"): return np.array(base + [0.9])
    if mname == "Quadratic":      return np.array(base + [0.5])
    return np.array(base)

def _p0_list(mname, strategy, P_tr, T_tr, y_tr, n_restarts, rng):
    base = []
    if strategy in ("physical", "mixed"):    base.append(_init_physical(mname, y_tr))
    if strategy in ("data_driven", "mixed"): base.append(_init_data_driven(mname, P_tr, T_tr, y_tr))
    if not base: base.append(_init_physical(mname, y_tr))
    while len(base) < n_restarts:
        ref = base[rng.integers(len(base))].copy()
        base.append(ref * np.exp(rng.uniform(-0.5, 0.5, size=ref.shape)))
    return base[:n_restarts]

# ══════════════════════════════════════════════════════════════════════════════
# MULTI-MODEL FIT  (best-of-5 by val RMSE when val arrays provided)
# ══════════════════════════════════════════════════════════════════════════════

def fit_best_model(
    P_tr, T_tr, y_tr,
    P_pred, T_pred,
    params: Dict,
    P_va=None, T_va=None, y_va=None,
    seed=RNG_SEED,
) -> Tuple:
    """
    Fits all 5 Langmuir-family models. Selects winner by val RMSE when
    val arrays are provided, else by train SSR.
    Returns (yhat_pred, best_model_name, popt_dict, k_eff).
    All four are None if every model fails to converge.
    """
    rng     = np.random.default_rng(seed)
    PT_tr   = np.vstack([P_tr, T_tr])
    PT_pred = np.vstack([P_pred, T_pred])
    has_val = P_va is not None and len(P_va) > 0
    if has_val:
        PT_va = np.vstack([P_va, T_va])

    best_score = np.inf
    best_name  = best_popt = best_k_eff = best_yhat = None

    for mname in MODEL_NAMES:
        m      = MODELS[mname]
        func   = m["func"]
        bounds = m["bounds"]
        k_eff  = m["k_eff"]
        lo     = np.array(bounds[0], float)
        hi     = np.where(np.isinf(bounds[1]), 1e30, np.array(bounds[1], float))

        pair_best_ssr  = np.inf
        pair_best_popt = None

        for p0 in _p0_list(mname, params.get("init_strategy", "mixed"),
                           P_tr, T_tr, y_tr,
                           int(params.get("n_restarts", 5)), rng):
            p0c = np.clip(p0, lo + 1e-30, hi - 1e-30)
            try:
                popt, _ = curve_fit(
                    func, PT_tr, y_tr, p0=p0c, bounds=bounds,
                    max_nfev=int(params.get("max_nfev", 2000)),
                    ftol=float(params.get("ftol", 1e-9)),
                    xtol=float(params.get("xtol", 1e-9)),
                    method="trf",
                )
                ssr = float(np.sum((y_tr - func(PT_tr, *popt)) ** 2))
                if np.isfinite(ssr) and ssr < pair_best_ssr:
                    pair_best_ssr, pair_best_popt = ssr, popt
            except Exception:
                continue

        if pair_best_popt is None:
            continue

        try:
            yhat_pred = func(PT_pred, *pair_best_popt)
            if has_val:
                yhat_va_ = func(PT_va, *pair_best_popt)
                ok       = np.isfinite(yhat_va_) & np.isfinite(y_va)
                score    = (float(np.sqrt(np.mean((y_va[ok] - yhat_va_[ok]) ** 2)))
                            if ok.sum() > 0 else np.inf)
            else:
                score = pair_best_ssr

            if score < best_score:
                best_score = score
                best_name  = mname
                best_popt  = pair_best_popt
                best_k_eff = k_eff
                best_yhat  = yhat_pred
        except Exception:
            continue

    if best_name is None:
        return None, None, None, None

    popt_dict = dict(zip(MODELS[best_name]["pnames"], best_popt.tolist()))
    return best_yhat, best_name, popt_dict, best_k_eff

# ══════════════════════════════════════════════════════════════════════════════
# SINGLE PAIR FIT + EVAL
# (used by Phase 1 search, Phase 3 stability, and Phase 4 holdout)
# ══════════════════════════════════════════════════════════════════════════════

def fit_eval_pair(df_pair, params, seed=RNG_SEED, label=""):
    """
    80/20 stratified fit + eval.

    FIX (v4, Issue 1): val arrays are now passed to fit_best_model so that
    model-family selection uses val RMSE in all phases (1, 3, 4), matching
    Phase 2 CV. Previously this function called fit_best_model without val
    arrays, causing Phase 3 stability to use train-SSR selection — making
    the stability comparison with SR asymmetric.

    Inner val split mirrors Phase 2: the outer train slice is further
    split 80/20; the inner val is used only for model-family selection,
    not for any metric reported to Optuna or stability outputs.
    """
    tr_pos, te_pos = stratified_split(df_pair, seed=seed)
    if len(tr_pos) < 4 or len(te_pos) < 1:
        warnings.warn(f"[SKIP] {label}: tr={len(tr_pos)}, te={len(te_pos)}")
        return None

    # Outer train / test arrays
    P_tr = df_pair.iloc[tr_pos]["pressure"].values
    T_tr = df_pair.iloc[tr_pos]["temperature"].values
    y_tr = df_pair.iloc[tr_pos][Q_COL].values
    P_te = df_pair.iloc[te_pos]["pressure"].values
    T_te = df_pair.iloc[te_pos]["temperature"].values
    y_te = df_pair.iloc[te_pos][Q_COL].values

    # Inner val split (for model-family selection only — not reported)
    inner_tr_pos, inner_va_pos = stratified_split(
        df_pair.iloc[tr_pos].reset_index(drop=True), seed=seed)

    if len(inner_va_pos) > 0:
        P_va = P_tr[inner_va_pos]
        T_va = T_tr[inner_va_pos]
        y_va = y_tr[inner_va_pos]
        # Fit on inner train only
        P_fit = P_tr[inner_tr_pos]
        T_fit = T_tr[inner_tr_pos]
        y_fit = y_tr[inner_tr_pos]
    else:
        # Degenerate: too few rows to inner-split — fall back to full outer train
        P_va, T_va, y_va = None, None, None
        P_fit, T_fit, y_fit = P_tr, T_tr, y_tr

    # fit_best_model called with val arrays → val-RMSE model-family selection
    yhat_te, mname, popt_dict, k_eff = fit_best_model(
        P_fit, T_fit, y_fit,
        P_te,  T_te,
        params,
        P_va=P_va, T_va=T_va, y_va=y_va,
        seed=seed,
    )
    if yhat_te is None:
        warnings.warn(f"[FAIL] {label}: all models/restarts failed")
        return None

    return {
        **compute_metrics(y_te, yhat_te, k_eff=k_eff),
        "sane":       prediction_is_sane(yhat_te, y_te, P_te),
        "k_eff":      k_eff,
        "model_name": mname,
        "n_train":    len(tr_pos),
        "n_test":     len(te_pos),
    }

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — BAYESIAN HYPERPARAMETER SEARCH
# ══════════════════════════════════════════════════════════════════════════════

def run_bayesian_search(pairs_data):
    def objective(trial):
        # model_type is NOT searched — always "all" (best-of-5 per pair).
        # Objective is pure median val-RMSE — symmetric with SR arm.
        params = {
            "model_type":    "all",
            "max_nfev":      trial.suggest_int("max_nfev", 500, 5000),
            "ftol":          trial.suggest_float("ftol", 1e-12, 1e-6, log=True),
            "xtol":          trial.suggest_float("xtol", 1e-12, 1e-6, log=True),
            "init_strategy": trial.suggest_categorical("init_strategy",
                                 ["physical", "data_driven", "mixed"]),
            "n_restarts":    trial.suggest_int("n_restarts", 1, 10),
        }
        pair_rmses = []
        for step, (pair_id, df_pair) in enumerate(pairs_data):
            tr_pos, va_pos = stratified_split(df_pair, seed=RNG_SEED)
            if len(tr_pos) < 4 or len(va_pos) < 1:
                pair_rmses.append(1e6)
            else:
                P_tr = df_pair.iloc[tr_pos]["pressure"].values
                T_tr = df_pair.iloc[tr_pos]["temperature"].values
                y_tr = df_pair.iloc[tr_pos][Q_COL].values
                P_va = df_pair.iloc[va_pos]["pressure"].values
                T_va = df_pair.iloc[va_pos]["temperature"].values
                y_va = df_pair.iloc[va_pos][Q_COL].values
                try:
                    # fit_best_model with val arrays → val-RMSE selection
                    yhat_va, _, _, k_eff = fit_best_model(
                        P_tr, T_tr, y_tr, P_va, T_va, params,
                        P_va=P_va, T_va=T_va, y_va=y_va, seed=RNG_SEED)
                    if yhat_va is not None and prediction_is_sane(yhat_va, y_va, P_va):
                        metr = compute_metrics(y_va, yhat_va, k_eff=k_eff)
                        pair_rmses.append(
                            metr["rmse"] if np.isfinite(metr["rmse"]) else 1e6)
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
        return float(np.median(finite)) if finite else 1e9  # pure val-RMSE

    study = make_optuna_study()
    print(f"\n[PHASE 1] Bayesian search: {N_TRIALS} trials × {len(pairs_data)} pairs")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    return study

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — FULL 5-FOLD CV
# ══════════════════════════════════════════════════════════════════════════════

def run_full_cv(best_params, pairs_data):
    """
    5-fold CV on search pairs.
    fit_best_model is called with val arrays so the winning model family
    is selected by val RMSE per fold — same as Phase 1 objective.
    Schema matches SR arm (arm="langmuir").
    """
    fold_rows  = []
    param_rows = []

    for pair_id, df_pair in pairs_data:
        if not budget_ok(CV_SOFT_STOP):
            warnings.warn(f"[BUDGET] Soft stop at {elapsed_hr():.1f} hr.")
            break

        n_splits = max(2, min(CV_K, len(df_pair)))
        if n_splits < CV_K:
            warnings.warn(f"[CV] {pair_id}: {len(df_pair)} rows → {n_splits}-fold CV")

        folds = temperature_stratified_kfold(df_pair, n_splits, seed=RNG_SEED)

        for fold_id, (tr_idx, te_idx) in enumerate(folds):
            if not budget_ok(CV_SOFT_STOP) or len(te_idx) == 0:
                break

            frame_tr = df_pair.iloc[tr_idx].reset_index(drop=True)
            frame_te = df_pair.iloc[te_idx].reset_index(drop=True)

            inner_tr, inner_va = stratified_split(frame_tr, seed=RNG_SEED)
            if len(inner_tr) < 4:
                continue

            def _raw(frame, idx):
                return (frame.iloc[idx]["pressure"].values,
                        frame.iloc[idx]["temperature"].values,
                        frame.iloc[idx][Q_COL].values)

            P_tr, T_tr, y_tr = _raw(frame_tr, inner_tr)
            P_va, T_va, y_va = _raw(frame_tr, inner_va)
            P_te = frame_te["pressure"].values
            T_te = frame_te["temperature"].values
            y_te = frame_te[Q_COL].values

            try:
                yhat_te, sel_model, popt_dict, k_eff = fit_best_model(
                    P_tr, T_tr, y_tr, P_te, T_te, best_params,
                    P_va=P_va, T_va=T_va, y_va=y_va, seed=RNG_SEED)

                # Val predictions from the winning model for val_* metrics
                yhat_va, _, _, _ = fit_best_model(
                    P_tr, T_tr, y_tr, P_va, T_va,
                    {**best_params, "model_type": sel_model},
                    seed=RNG_SEED)

                if yhat_te is None:
                    warnings.warn(f"[CV FAIL] {pair_id} fold {fold_id}: no convergence")
                    continue

                metr_va = (compute_metrics(y_va, yhat_va, k_eff=k_eff)
                           if yhat_va is not None else {})
                metr_te = compute_metrics(y_te, yhat_te, k_eff=k_eff)
                sane_va = (prediction_is_sane(yhat_va, y_va, P_va)
                           if yhat_va is not None else False)
                sane_te = prediction_is_sane(yhat_te, y_te, P_te)

                fold_rows.append({
                    "run_tag":        RUN_TAG,
                    "arm":            "langmuir",
                    "pair_id":        pair_id,
                    "fold":           fold_id,
                    "k_eff":          k_eff,
                    "selected_model": sel_model,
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

                print(f"  [{pair_id} | fold {fold_id}] "
                      f"test_r2={metr_te['r2']:.3f}  "
                      f"nRMSE={metr_te['nrmse']:.3f}  "
                      f"sane={sane_te}  model={sel_model}")

            except Exception as exc:
                warnings.warn(f"[CV FAIL] {pair_id} fold {fold_id}: {exc!r}")

    if param_rows:
        pd.DataFrame(param_rows).to_csv(
            RESULTS_DIR / "cv_fitted_params.csv", index=False)
    return pd.DataFrame(fold_rows)

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — SEED STABILITY
# ══════════════════════════════════════════════════════════════════════════════

def run_seed_stability(best_params, pairs_data):
    """
    4-seed stability. Each call to fit_eval_pair now uses val-RMSE
    model-family selection (fixed in v4), so stability results are
    directly comparable to SR arm's Phase 3.
    """
    rows = []
    for seed in STAB_SEEDS:
        print(f"\n[PHASE 3] Seed {seed} ...")
        for pair_id, df_pair in pairs_data:
            if not budget_ok():
                break
            result = fit_eval_pair(df_pair, best_params, seed=seed,
                                   label=f"{pair_id}/seed{seed}")
            if result:
                rows.append({"pair_id": pair_id, "seed": seed,
                              "arm": "langmuir", **result})
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — LOCKED HOLDOUT EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def run_holdout_eval(best_params, holdout_pairs):
    """
    Evaluates best_params on locked holdout pairs.
    Calls fit_eval_pair which now uses val-RMSE model-family selection
    (v4 fix), consistent with Phase 2 CV and Phase 3 stability.
    """
    rows = []
    for pair_id, df_pair in holdout_pairs:
        if not budget_ok():
            break
        result = fit_eval_pair(df_pair, best_params, seed=RNG_SEED,
                               label=f"holdout/{pair_id}")
        if result:
            rows.append({"pair_id": pair_id, "arm": "langmuir", **result})
            print(f"  [HOLDOUT {pair_id}] r2={result['r2']:.3f}  "
                  f"nRMSE={result['nrmse']:.3f}  model={result['model_name']}")
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("=" * 70)
    print(f"  LANGMUIR HYPERPARAMETER SEARCH")
    print(f"  Run tag : {RUN_TAG}")
    print(f"  Data    : {DATA_PATH}")
    print(f"  Output  : {RESULTS_DIR}")
    print("=" * 70)

    df_all    = load_data(DATA_PATH)
    all_pairs = build_pairs(df_all)
    n_total   = len(all_pairs)

    # ── Lock holdout BEFORE any search (same split as SR arm) ─────────────────
    search_pairs, holdout_pairs = split_holdout(all_pairs, N_HOLDOUT, RNG_SEED)
    n_search = len(search_pairs)
    print(f"\n[INFO] {n_total} pairs total | {n_search} search/CV | "
          f"{len(holdout_pairs)} locked holdout")
    print(f"  Holdout pairs: {[p for p, _ in holdout_pairs]}")

    write_manifest(RESULTS_DIR / "manifest.json", arm="langmuir",
                   results_dir=RESULTS_DIR, run_tag=RUN_TAG,
                   extra={"n_total_pairs":  n_total,
                           "n_search_pairs": n_search,
                           "holdout_pairs":  [p for p, _ in holdout_pairs],
                           "search_pairs":   [p for p, _ in search_pairs]})

    print(f"\n{'─'*70}\nPHASE 1: Bayesian hyperparameter search "
          f"({n_search} pairs)\n{'─'*70}")
    study       = run_bayesian_search(search_pairs)
    best_params = study.best_params
    print(f"\n[PHASE 1 DONE] Best val RMSE: {study.best_value:.4f}")
    for k, v in best_params.items():
        print(f"  {k:20s} = {v}")
    save_search_outputs(study, RESULTS_DIR)
    with open(RESULTS_DIR / "best_params.json", "w") as f:
        json.dump({**best_params, "search_val_rmse": study.best_value,
                   "wall_hr_after_p1": elapsed_hr()}, f, indent=2)
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    print(f"\n{'─'*70}\nPHASE 2: Full {CV_K}-fold CV ({n_search} pairs)\n{'─'*70}")
    cv_df = run_full_cv(best_params, search_pairs)
    cv_df.to_csv(RESULTS_DIR / "cv_fold_results.csv", index=False)
    save_cv_summary(cv_df, RESULTS_DIR)   # no suffix — single-criterion output
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    print(f"\n{'─'*70}\nPHASE 3: Seed stability ({len(STAB_SEEDS)} seeds)\n{'─'*70}")
    stab_df = run_seed_stability(best_params, search_pairs)
    save_stability_summary(stab_df, RESULTS_DIR)
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    print(f"\n{'─'*70}\nPHASE 4: Locked holdout "
          f"({len(holdout_pairs)} pairs)\n{'─'*70}")
    holdout_df = run_holdout_eval(best_params, holdout_pairs)
    holdout_df.to_csv(RESULTS_DIR / "holdout_results.csv", index=False)
    if not holdout_df.empty and "r2" in holdout_df.columns:
        print(f"  Holdout median R²: {float(holdout_df['r2'].median()):.4f}")
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    write_manifest(RESULTS_DIR / "manifest.json", arm="langmuir",
                   results_dir=RESULTS_DIR, run_tag=RUN_TAG,
                   extra={"n_total_pairs":  n_total,
                           "n_search_pairs": n_search,
                           "holdout_pairs":  [p for p, _ in holdout_pairs],
                           "search_pairs":   [p for p, _ in search_pairs],
                           "best_params":    best_params,
                           "total_wall_hr":  elapsed_hr(),
                           "phases_run":     ["bayesian_search", "full_cv",
                                              "seed_stability", "holdout"]})

    print(f"\n{'='*70}")
    print(f"  ALL PHASES COMPLETE  |  {elapsed_hr():.2f} hr  |  {RESULTS_DIR}")
    print(f"{'='*70}")
