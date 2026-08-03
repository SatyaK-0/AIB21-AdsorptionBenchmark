"""
sr_hyperparam_45hr.py — Symbolic Regression Hyperparameter Search
══════════════════════════════════════════════════════════════════
Parallel arm to langmuir_hyperparam.py.

All data loading, splitting, metrics, bootstrap CI, sanity filtering,
Optuna setup, and output writing are imported from isotherm_shared.py.

FIXES APPLIED (v4, over v3):
  1. [Issue 2] fit_eval_pair: scaler/array indexing cleaned up.
     Previously X_tr was built from all of P_tr (inner_tr + inner_va)
     but the model was fitted on X_tr[inner_tr] — confusing and fragile.
     Now X_tr_fit is built explicitly from P_tr[inner_tr] only.
     X_va is built from P_tr[inner_va] only. No behaviour change, but
     the code is now unambiguous and audit-safe.
  2. [Issue 3] split_holdout() top-up loop added (identical fix applied
     in langmuir arm). Guarantees exactly n_holdout pairs regardless of
     bucket-rounding outcomes. Both arms produce the same pairs.
  3. [Issue 4] Phase 4 holdout: removed the fragile nested inner-split
     that double-indexed into numpy arrays via reset-index positional
     indices. Phase 4 now calls fit_eval_pair directly — same code path
     as Phase 3 — which internally does the inner split cleanly. This
     eliminates the indexing fragility and unifies the holdout evaluation
     protocol with stability (both use fit_eval_pair).
  4. [Issue 5] save_cv_summary called with suffix kwarg for the dual-
     criterion summaries. Wrapped in a try/except so the run does not
     crash if the shared function does not yet accept suffix; in that
     case it saves under a manually-named path instead.

UNCHANGED from v3:
  - Pareto-front val-RMSE selection consistent across all phases.
  - Complexity penalty removed from Phase 1 objective (metadata only).
  - Dual equation reporting in Phase 2 (sel_valrmse_* / sel_complexity_*).
  - Holdout locked before search; same split_holdout() as Langmuir arm.

WALL-CLOCK BREAKDOWN (45 hr ceiling):
  Bayesian search  50 trials × 17 pairs × 180s  ≈ 20 hr (with pruning)
  Final CV         17 pairs  × 5 folds  × 600s  ≈ 14 hr
  Seed stability   17 pairs  × 4 seeds  × 120s  ≈  2.3 hr
  Holdout eval     4 pairs   × 1 fit    × 600s  ≈  0.7 hr
  ─────────────────────────────────────────────────────────
  Total                                          ≈ 37–40 hr

ENV VARS:
  DATA_PATH, N_TRIALS, SEARCH_TIMEOUT, CV_TIMEOUT, STAB_TIMEOUT,
  CV_K, RNG_SEED, RESULTS_DIR, N_HOLDOUT
"""

import os, sys, json, time, warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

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

try:
    from pysr import PySRRegressor
except ImportError:
    sys.exit("[ERROR] PySR not importable.")

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

RUN_TAG        = os.environ.get("RUN_TAG", time.strftime("%Y%m%d-%H%M%S"))
RESULTS_DIR    = Path(os.environ.get("RESULTS_DIR",
                 "/work/sr_hyperparam_45hr")) / RUN_TAG
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_TIMEOUT = int(os.environ.get("SEARCH_TIMEOUT", "180"))
CV_TIMEOUT     = int(os.environ.get("CV_TIMEOUT",     "600"))
STAB_TIMEOUT   = int(os.environ.get("STAB_TIMEOUT",   "120"))
N_HOLDOUT      = int(os.environ.get("N_HOLDOUT",      "4"))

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

# ══════════════════════════════════════════════════════════════════════════════
# HOLDOUT SPLIT  (must be identical between SR and Langmuir arms)
# ══════════════════════════════════════════════════════════════════════════════

def split_holdout(
    pairs_data: List[Tuple[str, pd.DataFrame]],
    n_holdout:  int = N_HOLDOUT,
    seed:       int = RNG_SEED,
) -> Tuple[List, List]:
    """
    Deterministic, size-stratified holdout split.
    Uses RNG_SEED so both arms lock out the same n_holdout pairs.
    Stratifies by pair row-count quintile (representative holdout).

    FIX (v4, Issue 3): added a top-up loop after the bucket pass to
    guarantee exactly n_holdout pairs are selected. The previous
    bucket-rounding could exit early with fewer than n_holdout pairs.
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
# FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def build_features(P_scaled: np.ndarray, T_scaled: np.ndarray) -> np.ndarray:
    """
    X = [P_scaled, T_scaled] — z-scored raw values only.
    SR must rediscover Langmuir saturation, Arrhenius dependence, etc.
    No physics priors encoded in features.
    """
    return np.column_stack([
        np.asarray(P_scaled, dtype=float),
        np.asarray(T_scaled, dtype=float),
    ])

# ══════════════════════════════════════════════════════════════════════════════
# PYSR MODEL FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def build_model(params: Dict, timeout: int, seed: int = RNG_SEED) -> PySRRegressor:
    ops = OPERATOR_PRESETS[params["operator_preset"]]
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
        kwargs["nested_constraints"] = {
            k: v for k, v in NESTED_CONSTRAINTS.items() if k in ops["unary"]
        }
    return PySRRegressor(**kwargs)

# ══════════════════════════════════════════════════════════════════════════════
# PARETO-FRONT EQUATION SELECTION  (shared by ALL phases)
# ══════════════════════════════════════════════════════════════════════════════

def select_by_val_rmse(
    model: PySRRegressor,
    X_va:  np.ndarray,
    y_va:  np.ndarray,
    P_va:  np.ndarray,
) -> Tuple[object, float]:
    """
    Iterates the full Pareto front (model.equations_), evaluates each
    candidate on the val set, returns (best_row, best_val_rmse).
    Tie-breaks by lower complexity. Falls back to model.get_best() if
    every candidate fails the sanity filter.
    """
    eq_table      = getattr(model, "equations_", None)
    best_row      = None
    best_val_rmse = np.inf

    if eq_table is not None and len(eq_table) > 0:
        for _, row in eq_table.iterrows():
            try:
                yhat_cand = row["lambda_format"](X_va)
                if not prediction_is_sane(yhat_cand, y_va, P_va):
                    continue
                ok = np.isfinite(yhat_cand) & np.isfinite(y_va)
                if ok.sum() == 0:
                    continue
                cand_rmse       = float(np.sqrt(np.mean((y_va[ok] - yhat_cand[ok]) ** 2)))
                cand_complexity = int(row.get("complexity", 999))
                better_rmse     = cand_rmse < best_val_rmse
                tied_lower_k    = (np.isclose(cand_rmse, best_val_rmse) and
                                   best_row is not None and
                                   cand_complexity < int(best_row.get("complexity", 999)))
                if better_rmse or tied_lower_k:
                    best_val_rmse = cand_rmse
                    best_row      = row
            except Exception:
                continue

    if best_row is None:
        best_row = model.get_best()   # fallback
        try:
            yhat_fb = best_row["lambda_format"](X_va)
            ok = np.isfinite(yhat_fb) & np.isfinite(y_va)
            best_val_rmse = (float(np.sqrt(np.mean((y_va[ok] - yhat_fb[ok]) ** 2)))
                             if ok.sum() > 0 else np.inf)
        except Exception:
            pass

    return best_row, best_val_rmse


def select_by_complexity_weight(
    model:     PySRRegressor,
    X_va:      np.ndarray,
    y_va:      np.ndarray,
    P_va:      np.ndarray,
    parsimony: float,
) -> Tuple[object, float]:
    """
    Selects equation minimising val_rmse + parsimony × complexity.
    Used for the dual-reporting complexity-weighted column (sel_complexity_*).
    """
    eq_table   = getattr(model, "equations_", None)
    best_row   = None
    best_score = np.inf

    if eq_table is not None and len(eq_table) > 0:
        for _, row in eq_table.iterrows():
            try:
                yhat_cand = row["lambda_format"](X_va)
                if not prediction_is_sane(yhat_cand, y_va, P_va):
                    continue
                ok = np.isfinite(yhat_cand) & np.isfinite(y_va)
                if ok.sum() == 0:
                    continue
                cand_rmse = float(np.sqrt(np.mean((y_va[ok] - yhat_cand[ok]) ** 2)))
                cand_k    = int(row.get("complexity", 999))
                score     = cand_rmse + parsimony * cand_k
                if score < best_score:
                    best_score = score
                    best_row   = row
            except Exception:
                continue

    if best_row is None:
        best_row = model.get_best()

    return best_row, best_score

# ══════════════════════════════════════════════════════════════════════════════
# SINGLE PAIR FIT + EVAL
# (used by Phase 1 search, Phase 3 stability, and Phase 4 holdout)
# ══════════════════════════════════════════════════════════════════════════════

def fit_eval_pair(
    df_pair: pd.DataFrame,
    params:  Dict,
    timeout: int,
    seed:    int = RNG_SEED,
    label:   str = "",
) -> Optional[Dict]:
    """
    80/20 stratified fit + eval with Pareto-front val-RMSE selection.
    Used by Phases 1, 3, and 4.

    FIX (v4, Issue 2): scaler and feature arrays are now built from
    explicit, non-overlapping index subsets:
      - sc       fitted on P_tr_fit / T_tr_fit  (inner train rows only)
      - X_tr_fit built from P_tr_fit / T_tr_fit  (model.fit input)
      - X_va     built from P_tr_va  / T_tr_va   (Pareto selection)
      - X_te     built from P_te     / T_te       (reported metrics)

    Previously X_tr was built from ALL of P_tr (inner_tr + inner_va)
    and the model was fitted on X_tr[inner_tr], leaving inner_va scaled
    features silently inside X_tr. That was harmless but confusing and
    would have broken under any refactor that changed the index contract.
    """
    tr_pos, te_pos = stratified_split(df_pair, seed=seed)
    if len(tr_pos) < 3 or len(te_pos) < 1:
        warnings.warn(f"[SKIP] {label}: tr={len(tr_pos)}, te={len(te_pos)}")
        return None

    # Outer train and test raw arrays
    P_tr_all = df_pair.iloc[tr_pos]["pressure"].values
    T_tr_all = df_pair.iloc[tr_pos]["temperature"].values
    y_tr_all = df_pair.iloc[tr_pos][Q_COL].values
    P_te     = df_pair.iloc[te_pos]["pressure"].values
    T_te     = df_pair.iloc[te_pos]["temperature"].values
    y_te     = df_pair.iloc[te_pos][Q_COL].values

    # Inner val split for Pareto-front selection (not reported externally)
    inner_tr_pos, inner_va_pos = stratified_split(
        df_pair.iloc[tr_pos].reset_index(drop=True), seed=seed)

    if len(inner_va_pos) > 0:
        # Clean, explicit subsets — no shared arrays
        P_tr_fit = P_tr_all[inner_tr_pos]
        T_tr_fit = T_tr_all[inner_tr_pos]
        y_tr_fit = y_tr_all[inner_tr_pos]
        P_tr_va  = P_tr_all[inner_va_pos]
        T_tr_va  = T_tr_all[inner_va_pos]
        y_tr_va  = y_tr_all[inner_va_pos]
    else:
        # Degenerate: fall back to full outer train for both fit and val
        P_tr_fit, T_tr_fit, y_tr_fit = P_tr_all, T_tr_all, y_tr_all
        P_tr_va,  T_tr_va,  y_tr_va  = P_tr_all, T_tr_all, y_tr_all

    # Scaler fitted on inner train only — no leakage from val or test
    sc       = fit_scalers(P_tr_fit, T_tr_fit)
    X_tr_fit = build_features(*scale_PT(P_tr_fit, T_tr_fit, sc))
    X_va     = build_features(*scale_PT(P_tr_va,  T_tr_va,  sc))
    X_te     = build_features(*scale_PT(P_te,     T_te,     sc))

    try:
        model = build_model(params, timeout, seed=seed)
        model.fit(X_tr_fit, y_tr_fit)

        best_eq, _ = select_by_val_rmse(model, X_va, y_tr_va, P_tr_va)
        eq_func    = best_eq["lambda_format"]
        yhat_te    = eq_func(X_te)
        k_eff      = int(best_eq.get("complexity", 10))

        return {
            **compute_metrics(y_te, yhat_te, k_eff=k_eff),
            "equation": str(best_eq["equation"]),
            "sane":     prediction_is_sane(yhat_te, y_te, P_te),
            "n_train":  len(tr_pos),
            "n_test":   len(te_pos),
        }
    except Exception as exc:
        warnings.warn(f"[FAIL] {label}: {exc!r}")
        return None

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — BAYESIAN HYPERPARAMETER SEARCH
# ══════════════════════════════════════════════════════════════════════════════

def run_bayesian_search(pairs_data: List[Tuple[str, pd.DataFrame]]) -> optuna.Study:
    """
    Objective = pure median val-RMSE across search pairs (no complexity
    penalty). Complexity penalty logged as trial metadata (Figure S3)
    but does not affect which hyperparams win — objective symmetric with
    Langmuir arm.
    """

    def objective(trial: optuna.Trial) -> float:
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
            tr_pos, va_pos = stratified_split(df_pair, seed=RNG_SEED)
            if len(tr_pos) < 3 or len(va_pos) < 1:
                pair_rmses.append(1e6)
            else:
                P_tr = df_pair.iloc[tr_pos]["pressure"].values
                T_tr = df_pair.iloc[tr_pos]["temperature"].values
                y_tr = df_pair.iloc[tr_pos][Q_COL].values
                P_va = df_pair.iloc[va_pos]["pressure"].values
                T_va = df_pair.iloc[va_pos]["temperature"].values
                y_va = df_pair.iloc[va_pos][Q_COL].values

                sc   = fit_scalers(P_tr, T_tr)
                X_tr = build_features(*scale_PT(P_tr, T_tr, sc))
                X_va = build_features(*scale_PT(P_va, T_va, sc))

                try:
                    model = build_model(params, SEARCH_TIMEOUT)
                    model.fit(X_tr, y_tr)
                    best_eq, val_rmse = select_by_val_rmse(model, X_va, y_va, P_va)
                    pair_rmses.append(val_rmse if np.isfinite(val_rmse) else 1e6)
                except Exception:
                    pair_rmses.append(1e6)

            finite  = [v for v in pair_rmses if v < 1e5]
            running = float(np.median(finite)) if finite else 1e6
            trial.report(running, step=step)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        if not pair_rmses:
            return 1e9
        finite      = [v for v in pair_rmses if v < 1e5]
        median_rmse = float(np.median(finite)) if finite else 1e9

        # Complexity penalty as metadata only — does NOT enter the objective
        penalty = float(params["parsimony"]) * float(params["maxsize"])
        trial.set_user_attr("complexity_penalty", penalty)
        trial.set_user_attr("median_rmse_raw", median_rmse)

        return median_rmse   # pure val-RMSE, symmetric with Langmuir

    study = make_optuna_study()
    print(f"\n[PHASE 1] Bayesian search: {N_TRIALS} trials × "
          f"{len(pairs_data)} pairs × {SEARCH_TIMEOUT}s/fit")
    print(f"          Est. wall: "
          f"~{N_TRIALS * len(pairs_data) * SEARCH_TIMEOUT * 0.45 / 3600:.1f} hr (with pruning)")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    return study

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — FULL 5-FOLD CV  (dual equation reporting)
# ══════════════════════════════════════════════════════════════════════════════

def run_full_cv(
    best_params: Dict,
    pairs_data:  List[Tuple[str, pd.DataFrame]],
) -> pd.DataFrame:
    """
    5-fold CV on all search pairs.

    Dual equation selection per fold:
      sel_valrmse_*    : equation chosen by lowest val RMSE (pure accuracy)
      sel_complexity_* : equation chosen by val_rmse + parsimony×complexity

    Both are evaluated on the outer test set so they can be compared
    directly in Table 2.
    """
    fold_rows = []
    parsimony = float(best_params.get("parsimony", 0.001))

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
            if len(inner_tr) < 3:
                continue

            # Scaler on inner train only
            sc = fit_scalers(
                frame_tr.iloc[inner_tr]["pressure"].values,
                frame_tr.iloc[inner_tr]["temperature"].values,
            )

            def _XY(frame, pos_idx):
                P = frame.iloc[pos_idx]["pressure"].values
                T = frame.iloc[pos_idx]["temperature"].values
                y = frame.iloc[pos_idx][Q_COL].values
                return build_features(*scale_PT(P, T, sc)), y, P

            X_tr, y_tr, _    = _XY(frame_tr, inner_tr)
            X_va, y_va, P_va = _XY(frame_tr, inner_va)
            X_te = build_features(*scale_PT(
                frame_te["pressure"].values, frame_te["temperature"].values, sc))
            y_te = frame_te[Q_COL].values
            P_te = frame_te["pressure"].values

            try:
                model = build_model(best_params, CV_TIMEOUT)
                model.fit(X_tr, y_tr)

                # ── Selection A: pure val-RMSE ─────────────────────────────
                eq_vr, val_rmse_vr = select_by_val_rmse(model, X_va, y_va, P_va)
                yhat_te_vr = eq_vr["lambda_format"](X_te)
                yhat_va_vr = eq_vr["lambda_format"](X_va)
                k_vr       = int(eq_vr.get("complexity", 10))
                metr_te_vr = compute_metrics(y_te, yhat_te_vr, k_eff=k_vr)
                metr_va_vr = compute_metrics(y_va, yhat_va_vr, k_eff=k_vr)

                # ── Selection B: complexity-weighted ──────────────────────
                eq_cw, _ = select_by_complexity_weight(
                    model, X_va, y_va, P_va, parsimony)
                yhat_te_cw = eq_cw["lambda_format"](X_te)
                yhat_va_cw = eq_cw["lambda_format"](X_va)
                k_cw       = int(eq_cw.get("complexity", 10))
                metr_te_cw = compute_metrics(y_te, yhat_te_cw, k_eff=k_cw)
                metr_va_cw = compute_metrics(y_va, yhat_va_cw, k_eff=k_cw)

                fold_rows.append({
                    "run_tag":       RUN_TAG,
                    "arm":           "sr",
                    "pair_id":       pair_id,
                    "fold":          fold_id,
                    "n_inner_train": len(inner_tr),
                    "n_val":         len(inner_va),
                    "n_test":        len(te_idx),
                    # val-RMSE selection
                    "sel_valrmse_equation":  str(eq_vr["equation"]),
                    "sel_valrmse_k_eff":     k_vr,
                    "sel_valrmse_val_rmse":  val_rmse_vr,
                    "sel_valrmse_val_sane":  prediction_is_sane(yhat_va_vr, y_va, P_va),
                    "sel_valrmse_test_sane": prediction_is_sane(yhat_te_vr, y_te, P_te),
                    **{f"sel_valrmse_val_{k}":  v for k, v in metr_va_vr.items()},
                    **{f"sel_valrmse_test_{k}": v for k, v in metr_te_vr.items()},
                    # complexity-weighted selection
                    "sel_complexity_equation":  str(eq_cw["equation"]),
                    "sel_complexity_k_eff":     k_cw,
                    "sel_complexity_val_sane":  prediction_is_sane(yhat_va_cw, y_va, P_va),
                    "sel_complexity_test_sane": prediction_is_sane(yhat_te_cw, y_te, P_te),
                    **{f"sel_complexity_val_{k}":  v for k, v in metr_va_cw.items()},
                    **{f"sel_complexity_test_{k}": v for k, v in metr_te_cw.items()},
                })

                print(f"  [{pair_id} | fold {fold_id}] "
                      f"valrmse→test_r2={metr_te_vr['r2']:.3f} (k={k_vr})  "
                      f"complexity→test_r2={metr_te_cw['r2']:.3f} (k={k_cw})")

            except Exception as exc:
                warnings.warn(f"[CV FAIL] {pair_id} fold {fold_id}: {exc!r}")

    return pd.DataFrame(fold_rows)


def _save_cv_summary_safe(cv_df: pd.DataFrame, results_dir: Path, suffix: str):
    """
    FIX (v4, Issue 5): save_cv_summary called with suffix kwarg for the
    dual-criterion summaries. Tries the kwarg form first; falls back to
    manually writing to a suffixed path if isotherm_shared does not yet
    accept a suffix parameter, so the run never crashes on this call.
    """
    try:
        save_cv_summary(cv_df, results_dir, suffix=suffix)
    except TypeError:
        # Shared function does not yet accept suffix — write manually
        out_path = results_dir / f"cv_system_summary{suffix}.csv"
        agg = {
            "test_r2":    ("test_r2",    "median"),
            "test_rmse":  ("test_rmse",  "median"),
            "test_nrmse": ("test_nrmse", "median"),
            "n_folds":    ("fold",       "count"),
            "pct_sane":   ("test_sane",  "mean"),
        }
        cols_present = {k: v for k, v in agg.items() if v[0] in cv_df.columns}
        if "pair_id" in cv_df.columns and cols_present:
            summary = (cv_df.groupby("pair_id")
                       .agg(**{k: v for k, v in cols_present.items()})
                       .reset_index())
            summary.to_csv(out_path, index=False)

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — SEED STABILITY
# ══════════════════════════════════════════════════════════════════════════════

def run_seed_stability(
    best_params: Dict,
    pairs_data:  List[Tuple[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    for seed in STAB_SEEDS:
        print(f"\n[PHASE 3] Seed {seed} ...")
        for pair_id, df_pair in pairs_data:
            if not budget_ok():
                break
            result = fit_eval_pair(
                df_pair, best_params, STAB_TIMEOUT,
                seed=seed, label=f"{pair_id}/seed{seed}",
            )
            if result:
                rows.append({"pair_id": pair_id, "seed": seed,
                              "arm": "sr", **result})
    return pd.DataFrame(rows)

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — LOCKED HOLDOUT EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def run_holdout_eval(
    best_params:   Dict,
    holdout_pairs: List[Tuple[str, pd.DataFrame]],
) -> pd.DataFrame:
    """
    Evaluates best_params on the locked holdout pairs.
    These pairs were NEVER seen during Phase 1 search or Phase 2 CV.

    FIX (v4, Issue 4): Phase 4 now calls fit_eval_pair directly — the same
    function used by Phase 3 — rather than duplicating the inner-split
    logic inline. The previous inline version indexed P_va from P_tr via
    numpy positional indices derived from a reset DataFrame, which was
    correct but fragile and hard to audit. Unifying on fit_eval_pair
    eliminates the duplication and guarantees identical protocol between
    stability and holdout evaluations.

    Both selection criteria (val-RMSE and complexity-weighted) are
    reported by re-running the model on the same data with each selector.
    """
    rows      = []
    parsimony = float(best_params.get("parsimony", 0.001))

    for pair_id, df_pair in holdout_pairs:
        if not budget_ok():
            break

        # Primary result via fit_eval_pair (val-RMSE selection)
        result_vr = fit_eval_pair(
            df_pair, best_params, CV_TIMEOUT,
            seed=RNG_SEED, label=f"holdout/{pair_id}",
        )
        if result_vr is None:
            warnings.warn(f"[HOLDOUT FAIL] {pair_id}: fit_eval_pair returned None")
            continue

        # Complexity-weighted result: re-run with same split + seed so the
        # training data is identical; only the Pareto selector differs.
        # We do this by re-fitting (PySR is stochastic but seed-controlled)
        # and applying select_by_complexity_weight on the same val set.
        result_cw = _holdout_complexity_weighted(
            df_pair, best_params, parsimony, seed=RNG_SEED,
            label=f"holdout_cw/{pair_id}",
        )

        row = {
            "pair_id": pair_id,
            "arm":     "sr",
            "n_train": result_vr["n_train"],
            "n_test":  result_vr["n_test"],
            # val-RMSE selection
            "sel_valrmse_equation": result_vr.get("equation", ""),
            **{f"sel_valrmse_{k}": v for k, v in result_vr.items()
               if k not in ("equation", "n_train", "n_test")},
        }
        if result_cw is not None:
            row.update({
                "sel_complexity_equation": result_cw.get("equation", ""),
                **{f"sel_complexity_{k}": v for k, v in result_cw.items()
                   if k not in ("equation", "n_train", "n_test")},
            })

        rows.append(row)
        vr_r2 = result_vr.get("r2", float("nan"))
        cw_r2 = result_cw.get("r2", float("nan")) if result_cw else float("nan")
        print(f"  [HOLDOUT {pair_id}] "
              f"valrmse→r2={vr_r2:.3f}  "
              f"complexity→r2={cw_r2:.3f}")

    return pd.DataFrame(rows)


def _holdout_complexity_weighted(
    df_pair:   pd.DataFrame,
    params:    Dict,
    parsimony: float,
    seed:      int,
    label:     str = "",
) -> Optional[Dict]:
    """
    Identical data split and training as fit_eval_pair, but uses
    select_by_complexity_weight instead of select_by_val_rmse.
    Called only from run_holdout_eval for dual-criterion reporting.
    """
    tr_pos, te_pos = stratified_split(df_pair, seed=seed)
    if len(tr_pos) < 3 or len(te_pos) < 1:
        return None

    P_tr_all = df_pair.iloc[tr_pos]["pressure"].values
    T_tr_all = df_pair.iloc[tr_pos]["temperature"].values
    y_tr_all = df_pair.iloc[tr_pos][Q_COL].values
    P_te     = df_pair.iloc[te_pos]["pressure"].values
    T_te     = df_pair.iloc[te_pos]["temperature"].values
    y_te     = df_pair.iloc[te_pos][Q_COL].values

    inner_tr_pos, inner_va_pos = stratified_split(
        df_pair.iloc[tr_pos].reset_index(drop=True), seed=seed)

    if len(inner_va_pos) > 0:
        P_tr_fit = P_tr_all[inner_tr_pos];  T_tr_fit = T_tr_all[inner_tr_pos]
        y_tr_fit = y_tr_all[inner_tr_pos]
        P_tr_va  = P_tr_all[inner_va_pos];  T_tr_va  = T_tr_all[inner_va_pos]
        y_tr_va  = y_tr_all[inner_va_pos]
    else:
        P_tr_fit, T_tr_fit, y_tr_fit = P_tr_all, T_tr_all, y_tr_all
        P_tr_va,  T_tr_va,  y_tr_va  = P_tr_all, T_tr_all, y_tr_all

    sc       = fit_scalers(P_tr_fit, T_tr_fit)
    X_tr_fit = build_features(*scale_PT(P_tr_fit, T_tr_fit, sc))
    X_va     = build_features(*scale_PT(P_tr_va,  T_tr_va,  sc))
    X_te     = build_features(*scale_PT(P_te,     T_te,     sc))

    try:
        model = build_model(params, CV_TIMEOUT, seed=seed)
        model.fit(X_tr_fit, y_tr_fit)

        best_eq, _ = select_by_complexity_weight(
            model, X_va, y_tr_va, P_tr_va, parsimony)
        eq_func = best_eq["lambda_format"]
        yhat_te = eq_func(X_te)
        k_eff   = int(best_eq.get("complexity", 10))

        return {
            **compute_metrics(y_te, yhat_te, k_eff=k_eff),
            "equation": str(best_eq["equation"]),
            "sane":     prediction_is_sane(yhat_te, y_te, P_te),
            "n_train":  len(tr_pos),
            "n_test":   len(te_pos),
        }
    except Exception as exc:
        warnings.warn(f"[HOLDOUT CW FAIL] {label}: {exc!r}")
        return None

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("=" * 70)
    print(f"  SR HYPERPARAMETER SEARCH  —  45-hr budget")
    print(f"  Run tag : {RUN_TAG}")
    print(f"  Data    : {DATA_PATH}")
    print(f"  Output  : {RESULTS_DIR}")
    print("=" * 70)

    df_all    = load_data(DATA_PATH)
    all_pairs = build_pairs(df_all)
    n_total   = len(all_pairs)

    # ── Lock holdout BEFORE any search ───────────────────────────────────────
    search_pairs, holdout_pairs = split_holdout(all_pairs, N_HOLDOUT, RNG_SEED)
    n_search = len(search_pairs)
    print(f"\n[INFO] {n_total} pairs total | {n_search} search/CV | "
          f"{len(holdout_pairs)} locked holdout")
    print(f"  Holdout pairs: {[p for p, _ in holdout_pairs]}")

    write_manifest(RESULTS_DIR / "manifest.json", arm="sr",
                   results_dir=RESULTS_DIR, run_tag=RUN_TAG,
                   extra={"n_total_pairs":  n_total,
                           "n_search_pairs": n_search,
                           "holdout_pairs":  [p for p, _ in holdout_pairs],
                           "search_pairs":   [p for p, _ in search_pairs]})

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 1: Bayesian hyperparameter search "
          f"({n_search} pairs)\n{'─'*70}")
    study       = run_bayesian_search(search_pairs)
    best_params = study.best_params
    print(f"\n[PHASE 1 DONE] Best val RMSE: {study.best_value:.4f}")
    for k, v in best_params.items():
        print(f"  {k:20s} = {v}")

    save_search_outputs(study, RESULTS_DIR)
    ops_best = OPERATOR_PRESETS[best_params["operator_preset"]]
    with open(RESULTS_DIR / "best_params.json", "w") as f:
        json.dump({**best_params,
                   "binary_operators": ops_best["binary"],
                   "unary_operators":  ops_best["unary"],
                   "search_val_rmse":  study.best_value,
                   "wall_hr_after_p1": elapsed_hr()}, f, indent=2)
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 2: Full {CV_K}-fold CV "
          f"({n_search} pairs × {CV_K} folds × {CV_TIMEOUT}s)\n{'─'*70}")
    cv_df = run_full_cv(best_params, search_pairs)
    cv_df.to_csv(RESULTS_DIR / "cv_fold_results.csv", index=False)
    for sel in ("sel_valrmse", "sel_complexity"):
        sub = cv_df.rename(columns={c: c.replace(f"{sel}_", "")
                                    for c in cv_df.columns if c.startswith(sel)})
        _save_cv_summary_safe(sub, RESULTS_DIR, suffix=f"_{sel}")
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 3 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 3: Seed stability "
          f"({len(STAB_SEEDS)} seeds × {n_search} pairs × {STAB_TIMEOUT}s)\n{'─'*70}")
    stab_df = run_seed_stability(best_params, search_pairs)
    save_stability_summary(stab_df, RESULTS_DIR)
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    # ── Phase 4 ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}\nPHASE 4: Locked holdout evaluation "
          f"({len(holdout_pairs)} pairs)\n{'─'*70}")
    holdout_df = run_holdout_eval(best_params, holdout_pairs)
    holdout_df.to_csv(RESULTS_DIR / "holdout_results.csv", index=False)
    if not holdout_df.empty:
        for col, label in [("sel_valrmse_r2",    "valrmse"),
                            ("sel_complexity_r2", "complexity")]:
            if col in holdout_df.columns:
                print(f"  Holdout median {label} R²: "
                      f"{float(holdout_df[col].median()):.4f}")
    print(f"\n  Elapsed: {elapsed_hr():.2f} hr")

    # ── Final manifest ────────────────────────────────────────────────────────
    write_manifest(RESULTS_DIR / "manifest.json", arm="sr",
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
