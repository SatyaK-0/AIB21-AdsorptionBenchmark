"""
isotherm_shared.py — Shared Infrastructure for SR and Langmuir Arms
════════════════════════════════════════════════════════════════════
Single source of truth. Both sr_hyperparam_45hr.py and
langmuir_hyperparam.py import everything from here.

DO NOT modify this file without updating both arms. Every function,
constant, and default value here is load-bearing for the 1-to-1
comparability guarantee between the two model arms.

Shared across both arms:
  • All config constants (RNG_SEED, STAB_SEEDS, INNER_FRAC, CV_K, ...)
  • HOLDOUT_PAIR_IDS     — the four fixed holdout pairs (name-based, not RNG)
  • split_holdout        — deterministic holdout split using HOLDOUT_PAIR_IDS;
                           raises RuntimeError if any named pair is absent
  • load_data            — identical CSV parsing and column normalisation
  • build_pairs          — deterministic sorted (adsorbate, adsorbent) pairs
  • stratified_split     — 80/20 temperature-stratified inner split
  • temperature_stratified_kfold — outer CV fold generator
  • fit_scalers          — z-score statistics (mean/std on inner train)
  • scale_PT             — applies z-score to P and T
  • prediction_is_sane   — NaN / constant / negative / non-monotone filter
  • compute_metrics      — R², RMSE, MAE, nRMSE, AIC, AICc
  • bootstrap_ci         — n=2000, 95% percentile CI
  • write_manifest        — reproducibility record
  • save_cv_summary       — per-pair median aggregation + bootstrap CI
  • save_stability_summary — seed-variance table
  • make_optuna_study     — TPE sampler + MedianPruner, identical settings
  • elapsed_hr / budget_ok / T_START

HOLDOUT PAIRS (fixed — never changes between runs or arms):
  1-Propanol__Co3(HCOO)6
  Nitrogen__Zeolite 5A
  O-Xylene__Zn2(bpdc)2(bpee)
  Toluene__Co3(HCOO)6
"""

import os, sys, json, time, warnings, platform
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    sys.exit("[ERROR] pip install optuna --break-system-packages")

# ══════════════════════════════════════════════════════════════════════════════
# SHARED CONSTANTS
# Any change here affects both arms simultaneously — that is the point.
# ══════════════════════════════════════════════════════════════════════════════

RNG_SEED      = int(os.environ.get("RNG_SEED", "42"))
N_TRIALS      = int(os.environ.get("N_TRIALS", "50"))
CV_K          = int(os.environ.get("CV_K",     "5"))
INNER_FRAC    = 0.80
WALL_LIMIT_HR = 45.0
CV_SOFT_STOP  = 42.0
STAB_SEEDS    = [42, 7, 123, 999]

PAIR_KEYS      = ["adsorbate_name", "adsorbent_name"]
Q_COL          = "total_adsorption"
Q_COL_FALLBACK = ["total_adsorption", "uptake", "adsorption"]

DATA_PATH = Path(os.environ.get("DATA_PATH",
            "Step8_SR_ready_monotoneEnvelope.csv"))

# Optuna study settings — shared so both arms use the exact same sampler
_TPE_N_STARTUP   = 10   # random trials before Bayesian acquisition
_PRUNER_STARTUP  = 5    # completed trials before pruner is active
_PRUNER_WARMUP   = 5    # steps (pairs) before pruner is eligible per trial

np.random.seed(RNG_SEED)
T_START = time.time()

# ══════════════════════════════════════════════════════════════════════════════
# TIMING
# ══════════════════════════════════════════════════════════════════════════════

def elapsed_hr() -> float:
    return (time.time() - T_START) / 3600.0

def budget_ok(soft_limit: float = WALL_LIMIT_HR) -> bool:
    return elapsed_hr() < soft_limit

# ══════════════════════════════════════════════════════════════════════════════
# MANIFEST
# ══════════════════════════════════════════════════════════════════════════════

def write_manifest(path: Path, arm: str, results_dir: Path,
                   run_tag: str, extra: Dict = None):
    """
    Write a reproducibility manifest. Both arms call this with the same
    structure; 'arm' field ('sr' or 'langmuir') is the only difference.
    """
    try:
        import importlib.metadata as md
        pkgs = {}
        for p in ["numpy", "pandas", "scipy", "pysr", "optuna", "scikit-learn"]:
            try:
                pkgs[p] = md.version(p)
            except Exception:
                pass
        man = {
            "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run_tag":   run_tag,
            "arm":       arm,
            "python":    sys.version,
            "platform":  platform.platform(),
            "packages":  pkgs,
            "rng_seed":  RNG_SEED,
            "data_path": str(DATA_PATH),
            "shared_config": {
                "n_trials":        N_TRIALS,
                "cv_k":            CV_K,
                "inner_frac":      INNER_FRAC,
                "stab_seeds":      STAB_SEEDS,
                "wall_limit_hr":   WALL_LIMIT_HR,
                "cv_soft_stop":    CV_SOFT_STOP,
                "tpe_n_startup":   _TPE_N_STARTUP,
                "pruner_startup":  _PRUNER_STARTUP,
                "pruner_warmup":   _PRUNER_WARMUP,
                "holdout_pair_ids": HOLDOUT_PAIR_IDS,
            },
            **(extra or {}),
        }
        with open(path, "w") as f:
            json.dump(man, f, indent=2)
    except Exception as exc:
        warnings.warn(f"Manifest write failed: {exc!r}")

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(path: Path) -> pd.DataFrame:
    """
    Load and normalise the isotherm CSV. Returns a clean DataFrame with
    canonical column names: adsorbate_name, adsorbent_name, pressure,
    temperature, total_adsorption.
    """
    df = pd.read_csv(path)
    colmap = {c.lower(): c for c in df.columns}
    aliases = {
        "adsorbate_name": ["adsorbate_name", "adsorbate"],
        "adsorbent_name": ["adsorbent_name", "adsorbent"],
        "pressure":       ["pressure"],
        "temperature":    ["temperature"],
    }
    for std, cands in aliases.items():
        for c in cands:
            if c in colmap and std not in df.columns:
                df = df.rename(columns={colmap[c]: std})
                break

    q_col = next((c for c in Q_COL_FALLBACK if c in df.columns), None)
    if q_col is None:
        raise ValueError(f"No adsorption column found. Looked for: {Q_COL_FALLBACK}")
    if q_col != Q_COL:
        df = df.rename(columns={q_col: Q_COL})

    for c in ["temperature", "pressure", Q_COL]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["temperature", "pressure", Q_COL,
                            "adsorbate_name", "adsorbent_name"])
    return df.reset_index(drop=True)


def build_pairs(df: pd.DataFrame) -> List[Tuple[str, pd.DataFrame]]:
    """
    Split the full DataFrame into per-(adsorbate, adsorbent) pairs.
    Returns a list of (pair_id, df_pair) in a deterministic sorted order.
    Both arms call this on the same df to guarantee identical pair ordering.
    """
    pairs = []
    for adsorbate, adsorbent in sorted(df.groupby(PAIR_KEYS).groups.keys()):
        pid  = f"{adsorbate}__{adsorbent}"
        df_p = df[
            (df["adsorbate_name"] == adsorbate) &
            (df["adsorbent_name"] == adsorbent)
        ].reset_index(drop=True)
        pairs.append((pid, df_p))
    return pairs

# ══════════════════════════════════════════════════════════════════════════════
# FIXED HOLDOUT PAIRS
# Centralised here so every arm (SR, Langmuir, extrapolation) locks out the
# exact same four pairs.  The list is the single source of truth — never
# inferred from RNG, never overridable by an env var.
#
# To change the holdout pairs, edit HOLDOUT_PAIR_IDS and re-run all arms
# from scratch.  Do NOT call split_holdout with a different seed or count —
# that would silently produce different splits in different arms.
# ══════════════════════════════════════════════════════════════════════════════

HOLDOUT_PAIR_IDS: List[str] = [
    "1-Propanol__Co3(HCOO)6",
    "Nitrogen__Zeolite 5A",
    "O-Xylene__Zn2(bpdc)2(bpee)",
    "Toluene__Co3(HCOO)6",
]


def split_holdout(
    pairs_data: List[Tuple[str, pd.DataFrame]],
    # n_holdout and seed are accepted as kwargs for backwards-compatibility
    # with call sites that pass them, but they are IGNORED — the split is
    # determined solely by HOLDOUT_PAIR_IDS.
    n_holdout: int = None,
    seed: int = None,
) -> Tuple[List, List]:
    """
    Splits pairs_data into (search_pairs, holdout_pairs) using the fixed
    HOLDOUT_PAIR_IDS list defined in this module.

    Rules:
      - The four holdout pair IDs are hardcoded above, not inferred from RNG.
      - Both SR and Langmuir arms call this function — they always get the
        same split because the split is name-based, not index-based.
      - If any HOLDOUT_PAIR_ID is absent from pairs_data, a RuntimeError is
        raised immediately with a clear message, rather than silently
        producing a smaller holdout set.
      - n_holdout and seed are accepted but ignored; they exist only so
        that existing call sites (split_holdout(all_pairs, N_HOLDOUT, RNG_SEED))
        do not need to be changed.

    Returns
    -------
    search_pairs  : list of (pair_id, df) — all pairs NOT in HOLDOUT_PAIR_IDS
    holdout_pairs : list of (pair_id, df) — exactly the four holdout pairs,
                    in the order they appear in HOLDOUT_PAIR_IDS
    """
    if n_holdout is not None or seed is not None:
        warnings.warn(
            "[split_holdout] n_holdout and seed arguments are ignored. "
            "The holdout is determined by HOLDOUT_PAIR_IDS in isotherm_shared.py. "
            "Remove these arguments to silence this warning.",
            stacklevel=2,
        )

    available = {pid: df for pid, df in pairs_data}

    # Validate: every named holdout pair must exist in the dataset
    missing = [pid for pid in HOLDOUT_PAIR_IDS if pid not in available]
    if missing:
        raise RuntimeError(
            f"[split_holdout] The following holdout pair IDs were not found in "
            f"pairs_data:\n"
            + "\n".join(f"  - {pid!r}" for pid in missing)
            + f"\n\nAvailable pair IDs:\n"
            + "\n".join(f"  - {pid!r}" for pid in sorted(available))
            + f"\n\nCheck that DATA_PATH points to the correct CSV and that "
            f"HOLDOUT_PAIR_IDS exactly matches the pair_id format "
            f"'<adsorbate>__<adsorbent>'."
        )

    holdout_set  = set(HOLDOUT_PAIR_IDS)
    # Preserve HOLDOUT_PAIR_IDS order for holdout, original pairs_data order
    # for search (deterministic, not shuffled)
    holdout_pairs = [(pid, available[pid]) for pid in HOLDOUT_PAIR_IDS]
    search_pairs  = [(pid, df) for pid, df in pairs_data if pid not in holdout_set]

    print(f"[split_holdout] {len(pairs_data)} total pairs → "
          f"{len(search_pairs)} search | {len(holdout_pairs)} holdout (fixed)")
    for pid in HOLDOUT_PAIR_IDS:
        print(f"  [HOLDOUT] {pid}")

    return search_pairs, holdout_pairs


# ══════════════════════════════════════════════════════════════════════════════
# SCALERS  (z-score P and T — fitted on inner-train only, never on val/test)
# ══════════════════════════════════════════════════════════════════════════════

def fit_scalers(P: np.ndarray, T: np.ndarray) -> Tuple:
    """Returns (muP, sP, muT, sT) from the provided training arrays."""
    return (
        float(np.mean(P)), float(np.std(P) + 1e-12),
        float(np.mean(T)), float(np.std(T) + 1e-12),
    )

def scale_PT(P: np.ndarray, T: np.ndarray, sc: Tuple) -> Tuple[np.ndarray, np.ndarray]:
    muP, sP, muT, sT = sc
    return (P - muP) / sP, (T - muT) / sT

# ══════════════════════════════════════════════════════════════════════════════
# SPLITS  — identical logic used by both arms
# ══════════════════════════════════════════════════════════════════════════════

def stratified_split(
    df: pd.DataFrame,
    train_frac: float = INNER_FRAC,
    seed: int = RNG_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Temperature-stratified 80/20 split.
    Guarantees every temperature value contributes ≥1 training point.
    Returns integer positional indices into df (not index labels).
    Used for: Phase 1 search val split, Phase 3 stability split.
    """
    rng = np.random.default_rng(seed)
    tr_pos, te_pos = [], []
    temps = df["temperature"].values
    for T_val in np.unique(temps):
        mask = np.where(temps == T_val)[0]
        rng.shuffle(mask)
        n_tr = max(1, int(round(train_frac * len(mask))))
        tr_pos.extend(mask[:n_tr].tolist())
        if len(mask) > 1:
            te_pos.extend(mask[n_tr:].tolist())
    return np.array(tr_pos), np.array(te_pos)


def temperature_stratified_kfold(
    df: pd.DataFrame,
    n_splits: int,
    seed: int = RNG_SEED,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    K-fold split guaranteeing every temperature has ≥1 training point per fold.
    Round-robin assignment within each temperature group.
    Used for: Phase 2 outer CV.
    Returns list of (train_idx, test_idx) positional index pairs.
    """
    rng = np.random.default_rng(seed)
    temps = df["temperature"].values
    unique_T = np.unique(temps)

    fold_ids = np.full(len(df), -1, dtype=int)
    for T_val in unique_T:
        pos = np.where(temps == T_val)[0]
        rng.shuffle(pos)
        for i, p in enumerate(pos):
            fold_ids[p] = i % n_splits

    folds = []
    for k in range(n_splits):
        te_idx = np.where(fold_ids == k)[0]
        tr_idx = np.where(fold_ids != k)[0]
        tr_temps = set(temps[tr_idx])
        missing = [T for T in unique_T if T not in tr_temps]
        if missing:
            warnings.warn(
                f"[CV] Fold {k}: temperatures {missing} absent from train "
                f"(pair too small); skipping fold."
            )
            continue
        folds.append((tr_idx, te_idx))
    return folds

# ══════════════════════════════════════════════════════════════════════════════
# PREDICTION SANITY FILTER  — identical criteria for both arms
# ══════════════════════════════════════════════════════════════════════════════

def prediction_is_sane(
    yhat: np.ndarray,
    y_ref: np.ndarray,
    P_ref: np.ndarray,
) -> bool:
    """
    Returns False for pathological predictions. Applied to every val and
    test prediction in both arms before recording metrics.

    Criteria (physics-driven):
      1. No NaN or Inf
      2. Not effectively constant (std < 1e-6 × std of targets)
      3. ≤10% of predictions are negative (adsorption ≥ 0 physically)
      4. ≤30% of consecutive P-sorted diffs are negative (monotonicity)
    """
    if not np.all(np.isfinite(yhat)):
        return False
    if np.std(yhat) < 1e-6 * (np.std(y_ref) + 1e-12):
        return False
    if np.mean(yhat < 0) > 0.10:
        return False
    order = np.argsort(P_ref)
    diffs = np.diff(yhat[order])
    if diffs.size > 0 and np.mean(diffs < -1e-9) > 0.30:
        return False
    return True

# ══════════════════════════════════════════════════════════════════════════════
# METRICS  — identical computation for both arms
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y: np.ndarray, yhat: np.ndarray, k_eff: int = 1) -> Dict:
    """
    Returns dict with keys: n, r2, rmse, mae, nrmse, aic, aicc.
    k_eff is the number of free parameters (used for AIC/AICc correction).
      SR arm:       k_eff = PySR equation complexity (node count)
      Langmuir arm: k_eff = 3 (1-site) or 6 (2-site)
    nRMSE is normalised by the range of y (max - min) so it is unit-free
    and directly comparable across pairs with different adsorption scales.
    """
    m = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[m], yhat[m]
    n = len(y)
    if n == 0:
        return dict(n=0, r2=np.nan, rmse=np.inf, mae=np.inf,
                    nrmse=np.inf, aic=np.nan, aicc=np.nan)
    resid = y - yhat
    ssr   = float(np.sum(resid ** 2))
    sst   = float(np.sum((y - float(np.mean(y))) ** 2))
    r2_   = np.nan if sst <= 0 else float(1.0 - ssr / sst)
    rmse_ = float(np.sqrt(ssr / n))
    mae_  = float(np.mean(np.abs(resid)))
    q_rng = float(np.max(y) - np.min(y))
    nrmse = rmse_ / q_rng if q_rng > 1e-12 else np.nan
    aic   = n * np.log(ssr / n + 1e-30) + 2 * k_eff
    aicc  = (np.nan if (n - k_eff - 1) <= 0
             else aic + (2 * k_eff * (k_eff + 1)) / (n - k_eff - 1))
    return dict(n=n, r2=r2_, rmse=rmse_, mae=mae_, nrmse=nrmse,
                aic=aic, aicc=aicc)


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    alpha:  float = 0.05,
    seed:   int = 0,
) -> Tuple[float, float, float]:
    """
    Percentile bootstrap CI.
    Returns (mean, lo_95, hi_95). n_boot=2000, seed=0 are fixed — changing
    either would break reproducibility across arms.
    """
    vals = np.asarray(values, float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(vals, size=vals.size, replace=True)))
             for _ in range(n_boot)]
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(vals)), float(lo), float(hi)

# ══════════════════════════════════════════════════════════════════════════════
# OPTUNA STUDY FACTORY  — identical sampler and pruner for both arms
# ══════════════════════════════════════════════════════════════════════════════

def make_optuna_study() -> optuna.Study:
    """
    Creates an Optuna study with the shared TPE sampler and MedianPruner.
    Both arms call this — guarantees identical Bayesian search machinery.
    """
    sampler = TPESampler(
        seed=RNG_SEED,
        n_startup_trials=_TPE_N_STARTUP,
        multivariate=True,
    )
    pruner = MedianPruner(
        n_startup_trials=_PRUNER_STARTUP,
        n_warmup_steps=_PRUNER_WARMUP,
        interval_steps=1,
    )
    return optuna.create_study(direction="minimize",
                               sampler=sampler, pruner=pruner)

# ══════════════════════════════════════════════════════════════════════════════
# SHARED CV OUTPUT WRITER
# ══════════════════════════════════════════════════════════════════════════════

def save_cv_summary(cv_df: pd.DataFrame, results_dir: Path):
    """
    Writes cv_system_summary.csv and cv_bootstrap_ci.json.
    Identical aggregation for both arms — this is the function that makes
    the per-pair and overall results directly comparable in one table.
    """
    if cv_df.empty:
        return

    agg = {
        "test_r2":    ("test_r2",    "median"),
        "test_rmse":  ("test_rmse",  "median"),
        "test_nrmse": ("test_nrmse", "median"),
        "test_aicc":  ("test_aicc",  "median"),
        "n_folds":    ("fold",       "count"),
        "pct_sane":   ("test_sane",  "mean"),
    }
    summary = (
        cv_df.groupby("pair_id")
        .agg(**{k: v for k, v in agg.items()})
        .reset_index()
    )
    summary.to_csv(results_dir / "cv_system_summary.csv", index=False)

    r2_mean,   r2_lo,   r2_hi   = bootstrap_ci(cv_df["test_r2"].values)
    rmse_mean, rmse_lo, rmse_hi = bootstrap_ci(cv_df["test_rmse"].values)
    nr_mean,   nr_lo,   nr_hi   = bootstrap_ci(cv_df["test_nrmse"].values)

    ci = {
        "test_r2":    {"mean": r2_mean,   "ci95_lo": r2_lo,   "ci95_hi": r2_hi},
        "test_rmse":  {"mean": rmse_mean, "ci95_lo": rmse_lo, "ci95_hi": rmse_hi},
        "test_nrmse": {"mean": nr_mean,   "ci95_lo": nr_lo,   "ci95_hi": nr_hi},
        "n_fold_results": len(cv_df),
        "pct_sane": float(cv_df["test_sane"].mean()),
    }
    with open(results_dir / "cv_bootstrap_ci.json", "w") as f:
        json.dump(ci, f, indent=2)

    print(f"\n[PHASE 2] Overall test R²   : {r2_mean:.4f}  95% CI [{r2_lo:.4f}, {r2_hi:.4f}]")
    print(f"[PHASE 2] Overall test nRMSE: {nr_mean:.4f}  95% CI [{nr_lo:.4f}, {nr_hi:.4f}]")
    print(f"[PHASE 2] Sanity rate       : {float(cv_df['test_sane'].mean()):.1%}")

# ══════════════════════════════════════════════════════════════════════════════
# SHARED STABILITY OUTPUT WRITER
# ══════════════════════════════════════════════════════════════════════════════

def save_stability_summary(stab_df: pd.DataFrame, results_dir: Path):
    """
    Writes stability_results.csv and stability_summary.json.
    Identical structure for both arms — directly comparable as Table S1.
    """
    if stab_df.empty:
        return

    stab_df.to_csv(results_dir / "stability_results.csv", index=False)

    summary_rows = []
    for pair_id, g in stab_df.groupby("pair_id"):
        r2_vals = g["r2"].dropna().values
        summary_rows.append({
            "pair_id": pair_id,
            "mean_r2": float(np.mean(r2_vals)),
            "std_r2":  float(np.std(r2_vals)),
            "min_r2":  float(np.min(r2_vals)),
            "max_r2":  float(np.max(r2_vals)),
            "n_seeds": len(r2_vals),
        })
    summary = pd.DataFrame(summary_rows)
    unstable = summary[summary["std_r2"] > 0.05]["pair_id"].tolist()

    out = {
        "overall_mean_r2": float(stab_df["r2"].mean()),
        "overall_std_r2":  float(stab_df["r2"].std()),
        "unstable_pairs":  unstable,
        "seeds":           STAB_SEEDS,
    }
    with open(results_dir / "stability_summary.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n[PHASE 3] Mean R² across seeds: {out['overall_mean_r2']:.4f} "
          f"± {out['overall_std_r2']:.4f}")
    if unstable:
        print(f"[PHASE 3] ⚠ Unstable pairs (std_r2 > 0.05): {unstable}")
    else:
        print(f"[PHASE 3] All pairs stable across seeds (std_r2 ≤ 0.05)")

# ══════════════════════════════════════════════════════════════════════════════
# SHARED OPTUNA OUTPUT WRITER
# ══════════════════════════════════════════════════════════════════════════════

def save_search_outputs(study: optuna.Study, results_dir: Path):
    """
    Writes search_trials.csv, search_param_sensitivity.csv, and
    search_param_importance.csv (fANOVA). Identical for both arms.
    """
    study.trials_dataframe().to_csv(
        results_dir / "search_trials.csv", index=False
    )

    rows = []
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            rows.append({**t.params, "val_rmse": t.value, "trial": t.number})
    pd.DataFrame(rows).to_csv(
        results_dir / "search_param_sensitivity.csv", index=False
    )

    try:
        imp = optuna.importance.get_param_importances(study)
        imp_df = pd.DataFrame(
            [{"param": k, "importance": v} for k, v in imp.items()]
        )
        imp_df.to_csv(results_dir / "search_param_importance.csv", index=False)
        print("\n[PHASE 1] fANOVA Hyperparameter Importances:")
        for k, v in imp.items():
            print(f"  {k:25s}: {v:.4f}")
    except Exception as exc:
        warnings.warn(f"fANOVA failed: {exc!r}")
