# Symbolic Regression Benchmarking for Adsorption Isotherm Extrapolation

Code and data accompanying **Interpolation Is Not Understanding: A Benchmark Revealing the Thermodynamic Limits of Symbolic Regression for Adsorption Extrapolation Compared to Classical Models** (Kokonda et al., 2026). This repository benchmarks unconstrained symbolic regression (SR), thermodynamically-constrained symbolic regression (TC-SR), and a classical Langmuir baseline on their ability to *extrapolate* single-component gas adsorption isotherms beyond the pressure or temperature range seen in training.

> **Status:** research code released for reproducibility alongside manuscript revision. Interfaces are stable; some run parameters (e.g. wall-clock budgets) were tuned for the compute environment used to generate the reported results and may need adjusting for other hardware.

---

## 1. Overview

Three model classes are trained and evaluated under identical data splits, using shared cross-validation, holdout, and metric code (`ModelTraining/isotherm_shared.py`) to guarantee 1-to-1 comparability:

| Arm | Description | Script(s) |
|---|---|---|
| **Langmuir (classical)** | Best-of-5 classical isotherm forms (Langmuir, Toth, Sips, Dual-Site, etc.) fit by nonlinear least squares | `langmuir_hyperparam.py`, `extrap_benchmark_LM.py` |
| **SR (unconstrained)** | [PySR](https://github.com/MilesCranmer/PySR)-based symbolic regression with no physical priors | `sr_hyperparam_45hr.py`, `extrap_benchmark_SR.py` |
| **TC-SR (thermodynamically-constrained)** | Symbolic regression with van't Hoff-informed feature engineering, a restricted operator grammar, and an optional thermodynamic regularization term | `extrap_benchmark_TCSR.py` |

Each arm is run twice — once holding out the **high-pressure tail** and once holding out the **high/low-temperature range** — to test extrapolation along each axis independently. A fixed set of 4 adsorbate/adsorbent pairs is locked out of all training entirely (see [§3](#3-data)) as a true generalization holdout.

The central scientific question: does giving SR the same thermodynamic structural priors that are hard-coded into classical isotherm equations (`K ∝ exp(−ΔH/RT)`) close the extrapolation gap between SR and classical models — and if not, why not?

---

## 2. Repository structure

```
.
├── AIB-21-AdsorptionBenchmark.csv     # Raw isotherm data (21 adsorbate/adsorbent pairs)
└── ModelTraining/
    ├── isotherm_shared.py             # Shared data loading, splitting, metrics, CV — single source of truth
    ├── langmuir_hyperparam.py         # Phase 1–4: Langmuir-family hyperparameter search + CV + holdout
    ├── sr_hyperparam_search.py        # Phase 1–4: SR (PySR) hyperparameter search + CV + holdout
    ├── extrap_benchmark_lm.py         # Phase 1–5: Langmuir extrapolation arm + statistical comparison
    ├── extrap_benchmark_sr.py         # Phase 1–5: SR extrapolation arm (resumable)
    └── extrap_benchmark_tcsr.py       # Phase 1–5: TC-SR extrapolation arm (resumable)
```

`isotherm_shared.py` is imported by every other script. **Do not modify it without re-running all arms** — every constant and helper in it (RNG seed, holdout pair list, CV folds, scaling, metrics) is load-bearing for cross-arm comparability.

---

## 3. Data

**File:** `AIB-21-AdsorptionBenchmark.csv` (8,486 rows)

Single-component equilibrium adsorption isotherm measurements curated from **29 primary literature sources** (DOIs given per-row), covering **21 adsorbate/adsorbent pairs** spanning gases, vapors, and a range of porous materials (MOFs, zeolites, activated carbon, silica gel, carbon nanotubes). Column definitions:

| Column | Description |
|---|---|
| `DOI` | Source publication |
| `adsorbent_name`, `adsorbent_hashkey` | Adsorbent identity and unique material hash |
| `adsorbate_name`, `adsorbate_InChIKey` | Adsorbate identity and standard chemical identifier |
| `pressure`, `pressureUnits` | Equilibrium pressure (bar) |
| `adsorption`, `adsorptionUnits` | Component uptake (units vary by source: mmol/g, mol/g, mmol/kg, µmol/m², molecules/unit cell) |
| `composition`, `compositionType` | Gas-phase composition (mole fraction; 1.0 for all rows — single-component only) |
| `total_adsorption` | Total uptake, used as the regression target (`Q_COL` in `isotherm_shared.py`) |
| `temperature` | Measurement temperature (K); range 23–800 K across the dataset |
| `filename` | Source isotherm file identifier |

Data were compiled via the [NIST Adsorption Database (ISOTDB)](https://adsorption.nist.gov/isodb/).

**Fixed holdout pairs** (excluded from all model training and hyperparameter search, evaluated only once as a final generalization check; defined centrally in `isotherm_shared.py::HOLDOUT_PAIR_IDS`):

- 1-Propanol / Co₃(HCOO)₆
- Nitrogen / Zeolite 5A
- O-Xylene / Zn₂(bpdc)₂(bpee)
- Toluene / Co₃(HCOO)₆

The remaining 17 pairs are used for hyperparameter search, cross-validation, and the pressure/temperature extrapolation splits.

> **Note on preprocessing:** `isotherm_shared.py` defaults `DATA_PATH` to `Step8_SR_ready_monotoneEnvelope.csv`, implying an upstream cleaning step (e.g. monotonic-envelope filtering) that is not included in this repository. `load_data()` will run correctly against `AIB-21-AdsorptionBenchmark.csv` directly — its column names already match what the loader expects — but if the manuscript's reported results were generated from a filtered/cleaned version of this file rather than the raw CSV, that preprocessing script should be added here for full reproducibility.

---

## 4. Pipeline

Set `DATA_PATH` to point at the CSV before running anything:

```bash
export DATA_PATH=/path/to/AIB-21-AdsorptionBenchmark.csv
```

### Step 1 — Hyperparameter search, CV, and holdout (interpolation setting)

Run both arms (order doesn't matter; both read the same `DATA_PATH` and use the same splits):

```bash
python ModelTraining/langmuir_hyperparam.py
python ModelTraining/sr_hyperparam_search.py
```

Key environment variables: `N_TRIALS` (default 50), `CV_K` (default 5), `RNG_SEED` (default 42), `RESULTS_DIR`, `N_HOLDOUT` (default 4).

### Step 2 — Extrapolation benchmark

The SR arm must run first — it writes `holdout_pairs.json`, `splits_cache.pkl`, and `sr_extrap_results.csv`, which the LM and TC-SR arms read for comparison:

```bash
export MODE=pressure          # or: temperature
export RUN_TAG=$(date +%Y%m%d-%H%M%S)
export RESULTS_DIR=/path/to/results/$MODE/$RUN_TAG

python ModelTraining/extrap_benchmark_sr.py   --mode $MODE
python ModelTraining/extrap_benchmark_tcsr.py --mode $MODE
python ModelTraining/extrap_benchmark_lm.py   --mode $MODE
```

Repeat with `MODE=temperature` for the temperature-extrapolation split.

Both `extrap_benchmark_sr.py` and `extrap_benchmark_tcsr.py` support `--resume` (or `RESUME=1`) to restart an interrupted run — completed rows in each phase's output CSV are detected and skipped rather than re-computed.

### Phases (all three extrapolation scripts)

1. Deterministic pressure/temperature split + locked holdout
2. Bayesian hyperparameter search (Optuna, TPE sampler + median pruner)
3. Full cross-validation
4. Seed-stability check (multiple seeds per pair)
5. Held-out extrapolation evaluation + statistical comparison (Wilcoxon signed-rank test, bootstrap CI)

### TC-SR-specific mechanisms

`extrap_benchmark_tcsr.py` gives PySR three van't Hoff-informed priors, each independently testable:

1. **Feature engineering** — adds `1/T_raw` and `log(P_raw)` as input features alongside scaled P and T, so the Langmuir form is linearly accessible rather than requiring the engine to compose `exp(1/T)` from primitives.
2. **Restricted operator grammar** — `{exp, log}` only (no `sqrt`), matching the operators needed for Langmuir/Toth/Sips/Dual-Site forms while avoiding artefacts like `sqrt` of negative values.
3. **Thermodynamic regularization** — an optional loss penalty on `|∂²ŷ/∂(1/T)²|²` that discourages non-physical curvature in `1/T`.

---

## 5. Key outputs

| File | Produced by | Contents |
|---|---|---|
| `sr_extrap_results.csv`, `tcsr_extrap_results.csv`, `langmuir_extrap_results.csv` | respective extrap scripts | Fitted equation/parameters, R², RMSE, k_eff per held-out pair |
| `cv_fold_results.csv`, `lm_cv_fold_results.csv` | Phase 2 | Per-fold cross-validation metrics |
| `stability_results_raw.csv`, `langmuir_stability_results.csv` | Phase 3 | Seed-variance results |
| `comparison_summary.csv` | LM arm | SR vs. LM statistical comparison (paired) |
| `wilcoxon_test.json`, `bootstrap_ci.json` | LM arm | Significance testing between arms |
| `manifest.json` | all arms | Full run configuration for reproducibility (seed, params, git state if available) |

---

## 6. Dependencies

- Python ≥ 3.9
- `numpy`, `pandas`, `scipy`, `optuna`
- [`pysr`](https://github.com/MilesCranmer/PySR) (requires a Julia backend — see PySR installation docs)

```bash
pip install numpy pandas scipy optuna pysr
python -c "import pysr; pysr.install()"   # installs/configures the Julia backend
```

No `requirements.txt` is included yet — consider adding one pinned to the exact versions used for the paper's reported results, since PySR's search behavior can vary across versions.

---

## 7. Reproducibility notes

- All stochastic steps (data splits, CV folds, Optuna sampling, PySR seeds) are controlled by `RNG_SEED` (default 42).
- Holdout pairs are **name-based, not RNG-based** — they will not change if seeds or split ratios are altered elsewhere.
- `isotherm_shared.py::split_holdout()` includes a deterministic top-up step guaranteeing exactly `N_HOLDOUT` pairs are locked regardless of bucket-rounding, and both the SR and Langmuir arms call the same function so they lock identical pairs.
- The SR and TC-SR extrapolation scripts are resumable; the Langmuir arm currently is not.

