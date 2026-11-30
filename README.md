# CITISAIS 2027 — Accuracy Is Not Explanation Quality

**Multi-Dimensional Quantitative Evaluation of SHAP and Partial Dependence on Glass-Box and Black-Box Regressors**

[![Venue](https://img.shields.io/badge/Venue-CITISAIS%202027-1B365D.svg)](#citation)
[![Format](https://img.shields.io/badge/Format-IEEEtran%206%20Pages-265E8A.svg)](main.tex)
[![Python](https://img.shields.io/badge/Python-3.12-1E7568.svg)](#environment--dependencies)

---

## Overview

This repository contains the reproducible code, experimental outputs, figures, LaTeX/BibTeX sources, and the compiled blind-review PDF for the CITISAIS 2027 research manuscript:

> **Accuracy Is Not Explanation Quality: Multi-Dimensional Quantitative Evaluation of SHAP and Partial Dependence on Glass-Box and Black-Box Regressors**
> *Australian Institute of Higher Education (AIH), Sydney, Australia*

Business Information Systems (BIS) increasingly pair machine learning regression predictions with post-hoc explanations, yet predictive accuracy does not guarantee faithful, stable, or efficient interpretability. This study conducts a controlled, five-dimensional quantitative evaluation of **SHapley Additive exPlanations (SHAP)** and **Partial Dependence Plots (PDP)**—supplemented by **Individual Conditional Expectation (ICE)** curves—across two tabular regression architectures on the **California Housing** benchmark ($N = 20{,}640$, 8 predictors), replicated on **UCI Bike Sharing** ($N = 17{,}379$, 11 predictors):

- **Black-box regressor:** Extreme Gradient Boosting (**XGBoost**)
- **Glass-box regressor:** Explainable Boosting Machine (**EBM**, $\mathrm{GA}^2\mathrm{M}$)

### Key Contributions

1. **Provenance-Tagged Five-Dimensional Evaluation Framework:** Unifies local SHAP and global PDP+ICE metrics across **Faithfulness**, **Stability**, **Sensitivity**, **Sparsity**, and **Computational Efficiency**, explicitly distinguishing reused, adapted, and new metrics.
2. **Permutation-SHAP Estimator-Noise Audit & 10-Refit Exact-SHAP Evaluation:** Demonstrates that antithetic permutation SHAP is mathematically exact (zero estimator variance) for pairwise-additive EBM yet injects substantial Monte Carlo noise into depth-5 XGBoost ($\mathrm{SENS}_{\max} = 0.2119$ on unperturbed inputs at `max_evals=33`). Eliminating this confound using **exact interventional TreeSHAP** (XGBoost) and **exact closed-form Shapley values** (EBM, matching permutation SHAP to $< 10^{-14}$) across **10 full refits** ($s = 42\text{--}51$) with paired 95% $t$-intervals ($\mathrm{df} = 9$) narrows—but preserves—the architectural gap.
3. **Quantitative Resolution of Spatial PDP Extrapolation:** Combines univariate $\Upsilon_j$, joint bivariate $\{\text{Latitude}, \text{Longitude}\}$ $\Upsilon_S$, 20-quantile-bin conditional $\Upsilon$, exact EBM term decomposition, and an off-manifold $0.2^\circ$ cell audit to prove why dominant spatial predictors yield negative single-feature PDP explainability coefficients yet turn sharply positive jointly.
4. **Exact-Estimator Efficiency Scaling & Stakeholder-Tagged BIS Governance:** Benchmarks clean median runtimes across $n \in \{50, 100, 200\}$ and maps five BIS stakeholder roles (Developers, Auditors, Regulators, Deployers, Decision Subjects) to operational governance guidelines.

---

## November 2026 Revision: Second Dataset, Controls, and Disparity Audit

The revised manuscript (`main.tex`, compiled PDF `Accuracy_Is_Not_Explanation_Quality_revised_blind.pdf`, Word version `Accuracy_Is_Not_Explanation_Quality_revised_blind.docx` for CITISAIS submission) adds the following. Full change log: [`CHANGES_REVISION_2026-11.md`](CHANGES_REVISION_2026-11.md).

| Addition | Key result | Script → output |
| :--- | :--- | :--- |
| **Second dataset: UCI Bike Sharing** (hourly, $N = 17{,}379$, 11 non-spatial predictors; same hyperparameters; 10 refits; noise 1/5/10% SD) | EBM less sensitive and more rank-stable than XGBoost in 10/10 refits at every radius; XGBoost more accurate ($R^2$ 0.947 vs 0.900); XGBoost's sparsity advantage does not replicate; no materially negative PDP $\Upsilon$ without spatial dependence | `run_bike_sharing_analysis.py` → `results_revision/bike_sharing_10refits_midpoint.json` |
| **Split-threshold tie control** | XGBoost's default histogram thresholds sit on observed values: a ±0.001 nudge changed 100% of Bike test predictions (1.5% with midpoint thresholds) and inflated SENS$_{\max}$ 91×; on California only 0.209 → 0.202 | `scripts_revision/split_threshold_tie_diagnostic.py`, `scripts_revision/ca_s42_midpoint_threshold_control.py` |
| **Equal-budget EBM tuning** (15 configs × 5 folds = 75 fits) | Higher-capacity EBM more than halves the accuracy gap ($R^2$ 0.834 vs 0.849) but becomes **more** sensitive (+0.019 [+0.014, +0.024]) and **less** rank-stable (−0.013 [−0.016, −0.010]) than XGBoost in 10/10 refits; ablation attributes most of this to boosting intensity (lr × rounds) | `run_ca_revision_controls.py tune / refits --ebm tuned`, `run_ebm_capacity_ablation.py` |
| **Spatial-proxy disparity audit** (California; location as proxy) | Observed north/south favourable-outcome ratio 0.797; predictions 0.778 (XGB) / 0.782 (EBM); errors balanced; removing coordinates raises the ratio to ~0.83 but creates a ~US$10k north–south residual gap | `run_ca_revision_controls.py fairness` → `results_revision/ca_spatial_proxy_disparity_audit.json` |

### Reproducing the revision experiments

```bash
# Data: California Housing as in step 1 below; Bike Sharing hour.csv from
# https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset (doi:10.24432/C5W894)
python3 run_bike_sharing_analysis.py --data hour.csv --seeds 42-51 --out results_revision/bike_sharing_10refits_midpoint.json
python3 run_bike_sharing_analysis.py --data hour.csv --seeds 42 --radii 0.01 --xgb-tree-method hist --out results_revision/bike_sharing_s42_histogram_thresholds.json
python3 run_ca_revision_controls.py tune     --data california_housing.csv --out ebm_tuning_75fits.json
python3 run_ca_revision_controls.py refits   --data california_housing.csv --ebm tuned --tuning ebm_tuning_75fits.json
python3 run_ca_revision_controls.py fairness --data california_housing.csv
python3 run_ebm_capacity_ablation.py --ca california_housing.csv --bike hour.csv --tuning ebm_tuning_75fits.json
python3 scripts_revision/split_threshold_tie_diagnostic.py
python3 scripts_revision/ca_s42_midpoint_threshold_control.py
```

Compute note: on a 2-core machine the Bike refits take ~4 min each, the 75-fit EBM search ~45 min, and each equal-budget California refit ~3 min.

---

## Summary of Key Empirical Results

### Primary Split ($s = 42$) Estimator Audit

| Metric | PermSHAP (`P33 / P129`) XGBoost | PermSHAP EBM | Exact SHAP & PDP XGBoost | Exact SHAP & PDP EBM |
| :--- | :---: | :---: | :---: | :---: |
| **Test RMSE / $R^2$** | 0.4459 / 0.8482 | 0.5014 / 0.8081 | 0.4459 / 0.8482 | 0.5014 / 0.8081 |
| **SHAP Noise $\mathrm{SENS}_{\max}$ (unperturbed)** | 0.2119 (`P129`: 0.0882) | 0.0000 (exact) | 0.0000 (exact) | 0.0000 (exact) |
| **SHAP Noise $\rho$ / Top-1 (%)** | 0.9356 / 93.4% | 1.0000 / 100.0% | 1.0000 / 100.0% | 1.0000 / 100.0% |
| **SHAP $\mathrm{SENS}_{\max}$ (1% SD noise)** | 0.3181 (`P129`: 0.2431) | 0.1588 | 0.2086 | 0.1588 |
| **SHAP Spearman $\rho$ / Top-1 (%)** | 0.9085 / 91.2% | 0.9605 / 96.0% | 0.9503 / 93.0% | 0.9605 / 96.0% |
| **SHAP SRG $\Delta$ (Median / Mean)** | 0.558 / 0.749 | 0.588 / 0.594 | 0.585 / 0.647 | 0.588 / 0.594 |
| **SHAP Sparsity $k_{0.90}$ ($k_{0.95}$)** | 4.11 (4.91) | 4.41 (5.43) | 4.13 (4.93) | 4.41 (5.43) |
| **PDP $\Upsilon$: MedInc / Lat. / {Lat., Lon.}** | — | — | 0.46 / −0.57 / 0.54 | 0.57 / −0.42 / 0.46 |
| **SHAP Time $n=200$ (s) [PDP]** | 2.576 (`P129`: 12.13) | 0.627 | 3.630 (Path: 0.119) [0.184] | 0.0053 [0.029] |

### Ten Full Refits with Exact Interventional SHAP ($s = 42\text{--}51$)

| Metric | XGBoost | EBM | Paired Diff. ($\text{EBM} - \text{XGB}$) [95% $t$-CI] | EBM Lower |
| :--- | :---: | :---: | :---: | :---: |
| **Test $R^2$** | 0.849 | 0.816 | −0.033 [−0.037, −0.030] | 10/10 |
| **Test RMSE** | 0.4480 | 0.4949 | +0.047 [+0.042, +0.052] | 0/10 |
| **SHAP $\mathrm{SENS}_{\max}$** | 0.218 | 0.168 | −0.051 [−0.055, −0.046] | 10/10 |
| **SHAP Spearman $\rho$** | 0.950 | 0.968 | +0.018 [+0.016, +0.021] | 0/10 |
| **SHAP Top-1 Retention (%)** | 94.56 | 95.26 | +0.69 [−0.46, +1.84] | 3/10 |
| **SHAP SRG $\Delta$ (Median)** | 0.564 | 0.562 | −0.002 [−0.019, +0.014] | 6/10 |
| **SHAP SRG $\Delta$ (Mean)** | 0.722 | 0.645 | −0.077 [−0.105, −0.048] | 10/10 |
| **SHAP Sparsity $k_{0.90}$** | 4.07 | 4.35 | +0.28 [+0.23, +0.33] | 0/10 |
| **PDP $\Upsilon$ MedInc** | 0.471 | 0.565 | +0.095 [+0.087, +0.103] | 0/10 |
| **PDP $\Upsilon$ Latitude** | −0.553 | −0.436 | +0.117 [+0.041, +0.194] | 1/10 |
| **PDP $\Upsilon$ Longitude** | −0.450 | −0.253 | +0.197 [+0.119, +0.275] | 0/10 |
| **PDP $\Upsilon$ {Lat., Lon.}** | 0.538 | 0.468 | −0.070 [−0.075, −0.064] | 10/10 |
| **Conditional $\Upsilon$ Latitude** | 0.209 | 0.220 | +0.011 [+0.008, +0.013] | 0/10 |
| **PDP Curve Deviation ($\times 10^{-3}$)** | 11.06 | 5.85 | −5.21 [−7.48, −2.95] | 10/10 |

---

## Repository Structure

```text
citisais-2027-xai-evaluation/
├── README.md                                                                # Project documentation & reproduction guide
├── requirements.txt                                                         # Pinned Python dependencies
├── .gitignore                                                               # Ignore rules for Python, LaTeX build files, and caches
├── run_bike_sharing_analysis.py                                             # Revision: Bike Sharing replication (10 refits, multi-radius)
├── run_ca_revision_controls.py                                              # Revision: equal-budget EBM tuning/refits and disparity audit
├── run_ebm_capacity_ablation.py                                             # Revision: EBM capacity ablation (s = 42)
├── scripts_revision/                                                        # Revision: split-threshold diagnostics
├── results_revision/                                                        # Revision: all new result JSONs
├── CHANGES_REVISION_2026-11.md                                              # Revision change log and author decisions
├── Accuracy_Is_Not_Explanation_Quality_revised_blind.pdf                    # Revised 6-page blind-review PDF
├── Accuracy_Is_Not_Explanation_Quality_revised_blind.docx                   # Same paper as a Word file (CITISAIS submission format)
├── manuscript_word/                                                         # Converts main.tex into the IEEE two-column Word file
├── run_extended_analysis.py                                                 # 10-refit exact SHAP, noise audit, spatial PDP, and timing pipeline
├── generate_figures.py                                                      # Generates 300-dpi IEEE single-column figures from results.json
├── build_paper.py                                                           # Original (pre-revision) generator of paper.docx/paper.tex from results.json
├── results.json                                                             # Complete empirical outputs (primary split, multi-seed, 10 refits)
├── figures/
│   ├── fig1_pipeline.png                                                    # Fig. 1: Five-dimensional experimental pipeline diagram
│   ├── fig2_shap_faithfulness.png                                           # Fig. 2: 10-refit exact-SHAP MIF/LIF/Random feature-flipping curves
│   ├── fig3_pdp_coefficients.png                                            # Fig. 3: Univariate, 20-bin conditional, and joint spatial PDP Upsilon
│   └── fig4_stability_sensitivity.png                                       # Fig. 4: Estimator noise, robustness, PDP deviation, and runtime scaling
├── main.tex                                                                 # Revised 6-page IEEEtran LaTeX manuscript
├── references.bib                                                           # 29 verified IEEEtran BibTeX references
├── README_OVERLEAF.txt                                                      # Overleaf compilation & submission notes
├── paper_comparison_audit.md                                                # Comparative technical & editorial revision audit
├── Paper_Revision_Prompt_for_AI_Agent.pdf                                   # Reviewer-feedback revision prompt document
└── Final_Proofreading_and_Checking_Prompt.pdf                               # Final pre-submission proofreading checklist prompt
```

---

## Environment & Dependencies

Experiments in `results.json` were recorded on Linux under:

- **Python:** `3.12.16`
- **NumPy:** `2.5.5`
- **Pandas:** `3.1.1`
- **SciPy:** `1.18.1`
- **scikit-learn:** `1.9.1`
- **XGBoost:** `3.4.1`
- **SHAP:** `0.54.1`
- **InterpretML (`interpret`):** EBM glass-box regressor
- **Matplotlib:** Figure rendering (`300 dpi` PNGs)
- **python-docx:** MS Word (`paper.docx`) manuscript generation

Install the required Python packages into a fresh virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# or: pip install numpy pandas scipy scikit-learn xgboost shap interpret joblib matplotlib python-docx
```

---

## Reproducing the Study

### 1. Prepare the California Housing Dataset

`run_extended_analysis.py` reads `california_housing.csv` from the repository root (8 predictors plus target `MedHouseVal`, $N = 20{,}640$). Generate it directly from `scikit-learn`:

```bash
python3 -c '
from sklearn.datasets import fetch_california_housing
fetch_california_housing(as_frame=True).frame.to_csv("california_housing.csv", index=False)
'
```

### 2. Run the Extended Analysis Pipeline

Executes the permutation-SHAP estimator-noise audit (`max_evals = 33, 129`), exact interventional TreeSHAP and closed-form EBM SHAP across 10 full refits ($s = 42\text{--}51$), univariate/joint/conditional PDP+ICE diagnostics, and uncontended timing benchmarks, merging outputs under `"extended_analysis"` in `results.json`:

```bash
python3 run_extended_analysis.py
```

### 3. Regenerate Publication Figures

Generates all four 300-dpi IEEE single-column (`3.5 in`) PNG figures in `figures/` directly from `results.json`:

```bash
python3 generate_figures.py
```

### 4. Rebuild the Original Manuscript Sources (`paper.docx` & `paper.tex`)

The pre-revision generator. It populates tables, inline metrics, equations, and IEEE citations programmatically from `results.json`; the current manuscript is `main.tex` (steps 5 and 6):

```bash
python3 build_paper.py
```

### 5. Compile LaTeX Locally or on Overleaf

**Local compilation (TeX Live / pdfLaTeX + BibTeX):**

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

**Overleaf:** Create a new project, upload `main.tex`, `references.bib`, and the `figures/` folder, set the compiler to `pdfLaTeX` with `main.tex` as the main document, and recompile. `main.tex` has a review-mode switch: `\blindtrue` (default) builds the anonymous double-blind version with an anonymised repository link; set `\blindfalse` for camera-ready (named authors, GitHub link) and add co-authors in the marked author block.

### 6. Build the Word Version

CITISAIS asks for a Word file. After compiling `main.tex` (step 5), convert it to the IEEE two-column `.docx` (Python 3, Node.js 18+); details in [`manuscript_word/README.md`](manuscript_word/README.md):

```bash
cd manuscript_word
npm install
npm run build    # writes ../Accuracy_Is_Not_Explanation_Quality_revised_blind.docx
```

---

## Citation

If you use this evaluation framework, code, or empirical results in your research, please cite:

```bibtex
@inproceedings{hasonrudd2027accuracy,
  title     = {Accuracy Is Not Explanation Quality: Multi-Dimensional Quantitative Evaluation of SHAP and Partial Dependence on Glass-Box and Black-Box Regressors},
  author    = {Hason Rudd, David and {[Co-authors TBC]}},
  booktitle = {Proceedings of the International Conference on Information Technology, Information Systems and Artificial Intelligence Security (CITISAIS 2027)},
  year      = {2027},
  note      = {Australian Institute of Higher Education, Sydney, Australia}
}
```
