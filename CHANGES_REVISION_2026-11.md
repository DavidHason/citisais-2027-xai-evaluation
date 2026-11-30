# Revision summary — November 2026 (blind-review version)

Manuscript: *Accuracy Is Not Explanation Quality: Multi-Dimensional Quantitative Evaluation of SHAP and Partial Dependence on Glass-Box and Black-Box Regressors* (CITISAIS 2027).
Output: 6-page IEEEtran PDF (double-blind) + Overleaf sources. Switch `\blindtrue` → `\blindfalse` in `main.tex` for camera-ready.

## 1. Reviewer revisions applied

| # | Request | What was done | Where |
|---|---|---|---|
| 1 | Second dataset without strong spatial dependence | UCI Bike Sharing (hourly, N = 17,379; 11 predictors after removing ids, leakage columns `casual`/`registered`, and `atemp`, r = 0.988 with `temp`). Same XGBoost/EBM hyperparameters, all five dimensions, ten full refits, paired 95% t-CIs, perturbation radii 1/5/10% SD, permutation-noise audit, timing. | Sec. IV, V-D, Table IV; `run_bike_sharing_analysis.py`; `results_revision/bike_sharing_10refits_midpoint.json` |
| 1a | (found during replication) Split-threshold tie artifact | XGBoost's histogram method puts thresholds on observed values; on discretised inputs a ±0.001 nudge changed 100% of Bike test predictions (1.5% with midpoint thresholds) and inflated SENSmax 91×. Bike runs use `tree_method="exact"` (midpoint thresholds). On California the effect was small (SENSmax 0.209 → 0.202). | Sec. III-D, V-E; `scripts_revision/split_threshold_tie_diagnostic.py` |
| 2 | Balance the tuning budget (75 vs 15 fits) | EBM re-tuned with 15 configs × 5 folds = 75 fits over an expanded space; best config re-ran all ten refits; one-at-a-time capacity ablation; Bike one-split check. **Result: the robustness contrast reverses** (equal-budget EBM is more sensitive and less rank-stable than XGBoost in 10/10 refits; accuracy gap halves). Reported as such; main claim reframed as capacity-dependent. | Sec. III-D, V-E, Table III (lower block); `run_ca_revision_controls.py`, `run_ebm_capacity_ablation.py` |
| 3a | Fairness metrics | Spatial-proxy disparity audit (no protected attribute exists): favourable-rate ratios (four-fifths rule) north/south and west/east vs observed, MAE ratios, signed-residual gaps, location share of |SHAP|, location-blind ablation, ten refits. | Sec. III-D, V-F, guideline 4; `results_revision/ca_spatial_proxy_disparity_audit.json` |
| 3b | Human evaluation (10–15 analysts) | **Not run** (requires ethics approval and participants; results cannot be simulated). Protocol stated as future work in Limitations. | Sec. VII |
| — | Limitations and Conclusion | Rewritten to reflect all additions. | Sec. VII, VIII |
| — | References | Added Fanaee-T & Gama (2014), UCI Bike Sharing dataset (doi:10.24432/C5W894), Feldman et al. (KDD 2015). 29 references, all cited. | `references.bib` |
| — | Repository link | `\repolink` macro: anonymised mirror in blind mode, GitHub URL in camera-ready mode. | Sec. IV |

## 2. Proofreading and consistency corrections

- Table III: `×10{3}` rendering bug fixed to `×10^{-3}`.
- "Explainable Boosting Machines (EBM)" → singular "Explainable Boosting Machine (EBM)" throughout.
- "Partial Dependence Plots (PDP)" capitalised only at acronym definitions; lowercase in generic use and keywords.
- Hyphens used as minus signs in text replaced with true minus signs; scientific notation standardised (e.g. `7.6e-15` → 7.6 × 10⁻¹⁵).
- Hard-coded "Eq. 1–4", "Table II", "Fig. 3", "Section III/VI" replaced with `\label`/`\eqref`/`\ref` (needed because tables/figures were renumbered).
- Section titles: "Results And Discussion" → "Results and Discussion"; same for "for"/"and" in other headings.
- Numbers checked against `results.json` and the new result files: abstract, introduction, results and conclusion values match Tables II–IV (e.g. 23.2% = 0.0506/0.2182).
- Table I column widths adjusted (overfull box removed).
- Abstract shortened to 232 words; several long sentences split or shortened.

## 3. Space changes to stay at six pages

- Removed Fig. 1 (pipeline diagram; still in `figures/`) and the stakeholder table (roles now stated in Section VI text).
- Removed the SRG and sparsity rows from Table II (ten-refit values remain in Table III).
- Moved full hyperparameter grids to the repository; tightened Related Work, Methods, Results, guidelines (five → four; provenance merged into guideline 1).

## 4. Items needing an author decision

1. **Anonymised repository link.** The blind PDF points to `https://anonymous.4open.science/r/citisais-2027-xai-evaluation`. Create that mirror (sign in with GitHub, choose ID `citisais-2027-xai-evaluation`, and list "David", "Hason", "Rudd", "AIH", "Australian Institute of Higher Education" as terms to anonymise), or change the `\repolink` text before submission.
2. **Revised headline.** The equal-budget control reverses EBM's robustness advantage. The paper now states that the advantage belongs to EBM's lower-capacity configuration. Please confirm this framing.
3. **Camera-ready length.** With named authors (`\blindfalse`) the paper compiles to 7 pages; adding five co-authors will need roughly 10–15 further lines trimmed, or a paid extra page if CITISAIS allows one.
4. **Affiliation.** The camera-ready block lists Australian Institute of Higher Education with the email david.hasonrudd@uts.edu.au; confirm the intended affiliation/email pairing.
5. **Submission format.** Earlier project notes say CITISAIS 2027 requests MS Word via Microsoft CMT; this revision was made in LaTeX. Confirm whether a .docx is required.
6. Bike Sharing reuses the California hyperparameters (as requested); its accuracy gap may partly reflect that choice.
