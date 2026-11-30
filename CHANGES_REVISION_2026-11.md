# Revision summary — November 2026 (blind-review version)

Manuscript: *Accuracy Is Not Explanation Quality: Multi-Dimensional Quantitative Evaluation of SHAP and Partial Dependence on Glass-Box and Black-Box Regressors* (CITISAIS 2027).
Output: 6-page IEEEtran PDF (double-blind), the same paper as a Word file (`Accuracy_Is_Not_Explanation_Quality_revised_blind.docx`, the CITISAIS submission format), and the Overleaf sources. Switch `\blindtrue` → `\blindfalse` in `main.tex` for camera-ready (7 pages with named authors, which is acceptable).

## 1. Reviewer revisions applied

| # | Request | What was done | Where |
|---|---|---|---|
| 1 | Second dataset without strong spatial dependence | UCI Bike Sharing (hourly, N = 17,379; 11 predictors after removing ids, leakage columns `casual`/`registered`, and `atemp`, r = 0.988 with `temp`). Same XGBoost/EBM hyperparameters, all five dimensions, ten full refits, paired 95% t-CIs, perturbation radii 1/5/10% SD, permutation-noise audit, timing. | Sec. IV, V-D, Table IV; `run_bike_sharing_analysis.py`; `results_revision/bike_sharing_10refits_midpoint.json` |
| 1a | (found during replication) Split-threshold tie artefact | XGBoost's histogram method puts thresholds on observed values; on discretised inputs a ±0.001 nudge changed 100% of Bike test predictions (1.5% with midpoint thresholds) and inflated SENSmax 91×. Bike runs use `tree_method="exact"` (midpoint thresholds). On California the effect on the results was small (SENSmax 0.209 → 0.202). | Sec. III-D, V-E; `scripts_revision/split_threshold_tie_diagnostic.py` |
| 2 | Balance the tuning budget (75 vs 15 fits) | EBM re-tuned with 15 configs × 5 folds = 75 fits over an expanded space; best config re-ran all ten refits; one-at-a-time capacity ablation; Bike one-split check. **Result: the robustness contrast reverses** (equal-budget EBM is more sensitive and less rank-stable than XGBoost in 10/10 refits; the accuracy gap more than halves). Reported as such; main claim reframed as capacity-dependent. | Sec. III-D, V-E, Table III (lower block); `run_ca_revision_controls.py`, `run_ebm_capacity_ablation.py` |
| 3a | Fairness metrics | Spatial-proxy disparity audit (no protected attribute exists): favourable-rate ratios (four-fifths rule) north/south and west/east vs observed, MAE ratios, signed-residual gaps, location share of \|SHAP\|, location-blind ablation, ten refits. | Sec. III-D, V-F, guideline 4; `results_revision/ca_spatial_proxy_disparity_audit.json` |
| 3b | Human evaluation (10–15 analysts) | **Not run** (requires ethics approval and participants; results cannot be simulated). Protocol stated as future work in Limitations. | Sec. VII |
| — | Limitations and Conclusion | Rewritten to reflect all additions. | Sec. VII, VIII |
| — | References | Added Fanaee-T & Gama (2014), UCI Bike Sharing dataset (doi:10.24432/C5W894), Feldman et al. (KDD 2015). 29 references, all cited. | `references.bib` |
| — | Repository link | `\repolink` macro: anonymised mirror in blind mode, GitHub URL in camera-ready mode. The paper points readers to the repository for code, settings, and per-refit results. | Sec. IV |

## 2. Proofreading and consistency corrections

First pass:

- Table III: `×10{3}` rendering bug fixed to `×10^{-3}`.
- "Explainable Boosting Machines (EBM)" → singular "Explainable Boosting Machine (EBM)" throughout.
- "Partial Dependence Plots (PDP)" capitalised only at acronym definitions; lowercase in generic use and keywords.
- Hyphens used as minus signs replaced with true minus signs; scientific notation standardised (e.g. `7.6e-15` → 7.6 × 10⁻¹⁵).
- Hard-coded "Eq. 1–4", "Table II", "Fig. 3", "Section III/VI" replaced with `\label`/`\eqref`/`\ref`.
- Section titles: "Results And Discussion" → "Results and Discussion"; same for "for"/"and" in other headings.
- Table I column widths adjusted (overfull box removed).

Second pass (30 November 2026):

- The whole text was rewritten in plainer, more natural prose: shorter sentences, no em dashes, the contributions in one sentence, four guidelines. The abstract is now 191 words.
- Every number in the text and tables was checked again against `results.json` and `results_revision/`. Corrected:
  - Bike Sharing EBM temperature ϒ: 0.132 → 0.131.
  - Capacity ablation, SENSmax with the interaction count reverted: 0.209 → 0.208.
  - "restored ρ to 0.950" → "raised ρ from 0.936 to 0.950" (the original EBM had 0.960 on s = 42, so "restored" overstated it).
  - Runtimes: permutation SHAP with 129 evaluations is a median of three runs, not five; the text now says so.
  - California ties: the text named HouseAge only; Latitude and Longitude (recorded to 0.01°) also carry ties, so all three are named.
  - RMSE gap written as "about US$4,700" instead of "roughly US$4,696".
- Table I: "[Study-specific]" → "[New]", matching "reused, adapted, or new" in the contributions.
- Related Work no longer repeats the PDP, ICE and SHAP definitions already given in the Introduction.
- Australian spelling throughout ("artefact", "normalised", "summarised", "favourable").
- Smaller clarity fixes: the three feature-flipping orders, which formula the 7.6 × 10⁻¹⁵ agreement refers to, "training median house value" as the favourable-outcome threshold, value order (XGBoost, EBM) stated where the PDP coefficients are compared.

## 3. Layout and page budget

- Fig. 1 (pipeline diagram, redrawn for both datasets and the three controls) and Table V (stakeholders and their priority dimensions) are back in the paper. Text was cut instead, mainly duplicated definitions and restatements of table values, so the blind version stays at 6 pages.
- Kept from the first pass: the SRG and sparsity rows are not in Table II (the ten-refit values are in Table III), and the full hyperparameter grids are in the repository.

## 4. Word version

- `Accuracy_Is_Not_Explanation_Quality_revised_blind.docx`: IEEE conference layout (US Letter, two columns, Times New Roman 10 pt, IEEE template margins), native Word equations, full-width Table II, the same figures, tables and 29 references as the PDF. Document properties are anonymous; the text contains no names, affiliations or e-mail addresses.
- It is generated from `main.tex` by the scripts in `manuscript_word/`, so the Word and LaTeX versions cannot drift apart. Rendered check: 6 pages. Word may break lines slightly differently; see `manuscript_word/README.md` if a table leaves a gap after edits.

## 5. Repository

- Removed the two files that identified the authors (the old combined PDF and the Overleaf zip) in commit `b540419`. They remain in the git history of the public repository; the anonymous mirror serves only the current files.
- Anonymous mirror for reviewers: https://anonymous.4open.science/r/citisais-2027-xai-evaluation/ (owner name, repository URL and the listed author and institution terms are masked). Refresh it after each push.

## 6. Items needing an author decision

1. **Revised headline.** The equal-budget control reverses EBM's robustness advantage. The paper states that the advantage belongs to EBM's lower-capacity configuration. Please confirm this framing.
2. **Camera-ready authors.** Add the five co-authors in the marked block in `main.tex` (`\blindfalse`), then rebuild the PDF and the Word file. Seven pages are acceptable.
3. **Affiliation.** Confirm the affiliation and e-mail pairing in the camera-ready author block of `main.tex`.
4. Bike Sharing reuses the California hyperparameters (as requested); its accuracy gap may partly reflect that choice. This is stated as a limitation.
5. **Repository visibility during review (optional).** The public GitHub repository carries the paper title and the owner's name, so a reviewer searching for the title could find it. If CITISAIS is strict about this, consider making it private until acceptance and check that the anonymous link still opens.
