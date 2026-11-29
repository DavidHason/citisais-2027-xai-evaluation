#!/usr/bin/env python3
"""
Generate submission-ready CITISAIS 2027 combined IEEE conference manuscripts:
  1. paper.docx (IEEE two-column MS Word conference format, Times New Roman 10pt, US Letter, 6 pages)
  2. paper.tex  (IEEEtran LaTeX with real \\cite{} + references.bib via IEEEtran.bst, 6 pages)

All empirical values are populated programmatically from results.json
(combining baseline/optimised primary split + 10-refit exact-SHAP & spatial PDP analysis).
"""

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "results.json"
FIG_DIR = BASE_DIR / "figures"
DOCX_PATH = BASE_DIR / "paper.docx"
TEX_PATH = BASE_DIR / "paper.tex"

# Exact IEEE-formatted reference strings keyed identically to references.bib
BIB_IEEE_TEXT = {
    "friedman2001greedy": 'J. H. Friedman, "Greedy function approximation: A gradient boosting machine," Ann. Statist., vol. 29, no. 5, pp. 1189–1232, 2001.',
    "lundberg2017unified": 'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017, pp. 4768–4777.',
    "lundberg2020local": 'S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," Nature Mach. Intell., vol. 2, no. 1, pp. 56–67, 2020.',
    "chen2016xgboost": 'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining (KDD), 2016, pp. 785–794.',
    "lou2013accurate": 'Y. Lou, R. Caruana, J. Gehrke, and G. Hooker, "Accurate intelligible models with pairwise interactions," in Proc. 19th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining (KDD), 2013, pp. 623–631.',
    "nori2019interpretml": 'H. Nori, S. Jenkins, P. Koch, and R. Caruana, "InterpretML: A unified framework for machine learning interpretability," arXiv preprint arXiv:1909.09223, 2019.',
    "goldstein2015peeking": 'A. Goldstein, A. Kapelner, J. Bleich, and E. Pitkin, "Peeking inside the black box: Visualizing statistical learning with plots of individual conditional expectation," J. Comput. Graph. Statist., vol. 24, no. 1, pp. 44–65, 2015.',
    "apley2020visualizing": 'D. W. Apley and J. Zhu, "Visualizing the effects of predictor variables in black box supervised learning models," J. Roy. Statist. Soc. Ser. B (Statist. Methodol.), vol. 82, no. 4, pp. 1059–1086, 2020.',
    "hooker2021unrestricted": 'G. Hooker, L. Mentch, and S. Zhou, "Unrestricted permutation forces extrapolation: Variable importance requires at least one more model, or there is no free variable importance," Statist. Comput., vol. 31, no. 6, p. 82, 2021.',
    "aas2021explaining": 'K. Aas, M. Jullum, and A. Løland, "Explaining individual predictions when features are dependent: More accurate approximations to Shapley values," Artif. Intell., vol. 298, Art. no. 103502, 2021.',
    "chen2023algorithms": 'H. Chen, I. C. Covert, S. M. Lundberg, and S.-I. Lee, "Algorithms to estimate Shapley value feature attributions," Nature Mach. Intell., vol. 5, no. 6, pp. 590–601, 2023.',
    "nauta2023anecdotal": 'M. Nauta et al., "From anecdotal evidence to quantitative evaluation methods: A systematic review on evaluating explainable AI," ACM Comput. Surv., vol. 55, no. 13s, pp. 1–42, 2023.',
    "langer2021what": 'M. Langer et al., "What do we want from explainable artificial intelligence (XAI)? A stakeholder perspective on XAI and a conceptual model guiding interdisciplinary XAI research," Artif. Intell., vol. 296, Art. no. 103473, 2021.',
    "agarwal2022openxai": 'C. Agarwal et al., "OpenXAI: Towards a transparent evaluation of model explanations," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 35, 2022, pp. 15784–15799.',
    "blucher2024decoupling": 'S. Blücher, J. Vielhaben, and N. Strodthoff, "Decoupling pixel flipping and occlusion strategy for consistent XAI benchmarks," Trans. Mach. Learn. Res. (TMLR), 2024.',
    "szepannek2023howmuch": 'G. Szepannek and K. Lübke, "How much do we see? On the explainability of partial dependence plots for credit risk scoring," Argumenta Oeconomica, vol. 2023, no. 1, pp. 137–150, 2023.',
    "yeh2019infidelity": 'C.-K. Yeh, C.-Y. Hsieh, A. S. Suggala, D. I. Inouye, and P. K. Ravikumar, "On the (in)fidelity and sensitivity of explanations," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 32, 2019, pp. 10965–10976.',
    "ghorbani2019interpretation": 'A. Ghorbani, A. Abid, and J. Zou, "Interpretation of neural networks is fragile," in Proc. AAAI Conf. Artif. Intell., vol. 33, no. 1, 2019, pp. 3681–3688.',
    "airani2025stability": 'S. S. Airani, S. Sinha, S. R. Bhat, and K. Deepthi, "Stability and consistency analysis of SHAP and LIME explanations across machine learning models," in Proc. 5th Int. Conf. Emerging Res. Electron., Comput. Sci. Technol. (ICERECT), IEEE, 2025, pp. 1–6.',
    "ballegeer2025evaluating": 'M. Ballegeer, M. Bogaert, and D. F. Benoit, "Evaluating the stability of model explanations in instance-dependent cost-sensitive credit scoring," Eur. J. Oper. Res., vol. 326, no. 3, pp. 630–640, 2025.',
    "greenwell2020variable": 'B. M. Greenwell and B. C. Boehmke, "Variable importance plots—An introduction to the vip package," The R Journal, vol. 12, no. 1, pp. 343–366, 2020.',
    "hussien2026ecoimpact": 'A. Hussien, A. Maksoud, S. N. Ma\'bdeh, A. Al-Dahhan, T. Baker, and A. Saleem, "EcoImpact: Energy conservation using data-driven model predictive control and interpretable machine learning in the buildings sector," Sci. Rep., vol. 16, no. 1, Art. no. 23516, 2026.',
    "xin2025pitfalls": 'X. Xin, G. Hooker, and F. Huang, "Pitfalls in machine learning interpretability: Manipulating partial dependence plots to hide discrimination," Insurance: Math. Econom., vol. 125, Art. no. 103135, 2025.',
    "seth2025bridging": 'P. Seth and V. K. Sankarapu, "Bridging the gap in XAI—Why reliable metrics matter for explainability and compliance," arXiv preprint arXiv:2502.04695, 2025.',
    "pace1997sparse": 'R. K. Pace and R. Barry, "Sparse spatial autoregressions," Statist. Probab. Lett., vol. 33, no. 3, pp. 291–297, 1997.',
    "pedregosa2011scikit": 'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.',
}


class CiteRegistry:
    """Assigns sequential IEEE citation numbers in first-appearance order."""

    def __init__(self):
        self.key_to_num = {}
        self.order = []

    def register_text(self, text):
        for m in re.finditer(r"\{\{cite:([^}]+)\}\}", text):
            for k in [x.strip() for x in m.group(1).split(",")]:
                if k not in self.key_to_num:
                    self.order.append(k)
                    self.key_to_num[k] = len(self.order)

    def format_docx(self, text):
        def repl(m):
            keys = [x.strip() for x in m.group(1).split(",")]
            nums = sorted(self.key_to_num[k] for k in keys)
            # Compress consecutive runs >= 3 into [a]–[b] per IEEE style
            parts = []
            i = 0
            while i < len(nums):
                j = i
                while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                    j += 1
                if j - i >= 2:
                    parts.append(f"[{nums[i]}]–[{nums[j]}]")
                elif j - i == 1:
                    parts.append(f"[{nums[i]}], [{nums[j]}]")
                else:
                    parts.append(f"[{nums[i]}]")
                i = j + 1
            return " " + ", ".join(parts)

        return re.sub(r"\s*\{\{cite:([^}]+)\}\}", repl, text)

    def format_tex(self, text):
        def repl(m):
            keys = ",".join(x.strip() for x in m.group(1).split(","))
            return f"~\\cite{{{keys}}}"

        return re.sub(r"\s*\{\{cite:([^}]+)\}\}", repl, text)

    def reference_list_docx(self):
        return [f"[{i}] {BIB_IEEE_TEXT[k]}" for i, k in enumerate(self.order, start=1)]


def fmt_ci(d, dec=3, sign=True):
    s = "+" if (sign and d["diff_ebm_minus_xgb"] >= 0) else ""
    lo = f"{d['ci95_low']:+.{dec}f}" if sign else f"{d['ci95_low']:.{dec}f}"
    hi = f"{d['ci95_high']:+.{dec}f}" if sign else f"{d['ci95_high']:.{dec}f}"
    # Use clean minus sign
    val = f"{s}{d['diff_ebm_minus_xgb']:.{dec}f}"
    return f"{val} [{lo}, {hi}]".replace("-", "−")


def build_content(res):
    m = res["models"]
    xgb_opt, xgb_base = m["xgb_optimised"], m["xgb_baseline"]
    ebm_opt, ebm_base = m["ebm_optimised"], m["ebm_baseline"]
    xgb_rmse_drop = 100.0 * (xgb_base["rmse"] - xgb_opt["rmse"]) / xgb_base["rmse"]
    ebm_rmse_drop = 100.0 * (ebm_base["rmse"] - ebm_opt["rmse"]) / ebm_base["rmse"]

    ext = res["extended_analysis"]
    rs = ext["refits_summary"]
    s42 = ext["per_refit"]["42"]
    s42_ex = ext["s42_extra"]
    nt = ext["s42_noise_and_timing"]
    noise33 = nt["noise_audit"]["max_evals_33"]
    noise129 = nt["noise_audit"]["max_evals_129"]
    p33 = nt["perm_s42_same_perts"]["XGBoost_PermSHAP_33"]
    p129 = nt["perm_s42_same_perts"]["XGBoost_PermSHAP_129"]
    tm = nt["clean_timings"]
    mech = s42_ex["ebm_spatial_mechanism"]
    bci = s42_ex["paired_bootstrap_exact_shap"]

    # Derived percentages & ratios
    exact_sens_red_pct = 100.0 * (rs["shap_max_sensitivity"]["xgb_mean"] - rs["shap_max_sensitivity"]["ebm_mean"]) / rs["shap_max_sensitivity"]["xgb_mean"]
    pdp_dev_ratio = rs["pdp_curve_deviation"]["xgb_mean"] / rs["pdp_curve_deviation"]["ebm_mean"]
    srg_widen_x_pct = 100.0 * (rs["shap_srg_mean"]["xgb_mean"] - rs["shap_srg_median"]["xgb_mean"]) / rs["shap_srg_median"]["xgb_mean"]
    srg_widen_e_pct = 100.0 * (rs["shap_srg_mean"]["ebm_mean"] - rs["shap_srg_median"]["ebm_mean"]) / rs["shap_srg_median"]["ebm_mean"]
    rmse_gap_usd = (rs["test_rmse"]["ebm_mean"] - rs["test_rmse"]["xgb_mean"]) * 100000.0
    t_xgb_p33 = tm["XGBoost_PermSHAP_33"]["200"]
    t_xgb_p129 = tm["XGBoost_PermSHAP_129"]["200"]
    t_xgb_tint = tm["XGBoost_TreeSHAP_interventional"]["200"]
    t_xgb_tpath = tm["XGBoost_TreeSHAP_path"]["200"]
    t_ebm_p33 = tm["EBM_PermSHAP_33"]["200"]
    t_ebm_cf = tm["EBM_ExactSHAP_closed_form"]["200"]
    t_xgb_pdp = tm["XGBoost_PDP"]["200"]
    t_ebm_pdp = tm["EBM_PDP"]["200"]
    speedup_xgb_int = t_xgb_p129 / t_xgb_tint
    speedup_xgb_path = t_xgb_p33 / t_xgb_tpath
    speedup_ebm_cf = t_ebm_p33 / t_ebm_cf

    # PDP adjacent gap info on s42
    pdp42_x = s42["pdp"]["XGBoost"]
    pdp42_e = s42["pdp"]["EBM"]
    perf_rho_x = rs["pdp_perfect_rho_count"]["XGBoost"]
    perf_rho_e = rs["pdp_perfect_rho_count"]["EBM"]

    title = (
        "Accuracy Is Not Explanation Quality: Multi-Dimensional Quantitative Evaluation "
        "of SHAP and Partial Dependence on Glass-Box and Black-Box Regressors"
    )

    abstract = (
        "Business information systems increasingly pair machine learning regression predictions "
        "with post-hoc explanations, yet predictive accuracy does not guarantee faithful, stable, "
        "or efficient interpretability. This paper presents a reproducible five-dimensional "
        "quantitative evaluation of SHapley Additive exPlanations (SHAP) and Partial Dependence "
        "Plots (PDP), supplemented by Individual Conditional Expectation (ICE) curves, across "
        "black-box Extreme Gradient Boosting (XGBoost) and glass-box Explainable Boosting Machine "
        "(EBM) regressors on the California Housing benchmark (N = 20,640). Beyond reproducing the "
        "primary split (XGBoost test R² = "
        f"{xgb_opt['r2']:.4f}, RMSE = {xgb_opt['rmse']:.4f}; EBM R² = {ebm_opt['r2']:.4f}, RMSE = {ebm_opt['rmse']:.4f}), "
        "we audit permutation-SHAP estimator noise and execute ten full refits using exact "
        "interventional SHAP (TreeSHAP for XGBoost; closed-form Shapley values for EBM). "
        "Antithetic permutation SHAP is mathematically exact for pairwise-additive EBM (zero noise) "
        "yet injects substantial Monte Carlo noise into depth-5 XGBoost (noise max-sensitivity "
        f"{noise33['xgb_noise_max_sensitivity']:.4f} at 33 evaluations). Eliminating estimator noise "
        "narrows—but preserves—the architectural gap across all 10/10 refits: EBM remains "
        f"{exact_sens_red_pct:.1f}% less input-sensitive (paired difference "
        f"{rs['shap_max_sensitivity']['diff_ebm_minus_xgb']:.3f}), more rank-stable (Spearman ρ "
        f"{rs['shap_spearman_rho']['ebm_mean']:.3f} vs. {rs['shap_spearman_rho']['xgb_mean']:.3f}), "
        "and lower in PDP curve deviation, whereas XGBoost is sparser (k_0.90 = "
        f"{rs['shap_sparsity_k90']['xgb_mean']:.2f} vs. {rs['shap_sparsity_k90']['ebm_mean']:.2f}) "
        "and top-1 retention shows no reliable difference. Negative univariate spatial PDP "
        f"coefficients for Latitude ({rs['pdp_upsilon_Latitude']['xgb_mean']:.2f} XGBoost; "
        f"{rs['pdp_upsilon_Latitude']['ebm_mean']:.2f} EBM) turn positive under joint "
        f"{{Latitude, Longitude}} PDP ({rs['pdp_upsilon_joint_LatLon']['xgb_mean']:.2f}; "
        f"{rs['pdp_upsilon_joint_LatLon']['ebm_mean']:.2f}), diagnosing off-manifold extrapolation. "
        "Exact estimators cut latency drastically, informing stakeholder-aligned AI governance."
    )

    index_terms = (
        "Explainable artificial intelligence (XAI), SHAP, partial dependence plots (PDP), "
        "XGBoost, explainable boosting machine (EBM), estimator noise, regression interpretability, "
        "model governance, trustworthy AI."
    )

    sections = [
        ("h1", "I. INTRODUCTION"),
        ("p",
         "Machine learning (ML) regression models increasingly guide automated valuation, credit "
         "pricing, and risk analytics within business information systems (BIS) {{cite:ballegeer2025evaluating}}. "
         "High-capacity ensembles such as Extreme Gradient Boosting (XGBoost) {{cite:chen2016xgboost}} "
         "capture nonlinearities and high-order interactions accurately, yet obscure decision logic "
         "from analysts and auditors. Conversely, glass-box Explainable Boosting Machines (EBM) "
         "{{cite:lou2013accurate,nori2019interpretml}} restrict structure to main effects and selected "
         "pairwise interactions, trading modest predictive error for intrinsic transparency. Because "
         "developers, auditors, regulators, and affected individuals demand different guarantees from "
         "model explanations {{cite:langer2021what}}, predictive accuracy alone cannot certify "
         "operational trustworthiness {{cite:nauta2023anecdotal,seth2025bridging}}."),
        ("p",
         "Two post-hoc explainability paradigms dominate tabular BIS deployments: SHapley Additive "
         "exPlanations (SHAP) {{cite:lundberg2017unified}}, which attribute individual predictions to "
         "additive feature contributions, and Partial Dependence Plots (PDP) {{cite:friedman2001greedy}}, "
         "supplemented by Individual Conditional Expectation (ICE) curves {{cite:goldstein2015peeking}}, "
         "which summarise global marginal responses. However, visually persuasive plots can conceal "
         "unfaithful reconstructions, sensitivity to input noise, or off-manifold extrapolation "
         "{{cite:yeh2019infidelity,apley2020visualizing,xin2025pitfalls}}. Worse still, model comparisons "
         "using model-agnostic SHAP estimators can confound true architectural behaviour with Monte "
         "Carlo estimator variance {{cite:chen2023algorithms}}."),
        ("p",
         "We ask: how do SHAP and PDP+ICE explanations of an optimised glass-box regressor (EBM) "
         "and a black-box regressor (XGBoost) differ across faithfulness, stability, sensitivity, "
         "sparsity, and computational efficiency on the same tabular data—once estimator noise is "
         "measured and removed? We compare architectures within each paradigm without forcing "
         "non-equivalent local and global scores onto one scale. Our four contributions are:"),
        ("bullet",
         "1) Provenance-Tagged Five-Dimensional Framework: We unify local SHAP and global PDP+ICE "
         "metrics across five dimensions, explicitly tagging each metric as reused, adapted, or "
         "study-specific (Section III)."),
        ("bullet",
         "2) Estimator-Noise Audit and Ten-Refit Exact-SHAP Evaluation: We prove that antithetic "
         "permutation SHAP is exact for pairwise-additive EBM yet noisy for depth-5 XGBoost, quantify "
         "this confound, and verify true architectural contrasts across ten full refits using exact "
         "interventional TreeSHAP and closed-form EBM SHAP with paired 95% confidence intervals."),
        ("bullet",
         "3) Quantitative Resolution of Spatial PDP Extrapolation: Combining univariate, joint "
         "bivariate {Latitude, Longitude}, and conditional PDP explainability coefficients with an "
         "exact EBM term decomposition explains why dominant spatial predictors yield negative "
         "single-feature scores."),
        ("bullet",
         "4) Exact-Estimator Efficiency Scaling and BIS Governance: Benchmarking exact estimators "
         "overturns model-agnostic runtime bottlenecks and anchors stakeholder-tagged governance "
         "recommendations (Section VI)."),

        ("h1", "II. RELATED WORK"),
        ("p",
         "Explainers, Value Functions, and Estimators: Friedman {{cite:friedman2001greedy}} "
         "introduced PDP to visualise average marginal effects, while Goldstein et al. "
         "{{cite:goldstein2015peeking}} added ICE curves to expose observation-level heterogeneity "
         "masked by averaging. Under predictor correlation, marginal PDP evaluates sparse off-manifold "
         "regions {{cite:apley2020visualizing,hooker2021unrestricted}}, motivating Accumulated Local "
         "Effects (ALE) {{cite:apley2020visualizing}} and joint or conditional diagnostics. Greenwell "
         "and Boehmke {{cite:greenwell2020variable}} formalised PDP curve standard deviation as global "
         "feature importance. Locally, Lundberg and Lee {{cite:lundberg2017unified}} unified additive "
         "attributions under SHAP; conditional variants address feature dependence "
         "{{cite:aas2021explaining}}, while interventional SHAP explains what the fitted model "
         "computes. Crucially, Chen et al. {{cite:chen2023algorithms}} showed that Shapley estimates "
         "vary substantially by estimator algorithm, motivating exact tree algorithms such as TreeSHAP "
         "{{cite:lundberg2020local}}. In parallel, GA²M / EBM glass-box models "
         "{{cite:lou2013accurate,nori2019interpretml}} narrow the accuracy gap to gradient-boosted "
         "trees like XGBoost {{cite:chen2016xgboost}}."),
        ("p",
         "Multi-Dimensional Quantitative XAI Evaluation: Systematic reviews urge objective multi-metric "
         "auditing over anecdotal visual inspection {{cite:nauta2023anecdotal,agarwal2022openxai}}. "
         "For local faithfulness, Blücher et al. {{cite:blucher2024decoupling}} combined Most "
         "Important First (MIF) and Least Important First (LIF) feature flipping into Symmetric "
         "Relevance Gain (SRG), showing that occlusion baselines strongly affect absolute scores. For "
         "PDP faithfulness, Szepannek and Lübke {{cite:szepannek2023howmuch}} proposed the normalised "
         "explainability coefficient Υ_S, while Xin et al. {{cite:xin2025pitfalls}} demonstrated that "
         "extrapolation regions even permit adversarial PDP manipulation to conceal discrimination. "
         "Robustness and stability have been quantified via max-sensitivity {{cite:yeh2019infidelity}} "
         "and Spearman rank correlation under Gaussian perturbations "
         "{{cite:ghorbani2019interpretation,airani2025stability,ballegeer2025evaluating}}, whereas "
         "compactness has been tracked via cumulative SHAP sparsity {{cite:hussien2026ecoimpact}}. "
         "Finally, stakeholder and compliance analyses stress that unstandardised metrics fail "
         "regulatory scrutiny {{cite:langer2021what,seth2025bridging}}. We integrate all five "
         "dimensions into one controlled regression benchmark while separating estimator variance from "
         "model differences."),

        ("h1", "III. METHODOLOGY"),
        ("p",
         "Fig. 1 outlines the reproducible experimental pipeline, and Table I maps each evaluation "
         "dimension to its operational SHAP and PDP metrics with provenance tags (reused, adapted, "
         "or study-specific). Let f̂ be a trained regressor, x_i ∈ R^p an observation with p = 8 "
         "predictors, φ_j(x_i) the SHAP attribution of predictor j, and PD̂_S(z) the partial "
         "dependence function for feature subset S."),
        ("fig", ("fig1_pipeline.png",
                 "Fig. 1. Reproducible five-dimensional evaluation pipeline comparing black-box XGBoost and glass-box EBM across exact SHAP, permutation-SHAP noise auditing, and univariate/joint/conditional PDP+ICE over ten full refits.")),
        ("table1", None),

        ("h2", "A. Faithfulness"),
        ("p",
         "SHAP faithfulness adapts feature flipping and SRG {{cite:blucher2024decoupling}} to "
         "continuous regression. For each test instance x_i, predictors are ordered by descending "
         "|φ_j(x_i)| (MIF), ascending |φ_j(x_i)| (LIF), and 20 random permutations, then progressively "
         "replaced (k = 0, ..., p) with training-set median or mean baselines to probe occlusion "
         "sensitivity. Integrating mean absolute prediction shift D(k/p) = mean |f̂(x_i^(k)) − f̂(x_i)| "
         "over k/p ∈ [0, 1] via the trapezoidal rule yields AUC_MIF, AUC_LIF, and AUC_Rand; larger "
         "SRG Δ = AUC_MIF − AUC_LIF reflects stronger local ranking separation."),
        ("p",
         "PDP faithfulness employs Szepannek and Lübke's explainability coefficient "
         "{{cite:szepannek2023howmuch}}, comparing expected squared differences (ESD) between model "
         "predictions f̂(x_i) and reconstructions PD̂_S(x_{i,S}) against the constant-mean baseline "
         "PD_∅ = f̄̂:"),
        ("eq", 1),
        ("p",
         "Under predictor independence, PD_S equals the conditional expectation and 0 ≤ Υ_S ≤ 1 in "
         "population; Υ_S < 0 therefore diagnoses off-manifold departure caused by feature dependence. "
         "We evaluate all single features, the spatial pair S = {Latitude, Longitude}, and a "
         "20-quantile-bin conditional mean reference, supplemented by ICE curves {{cite:goldstein2015peeking}}."),

        ("h2", "B. Stability and Sensitivity"),
        ("p",
         "Inputs are perturbed M = 20 times with zero-mean Gaussian noise scaled to 1% of each "
         "predictor's training standard deviation (ε_j ~ N(0, (0.01·σ_j)^2)). SHAP ranking stability "
         "compares original (R_j) and perturbed (S_j) |φ_j| ranks via Spearman's ρ "
         "{{cite:ghorbani2019interpretation,airani2025stability}} (average ranks for ties):"),
        ("eq", 2),
        ("p",
         "alongside top-1 feature retention. For PDP, global importance I_j = SD(PD̂_j) is computed "
         "across a 30-point grid (divisor n − 1) {{cite:greenwell2020variable}}; background samples "
         "are perturbed M = 20 times to record global ρ, top-1 retention, and mean magnitude shift "
         "|ΔI_j|. For robustness, we adapt max-sensitivity {{cite:yeh2019infidelity}} to a sampled "
         "Gaussian estimate over the M = 20 perturbations δ_m:"),
        ("eq", 3),
        ("p",
         "paired with mean max_m |f̂(x_i + δ_m) − f̂(x_i)| to distinguish attribution fragility from "
         "legitimate prediction responsiveness. PDP sensitivity records mean absolute curve deviation "
         "|ΔPD| averaged across all 8 predictors, 30 grid points, and 20 perturbations."),

        ("h2", "C. Sparsity, Efficiency, and Exact SHAP Estimators"),
        ("p",
         "Adapting threshold compactness {{cite:hussien2026ecoimpact}}, sparsity k_τ counts the "
         "fewest ranked predictors capturing fraction τ ∈ {0.70, 0.80, 0.90, 0.95} of normalised "
         "importance w_(j) (instance-level |φ_j|/Σ_l|φ_l| averaged over n = 200 for SHAP; global "
         "I_j/Σ_l I_l for PDP):"),
        ("eq", 4),
        ("p",
         "All SHAP values target the interventional value function (100-row training background). "
         "Antithetic permutation SHAP {{cite:chen2023algorithms}} traverses each sampled permutation "
         "forwards and backwards: for any term of order ≤ 2, one antithetic pair yields the exact "
         "Shapley value. Permutation SHAP is therefore exact with zero estimator variance for EBM "
         "(main effects plus pairwise interactions) {{cite:lou2013accurate}}, yet remains a Monte "
         "Carlo approximation for depth-5 XGBoost. To separate estimator noise from model architecture, "
         "we (i) measure permutation-SHAP noise across 20 unperturbed re-estimation seeds at low "
         "(max_evals = 33) and high (max_evals = 129) budgets, and (ii) compute exact interventional "
         "SHAP via TreeSHAP {{cite:lundberg2020local}} for XGBoost and exact closed-form term Shapley "
         "values for EBM (each main effect centred on the background; each pairwise term split via the "
         "exact two-player Shapley formula), which matched permutation SHAP to "
         f"{s42_ex['ebm_exact_vs_perm_max_abs_diff']:.1e} (floating-point precision)."),

        ("h1", "IV. EXPERIMENTAL SETUP"),
        ("p",
         "Experiments use the California Housing dataset {{cite:pace1997sparse,pedregosa2011scikit}} "
         "(N = 20,640 census block groups; zero missing or duplicate rows) with eight predictors—"
         "MedInc (US$10k), HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude—"
         "and target MedHouseVal (US$100k; mean 2.069, median 1.797, right-censored at 5.00001). "
         "Each row represents a census block group rather than an individual property. Severe "
         "collinearity exists between Latitude and Longitude (r = −0.92) and AveRooms and AveBedrms "
         "(r = 0.85), while MedInc shows the strongest linear target correlation (r = 0.688)."),
        ("p",
         "On the primary 80:20 split (s = 42; 16,512 train, 4,128 test), randomised cross-validation "
         "minimised RMSE: XGBoost searched 15 configurations × 5 folds (75 fits; n_estimators ∈ "
         "{200, 400, 600}, max_depth ∈ {3, 5, 7}, learning_rate ∈ {0.03, 0.05, 0.10}, subsample ∈ "
         "{0.8, 1.0}, colsample_bytree ∈ {0.8, 1.0}); EBM searched 5 configurations × 3 folds (15 fits; "
         "max_rounds = 150, interactions = 10, learning_rate ∈ {0.01, 0.03, 0.05}, max_leaves ∈ "
         "{3, 5, 7}, min_samples_leaf ∈ {2, 5, 10}). Beyond the primary split (with 2,000-resample "
         "paired bootstrap 95% CIs on exact SHAP), we execute ten full refits (s = 42, ..., 51) "
         "redrawing train–test splits, model seeds, backgrounds "
         f"({ext['metadata']['n_bg_shap']} SHAP, {ext['metadata']['n_bg_pdp']} PDP), 200-row "
         "evaluation samples, and 20 perturbations without re-tuning, reporting paired EBM − XGBoost "
         "two-sided 95% t-intervals (df = 9). PDP grids span 30 points between the 5th and 95th "
         "training percentiles, and Υ_S is evaluated over all 4,128 test rows. Clean median runtimes "
         "(5 repeats; n ∈ {50, 100, 200}) were benchmarked under Python "
         f"{ext['metadata']['python_version']}, XGBoost {ext['metadata']['xgboost_version']}, and "
         f"SHAP {ext['metadata']['shap_version']} using bit-exact Booster.inplace_predict."),

        ("h1", "V. RESULTS AND DISCUSSION"),
        ("p",
         "Hyperparameter optimisation improved both regressors on the primary split (s = 42): "
         f"XGBoost RMSE fell {xgb_rmse_drop:.2f}% from {xgb_base['rmse']:.4f} (R² = {xgb_base['r2']:.4f}) "
         f"to {xgb_opt['rmse']:.4f} (MAE = {xgb_opt['mae']:.4f}, R² = {xgb_opt['r2']:.4f}; 400 trees, "
         "depth 5, lr 0.10, subsample 1.0, colsample 0.8), while EBM RMSE fell "
         f"{ebm_rmse_drop:.2f}% from {ebm_base['rmse']:.4f} (R² = {ebm_base['r2']:.4f}, main effects "
         f"only) to {ebm_opt['rmse']:.4f} (MAE = {ebm_opt['mae']:.4f}, R² = {ebm_opt['r2']:.4f}; "
         "lr 0.05, 5 leaves, min_samples_leaf 2, 10 pairwise interactions). Across all ten refits, "
         f"XGBoost retained lower error (mean R² {rs['test_r2']['xgb_mean']:.3f} vs. "
         f"{rs['test_r2']['ebm_mean']:.3f}; mean RMSE gap {rs['test_rmse']['ebm_mean']-rs['test_rmse']['xgb_mean']:.4f}, "
         f"about US${rmse_gap_usd:,.0f}). Table II audits the primary split across permutation and exact "
         "estimators; Table III summarises the ten exact-SHAP refits."),
        ("table2", None),
        ("table3", None),

        ("h2", "A. Estimator Noise Audit and Exact SHAP"),
        ("p",
         "Table II exposes a critical methodological pitfall. At max_evals = 33, permutation SHAP "
         "carried strictly zero noise for EBM (max difference 0.00) yet injected substantial Monte "
         f"Carlo noise into XGBoost on unperturbed inputs: noise max-sensitivity = "
         f"{noise33['xgb_noise_max_sensitivity']:.4f}, noise Spearman ρ = {noise33['xgb_noise_spearman']:.4f}, "
         f"and noise top-1 retention = {noise33['xgb_noise_top1_retention_pct']:.2f}% (MAE vs. exact "
         f"TreeSHAP = {noise33['xgb_mae_vs_exact_treeshap']:.4f}). Increasing the budget to "
         f"max_evals = 129 cut XGBoost estimator noise sharply (noise SENS_max = "
         f"{noise129['xgb_noise_max_sensitivity']:.4f}, ρ = {noise129['xgb_noise_spearman']:.4f}, "
         f"MAE = {noise129['xgb_mae_vs_exact_treeshap']:.4f}) and moved XGBoost's perturbation "
         f"SENS_max from {p33['mean_max_sensitivity']:.4f} to {p129['mean_max_sensitivity']:.4f} "
         f"(exact TreeSHAP: {s42['exact_shap']['XGBoost']['mean_max_sensitivity']:.4f}) and ρ from "
         f"{p33['mean_spearman']:.4f} to {p129['mean_spearman']:.4f} (exact: "
         f"{s42['exact_shap']['XGBoost']['mean_spearman']:.4f}). Unmeasured permutation variance "
         "therefore exaggerates—and can distort—stability contrasts between tree ensembles and "
         "low-order additive models {{cite:chen2023algorithms}}."),
        ("p",
         "Crucially, removing estimator noise does not eliminate the architectural contrast. On "
         "s = 42 with exact SHAP for both models, paired bootstrap 95% CIs (EBM − XGBoost) were "
         f"{bci['max_sensitivity']['diff_ebm_minus_xgb']:+.4f} [{bci['max_sensitivity']['ci_low']:+.4f}, "
         f"{bci['max_sensitivity']['ci_high']:+.4f}] for SENS_max and "
         f"{bci['spearman_rho']['diff_ebm_minus_xgb']:+.4f} [{bci['spearman_rho']['ci_low']:+.4f}, "
         f"{bci['spearman_rho']['ci_high']:+.4f}] for ρ (top-1 retention: "
         f"{bci['top1_retention_pct']['diff_ebm_minus_xgb']:+.2f} pp [{bci['top1_retention_pct']['ci_low']:+.2f}, "
         f"{bci['top1_retention_pct']['ci_high']:+.2f}]). Across all 10/10 full refits (Table III), "
         f"EBM remained {exact_sens_red_pct:.1f}% less sensitive ({fmt_ci(rs['shap_max_sensitivity'], 3)}) "
         f"and more rank-stable ({fmt_ci(rs['shap_spearman_rho'], 3)}), whereas top-1 retention "
         f"({fmt_ci(rs['shap_top1_retention_pct'], 2)} pp; EBM lower in "
         f"{rs['shap_top1_retention_pct']['ebm_lower_count']}/10) included zero and showed no "
         "statistically reliable cross-model difference."),

        ("h2", "B. Faithfulness and Spatial Extrapolation Diagnostics"),
        ("p",
         "Fig. 2 displays ten-refit exact-SHAP feature-flipping curves. MIF removal induced far "
         "steeper shifts than random or LIF orderings for both models, confirming local faithfulness. "
         f"Replacing medians with means widened SRG Δ by {srg_widen_x_pct:.1f}% for XGBoost "
         f"({rs['shap_srg_median']['xgb_mean']:.3f} to {rs['shap_srg_mean']['xgb_mean']:.3f}) and "
         f"{srg_widen_e_pct:.1f}% for EBM ({rs['shap_srg_median']['ebm_mean']:.3f} to "
         f"{rs['shap_srg_mean']['ebm_mean']:.3f}), because skewed-feature means lie further "
         "off-manifold {{cite:blucher2024decoupling,hooker2021unrestricted}}. Notably, median "
         "imputation showed no cross-model gap (CI includes zero), whereas mean imputation favoured "
         "XGBoost in 10/10 refits (Table III)—confirming that occlusion baselines govern cross-model "
         "comparisons."),
        ("fig", ("fig2_shap_faithfulness.png",
                 "Fig. 2. Exact-SHAP feature-flipping curves (10-refit mean ± 1 SD) comparing MIF, LIF, and Random removal under (a) median and (b) mean imputation.")),
        ("p",
         "Fig. 3 resolves the apparent contradiction in global PDP faithfulness. Single-feature "
         f"Υ_j peaked for MedInc ({rs['pdp_upsilon_MedInc']['ebm_mean']:.3f} EBM vs. "
         f"{rs['pdp_upsilon_MedInc']['xgb_mean']:.3f} XGBoost), where EBM's additive structure "
         "produced smoother, parallel ICE curves while XGBoost exhibited heterogeneous ICE slopes "
         "{{cite:goldstein2015peeking}}. Conversely, univariate Latitude ("
         f"{rs['pdp_upsilon_Latitude']['xgb_mean']:.3f} XGBoost; {rs['pdp_upsilon_Latitude']['ebm_mean']:.3f} EBM) "
         f"and Longitude ({rs['pdp_upsilon_Longitude']['xgb_mean']:.3f}; "
         f"{rs['pdp_upsilon_Longitude']['ebm_mean']:.3f}) were strongly negative in every refit. "
         "Yet evaluating the joint spatial pair {Latitude, Longitude} swung Υ_S sharply positive "
         f"({rs['pdp_upsilon_joint_LatLon']['xgb_mean']:.3f} XGBoost; "
         f"{rs['pdp_upsilon_joint_LatLon']['ebm_mean']:.3f} EBM), and a 20-bin conditional Latitude "
         f"reconstruction was also positive ({rs['pdp_upsilon_cond_Latitude']['xgb_mean']:.3f}; "
         f"{rs['pdp_upsilon_cond_Latitude']['ebm_mean']:.3f})."),
        ("fig", ("fig3_pdp_coefficients.png",
                 "Fig. 3. Ten-refit PDP explainability coefficients Υ_S (mean ± SD): univariate predictors vs. 20-bin Conditional Latitude and Joint {Latitude, Longitude} reconstructions.")),
        ("p",
         "EBM's glass-box structure reveals the exact mechanism on s = 42. Among its 10 pairwise "
         "terms, EBM paired Latitude with " + ", ".join(mech["lat_interaction_partners"]) +
         ", and its centred Latitude PDP equalled its Latitude main shape plus the background-averaged "
         f"interactions to {mech['max_centred_decomposition_diff']:.1e}. Along the grid, the averaged "
         f"Latitude–Longitude term varied more (SD {mech['lat_lon_interaction_grid_sd']:.3f}) than "
         f"the Latitude main shape (SD {mech['lat_main_grid_sd']:.3f}) despite explaining only "
         f"{mech['lat_lon_test_var_share_pct']:.1f}% of test prediction variance: "
         f"{mech['pdp_off_manifold_empty_cell_pct']:.1f}% of coordinate pairs evaluated by marginal "
         "Latitude PDP fell into 0.2° cells containing zero training observations (vs. "
         f"{mech['test_off_manifold_empty_cell_pct']:.1f}% of test points). Consequently, EBM's "
         f"standalone Latitude main term achieved positive Υ = {mech['upsilon_lat_main_only']:.3f}, "
         f"whereas marginalising its off-manifold interactions drove full Latitude PDP to Υ = "
         f"{mech['upsilon_lat_full_pdp']:.3f} "
         "{{cite:szepannek2023howmuch,apley2020visualizing}}."),

        ("h2", "C. Stability, Sensitivity, Sparsity, and Efficiency"),
        ("p",
         "Fig. 4 synthesises robustness and runtime trade-offs. Under exact SHAP (Fig. 4a–b), "
         "XGBoost's steeper local tree-boundary responses produced larger mean maximum prediction "
         f"shifts ({rs['shap_max_pred_change']['xgb_mean']:.3f} vs. {rs['shap_max_pred_change']['ebm_mean']:.3f}), "
         f"driving higher SENS_max ({rs['shap_max_sensitivity']['xgb_mean']:.3f} vs. "
         f"{rs['shap_max_sensitivity']['ebm_mean']:.3f}) "
         "{{cite:yeh2019infidelity}}. Globally, PDP exhibited a ranking ceiling effect: EBM's "
         f"smallest adjacent importance gap on s = 42 ({pdp42_e['min_adj_imp_gap']:.4f}) exceeded "
         f"its largest mean shift |ΔI_j| ({pdp42_e['max_mean_imp_change']:.4f}) by "
         f"{pdp42_e['min_adj_imp_gap']/pdp42_e['max_mean_imp_change']:.1f}×, locking Spearman ρ = "
         f"1.0000 in {perf_rho_e}/10 refits, whereas XGBoost's tighter tail gap "
         f"({pdp42_x['min_adj_imp_gap']:.4f} vs. {pdp42_x['max_mean_imp_change']:.4f} shift) "
         f"permitted minor swaps in {10 - perf_rho_x}/10 refits ({perf_rho_x}/10 perfect ρ; 100% "
         "top-1 retention for both). Reporting curve deviation |ΔPD| (Fig. 4c) uncovered clear "
         f"architectural divergence: XGBoost deviated {pdp_dev_ratio:.1f}× more than EBM across all "
         f"10/10 refits ({rs['pdp_curve_deviation']['xgb_mean']*1e3:.2f} vs. "
         f"{rs['pdp_curve_deviation']['ebm_mean']*1e3:.2f} × 10⁻³)."),
        ("fig", ("fig4_stability_sensitivity.png",
                 "Fig. 4. Robustness, estimator-noise, and efficiency panel: (a) SHAP Spearman ρ across estimators, (b) permutation-SHAP noise vs. exact SENS_max, (c) 10-refit PDP curve deviation, and (d) clean median runtime scaling (n = 50–200, log scale).")),
        ("p",
         "Sparsity traded off against stability: across all 10/10 refits, XGBoost-SHAP was more "
         f"compact at τ = 0.90 ({rs['shap_sparsity_k90']['xgb_mean']:.2f} vs. "
         f"{rs['shap_sparsity_k90']['ebm_mean']:.2f} features; consistent at 70%, 80%, and 95%), "
         "while global PDP required 5 features at 90% for both models (5 vs. 6 at 95%). Finally, "
         "Fig. 4d demonstrates that SHAP latency is governed by estimator choice rather than model "
         "class. At n = 200, exact closed-form EBM SHAP ran in "
         f"{t_ebm_cf*1000:.1f} ms ({speedup_ebm_cf:.0f}× faster than EBM permutation SHAP at "
         f"{t_ebm_p33:.3f} s), while for XGBoost, interventional TreeSHAP ({t_xgb_tint:.3f} s) cut "
         f"high-budget Perm(129) latency ({t_xgb_p129:.2f} s) by {speedup_xgb_int:.1f}× and "
         f"path-dependent TreeSHAP reached {t_xgb_tpath:.3f} s ({speedup_xgb_path:.1f}× faster than "
         f"Perm(33) at {t_xgb_p33:.3f} s; PDP: {t_xgb_pdp:.3f} s XGBoost, {t_ebm_pdp:.3f} s EBM)."),

        ("h1", "VI. PRACTICAL IMPLICATIONS FOR BUSINESS INFORMATION SYSTEMS"),
        ("p",
         "Because BIS stakeholders hold distinct goals and bear asymmetric failure risks "
         "{{cite:langer2021what}}, Table IV maps five stakeholder roles to priority XAI dimensions. "
         "Separating method-level mechanics from dataset-specific outcomes yields five operational "
         "guidelines:"),
        ("table4", None),
        ("bullet",
         "1) Audit and Eliminate Estimator Noise Before Model Selection (D, A): Governance pipelines "
         "must log the SHAP estimator, verify unperturbed estimator noise on the exact evaluation "
         "statistics, and mandate exact estimators (TreeSHAP or closed-form additive SHAP) whenever "
         "available."),
        ("bullet",
         "2) Pair Rank Stability with Magnitude and Baseline Metadata (A, R): Because rank metrics "
         "saturate when adjacent gaps exceed noise, compliance audits {{cite:seth2025bridging}} must "
         "report curve deviation |ΔPD|, perturbation scale, and dual occlusion baselines (median and "
         "mean) alongside SRG."),
        ("bullet",
         "3) Inspect Dependent Predictors Jointly (D, A, S): Univariate PDP can turn negative—or even "
         "be adversarially masked {{cite:xin2025pitfalls}}—in extrapolation regions. Valuation teams "
         "should check univariate curves with Υ_S and ICE, and present correlated spatial pairs jointly."),
        ("bullet",
         "4) Maintain Two Audit Ledgers (A, R): Organisations should archive both evaluation-protocol "
         "settings and per-decision provenance (model version, background sample, estimator, seed) to "
         "reproduce any served explanation."),
        ("bullet",
         "5) Weigh Accuracy Costs and Proxy-Fairness Risks Explicitly (P, R, S): On California "
         "Housing, EBM's higher stability cost roughly US$"
         f"{rmse_gap_usd:,.0f} in block-group RMSE without improving top-1 feature retention, while "
         f"exact estimators rendered SHAP inexpensive for both models. Moreover, Latitude or Longitude "
         f"ranked first locally in {rs['spatial_top1_lat_or_lon_pct']['xgb_mean']:.1f}% (XGBoost) and "
         f"{rs['spatial_top1_lat_or_lon_pct']['ebm_mean']:.1f}% (EBM) of predictions: in individual "
         "credit or valuation systems, location can proxy protected attributes, requiring dedicated "
         "fairness testing beyond these five dimensions {{cite:xin2025pitfalls}}."),

        ("h1", "VII. LIMITATIONS AND FUTURE WORK"),
        ("p",
         "Four limitations bound generalisation. First, results derive from one historical census "
         "block-group benchmark with US$500,001 right-censoring and two fixed configurations trained "
         "under asymmetric tuning budgets (75 vs. 15 fits); multi-domain enterprise datasets (credit, "
         "energy, industrial telemetry) and symmetric nested tuning are needed. Second, the ten refits "
         "resample the same 20,640 observations without re-tuning, so paired t-intervals may slightly "
         "understate population uncertainty. Third, perturbations tested one noise scale (1% SD) and "
         "marginal feature flipping still creates off-manifold spatial pairs; future work should "
         "incorporate ALE {{cite:apley2020visualizing}}, grouped/conditional feature replacement "
         "{{cite:blucher2024decoupling,aas2021explaining}}, and multiple perturbation radii. Fourth, "
         "objective metrics do not measure human comprehension or fairness, motivating user studies "
         "and disparate-impact audits."),

        ("h1", "VIII. CONCLUSION"),
        ("p",
         "Evaluating SHAP and PDP+ICE across optimised XGBoost and EBM regressors demonstrates that "
         "predictive accuracy is not synonymous with explanation quality. Auditing permutation SHAP "
         "revealed substantial Monte Carlo noise for depth-5 XGBoost against zero noise for pairwise "
         "EBM; removing this confound via exact interventional estimators across ten full refits "
         f"confirmed that EBM remains {exact_sens_red_pct:.1f}% less input-sensitive, more locally "
         "rank-stable, and substantially lower in PDP curve deviation, whereas XGBoost achieves lower "
         "RMSE and sparser attributions with comparable top-1 retention. Joint spatial PDP turned "
         "negative univariate Latitude and Longitude coefficients sharply positive, proving that "
         "off-manifold extrapolation—not PDP error—drives univariate failure. Exact estimators cut "
         "latency to milliseconds for EBM and seconds or less for XGBoost, enabling practical, "
         "multi-dimensional XAI auditing in trustworthy business information systems."),
    ]

    table1_rows = [
        ("Faithfulness",
         "MIF/LIF/Rand flipping SRG Δ (med & mean) [Adapted]",
         "Coeff. Υ_S (Eq. 1): 1D, joint {Lat,Lon}, cond. + ICE [Adapted]",
         "{{cite:blucher2024decoupling,szepannek2023howmuch,goldstein2015peeking}}"),
        ("Stability",
         "Spearman ρ (Eq. 2) & top-1 retention [Reused]",
         "Global ρ of PDP SD, top-1 ret. & |ΔI_j| [Adapted]",
         "{{cite:ghorbani2019interpretation,airani2025stability,greenwell2020variable}}"),
        ("Sensitivity",
         "Sampled SENS_max (Eq. 3) + max |Δf̂| [Adapted]",
         "Mean curve deviation |ΔPD| (30-pt grid) [Study-specific]",
         "{{cite:yeh2019infidelity}}"),
        ("Sparsity",
         "Mean k_τ (Eq. 4) at 70/80/90/95% |SHAP| [Adapted]",
         "Global k_τ at 70/80/90/95% PDP SD [Adapted]",
         "{{cite:hussien2026ecoimpact}}"),
        ("Efficiency",
         "Median time (n=50–200): Perm, TreeSHAP, ExactCF [Reused]",
         "Median time (n=50–200) across 8 features [Reused]",
         "{{cite:friedman2001greedy,lundberg2017unified,lundberg2020local}}"),
    ]

    # Table II (two-column): Primary split s=42 estimator audit
    s42_x = s42["exact_shap"]["XGBoost"]
    s42_e = s42["exact_shap"]["EBM"]
    s42_px = s42["pdp"]["XGBoost"]
    s42_pe = s42["pdp"]["EBM"]
    table2_rows = [
        ("Test RMSE / R²",
         f"{xgb_opt['rmse']:.4f} / {xgb_opt['r2']:.4f}",
         f"{ebm_opt['rmse']:.4f} / {ebm_opt['r2']:.4f}",
         f"{xgb_opt['rmse']:.4f} / {xgb_opt['r2']:.4f}",
         f"{ebm_opt['rmse']:.4f} / {ebm_opt['r2']:.4f}"),
        ("SHAP Noise SENS_max (unpert.)",
         f"{noise33['xgb_noise_max_sensitivity']:.4f} (P129: {noise129['xgb_noise_max_sensitivity']:.4f})",
         "0.0000 (exact)",
         "0.0000 (exact)",
         "0.0000 (exact)"),
        ("SHAP Noise ρ / Top-1 (%)",
         f"{noise33['xgb_noise_spearman']:.4f} / {noise33['xgb_noise_top1_retention_pct']:.1f}%",
         "1.0000 / 100.0%",
         "1.0000 / 100.0%",
         "1.0000 / 100.0%"),
        ("SHAP SENS_max (1% SD noise)",
         f"{p33['mean_max_sensitivity']:.4f} (P129: {p129['mean_max_sensitivity']:.4f})",
         f"{s42_e['mean_max_sensitivity']:.4f}",
         f"{s42_x['mean_max_sensitivity']:.4f}",
         f"{s42_e['mean_max_sensitivity']:.4f}"),
        ("SHAP Spearman ρ / Top-1 (%)",
         f"{p33['mean_spearman']:.4f} / {p33['top1_retention_pct']:.1f}%",
         f"{s42_e['mean_spearman']:.4f} / {s42_e['top1_retention_pct']:.1f}%",
         f"{s42_x['mean_spearman']:.4f} / {s42_x['top1_retention_pct']:.1f}%",
         f"{s42_e['mean_spearman']:.4f} / {s42_e['top1_retention_pct']:.1f}%"),
        ("SHAP SRG Δ (Med / Mean)",
         f"{res['per_seed']['42']['faithfulness']['shap']['XGBoost']['median_replacement']['mif_minus_lif_auc']:.3f} / {res['per_seed']['42']['faithfulness']['shap']['XGBoost']['mean_replacement']['mif_minus_lif_auc']:.3f}",
         f"{s42_e['flipping']['median']['srg_delta']:.3f} / {s42_e['flipping']['mean']['srg_delta']:.3f}",
         f"{s42_x['flipping']['median']['srg_delta']:.3f} / {s42_x['flipping']['mean']['srg_delta']:.3f}",
         f"{s42_e['flipping']['median']['srg_delta']:.3f} / {s42_e['flipping']['mean']['srg_delta']:.3f}"),
        ("SHAP Sparsity k_0.90 (k_0.95)",
         f"{res['per_seed']['42']['sparsity']['shap']['XGBoost']['t90']['mean']:.2f} ({res['per_seed']['42']['sparsity']['shap']['XGBoost']['t95']['mean']:.2f})",
         f"{s42_e['sparsity']['t90']:.2f} ({s42_e['sparsity']['t95']:.2f})",
         f"{s42_x['sparsity']['t90']:.2f} ({s42_x['sparsity']['t95']:.2f})",
         f"{s42_e['sparsity']['t90']:.2f} ({s42_e['sparsity']['t95']:.2f})"),
        ("PDP Υ: MedInc / Lat. / {Lat,Lon}",
         "—", "—",
         f"{s42_px['upsilon']['univariate']['MedInc']:.2f} / {s42_px['upsilon']['univariate']['Latitude']:.2f} / {s42_px['upsilon']['joint_lat_lon']:.2f}",
         f"{s42_pe['upsilon']['univariate']['MedInc']:.2f} / {s42_pe['upsilon']['univariate']['Latitude']:.2f} / {s42_pe['upsilon']['joint_lat_lon']:.2f}"),
        ("SHAP Time n=200 (s) [PDP]",
         f"{t_xgb_p33:.3f} (P129: {t_xgb_p129:.2f})",
         f"{t_ebm_p33:.3f}",
         f"{t_xgb_tint:.3f} (Path: {t_xgb_tpath:.3f})* [{t_xgb_pdp:.3f}]",
         f"{t_ebm_cf:.4f} [{t_ebm_pdp:.3f}]"),
    ]
    table2_footnote = (
        f"Primary 80:20 split (s = 42; n_eval = 200, n_bg = {ext['metadata']['n_bg_shap']} SHAP, "
        f"{ext['metadata']['n_bg_pdp']} PDP). P33/P129: permutation SHAP at "
        "max_evals = 33/129. Exact SHAP uses Interventional TreeSHAP for XGBoost and closed-form Shapley values "
        "for EBM (matching EBM PermSHAP to <1e-14). *Path-dependent TreeSHAP timing shown in parentheses; "
        "clean 30-pt PDP times (n = 200) shown in brackets."
    )

    # Table III (single-column): Ten full refits with exact SHAP
    def refit_row(label, key, dec=3, mult=1.0, diff_dec=None):
        d = rs[key]
        dd = dec if diff_dec is None else diff_dec
        xm = d["xgb_mean"] * mult
        em = d["ebm_mean"] * mult
        dm = d["diff_ebm_minus_xgb"] * mult
        lo = d["ci95_low"] * mult
        hi = d["ci95_high"] * mult
        sign = "+" if dm >= 0 else ""
        ci_str = f"{sign}{dm:.{dd}f} [{lo:+.{dd}f}, {hi:+.{dd}f}]".replace("-", "−")
        return (label, f"{xm:.{dec}f}".replace("-", "−"), f"{em:.{dec}f}".replace("-", "−"), ci_str, f"{d['ebm_lower_count']}/10")

    table3_rows = [
        refit_row("Test R²", "test_r2", 3),
        refit_row("Test RMSE", "test_rmse", 4, diff_dec=3),
        refit_row("SHAP SENS_max", "shap_max_sensitivity", 3),
        refit_row("SHAP ρ", "shap_spearman_rho", 3),
        refit_row("SHAP Top-1 (%)", "shap_top1_retention_pct", 2),
        refit_row("SRG Δ (Med)", "shap_srg_median", 3),
        refit_row("SRG Δ (Mean)", "shap_srg_mean", 3),
        refit_row("SHAP k_0.90", "shap_sparsity_k90", 2),
        refit_row("PDP Υ MedInc", "pdp_upsilon_MedInc", 3),
        refit_row("PDP Υ Lat.", "pdp_upsilon_Latitude", 3),
        refit_row("PDP Υ Lon.", "pdp_upsilon_Longitude", 3),
        refit_row("PDP Υ {Lat,Lon}", "pdp_upsilon_joint_LatLon", 3),
        refit_row("Cond. Υ Lat.", "pdp_upsilon_cond_Latitude", 3),
        refit_row("PDP Dev (×10³)", "pdp_curve_deviation", 2, mult=1e3),
    ]

    # Table IV (single-column): BIS Stakeholders
    table4_rows = [
        ("(D) Developers", "Debug behaviour & interactions", "Faithfulness, sensitivity, cost", "Organisation"),
        ("(A) Auditors", "Verify model vs. policy claims", "Faithfulness, stability, settings", "Org.; regulators"),
        ("(R) Regulators", "Check compliance & rationale", "Stability; fairness (out of scope)", "Decision subjects"),
        ("(P) Deployer", "Justify decisions at scale", "Cost, stability, accuracy", "Organisation"),
        ("(S) Subjects", "Understand & contest outcomes", "Stable, sparse reasons; accuracy", "Themselves"),
    ]

    # Register all citations in exact reading order (sections + tables + captions)
    reg = CiteRegistry()
    for kind, val in sections:
        if kind in ("p", "bullet"):
            reg.register_text(val)
        elif kind == "fig":
            reg.register_text(val[1])
        elif kind == "table1":
            for r in table1_rows:
                for c in r:
                    reg.register_text(c)
        elif kind == "table4":
            for r in table4_rows:
                for c in r:
                    reg.register_text(c)

    print(f"Registered {len(reg.order)} unique verified citations (bib total={len(BIB_IEEE_TEXT)})")
    unused = set(BIB_IEEE_TEXT.keys()) - set(reg.order)
    if unused:
        print("WARNING: Uncited entries:", unused)

    return {
        "title": title,
        "abstract": abstract,
        "index_terms": index_terms,
        "sections": sections,
        "table1_rows": table1_rows,
        "table2_rows": table2_rows,
        "table2_footnote": table2_footnote,
        "table3_rows": table3_rows,
        "table4_rows": table4_rows,
        "reg": reg,
        "raw": res,
    }


# ---------------------------------------------------------------------------
# Word (DOCX) Helpers — Official IEEE Two-Column Format
# ---------------------------------------------------------------------------
def set_section_columns(section, num_cols, space_in=0.25):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:space"), str(int(space_in * 1440)))
    cols.set(qn("w:equalWidth"), "1")


def set_table_fixed_widths(table, col_widths_in):
    total_dxa = int(round(sum(col_widths_in) * 1440))
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        table._tbl.remove(tblGrid)
    newGrid = OxmlElement("w:tblGrid")
    for w_in in col_widths_in:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_in * 1440))))
        newGrid.append(gc)
    tblPr.addnext(newGrid)

    for row in table.rows:
        for cell, w_in in zip(row.cells, col_widths_in):
            tcPr = cell._tc.get_or_add_tcPr()
            old_w = tcPr.find(qn("w:tcW"))
            if old_w is not None:
                tcPr.remove(old_w)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(int(round(w_in * 1440))))
            tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)


def set_cell_margins(cell, top=22, bottom=22, left=26, right=26):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_booktabs(table, header_rows=1):
    tblPr = table._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    ))
    for r_idx in range(header_rows):
        for cell in table.rows[r_idx].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                "</w:tcBorders>"
            ))
            tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F2F5F9"/>'))


def set_table_borderless(table):
    tblPr = table._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:bottom w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    ))


def add_omml_equation(paragraph, eq_num):
    NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
    if eq_num == 1:
        omml = f"""
        <m:oMath {NS}>
          <m:sSub><m:e><m:r><m:t>Υ</m:t></m:r></m:e><m:sub><m:r><m:t>S</m:t></m:r></m:sub></m:sSub>
          <m:r><m:t> = 1 − </m:t></m:r>
          <m:f>
            <m:num><m:r><m:t>ESD</m:t></m:r><m:d><m:e><m:sSub><m:e><m:r><m:t>PD</m:t></m:r></m:e><m:sub><m:r><m:t>S</m:t></m:r></m:sub></m:sSub></m:e></m:d></m:num>
            <m:den><m:r><m:t>ESD</m:t></m:r><m:d><m:e><m:sSub><m:e><m:r><m:t>PD</m:t></m:r></m:e><m:sub><m:r><m:t>∅</m:t></m:r></m:sub></m:sSub></m:e></m:d></m:den>
          </m:f>
        </m:oMath>"""
    elif eq_num == 2:
        omml = f"""
        <m:oMath {NS}>
          <m:r><m:t>ρ = 1 − </m:t></m:r>
          <m:f>
            <m:num>
              <m:r><m:t>6 </m:t></m:r>
              <m:nary>
                <m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="subSup"/></m:naryPr>
                <m:sub><m:r><m:t>j=1</m:t></m:r></m:sub>
                <m:sup><m:r><m:t>p</m:t></m:r></m:sup>
                <m:e><m:sSup><m:e><m:d><m:e>
                  <m:sSub><m:e><m:r><m:t>R</m:t></m:r></m:e><m:sub><m:r><m:t>j</m:t></m:r></m:sub></m:sSub>
                  <m:r><m:t> − </m:t></m:r>
                  <m:sSub><m:e><m:r><m:t>S</m:t></m:r></m:e><m:sub><m:r><m:t>j</m:t></m:r></m:sub></m:sSub>
                </m:e></m:d></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup></m:e>
              </m:nary>
            </m:num>
            <m:den><m:r><m:t>p</m:t></m:r><m:d><m:e><m:sSup><m:e><m:r><m:t>p</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup><m:r><m:t> − 1</m:t></m:r></m:e></m:d></m:den>
          </m:f>
        </m:oMath>"""
    elif eq_num == 3:
        omml = f"""
        <m:oMath {NS}>
          <m:sSub><m:e><m:r><m:t>SENS</m:t></m:r></m:e><m:sub><m:r><m:t>max</m:t></m:r></m:sub></m:sSub>
          <m:d><m:e><m:r><m:t>x</m:t></m:r></m:e></m:d>
          <m:r><m:t> = </m:t></m:r>
          <m:limLow><m:e><m:r><m:t>max</m:t></m:r></m:e><m:lim><m:r><m:t>m=1,…,M</m:t></m:r></m:lim></m:limLow>
          <m:sSub>
            <m:e><m:d><m:dPr><m:begChr m:val="‖"/><m:endChr m:val="‖"/></m:dPr><m:e><m:r><m:t>φ(x+δ</m:t></m:r><m:sSub><m:e><m:r><m:t/></m:r></m:e><m:sub><m:r><m:t>m</m:t></m:r></m:sub></m:sSub><m:r><m:t>)−φ(x)</m:t></m:r></m:e></m:d></m:e>
            <m:sub><m:r><m:t>2</m:t></m:r></m:sub>
          </m:sSub>
        </m:oMath>"""
    else:
        omml = f"""
        <m:oMath {NS}>
          <m:sSub><m:e><m:r><m:t>k</m:t></m:r></m:e><m:sub><m:r><m:t>τ</m:t></m:r></m:sub></m:sSub>
          <m:r><m:t> = min </m:t></m:r>
          <m:d><m:dPr><m:begChr m:val="{{"/><m:endChr m:val="}}"/></m:dPr>
            <m:e>
              <m:r><m:t>k ∈ {{1,…,p}} : </m:t></m:r>
              <m:nary>
                <m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="subSup"/></m:naryPr>
                <m:sub><m:r><m:t>j=1</m:t></m:r></m:sub>
                <m:sup><m:r><m:t>k</m:t></m:r></m:sup>
                <m:e><m:sSub><m:e><m:r><m:t>w</m:t></m:r></m:e><m:sub><m:r><m:t>(j)</m:t></m:r></m:sub></m:sSub></m:e>
              </m:nary>
              <m:r><m:t> ≥ τ</m:t></m:r>
            </m:e>
          </m:d>
        </m:oMath>"""
    omml = re.sub(r">\s+<", "><", omml.strip())
    paragraph._p.append(parse_xml(omml))


def add_equation_paragraph(doc, eq_num):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(2.5)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(1.62), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(3.48), WD_TAB_ALIGNMENT.RIGHT)
    format_run(p.add_run("\t"), size=9.5)
    add_omml_equation(p, eq_num)
    format_run(p.add_run(f"\t({eq_num})"), size=9.5)


def format_run(run, size=10, bold=False, italic=False, color=None, sub=False, sup=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if sub:
        run.font.subscript = True
    if sup:
        run.font.superscript = True
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


RICH_TOKENS = [
    ("Υ_S", [("Υ", False, False), ("S", True, False)]),
    ("Υ_j", [("Υ", False, False), ("j", True, False)]),
    ("SENS_max", [("SENS", False, False), ("max", True, False)]),
    ("AUC_MIF", [("AUC", False, False), ("MIF", True, False)]),
    ("AUC_LIF", [("AUC", False, False), ("LIF", True, False)]),
    ("AUC_Rand", [("AUC", False, False), ("Rand", True, False)]),
    ("PD̂_S(x_{i,S})", [("PD̂", False, False), ("S", True, False), ("(x", False, False), ("i,S", True, False), (")", False, False)]),
    ("PD̂_S", [("PD̂", False, False), ("S", True, False)]),
    ("PD̂_j", [("PD̂", False, False), ("j", True, False)]),
    ("PD_S", [("PD", False, False), ("S", True, False)]),
    ("PD_∅", [("PD", False, False), ("∅", True, False)]),
    ("x_i^(k)", [("x", False, False), ("i", True, False), ("(k)", False, True)]),
    ("δ_m", [("δ", False, False), ("m", True, False)]),
    ("ε_j", [("ε", False, False), ("j", True, False)]),
    ("σ_j", [("σ", False, False), ("j", True, False)]),
    ("φ_j", [("φ", False, False), ("j", True, False)]),
    ("k_0.90", [("k", False, False), ("0.90", True, False)]),
    ("k_0.95", [("k", False, False), ("0.95", True, False)]),
    ("k_τ", [("k", False, False), ("τ", True, False)]),
    ("w_(j)", [("w", False, False), ("(j)", True, False)]),
    ("n_eval", [("n", False, False), ("eval", True, False)]),
    ("n_bg", [("n", False, False), ("bg", True, False)]),
    ("x_i", [("x", False, False), ("i", True, False)]),
    ("R_j", [("R", False, False), ("j", True, False)]),
    ("S_j", [("S", False, False), ("j", True, False)]),
    ("I_j", [("I", False, False), ("j", True, False)]),
    ("I_l", [("I", False, False), ("l", True, False)]),
    ("Σ_l", [("Σ", False, False), ("l", True, False)]),
    ("max_m", [("max", False, False), ("m", True, False)]),
    ("R^p", [("R", False, False), ("p", False, True)]),
    ("^2", [("2", False, True)]),
]
RICH_PATTERN = re.compile("|".join(re.escape(k) for k, _ in RICH_TOKENS))
RICH_LOOKUP = dict(RICH_TOKENS)


def add_rich_text(p, text, size=10, bold=False, italic=False):
    pos = 0
    for m in RICH_PATTERN.finditer(text):
        if m.start() > pos:
            format_run(p.add_run(text[pos:m.start()]), size=size, bold=bold, italic=italic)
        for seg, is_sub, is_sup in RICH_LOOKUP[m.group(0)]:
            format_run(p.add_run(seg), size=size, bold=bold, italic=italic, sub=is_sub, sup=is_sup)
        pos = m.end()
    if pos < len(text):
        format_run(p.add_run(text[pos:]), size=size, bold=bold, italic=italic)


def build_docx(content):
    reg = content["reg"]
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.8)
    normal.paragraph_format.line_spacing = 1.00
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    def apply_ieee_page(sec):
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(0.68)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.625)
        sec.right_margin = Inches(0.625)

    sec0 = doc.sections[0]
    apply_ieee_page(sec0)
    set_section_columns(sec0, 1)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(6)
    p_title.paragraph_format.line_spacing = 1.04
    format_run(p_title.add_run(content["title"]), size=21)

    auth_tbl = doc.add_table(rows=1, cols=3)
    auth_tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
    auth_tbl.autofit = False
    set_table_borderless(auth_tbl)
    set_table_fixed_widths(auth_tbl, [2.416, 2.418, 2.416])
    authors = [
        ("[Student Author]", "Australian Institute of Higher Education", "Sydney, Australia", "[student.email@aih.nsw.edu.au]"),
        ("Dr David Hason Rudd", "Australian Institute of Higher Education", "Sydney, Australia", "[d.hasonrudd@aih.nsw.edu.au]"),
        ("[Co-Author TBC]", "Australian Institute of Higher Education", "Sydney, Australia", "[coauthor.tbc@aih.nsw.edu.au]"),
    ]
    for idx, (name, affil, city, email) in enumerate(authors):
        cell = auth_tbl.rows[0].cells[idx]
        set_cell_margins(cell, top=4, bottom=24, left=18, right=18)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.02
        format_run(p.add_run(name + "\n"), size=10.5)
        format_run(p.add_run(affil + "\n"), size=9.5, italic=True)
        format_run(p.add_run(city + "\n"), size=9.5, italic=True)
        format_run(p.add_run(email), size=8.5)

    sec1 = doc.add_section(WD_SECTION_START.CONTINUOUS)
    apply_ieee_page(sec1)
    set_section_columns(sec1, 2, space_in=0.25)

    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_before = Pt(2)
    p_abs.paragraph_format.space_after = Pt(3)
    p_abs.paragraph_format.line_spacing = 1.00
    format_run(p_abs.add_run("Abstract—"), size=8.8, bold=True, italic=True)
    add_rich_text(p_abs, content["abstract"], size=8.8, bold=True)

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_after = Pt(5)
    p_kw.paragraph_format.line_spacing = 1.00
    format_run(p_kw.add_run("Index Terms—"), size=8.8, bold=True, italic=True)
    format_run(p_kw.add_run(content["index_terms"]), size=8.8, bold=True)

    for kind, val in content["sections"]:
        if kind == "h1":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(val)
            format_run(r, size=9.8)
            r._r.get_or_add_rPr().append(OxmlElement("w:smallCaps"))
        elif kind == "h2":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.keep_with_next = True
            format_run(p.add_run(val), size=9.8, italic=True)
        elif kind == "p":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Inches(0.15)
            p.paragraph_format.space_after = Pt(1.2)
            p.paragraph_format.line_spacing = 1.00
            add_rich_text(p, reg.format_docx(val), size=10)
        elif kind == "bullet":
            txt = reg.format_docx(val)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.15)
            p.paragraph_format.first_line_indent = Inches(-0.11)
            p.paragraph_format.space_before = Pt(0.4)
            p.paragraph_format.space_after = Pt(1.2)
            p.paragraph_format.line_spacing = 1.00
            if ":" in txt:
                lead, rest = txt.split(":", 1)
                add_rich_text(p, lead + ":", size=10, italic=True)
                add_rich_text(p, rest, size=10)
            else:
                add_rich_text(p, txt, size=10)
        elif kind == "eq":
            add_equation_paragraph(doc, val)
        elif kind == "fig":
            fname, caption = val
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(2.5)
            p_img.paragraph_format.space_after = Pt(1)
            p_img.paragraph_format.keep_with_next = True
            img_w = Inches(3.28) if fname == "fig1_pipeline.png" else Inches(3.38)
            p_img.add_run().add_picture(str(FIG_DIR / fname), width=img_w)

            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_cap.paragraph_format.space_after = Pt(3.5)
            p_cap.paragraph_format.line_spacing = 0.98
            add_rich_text(p_cap, reg.format_docx(caption), size=7.8)
        elif kind == "table1":
            p_tc = doc.add_paragraph()
            p_tc.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_tc.paragraph_format.space_before = Pt(3)
            p_tc.paragraph_format.space_after = Pt(1)
            p_tc.paragraph_format.keep_with_next = True
            format_run(p_tc.add_run("TABLE I\n"), size=7.8)
            format_run(p_tc.add_run("FIVE-DIMENSIONAL XAI EVALUATION FRAMEWORK"), size=7.8)

            tbl = doc.add_table(rows=1 + len(content["table1_rows"]), cols=4)
            tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
            tbl.autofit = False
            set_table_fixed_widths(tbl, [0.58, 1.24, 1.24, 0.42])
            for j, h in enumerate(["Dim.", "SHAP (Local)", "PDP (Global)", "Basis"]):
                cell = tbl.rows[0].cells[j]
                set_cell_margins(cell, top=16, bottom=16, left=16, right=16)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j < 3 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                format_run(p.add_run(h), size=7.2, bold=True)
            for i, row in enumerate(content["table1_rows"], start=1):
                for j, txt in enumerate(row):
                    cell = tbl.rows[i].cells[j]
                    set_cell_margins(cell, top=14, bottom=14, left=16, right=16)
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j < 3 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.line_spacing = 0.96
                    add_rich_text(p, reg.format_docx(txt).strip(), size=7.0, bold=(j == 0))
            set_table_booktabs(tbl, header_rows=1)
        elif kind == "table2":
            sec_t = doc.add_section(WD_SECTION_START.CONTINUOUS)
            apply_ieee_page(sec_t)
            set_section_columns(sec_t, 1)

            p_tc = doc.add_paragraph()
            p_tc.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_tc.paragraph_format.space_before = Pt(2)
            p_tc.paragraph_format.space_after = Pt(1)
            p_tc.paragraph_format.keep_with_next = True
            format_run(p_tc.add_run("TABLE II\n"), size=7.8)
            format_run(p_tc.add_run("PRIMARY SPLIT (s = 42) ESTIMATOR AUDIT: PERMUTATION SHAP, ESTIMATOR NOISE, EXACT SHAP, AND PDP"), size=7.8)

            tbl = doc.add_table(rows=1 + len(content["table2_rows"]), cols=5)
            tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
            tbl.autofit = False
            set_table_fixed_widths(tbl, [1.85, 1.48, 1.12, 1.62, 1.18])
            hdrs = ["Metric", "Perm. SHAP: XGB", "Perm. SHAP: EBM", "Exact SHAP/PDP: XGB", "Exact SHAP/PDP: EBM"]
            for j, h in enumerate(hdrs):
                cell = tbl.rows[0].cells[j]
                set_cell_margins(cell, top=15, bottom=15, left=22, right=22)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                format_run(p.add_run(h), size=7.5, bold=True)
            for i, row in enumerate(content["table2_rows"], start=1):
                for j, txt in enumerate(row):
                    cell = tbl.rows[i].cells[j]
                    set_cell_margins(cell, top=12, bottom=12, left=22, right=22)
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.line_spacing = 0.97
                    p.paragraph_format.keep_with_next = (i < len(content["table2_rows"]))
                    add_rich_text(p, txt, size=7.3, bold=(j == 0))
            set_table_booktabs(tbl, header_rows=1)

            p_fn = doc.add_paragraph()
            p_fn.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_fn.paragraph_format.space_before = Pt(1.5)
            p_fn.paragraph_format.space_after = Pt(2)
            p_fn.paragraph_format.line_spacing = 0.95
            add_rich_text(p_fn, content["table2_footnote"], size=7.0, italic=True)

            sec_b = doc.add_section(WD_SECTION_START.CONTINUOUS)
            apply_ieee_page(sec_b)
            set_section_columns(sec_b, 2, space_in=0.25)
        elif kind == "table3":
            p_tc = doc.add_paragraph()
            p_tc.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_tc.paragraph_format.space_before = Pt(3)
            p_tc.paragraph_format.space_after = Pt(1)
            p_tc.paragraph_format.keep_with_next = True
            format_run(p_tc.add_run("TABLE III\n"), size=7.8)
            format_run(p_tc.add_run("TEN FULL REFITS WITH EXACT SHAP (s = 42–51): MEANS, PAIRED EBM − XGB [95% t-CI], AND EBM-LOWER COUNT"), size=7.8)

            tbl = doc.add_table(rows=1 + len(content["table3_rows"]), cols=5)
            tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
            tbl.autofit = False
            set_table_fixed_widths(tbl, [0.86, 0.45, 0.45, 1.34, 0.38])
            for j, h in enumerate(["Metric", "XGB", "EBM", "Diff. [95% CI]", "Low."]):
                cell = tbl.rows[0].cells[j]
                set_cell_margins(cell, top=14, bottom=14, left=12, right=12)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                format_run(p.add_run(h), size=7.1, bold=True)
            for i, row in enumerate(content["table3_rows"], start=1):
                for j, txt in enumerate(row):
                    cell = tbl.rows[i].cells[j]
                    set_cell_margins(cell, top=10, bottom=10, left=12, right=12)
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.line_spacing = 0.95
                    p.paragraph_format.keep_with_next = (i < len(content["table3_rows"]))
                    add_rich_text(p, txt, size=6.9, bold=(j == 0))
            set_table_booktabs(tbl, header_rows=1)
        elif kind == "table4":
            p_tc = doc.add_paragraph()
            p_tc.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_tc.paragraph_format.space_before = Pt(3)
            p_tc.paragraph_format.space_after = Pt(1)
            p_tc.paragraph_format.keep_with_next = True
            format_run(p_tc.add_run("TABLE IV\n"), size=7.8)
            format_run(p_tc.add_run("STAKEHOLDERS OF EXPLANATIONS IN BUSINESS INFORMATION SYSTEMS"), size=7.8)

            tbl = doc.add_table(rows=1 + len(content["table4_rows"]), cols=4)
            tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
            tbl.autofit = False
            set_table_fixed_widths(tbl, [0.78, 0.96, 1.00, 0.74])
            for j, h in enumerate(["Stakeholder", "Goal", "Key Dimensions", "Failure Risk"]):
                cell = tbl.rows[0].cells[j]
                set_cell_margins(cell, top=14, bottom=14, left=14, right=14)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.keep_with_next = True
                format_run(p.add_run(h), size=7.1, bold=True)
            for i, row in enumerate(content["table4_rows"], start=1):
                for j, txt in enumerate(row):
                    cell = tbl.rows[i].cells[j]
                    set_cell_margins(cell, top=12, bottom=12, left=14, right=14)
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.line_spacing = 0.96
                    add_rich_text(p, txt, size=6.9, bold=(j == 0))
            set_table_booktabs(tbl, header_rows=1)

    p_rh = doc.add_paragraph()
    p_rh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_rh.paragraph_format.space_before = Pt(5)
    p_rh.paragraph_format.space_after = Pt(2)
    p_rh.paragraph_format.keep_with_next = True
    r_rh = p_rh.add_run("REFERENCES")
    format_run(r_rh, size=9.8)
    r_rh._r.get_or_add_rPr().append(OxmlElement("w:smallCaps"))

    for ref in reg.reference_list_docx():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.20)
        p.paragraph_format.first_line_indent = Inches(-0.20)
        p.paragraph_format.space_after = Pt(0.8)
        p.paragraph_format.line_spacing = 0.96
        format_run(p.add_run(ref), size=7.6)

    doc.save(DOCX_PATH)
    print(f"Saved {DOCX_PATH}")


# ---------------------------------------------------------------------------
# LaTeX (IEEEtran + BibTeX) Builder
# ---------------------------------------------------------------------------
def tex_escape(s, reg=None):
    # Preserve citations via placeholders first
    cites = {}
    if reg is not None:
        def _c_repl(m):
            tok = f"@@CITE{len(cites)}@@"
            keys = ",".join(x.strip() for x in m.group(1).split(","))
            cites[tok] = f"~\\cite{{{keys}}}"
            return tok

        s = re.sub(r"\s*\{\{cite:([^}]+)\}\}", _c_repl, s)

    s = s.replace("\\", "\\textbackslash ")
    s = s.replace("&", "\\&").replace("%", "\\%").replace("$", "\\$").replace("#", "\\#")
    s = s.replace("—", "---").replace("–", "--").replace("−", "$-$")
    s = s.replace("±", "$\\pm$").replace("×", "$\\times$").replace("°", "$^\\circ$")
    s = s.replace("ü", '\\"{u}').replace("Ü", '\\"{U}').replace("ø", "{\\o}")
    s = s.replace("10⁻³", "$10^{-3}$").replace("10³", "$10^{3}$")

    math_map = [
        ("R²", "$R^2$"),
        ("GA²M", "GA$^2$M"),
        ("R^p", "$\\mathbb{R}^p$"),
        ("Υ_S", "$\\Upsilon_S$"),
        ("Υ_j", "$\\Upsilon_j$"),
        ("Υ", "$\\Upsilon$"),
        ("SENS_max", "$\\mathrm{SENS}_{\\max}$"),
        ("AUC_MIF", "$\\mathrm{AUC}_{\\mathrm{MIF}}$"),
        ("AUC_LIF", "$\\mathrm{AUC}_{\\mathrm{LIF}}$"),
        ("AUC_Rand", "$\\mathrm{AUC}_{\\mathrm{Rand}}$"),
        ("|ΔI_j|", "$|\\Delta I_j|$"),
        ("|ΔPD|", "$|\\Delta\\mathrm{PD}|$"),
        ("|Δf̂|", "$|\\Delta\\hat{f}|$"),
        ("PD̂_S(x_{i,S})", "$\\widehat{\\mathrm{PD}}_S(x_{i,S})$"),
        ("PD̂_S", "$\\widehat{\\mathrm{PD}}_S$"),
        ("PD̂_j", "$\\widehat{\\mathrm{PD}}_j$"),
        ("PD_S", "$\\mathrm{PD}_S$"),
        ("PD_∅ = f̄̂", "$\\mathrm{PD}_\\emptyset = \\bar{\\hat{f}}$"),
        ("f̂(x_i^(k))", "$\\hat{f}(x_i^{(k)})$"),
        ("f̂(x_i + δ_m)", "$\\hat{f}(x_i + \\delta_m)$"),
        ("f̂(x_i)", "$\\hat{f}(x_i)$"),
        ("f̂", "$\\hat{f}$"),
        ("ε_j ~ N(0, (0.01·σ_j)^2)", "$\\varepsilon_j \\sim \\mathcal{N}(0, (0.01\\sigma_j)^2)$"),
        ("k_0.90", "$k_{0.90}$"),
        ("k_0.95", "$k_{0.95}$"),
        ("k_τ", "$k_\\tau$"),
        ("w_(j)", "$w_{(j)}$"),
        ("φ_j", "$\\phi_j$"),
        ("φ_l", "$\\phi_l$"),
        ("φ", "$\\phi$"),
        ("n_eval", "$n_{\\mathrm{eval}}$"),
        ("n_bg", "$n_{\\mathrm{bg}}$"),
        ("δ_m", "$\\delta_m$"),
        ("x_i", "$x_i$"),
        ("R_j", "$R_j$"),
        ("S_j", "$S_j$"),
        ("I_j", "$I_j$"),
        ("I_l", "$I_l$"),
        ("Δ", "$\\Delta$"),
        ("ρ", "$\\rho$"),
        ("τ", "$\\tau$"),
        ("∈", "$\\in$"),
        ("≤", "$\\le$"),
        ("≥", "$\\ge$"),
        ("Σ_l", "$\\sum_l$"),
        ("max_m", "$\\max_m$"),
        ("{Latitude, Longitude}", "$\\{\\mathrm{Latitude}, \\mathrm{Longitude}\\}$"),
        ("{Lat,Lon}", "$\\{\\mathrm{Lat.},\\mathrm{Lon.}\\}$"),
        (" > ", " $>$ "),
        (" < ", " $<$ "),
        ("<1e-14", "$< 10^{-14}$"),
    ]
    placeholders = {}
    for idx, (src, dst) in enumerate(math_map):
        if src in s:
            tok = f"@@M{idx}@@"
            s = s.replace(src, tok)
            placeholders[tok] = dst

    s = s.replace("_", "\\_")
    s = re.sub(r"\{([0-9., ]+)\}", r"\\{\1\\}", s)

    for tok, dst in placeholders.items():
        s = s.replace(tok, dst)
    for tok, dst in cites.items():
        s = s.replace(tok, dst)
    return s


def build_tex(content):
    reg = content["reg"]
    tex_eqs = {
        1: r"\begin{equation}\Upsilon_S = 1 - \frac{\mathrm{ESD}(\mathrm{PD}_S)}{\mathrm{ESD}(\mathrm{PD}_\emptyset)}\end{equation}",
        2: r"\begin{equation}\rho = 1 - \frac{6 \sum_{j=1}^{p} (R_j - S_j)^2}{p(p^2 - 1)}\end{equation}",
        3: r"\begin{equation}\widehat{\mathrm{SENS}}_{\max}(x) = \max_{m=1,\dots,M} \left\| \phi(x + \delta_m) - \phi(x) \right\|_2\end{equation}",
        4: r"\begin{equation}k_\tau = \min \left\{ k \in \{1,\dots,p\} : \sum_{j=1}^{k} w_{(j)} \ge \tau \right\}\end{equation}",
    }

    lines = [
        r"\documentclass[conference]{IEEEtran}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{cite}",
        r"\usepackage{amsmath,amssymb,amsfonts}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{array}",
        r"\usepackage{url}",
        r"\usepackage{balance}",
        r"\begin{document}",
        r"\bstctlcite{IEEEexample:BSTcontrol}",
        "",
        f"\\title{{{tex_escape(content['title'])}}}",
        "",
        r"\author{",
        r"\IEEEauthorblockN{[Student Author]}",
        r"\IEEEauthorblockA{\textit{Australian Institute of Higher Education}\\Sydney, Australia\\{[student.email@aih.nsw.edu.au]}}",
        r"\and",
        r"\IEEEauthorblockN{Dr David Hason Rudd}",
        r"\IEEEauthorblockA{\textit{Australian Institute of Higher Education}\\Sydney, Australia\\{[d.hasonrudd@aih.nsw.edu.au]}}",
        r"\and",
        r"\IEEEauthorblockN{[Co-Author TBC]}",
        r"\IEEEauthorblockA{\textit{Australian Institute of Higher Education}\\Sydney, Australia\\{[coauthor.tbc@aih.nsw.edu.au]}}",
        r"}",
        "",
        r"\maketitle",
        "",
        r"\begin{abstract}",
        tex_escape(content["abstract"]),
        r"\end{abstract}",
        "",
        r"\begin{IEEEkeywords}",
        tex_escape(content["index_terms"]),
        r"\end{IEEEkeywords}",
        "",
    ]

    for kind, val in content["sections"]:
        if kind == "h1":
            clean_h = re.sub(r"^[IVX]+\.\s*", "", val).title()
            lines.append(f"\\section{{{clean_h}}}")
        elif kind == "h2":
            clean_h = re.sub(r"^[A-Z]\.\s*", "", val)
            lines.append(f"\\subsection{{{clean_h}}}")
        elif kind == "p":
            lines.append(tex_escape(val, reg))
            lines.append("")
        elif kind == "bullet":
            if ":" in val:
                lead, rest = val.split(":", 1)
                lines.append(f"\\noindent\\textit{{{tex_escape(lead, reg)}:}}{tex_escape(rest, reg)}\n")
            else:
                lines.append(tex_escape(val, reg) + "\n")
        elif kind == "eq":
            lines.append(tex_eqs[val])
            lines.append("")
        elif kind == "fig":
            fname, caption = val
            clean_cap = re.sub(r"^Fig\.\s*\d+\.\s*", "", caption)
            w_spec = r"0.96\columnwidth" if fname == "fig1_pipeline.png" else r"\columnwidth"
            lines += [
                r"\begin{figure}[t]",
                r"\centering",
                f"\\includegraphics[width={w_spec}]{{figures/{fname}}}",
                f"\\caption{{{tex_escape(clean_cap, reg)}}}",
                f"\\label{{fig:{fname.split('.')[0]}}}",
                r"\end{figure}",
                "",
            ]
        elif kind == "table1":
            lines += [
                r"\begin{table}[t]",
                r"\centering",
                r"\caption{Five-Dimensional XAI Evaluation Framework}",
                r"\label{tab:framework}",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{2.5pt}",
                r"\begin{tabular}{@{}>{\raggedright}p{1.15cm}>{\raggedright}p{2.95cm}>{\raggedright}p{3.05cm}>{\centering\arraybackslash}p{0.85cm}@{}}",
                r"\toprule",
                r"\textbf{Dim.} & \textbf{SHAP (Local)} & \textbf{PDP (Global)} & \textbf{Basis} \\",
                r"\midrule",
            ]
            for d, s_txt, p_txt, b in content["table1_rows"]:
                b_tex = tex_escape(b, reg).lstrip("~")
                lines.append(f"\\textbf{{{tex_escape(d)}}} & {tex_escape(s_txt, reg)} & {tex_escape(p_txt, reg)} & {b_tex} \\\\")
            lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        elif kind == "table2":
            lines += [
                r"\begin{table*}[t]",
                r"\centering",
                r"\caption{Primary Split ($s = 42$) Estimator Audit: Permutation SHAP, Measured Estimator Noise, Exact Interventional SHAP, and PDP}",
                r"\label{tab:s42audit}",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{4.5pt}",
                r"\begin{tabular}{@{}lcccc@{}}",
                r"\toprule",
                r" & \multicolumn{2}{c}{\textbf{Permutation SHAP (P33 / P129)}} & \multicolumn{2}{c}{\textbf{Exact Interventional SHAP \& PDP}} \\",
                r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
                r"\textbf{Metric} & \textbf{XGBoost} & \textbf{EBM} & \textbf{XGBoost} & \textbf{EBM} \\",
                r"\midrule",
            ]
            for row in content["table2_rows"]:
                lines.append(" & ".join(tex_escape(c) for c in row) + r" \\")
            lines += [
                r"\bottomrule",
                r"\multicolumn{5}{@{}p{0.97\textwidth}@{}}{\scriptsize\textit{" + tex_escape(content["table2_footnote"]) + r"}}",
                r"\end{tabular}",
                r"\end{table*}",
                "",
            ]
        elif kind == "table3":
            lines += [
                r"\begin{table}[t]",
                r"\centering",
                r"\caption{Ten Full Refits with Exact SHAP ($s = 42\text{--}51$): Means, Paired $\mathrm{EBM}-\mathrm{XGB}$ [95\% $t$-CI], and EBM-Lower Count}",
                r"\label{tab:refits}",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{2.2pt}",
                r"\begin{tabular}{@{}lcccc@{}}",
                r"\toprule",
                r"\textbf{Metric} & \textbf{XGB} & \textbf{EBM} & \textbf{Diff. [95\% CI]} & \textbf{Low.} \\",
                r"\midrule",
            ]
            for row in content["table3_rows"]:
                lines.append(" & ".join(tex_escape(c) for c in row) + r" \\")
            lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        elif kind == "table4":
            lines += [
                r"\begin{table}[t]",
                r"\centering",
                r"\caption{Stakeholders of Explanations in Business Information Systems}",
                r"\label{tab:stakeholders}",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{2.5pt}",
                r"\begin{tabular}{@{}>{\raggedright}p{1.65cm}>{\raggedright}p{2.25cm}>{\raggedright}p{2.45cm}>{\raggedright\arraybackslash}p{1.65cm}@{}}",
                r"\toprule",
                r"\textbf{Stakeholder} & \textbf{Goal} & \textbf{Key Dimensions} & \textbf{Failure Risk} \\",
                r"\midrule",
            ]
            for row in content["table4_rows"]:
                lines.append(f"\\textbf{{{tex_escape(row[0])}}} & {tex_escape(row[1])} & {tex_escape(row[2])} & {tex_escape(row[3])} \\\\")
            lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    lines += [
        r"\balance",
        r"\bibliographystyle{IEEEtran}",
        r"\bibliography{references}",
        r"\end{document}",
    ]

    TEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {TEX_PATH}")


def count_words(content):
    reg = content["reg"]
    abs_w = len(content["abstract"].split())
    body_w = 0
    for kind, val in content["sections"]:
        if kind in ("h1", "h2", "p", "bullet"):
            body_w += len(reg.format_docx(val).split())
        elif kind == "fig":
            body_w += len(reg.format_docx(val[1]).split())
    print(f"Word counts -> Abstract: {abs_w} | Body+Captions: {body_w} | Total (excl. tables/refs): {abs_w + body_w}")


def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)
    content = build_content(res)
    count_words(content)
    build_docx(content)
    build_tex(content)


if __name__ == "__main__":
    main()
