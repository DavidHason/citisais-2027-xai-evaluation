#!/usr/bin/env python3
"""
Generate four compact, publication-quality figures (300 dpi PNG, single IEEE
column width = 3.5 in) directly from results.json (including extended_analysis).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "results.json"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Colourblind-safe academic palette
NAVY = "#1B365D"
BLUE = "#265E8A"
TEAL = "#1E7568"
AMBER = "#B86B14"
CRIMSON = "#A63A3A"
SLATE = "#4A5568"
GREY = "#718096"
BG_LIGHT = "#F4F7FA"
BG_BLUE = "#EAF2F9"
BG_TEAL = "#E8F4F1"
BG_AMBER = "#FDF5EB"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.65,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A202C",
    }
)


def make_fig1_pipeline():
    """Ultra-compact single-column pipeline diagram (3.5 x 2.35 in)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.35), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc=BG_LIGHT, ec=NAVY, lw=0.8,
            title_color=NAVY, ts=5.9, bs=4.85):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
                    fontsize=ts, fontweight="bold", color=title_color)
            ax.text(x + w / 2, y + h * 0.27, body, ha="center", va="center",
                    fontsize=bs, color="#222222", linespacing=1.15)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=ts, fontweight="bold", color=title_color)

    def arrow(x1, y1, x2, y2, color=SLATE):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=2.8,head_width=1.7",
            color=color, linewidth=0.8, shrinkA=0, shrinkB=0,
        ))

    box(0.15, 6.08, 9.7, 0.96,
        "1. California Housing (N = 20,640; 8 predictors) + Bike Sharing (N = 17,379; 11)",
        "80:20 splits; 10 full refits per dataset (s = 42..51); primary split s = 42",
        fc=BG_LIGHT, ec=NAVY, title_color=NAVY, ts=4.95, bs=4.60)

    arrow(2.55, 6.03, 2.55, 5.56)
    arrow(7.45, 6.03, 7.45, 5.56)

    box(0.15, 4.46, 4.65, 1.04,
        "2a. Black-Box: XGBoost",
        "75-fit search: 400 trees, depth 5, lr 0.10\nhistogram vs. midpoint split thresholds",
        fc=BG_BLUE, ec=BLUE, title_color=BLUE, ts=5.65, bs=4.45)
    box(5.20, 4.46, 4.65, 1.04,
        "2b. Glass-Box: EBM (GA2M)",
        "15-fit: 150 rounds, 10 pairs\nequal-budget 75-fit: 500 rounds, 15 pairs",
        fc=BG_TEAL, ec=TEAL, title_color=TEAL, ts=5.65, bs=4.45)

    arrow(2.45, 4.40, 2.45, 3.92, BLUE)
    arrow(3.15, 4.40, 6.85, 3.92, BLUE)
    arrow(7.55, 4.40, 7.55, 3.92, TEAL)
    arrow(6.85, 4.40, 3.15, 3.92, TEAL)

    box(0.15, 2.68, 4.65, 1.18,
        "3a. Local: Exact & Perm SHAP",
        "Interventional TreeSHAP / closed form\n+ PermSHAP noise audit (bg = 100, n = 200)",
        fc=BG_BLUE, ec=NAVY, title_color=NAVY, ts=5.45, bs=4.45)
    box(5.20, 2.68, 4.65, 1.18,
        "3b. Global: PDP + ICE Suite",
        "30-pt univariate, joint pair &\nconditional \u03d2 (bg = 200) + ICE",
        fc=BG_TEAL, ec=NAVY, title_color=NAVY, ts=5.45, bs=4.45)

    arrow(2.45, 2.62, 2.45, 2.18)
    arrow(7.55, 2.62, 7.55, 2.18)

    box(0.15, 1.18, 9.7, 0.94,
        "4. Five-Dimension Audit (20 perturbations at 1/5/10% SD; paired 95% t-CIs)",
        "Faithfulness (SRG, \u03d2) | Stability (\u03c1, |\u0394I|) | Sensitivity (SENSmax, |\u0394PD|) | Sparsity | Cost",
        fc="#FAFAFC", ec=NAVY, lw=0.85, title_color=NAVY, ts=5.0, bs=4.40)

    arrow(5.0, 1.12, 5.0, 0.78, AMBER)

    box(0.15, 0.08, 9.7, 0.66,
        "5. Controls (tuning budget, threshold ties, proxy disparity) + BIS Governance",
        fc=BG_AMBER, ec=AMBER, title_color=AMBER, ts=4.85)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    plt.savefig(FIG_DIR / "fig1_pipeline.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated fig1_pipeline.png")


def make_fig2_shap_faithfulness(res):
    """Exact-SHAP 10-refit feature-flipping curves (median vs mean imputation)."""
    ext = res["extended_analysis"]
    refits = [ext["per_refit"][str(s)] for s in ext["metadata"]["refit_seeds"]]
    summ = ext["refits_summary"]
    x = np.arange(9)

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.08), dpi=300, sharey=True)
    panels = [
        ("median", "(a) Median Replacement", "shap_srg_median"),
        ("mean", "(b) Mean Replacement", "shap_srg_mean"),
    ]

    for ax, (rep_key, title, srg_key) in zip(axes, panels):
        for mname, col, mk in [("XGBoost", BLUE, "o"), ("EBM", TEAL, "s")]:
            mif = np.array([r["exact_shap"][mname]["flipping"][rep_key]["mif_curve"] for r in refits])
            lif = np.array([r["exact_shap"][mname]["flipping"][rep_key]["lif_curve"] for r in refits])
            rnd = np.array([r["exact_shap"][mname]["flipping"][rep_key]["random_curve"] for r in refits])

            mif_m, mif_sd = mif.mean(axis=0), mif.std(axis=0, ddof=1)
            lif_m, lif_sd = lif.mean(axis=0), lif.std(axis=0, ddof=1)
            rnd_m = rnd.mean(axis=0)

            ax.plot(x, mif_m, color=col, lw=1.2, marker=mk, ms=2.4, label=f"{mname} MIF")
            ax.fill_between(x, mif_m - mif_sd, mif_m + mif_sd, color=col, alpha=0.14, lw=0)
            ax.plot(x, lif_m, color=col, lw=1.05, ls="--", marker=mk, ms=2.1, mfc="white", label=f"{mname} LIF")
            ax.fill_between(x, lif_m - lif_sd, lif_m + lif_sd, color=col, alpha=0.09, lw=0)
            if mname == "XGBoost":
                ax.plot(x, rnd_m, color=GREY, lw=0.85, ls=":", label="Random (XGB)")

        gx = summ[srg_key]["xgb_mean"]
        ge = summ[srg_key]["ebm_mean"]
        ax.set_ylim(-0.05, 1.72)
        ax.text(
            0.97, 0.96,
            f"$\\Delta$: XGB {gx:.3f} | EBM {ge:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.55,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E0", lw=0.5, alpha=0.95),
        )
        ax.set_title(title, fontsize=6.4, fontweight="bold", pad=3)
        ax.set_xlabel("Replaced features ($k$)", fontsize=5.8)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
        ax.tick_params(labelsize=5.5)
        ax.grid(True, ls=":", lw=0.45, color="#CBD5E0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Mean $|\\Delta\\hat{f}|$ (US\\$100k)", fontsize=5.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, fontsize=5.0,
        frameon=False, bbox_to_anchor=(0.52, 1.01), handlelength=1.6, columnspacing=0.8,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.84], w_pad=0.6)
    plt.savefig(FIG_DIR / "fig2_shap_faithfulness.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated fig2_shap_faithfulness.png")


def make_fig3_pdp_coefficients(res):
    """
    10-refit PDP explainability coefficients Upsilon_S:
    8 univariate predictors + Conditional Latitude (20-bin) + Joint {Lat., Lon.}.
    """
    summ = res["extended_analysis"]["refits_summary"]
    uni = summ["pdp_upsilon_all_features"]

    uni_feats = sorted(uni.keys(), key=lambda f: uni[f]["ebm_mean"])
    rows = [(f, uni[f]["xgb_mean"], uni[f]["xgb_sd"], uni[f]["ebm_mean"], uni[f]["ebm_sd"]) for f in uni_feats]
    rows.append((
        "Cond. Lat. (20-bin)",
        summ["pdp_upsilon_cond_Latitude"]["xgb_mean"],
        summ["pdp_upsilon_cond_Latitude"]["xgb_sd"],
        summ["pdp_upsilon_cond_Latitude"]["ebm_mean"],
        summ["pdp_upsilon_cond_Latitude"]["ebm_sd"],
    ))
    rows.append((
        "Joint {Lat., Lon.}",
        summ["pdp_upsilon_joint_LatLon"]["xgb_mean"],
        summ["pdp_upsilon_joint_LatLon"]["xgb_sd"],
        summ["pdp_upsilon_joint_LatLon"]["ebm_mean"],
        summ["pdp_upsilon_joint_LatLon"]["ebm_sd"],
    ))

    labels = [r[0] for r in rows]
    xgb_m = np.array([r[1] for r in rows])
    xgb_sd = np.array([r[2] for r in rows])
    ebm_m = np.array([r[3] for r in rows])
    ebm_sd = np.array([r[4] for r in rows])

    y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8.35, 9.35], dtype=float)
    h = 0.36

    fig, ax = plt.subplots(figsize=(3.5, 2.48), dpi=300)
    ax.axvline(0.0, color="#2D3748", lw=0.75, ls="--", zorder=1)
    ax.axhline(7.68, color="#A0AEC0", lw=0.65, ls=":", zorder=1)

    ax.barh(
        y + h / 2, xgb_m, height=h, xerr=xgb_sd, color=BLUE, edgecolor="white",
        lw=0.35, capsize=1.3, error_kw=dict(lw=0.6, ecolor="#1A202C"), label="XGBoost", zorder=3,
    )
    ax.barh(
        y - h / 2, ebm_m, height=h, xerr=ebm_sd, color=TEAL, edgecolor="white",
        lw=0.35, capsize=1.3, error_kw=dict(lw=0.6, ecolor="#1A202C"), label="EBM", zorder=3,
    )

    xmin = min((xgb_m - xgb_sd).min(), (ebm_m - ebm_sd).min()) - 0.28
    xmax = max((xgb_m + xgb_sd).max(), (ebm_m + ebm_sd).max()) + 0.26
    ax.set_xlim(xmin, xmax)

    for idx, (yi, xm, xsd, em, esd) in enumerate(zip(y, xgb_m, xgb_sd, ebm_m, ebm_sd)):
        if abs(xm) >= 0.12 or idx >= 8:
            off = xsd + 0.025 if xm >= 0 else -(xsd + 0.025)
            ha = "left" if xm >= 0 else "right"
            ax.text(xm + off, yi + h / 2, f"{xm:+.2f}", va="center", ha=ha, fontsize=4.7, color=BLUE, fontweight="bold" if idx >= 8 else "normal")
        if abs(em) >= 0.12 or idx >= 8:
            off = esd + 0.025 if em >= 0 else -(esd + 0.025)
            ha = "left" if em >= 0 else "right"
            ax.text(em + off, yi - h / 2, f"{em:+.2f}", va="center", ha=ha, fontsize=4.7, color=TEAL, fontweight="bold" if idx >= 8 else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.55)
    for lbl in ax.get_yticklabels()[-2:]:
        lbl.set_fontweight("bold")
        lbl.set_color(NAVY)

    ax.set_xlabel("PDP Explainability Coefficient $\\Upsilon_S$ (10-Refit Mean $\\pm$ SD)", fontsize=5.7)
    ax.tick_params(axis="x", labelsize=5.5)
    ax.grid(True, axis="x", ls=":", lw=0.45, color="#CBD5E0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(0.03, 0.44, "Off-manifold\nextrapolation\n($\\Upsilon_j < 0$)", transform=ax.transAxes,
            fontsize=4.8, color=CRIMSON, style="italic", va="center", ha="left")
    ax.legend(loc="lower right", fontsize=5.4, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    plt.tight_layout(pad=0.45)
    plt.savefig(FIG_DIR / "fig3_pdp_coefficients.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated fig3_pdp_coefficients.png")


def make_fig4_stability_sensitivity(res):
    """
    2x2 combined robustness, estimator-noise, and runtime scaling panel (3.5 x 2.75 in).
    """
    ext = res["extended_analysis"]
    summ = ext["refits_summary"]
    nt = ext["s42_noise_and_timing"]
    noise33 = nt["noise_audit"]["max_evals_33"]
    noise129 = nt["noise_audit"]["max_evals_129"]
    perm33 = nt["perm_s42_same_perts"]["XGBoost_PermSHAP_33"]
    perm129 = nt["perm_s42_same_perts"]["XGBoost_PermSHAP_129"]
    timings = nt["clean_timings"]

    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.75), dpi=300)

    # (a) SHAP Rank Stability (Spearman rho)
    ax = axes[0, 0]
    cats = ["XGB\nP(33)", "XGB\nP(129)", "XGB\nExact", "EBM\nExact"]
    vals = [
        perm33["mean_spearman"],
        perm129["mean_spearman"],
        summ["shap_spearman_rho"]["xgb_mean"],
        summ["shap_spearman_rho"]["ebm_mean"],
    ]
    errs = [0.0, 0.0, summ["shap_spearman_rho"]["xgb_sd"], summ["shap_spearman_rho"]["ebm_sd"]]
    cols = ["#7BA7CC", "#4D83B0", BLUE, TEAL]
    xp = np.arange(len(cats))
    ax.bar(xp, vals, width=0.56, color=cols, edgecolor="white", yerr=errs, capsize=1.5, error_kw=dict(lw=0.65, ecolor="#1A202C"), zorder=3)
    ax.axhline(noise33["xgb_noise_spearman"], color=CRIMSON, lw=0.75, ls="--", zorder=4)
    ax.text(0.03, 0.96, f"P(33) noise: {noise33['xgb_noise_spearman']:.3f}",
            transform=ax.transAxes, fontsize=4.35, color=CRIMSON, ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
    for i, v in enumerate(vals):
        ax.text(i, v + (errs[i] if errs[i] > 0 else 0) + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=4.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=4.7)
    ax.set_ylim(0.86, 1.008)
    ax.set_ylabel("Spearman $\\rho$", fontsize=5.5)
    ax.set_title("(a) SHAP Stability & Noise", fontsize=5.85, fontweight="bold", pad=3)
    ax.tick_params(axis="y", labelsize=5.1)
    ax.grid(True, axis="y", ls=":", lw=0.4, color="#CBD5E0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) SHAP Max-Sensitivity & Estimator Noise
    ax = axes[0, 1]
    cats_b = ["Noise\nP(33)", "Noise\nP(129)", "XGB\nExact", "EBM\nExact"]
    vals_b = [
        noise33["xgb_noise_max_sensitivity"],
        noise129["xgb_noise_max_sensitivity"],
        summ["shap_max_sensitivity"]["xgb_mean"],
        summ["shap_max_sensitivity"]["ebm_mean"],
    ]
    errs_b = [0.0, 0.0, summ["shap_max_sensitivity"]["xgb_sd"], summ["shap_max_sensitivity"]["ebm_sd"]]
    cols_b = [CRIMSON, AMBER, BLUE, TEAL]
    ax.bar(xp, vals_b, width=0.56, color=cols_b, edgecolor="white", yerr=errs_b, capsize=1.5, error_kw=dict(lw=0.65, ecolor="#1A202C"), zorder=3)
    for i, v in enumerate(vals_b):
        ax.text(i, v + errs_b[i] + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=4.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats_b, fontsize=4.7)
    ax.set_ylim(0, max(vals_b) * 1.26)
    ax.set_ylabel("Max-Sens. ($L_2$)", fontsize=5.5)
    ax.set_title("(b) Noise vs. Exact Sens.", fontsize=5.85, fontweight="bold", pad=3)
    ax.tick_params(axis="y", labelsize=5.1)
    ax.grid(True, axis="y", ls=":", lw=0.4, color="#CBD5E0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) 10-refit PDP Curve Deviation (x 10^3)
    ax = axes[1, 0]
    xm_dev = summ["pdp_curve_deviation"]["xgb_mean"] * 1e3
    xs_dev = summ["pdp_curve_deviation"]["xgb_sd"] * 1e3
    em_dev = summ["pdp_curve_deviation"]["ebm_mean"] * 1e3
    es_dev = summ["pdp_curve_deviation"]["ebm_sd"] * 1e3
    ax.bar([0, 1], [xm_dev, em_dev], width=0.46, yerr=[xs_dev, es_dev], color=[BLUE, TEAL],
           edgecolor="white", capsize=2.0, error_kw=dict(lw=0.7, ecolor="#1A202C"), zorder=3)
    ax.text(0, xm_dev + xs_dev + 0.4, f"{xm_dev:.2f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=BLUE)
    ax.text(1, em_dev + es_dev + 0.4, f"{em_dev:.2f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=TEAL)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["XGBoost", "EBM"], fontsize=5.5)
    ax.set_ylim(0, (xm_dev + xs_dev) * 1.28)
    ax.set_ylabel("Mean $|\\Delta\\mathrm{PD}|\\,(\\times 10^3)$", fontsize=5.3)
    ax.set_title("(c) PDP Deviation (10 Refits)", fontsize=5.85, fontweight="bold", pad=3)
    ax.tick_params(axis="y", labelsize=5.1)
    ax.grid(True, axis="y", ls=":", lw=0.4, color="#CBD5E0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (d) Runtime scaling (log scale)
    ax = axes[1, 1]
    ns = [50, 100, 200]
    series = [
        ("XGBoost_TreeSHAP_interventional", "XGB Tree(Int)", AMBER, "-.", "^"),
        ("XGBoost_PermSHAP_33", "XGB Perm(33)", BLUE, "-", "o"),
        ("XGBoost_PDP", "XGB PDP", SLATE, ":", "x"),
        ("XGBoost_TreeSHAP_path", "XGB Tree(Path)", CRIMSON, "--", "d"),
        ("EBM_ExactSHAP_closed_form", "EBM ExactCF", TEAL, "-", "s"),
    ]
    for key, lbl, col, ls, mk in series:
        ys = [timings[key][str(n)] for n in ns]
        ax.plot(ns, ys, color=col, ls=ls, marker=mk, lw=1.0, ms=2.3, label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(1.8e-3, 12.0)
    ax.set_xticks(ns)
    ax.set_xlabel("Sample size ($n$)", fontsize=5.3)
    ax.set_ylabel("Time (s, log)", fontsize=5.3)
    ax.set_title("(d) Runtime Scaling", fontsize=5.85, fontweight="bold", pad=3)
    ax.tick_params(labelsize=5.0)
    ax.grid(True, which="both", ls=":", lw=0.35, color="#CBD5E0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.30), fontsize=3.95, frameon=True,
              facecolor="white", edgecolor="#CBD5E0", handlelength=1.35, borderpad=0.18, labelspacing=0.15)

    plt.tight_layout(pad=0.45, h_pad=0.62, w_pad=0.55)
    plt.savefig(FIG_DIR / "fig4_stability_sensitivity.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated fig4_stability_sensitivity.png")


def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)
    make_fig1_pipeline()
    make_fig2_shap_faithfulness(res)
    make_fig3_pdp_coefficients(res)
    make_fig4_stability_sensitivity(res)


if __name__ == "__main__":
    main()
