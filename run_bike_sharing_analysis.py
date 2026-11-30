#!/usr/bin/env python3
"""
Second-dataset replication (Revision 1): UCI Bike Sharing (hourly), Fanaee-T (2013).

Reuses the exact metric implementations from run_extended_analysis.py and the SAME
fixed hyperparameters (no re-tuning), so the EBM-vs-XGBoost contrast can be checked
for replication on a dataset without spatial predictors.

Design choices (documented for the paper):
  * Target: cnt (total hourly rentals).
  * Dropped: instant, dteday (identifiers), casual + registered (sum exactly to cnt
    -> target leakage), atemp (r = 0.988 with temp; dropped so the replication is not
    driven by near-duplicate collinearity).
  * 11 predictors: season, yr, mnth, hr, holiday, weekday, workingday, weathersit,
    temp, hum, windspeed.
  * Joint PDP pair: {season, mnth} (most correlated remaining pair, r = 0.83);
    conditional 20-bin reconstruction for hr and temp.

Usage:
  python3 run_bike_sharing_analysis.py --data hour.csv --seeds 42          # pilot
  python3 run_bike_sharing_analysis.py --data hour.csv --seeds 42-51       # full 10 refits
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingRegressor
from scipy.stats import t as student_t
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

import run_extended_analysis as base

TARGET = "cnt"
FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
            "weathersit", "temp", "hum", "windspeed"]
JOINT_PAIR = ("season", "mnth")
COND_FEATURES = ("hr", "temp")
RADII = [0.01, 0.05, 0.10]  # perturbation scale as fraction of training SD


def pdp_values(predict_fn, X_te, X_bg, subset, ebm=None):
    if ebm is not None:
        return base.ebm_exact_pdp_values(ebm, X_te, X_bg, tuple(subset))
    n, p = X_te.shape
    out = np.empty(n)
    for s in range(0, n, 256):
        e = min(s + 256, n)
        B = np.repeat(X_bg[None], e - s, axis=0)
        for j in subset:
            B[:, :, j] = X_te[s:e, j][:, None]
        out[s:e] = predict_fn(B.reshape(-1, p)).reshape(e - s, -1).mean(axis=1)
    return out


def upsilon_suite(predict_fn, X_te, X_bg, names, ebm=None):
    f = predict_fn(X_te)
    null = float(np.mean((f - f.mean()) ** 2))
    ups = lambda pdv: float(1 - np.mean((f - pdv) ** 2) / null)
    uni = {c: ups(pdp_values(predict_fn, X_te, X_bg, [j], ebm)) for j, c in enumerate(names)}
    jp = [names.index(c) for c in JOINT_PAIR]
    joint = ups(pdp_values(predict_fn, X_te, X_bg, jp, ebm))
    cond = {}
    for c in COND_FEATURES:
        bins = pd.qcut(X_te[:, names.index(c)], q=20, labels=False, duplicates="drop")
        rec = np.empty_like(f)
        for b in np.unique(bins):
            rec[bins == b] = f[bins == b].mean()
        cond[c] = ups(rec)
    return {"univariate": uni, "joint": joint, "conditional_20bin": cond}


def run_refit(df, seed):
    t0 = time.perf_counter()
    X, y = df[FEATURES], df[TARGET].to_numpy(dtype=np.float64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed)
    Xtr, Xte = X_tr.to_numpy(np.float64), X_te.to_numpy(np.float64)
    sd, med, mean = (X_tr.std(ddof=1).to_numpy(), X_tr.median().to_numpy(), X_tr.mean().to_numpy())
    p = len(FEATURES)

    xm = xgb.XGBRegressor(**base.XGB_PARAMS, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
    em = ExplainableBoostingRegressor(**base.EBM_PARAMS, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
    xf, ef = base.make_xgb_predict_fn(xm), base.make_ebm_predict_fn(em)
    perf = {}
    for k, fn in (("XGBoost", xf), ("EBM", ef)):
        pr = fn(Xte)
        perf[k] = {"rmse": float(root_mean_squared_error(y_te, pr)),
                   "mae": float(mean_absolute_error(y_te, pr)), "r2": float(r2_score(y_te, pr))}

    rng = np.random.default_rng(seed)
    bgs = rng.choice(len(Xtr), base.N_BG_SHAP, replace=False)
    bgp = rng.choice(len(Xtr), base.N_BG_PDP, replace=False)
    ev = rng.choice(len(Xte), base.N_EVAL, replace=False)
    Xbs, Xbp, Xev = Xtr[bgs], Xtr[bgp], Xte[ev]

    texp = shap.TreeExplainer(xm, data=X_tr.iloc[bgs], feature_perturbation="interventional")
    phi_x = np.asarray(texp.shap_values(X_te.iloc[ev]), np.float64)
    phi_e = base.ebm_exact_shap(em, Xev, Xbs)

    xo, eo = xf(Xev), ef(Xev)
    ss_by_radius = {}
    for rad in RADII:
        noise = np.random.default_rng(seed + 1000).normal(0, rad * sd, size=(base.N_PERTURB, base.N_EVAL, p))
        Xp = (Xev[None] + noise).reshape(-1, p)
        pphi_x = np.asarray(texp.shap_values(pd.DataFrame(Xp, columns=FEATURES)), np.float64).reshape(base.N_PERTURB, base.N_EVAL, p)
        pphi_e = base.ebm_exact_shap(em, Xp, Xbs).reshape(base.N_PERTURB, base.N_EVAL, p)
        ss_by_radius[str(rad)] = {
            "XGBoost": base.compute_shap_metrics_from_arrays(phi_x, list(pphi_x), xo, list(xf(Xp).reshape(base.N_PERTURB, -1))),
            "EBM": base.compute_shap_metrics_from_arrays(phi_e, list(pphi_e), eo, list(ef(Xp).reshape(base.N_PERTURB, -1))),
        }
        for d in ss_by_radius[str(rad)].values():
            for key in ("obs_max_sens", "obs_mean_rho", "obs_ret"):
                d.pop(key, None)
    ss = ss_by_radius[str(RADII[0])]
    top1 = {k: {FEATURES[j]: float(100 * np.mean(np.argmax(np.abs(ph), 1) == j)) for j in range(p)}
            for k, ph in (("XGBoost", phi_x), ("EBM", phi_e))}

    flip = {}
    for k, fn, ph in (("XGBoost", xf, phi_x), ("EBM", ef, phi_e)):
        r = np.random.default_rng(seed + 3000)
        flip[k] = {"median": base.compute_shap_flipping(fn, Xev, ph, med, r),
                   "mean": base.compute_shap_flipping(fn, Xev, ph, mean, r)}

    grids = [np.linspace(*np.percentile(Xtr[:, j], [5, 95]), base.PDP_GRID_POINTS) for j in range(p)]
    def pdp_stab(fn, curves, rad):
        prng = np.random.default_rng(seed + 2000)
        bg_perts = [Xbp + prng.normal(0, rad * sd, size=Xbp.shape) for _ in range(base.N_PERTURB)]
        from scipy.stats import spearmanr
        imp = np.std(curves, axis=1, ddof=1)
        rh, rt, dev = [], [], []
        for b in bg_perts:
            pc = base.compute_pdp_curves(fn, b, grids)
            pi = np.std(pc, axis=1, ddof=1)
            rh.append(float(spearmanr(imp, pi)[0])); rt.append(float(np.argmax(pi) == np.argmax(imp)))
            dev.append(float(np.mean(np.abs(pc - curves))))
        return {"mean_spearman": float(np.mean(rh)), "top1_retention_pct": 100 * float(np.mean(rt)),
                "mean_curve_deviation": float(np.mean(dev)),
                "per_feature_imp": {c: float(imp[j]) for j, c in enumerate(FEATURES)}}

    out_pdp, out_sp = {}, {}
    for k, fn, ph, mdl in (("XGBoost", xf, phi_x, None), ("EBM", ef, phi_e, em)):
        curves = base.compute_pdp_curves(fn, Xbp, grids)
        sh_sp, pd_sp, _ = base.compute_sparsity(ph, curves, FEATURES)
        out_pdp[k] = {**pdp_stab(fn, curves, RADII[0]), "sparsity": pd_sp, "upsilon": upsilon_suite(fn, Xte, Xbp, FEATURES, mdl),
                      "stability_by_radius": {str(r): pdp_stab(fn, curves, r) for r in RADII[1:]}}
        out_sp[k] = sh_sp

    # Efficiency (s = 42 only): clean median of 5 repeats at n = 200
    timing = {}
    if seed == 42:
        def med_time(fn_, reps=5):
            ts = []
            for _ in range(reps):
                t1 = time.perf_counter(); fn_(); ts.append(time.perf_counter() - t1)
            return float(np.median(ts))
        texp_path = shap.TreeExplainer(xm)
        timing = {
            "XGBoost_interventional_treeshap_s": med_time(lambda: texp.shap_values(X_te.iloc[ev])),
            "XGBoost_path_treeshap_s": med_time(lambda: texp_path.shap_values(X_te.iloc[ev])),
            "EBM_closed_form_shap_s": med_time(lambda: base.ebm_exact_shap(em, Xev, Xbs)),
            "XGBoost_pdp_s": med_time(lambda: base.compute_pdp_curves(xf, Xbp, grids)),
            "EBM_pdp_s": med_time(lambda: base.compute_pdp_curves(ef, Xbp, grids)),
        }
        # Permutation-SHAP estimator-noise audit on unperturbed inputs (20 seeds, max_evals = 4p+1)
        me = 4 * p + 1
        noise_audit = {}
        for k, fn, exact_phi in (("XGBoost", xf, phi_x), ("EBM", ef, phi_e)):
            t1 = time.perf_counter()
            ref = base.compute_perm_shap(fn, Xbs, Xev, seed=0, max_evals=me)
            perm_time = time.perf_counter() - t1
            reps = [base.compute_perm_shap(fn, Xbs, Xev, seed=sd_, max_evals=me) for sd_ in range(1, 21)]
            m_ = base.compute_shap_metrics_from_arrays(ref, reps, None, None)
            noise_audit[k] = {"max_evals": me, "noise_sens_max": m_["mean_max_sensitivity"],
                              "noise_spearman": m_["mean_spearman"], "noise_top1_pct": m_["top1_retention_pct"],
                              "mae_vs_exact": float(np.mean(np.abs(ref - exact_phi))), "perm_time_s": perm_time}
        timing["perm_noise_audit"] = noise_audit
    res = {"seed": seed, "performance": perf,
           "exact_shap": {k: {**ss[k], "sparsity": out_sp[k], "flipping": flip[k], "top1_share_pct": top1[k],
                              "by_radius": {r: ss_by_radius[r][k] for r in ss_by_radius}} for k in ss},
           "timing_s42": timing,
           "pdp": out_pdp, "ebm_interaction_terms": [[FEATURES[i] for i in t] for t in em.term_features_ if len(t) == 2],
           "elapsed_s": time.perf_counter() - t0}
    print(f"[bike s={seed}] {res['elapsed_s']:.0f}s R2 XGB={perf['XGBoost']['r2']:.4f} EBM={perf['EBM']['r2']:.4f} | "
          f"SENS XGB={ss['XGBoost']['mean_max_sensitivity']:.3f} EBM={ss['EBM']['mean_max_sensitivity']:.3f} | "
          f"rho XGB={ss['XGBoost']['mean_spearman']:.4f} EBM={ss['EBM']['mean_spearman']:.4f}", flush=True)
    return res


def paired_summary(refits):
    """Paired EBM - XGBoost 95% t-intervals across refits (df = n - 1)."""
    get = {
        "r2": lambda r, m: r["performance"][m]["r2"],
        "rmse": lambda r, m: r["performance"][m]["rmse"],
        "shap_sens_max": lambda r, m: r["exact_shap"][m]["mean_max_sensitivity"],
        "shap_spearman": lambda r, m: r["exact_shap"][m]["mean_spearman"],
        "shap_top1_pct": lambda r, m: r["exact_shap"][m]["top1_retention_pct"],
        "srg_median": lambda r, m: r["exact_shap"][m]["flipping"]["median"]["srg_delta"],
        "srg_mean": lambda r, m: r["exact_shap"][m]["flipping"]["mean"]["srg_delta"],
        "shap_k90": lambda r, m: r["exact_shap"][m]["sparsity"]["t90"],
        "pdp_curve_dev": lambda r, m: r["pdp"][m]["mean_curve_deviation"],
        "pdp_joint_upsilon": lambda r, m: r["pdp"][m]["upsilon"]["joint"],
        "pdp_upsilon_hr": lambda r, m: r["pdp"][m]["upsilon"]["univariate"]["hr"],
        "pdp_upsilon_temp": lambda r, m: r["pdp"][m]["upsilon"]["univariate"]["temp"],
        "pdp_spearman": lambda r, m: r["pdp"][m]["mean_spearman"],
        "pdp_k90": lambda r, m: r["pdp"][m]["sparsity"]["t90"],
    }
    for rad in RADII[1:]:
        rk = str(rad)
        get[f"shap_sens_max@{rk}"] = lambda r, m, rk=rk: r["exact_shap"][m]["by_radius"][rk]["mean_max_sensitivity"]
        get[f"shap_spearman@{rk}"] = lambda r, m, rk=rk: r["exact_shap"][m]["by_radius"][rk]["mean_spearman"]
        get[f"shap_top1_pct@{rk}"] = lambda r, m, rk=rk: r["exact_shap"][m]["by_radius"][rk]["top1_retention_pct"]
        get[f"pdp_curve_dev@{rk}"] = lambda r, m, rk=rk: r["pdp"][m]["stability_by_radius"][rk]["mean_curve_deviation"]
    n = len(refits)
    out = {}
    for name, g in get.items():
        x = np.array([g(r, "XGBoost") for r in refits]); e = np.array([g(r, "EBM") for r in refits])
        d = e - x
        half = float(student_t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        out[name] = {"xgb_mean": float(x.mean()), "ebm_mean": float(e.mean()), "diff_mean": float(d.mean()),
                     "ci_low": float(d.mean() - half), "ci_high": float(d.mean() + half),
                     "ebm_lower_count": int(np.sum(e < x))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="hour.csv")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--out", default="results_bike_sharing.json")
    ap.add_argument("--radii", default=None, help="comma list, e.g. 0.01 (default 0.01,0.05,0.10)")
    ap.add_argument("--xgb-tree-method", default="exact", choices=["hist", "exact"],
                    help="exact = midpoint split thresholds (tie-artifact control)")
    a = ap.parse_args()
    if a.radii:
        RADII[:] = [float(x) for x in a.radii.split(",")]
    if a.xgb_tree_method:
        base.XGB_PARAMS["tree_method"] = a.xgb_tree_method
    seeds = list(range(int(a.seeds.split("-")[0]), int(a.seeds.split("-")[1]) + 1)) if "-" in a.seeds else [int(a.seeds)]
    df = pd.read_csv(a.data)
    refits = [run_refit(df, s) for s in seeds]
    out = {"dataset": "UCI Bike Sharing (hourly), Fanaee-T 2013, doi:10.24432/C5W894",
           "n_rows": int(len(df)), "features": FEATURES, "target": TARGET,
           "dropped": {"instant": "id", "dteday": "id", "casual": "leakage", "registered": "leakage", "atemp": "r=0.988 with temp"},
           "xgb_params": base.XGB_PARAMS, "ebm_params": base.EBM_PARAMS, "radii": RADII,
           "refits": refits, "summary": paired_summary(refits)}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
