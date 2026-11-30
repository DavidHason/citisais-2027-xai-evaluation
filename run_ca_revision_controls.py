#!/usr/bin/env python3
"""
California Housing revision controls (Revisions 2 and 3a), reusing run_extended_analysis.py.

  tune      Equal-budget EBM re-tuning: 15 random configurations x 5 folds = 75 fits on the
            s = 42 training split (matching XGBoost's 75-fit budget), over an expanded space
            that contains the original EBM grid.
  refits    Ten full refits (s = 42..51) of the complete exact-SHAP/PDP protocol with either
            the re-tuned EBM (--ebm tuned) or XGBoost with midpoint split thresholds
            (--xgb-tree-method exact; tie-artifact control). Paired EBM - XGBoost t-intervals.
  fairness  Spatial-proxy disparity audit over ten refits with the original hyperparameters:
            favourable-outcome ratio (prediction above the training median value) between
            regions vs. the observed ratio, error parity, signed residual gap, share of exact
            SHAP attribution assigned to Latitude/Longitude, and a location-blind ablation.

Usage:
  python3 run_ca_revision_controls.py tune      --data california_housing.csv
  python3 run_ca_revision_controls.py refits    --data california_housing.csv --ebm tuned
  python3 run_ca_revision_controls.py refits    --data california_housing.csv --xgb-tree-method exact
  python3 run_ca_revision_controls.py fairness  --data california_housing.csv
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
from sklearn.model_selection import KFold, ParameterSampler, train_test_split

import run_extended_analysis as base

TARGET = "MedHouseVal"
SEEDS = list(range(42, 52))

EBM_SPACE = {
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.10],
    "max_leaves": [3, 5, 7],
    "min_samples_leaf": [2, 5, 10, 20],
    "max_rounds": [150, 500, 1000],
    "interactions": [10, 15],
}


def paired(xs, es):
    x, e = np.asarray(xs, float), np.asarray(es, float)
    d = e - x
    n = len(d)
    half = float(student_t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"xgb_mean": float(x.mean()), "ebm_mean": float(e.mean()), "diff_mean": float(d.mean()),
            "ci_low": float(d.mean() - half), "ci_high": float(d.mean() + half), "ebm_lower_count": int(np.sum(e < x)),
            "n": n}


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c != TARGET]
    return df, feats


# ----------------------------------------------------------------------------------------------
def cmd_tune(a):
    df, feats = load(a.data)
    X_tr, _, y_tr, _ = train_test_split(df[feats], df[TARGET].values, test_size=0.20, random_state=42)
    configs = list(ParameterSampler(EBM_SPACE, n_iter=15, random_state=2027))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    t0 = time.perf_counter()
    for ci, cfg in enumerate(configs):
        rmses = []
        for tr_i, va_i in kf.split(X_tr):
            m = ExplainableBoostingRegressor(**cfg, random_state=42, n_jobs=-1)
            m.fit(X_tr.iloc[tr_i], y_tr[tr_i])
            rmses.append(float(root_mean_squared_error(y_tr[va_i], m.predict(X_tr.iloc[va_i]))))
        rows.append({"config": {k: (float(v) if isinstance(v, float) else int(v)) for k, v in cfg.items()},
                     "cv_rmse_mean": float(np.mean(rmses)), "cv_rmse_sd": float(np.std(rmses, ddof=1))})
        print(f"[tune {ci + 1}/15] {cfg} -> CV RMSE {np.mean(rmses):.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    # Original configuration under the same 5-fold CV for a like-for-like reference
    rm = []
    for tr_i, va_i in kf.split(X_tr):
        m = ExplainableBoostingRegressor(**base.EBM_PARAMS, random_state=42, n_jobs=-1).fit(X_tr.iloc[tr_i], y_tr[tr_i])
        rm.append(float(root_mean_squared_error(y_tr[va_i], m.predict(X_tr.iloc[va_i]))))
    best = min(rows, key=lambda r: r["cv_rmse_mean"])
    out = {"search_space": EBM_SPACE, "n_configs": 15, "n_folds": 5, "n_fits": 75,
           "original_config": base.EBM_PARAMS, "original_cv_rmse_mean": float(np.mean(rm)),
           "trials": rows, "best": best, "elapsed_s": time.perf_counter() - t0}
    Path(a.out or "ebm_tuning_75fits.json").write_text(json.dumps(out, indent=2))
    print("BEST", best, "original CV RMSE", np.mean(rm))


# ----------------------------------------------------------------------------------------------
def cmd_refits(a):
    base.DATA_PATH = Path(a.data).resolve()
    tag = []
    if a.ebm == "tuned":
        best = json.loads(Path(a.tuning).read_text())["best"]["config"]
        base.EBM_PARAMS.clear()
        base.EBM_PARAMS.update(best)
        tag.append("ebm_tuned")
    if a.xgb_tree_method:
        base.XGB_PARAMS["tree_method"] = a.xgb_tree_method
        tag.append(f"xgb_{a.xgb_tree_method}")
    refits = [base.run_single_refit(s) for s in SEEDS]
    g = lambda f: paired([f(r, "XGBoost") for r in refits], [f(r, "EBM") for r in refits])
    summ = {
        "r2": g(lambda r, m: r["performance"][m]["r2"]),
        "rmse": g(lambda r, m: r["performance"][m]["rmse"]),
        "shap_sens_max": g(lambda r, m: r["exact_shap"][m]["mean_max_sensitivity"]),
        "shap_spearman": g(lambda r, m: r["exact_shap"][m]["mean_spearman"]),
        "shap_top1_pct": g(lambda r, m: r["exact_shap"][m]["top1_retention_pct"]),
        "srg_median": g(lambda r, m: r["exact_shap"][m]["flipping"]["median"]["srg_delta"]),
        "srg_mean": g(lambda r, m: r["exact_shap"][m]["flipping"]["mean"]["srg_delta"]),
        "shap_k90": g(lambda r, m: r["exact_shap"][m]["sparsity"]["t90"]),
        "pdp_curve_dev": g(lambda r, m: r["pdp"][m]["mean_curve_deviation"]),
        "pdp_upsilon_medinc": g(lambda r, m: r["pdp"][m]["upsilon"]["univariate"]["MedInc"]),
        "pdp_upsilon_lat": g(lambda r, m: r["pdp"][m]["upsilon"]["univariate"]["Latitude"]),
        "pdp_upsilon_joint": g(lambda r, m: r["pdp"][m]["upsilon"]["joint_lat_lon"]),
    }
    for r in refits:
        r.pop("extra_s42", None)
        for m in ("XGBoost", "EBM"):
            r["exact_shap"][m]["flipping"] = {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_curve")}
                                              for k, v in r["exact_shap"][m]["flipping"].items()}
    out = {"variant": "+".join(tag) or "original", "xgb_params": base.XGB_PARAMS, "ebm_params": base.EBM_PARAMS,
           "summary": summ, "refits": refits}
    Path(a.out or f"ca_refits_{out['variant']}.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------------------------
def group_metrics(y, pred, grp, tau):
    """grp: boolean array; True = group A. Returns ratios A/B (and differences)."""
    fav = pred > tau
    fav_obs = y > tau
    ra, rb = fav[grp].mean(), fav[~grp].mean()
    oa, ob = fav_obs[grp].mean(), fav_obs[~grp].mean()
    res = pred - y
    return {
        "fav_rate_A": float(ra), "fav_rate_B": float(rb), "fav_ratio_pred": float(min(ra, rb) / max(ra, rb)),
        "obs_rate_A": float(oa), "obs_rate_B": float(ob), "fav_ratio_obs": float(min(oa, ob) / max(oa, ob)),
        "mae_A": float(np.mean(np.abs(res[grp]))), "mae_B": float(np.mean(np.abs(res[~grp]))),
        "mae_ratio": float(np.mean(np.abs(res[grp])) / np.mean(np.abs(res[~grp]))),
        "signed_resid_A": float(res[grp].mean()), "signed_resid_B": float(res[~grp].mean()),
        "signed_resid_gap": float(res[grp].mean() - res[~grp].mean()),
    }


def cmd_fairness(a):
    df, feats = load(a.data)
    lat_i, lon_i = feats.index("Latitude"), feats.index("Longitude")
    blind = [c for c in feats if c not in ("Latitude", "Longitude")]
    refits = []
    for s in SEEDS:
        t0 = time.perf_counter()
        X_tr, X_te, y_tr, y_te = train_test_split(df[feats], df[TARGET].values, test_size=0.20, random_state=s)
        tau = float(np.median(y_tr))
        lat_med, lon_med = float(X_tr["Latitude"].median()), float(X_tr["Longitude"].median())
        parts = {
            "north_vs_south": (X_te["Latitude"].values > lat_med),
            "coastal_west_vs_inland_east": (X_te["Longitude"].values < lon_med),
        }
        res = {"seed": s, "tau_median_value": tau}
        rng = np.random.default_rng(s)
        ev = rng.choice(len(X_te), 1000, replace=False)
        bg = rng.choice(len(X_tr), base.N_BG_SHAP, replace=False)
        for variant, cols in (("full", feats), ("location_blind", blind)):
            xm = xgb.XGBRegressor(**base.XGB_PARAMS, random_state=s, n_jobs=-1).fit(X_tr[cols], y_tr)
            em = ExplainableBoostingRegressor(**base.EBM_PARAMS, random_state=s, n_jobs=-1).fit(X_tr[cols], y_tr)
            for name, mdl in (("XGBoost", xm), ("EBM", em)):
                pred = np.asarray(mdl.predict(X_te[cols]), float)
                entry = {"r2": float(r2_score(y_te, pred)), "rmse": float(root_mean_squared_error(y_te, pred))}
                for pn, gmask in parts.items():
                    entry[pn] = group_metrics(y_te, pred, gmask, tau)
                if variant == "full":
                    Xev, Xbg = X_te.iloc[ev], X_tr.iloc[bg]
                    if name == "XGBoost":
                        phi = np.asarray(shap.TreeExplainer(xm, data=Xbg, feature_perturbation="interventional")
                                         .shap_values(Xev), float)
                    else:
                        phi = base.ebm_exact_shap(em, Xev.to_numpy(float), Xbg.to_numpy(float))
                    ab = np.abs(phi)
                    share = (ab[:, lat_i] + ab[:, lon_i]) / ab.sum(axis=1)
                    top1 = np.argmax(ab, axis=1)
                    loc_top1 = (top1 == lat_i) | (top1 == lon_i)
                    entry["loc_attr_share_mean"] = float(share.mean())
                    entry["loc_top1_pct"] = float(100 * loc_top1.mean())
                    for pn, gmask in parts.items():
                        gm = gmask[ev]
                        entry[pn]["loc_attr_share_A"] = float(share[gm].mean())
                        entry[pn]["loc_attr_share_B"] = float(share[~gm].mean())
                res.setdefault(variant, {})[name] = entry
        refits.append(res)
        print(f"[fair s={s}] {time.perf_counter() - t0:.0f}s "
              f"NS ratio pred XGB={res['full']['XGBoost']['north_vs_south']['fav_ratio_pred']:.3f} "
              f"EBM={res['full']['EBM']['north_vs_south']['fav_ratio_pred']:.3f} "
              f"obs={res['full']['XGBoost']['north_vs_south']['fav_ratio_obs']:.3f}", flush=True)

    summ = {}
    for variant in ("full", "location_blind"):
        summ[variant] = {}
        pick = lambda f: paired([f(r[variant]["XGBoost"]) for r in refits], [f(r[variant]["EBM"]) for r in refits])
        summ[variant]["r2"] = pick(lambda e: e["r2"])
        for pn in ("north_vs_south", "coastal_west_vs_inland_east"):
            summ[variant][pn] = {k: pick(lambda e, k=k: e[pn][k]) for k in
                                 ("fav_ratio_pred", "fav_ratio_obs", "mae_ratio", "signed_resid_gap")}
            if variant == "full":
                for k in ("loc_attr_share_A", "loc_attr_share_B"):
                    summ[variant][pn][k] = pick(lambda e, k=k: e[pn][k])
        if variant == "full":
            summ[variant]["loc_attr_share_mean"] = pick(lambda e: e["loc_attr_share_mean"])
            summ[variant]["loc_top1_pct"] = pick(lambda e: e["loc_top1_pct"])
    out = {"definition": {
        "favourable_outcome": "predicted MedHouseVal above the training-split median",
        "fav_ratio": "min(rate_A, rate_B) / max(rate_A, rate_B); 1 = parity, < 0.8 fails four-fifths rule",
        "groups": "split at training medians: Latitude (north vs south), Longitude (west/coastal vs east/inland)",
        "note": "No protected attribute exists in California Housing; location is audited as a proxy only."},
        "summary": summ, "refits": refits}
    Path(a.out or "ca_fairness_audit.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "refits", "fairness"])
    ap.add_argument("--data", default="california_housing.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ebm", default="original", choices=["original", "tuned"])
    ap.add_argument("--tuning", default="ebm_tuning_75fits.json")
    ap.add_argument("--xgb-tree-method", default=None, choices=[None, "hist", "exact"])
    a = ap.parse_args()
    {"tune": cmd_tune, "refits": cmd_refits, "fairness": cmd_fairness}[a.cmd](a)


if __name__ == "__main__":
    main()
