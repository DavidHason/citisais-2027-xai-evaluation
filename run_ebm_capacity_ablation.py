#!/usr/bin/env python3
"""
EBM capacity ablation (s = 42): which setting of the equal-budget EBM drives its loss of
explanation robustness? Starting from the re-tuned configuration, each setting is reverted
to its original value one at a time; exact SHAP max-sensitivity, Spearman rho and top-1
retention (1% SD noise, 20 perturbations, n_eval = 200, bg = 100) and test R^2 are reported.
XGBoost (unchanged) is included as the reference. A one-split Bike Sharing check repeats
original vs re-tuned EBM.

Usage: python3 run_ebm_capacity_ablation.py --ca california_housing.csv --bike hour.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

import run_extended_analysis as base

ORIG = dict(base.EBM_PARAMS)


def robustness(predict_fn, phi_fn, X_tr, X_te, seed=42):
    rng = np.random.default_rng(seed)
    Xtr, Xte = X_tr.to_numpy(float), X_te.to_numpy(float)
    bgs = rng.choice(len(Xtr), base.N_BG_SHAP, replace=False)
    _ = rng.choice(len(Xtr), base.N_BG_PDP, replace=False)  # keep RNG stream aligned with main pipeline
    ev = rng.choice(len(Xte), base.N_EVAL, replace=False)
    sd = X_tr.std(ddof=1).to_numpy()
    Xev = Xte[ev]
    phi = phi_fn(Xev, Xtr[bgs])
    noise = np.random.default_rng(seed + 1000).normal(0, base.NOISE_FRAC * sd, size=(base.N_PERTURB, base.N_EVAL, Xte.shape[1]))
    Xp = (Xev[None] + noise).reshape(-1, Xte.shape[1])
    pphi = phi_fn(Xp, Xtr[bgs]).reshape(base.N_PERTURB, base.N_EVAL, -1)
    m = base.compute_shap_metrics_from_arrays(phi, list(pphi), predict_fn(Xev), list(predict_fn(Xp).reshape(base.N_PERTURB, -1)))
    return {k: m[k] for k in ("mean_max_sensitivity", "mean_spearman", "top1_retention_pct", "mean_max_pred_change")}


def eval_ebm(params, X_tr, X_te, y_tr, y_te):
    em = ExplainableBoostingRegressor(**params, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    fn = base.make_ebm_predict_fn(em)
    out = robustness(fn, lambda A, B: base.ebm_exact_shap(em, A, B), X_tr, X_te)
    out["r2"] = float(r2_score(y_te, fn(X_te.to_numpy(float))))
    out["n_pairwise_terms"] = int(sum(len(t) == 2 for t in em.term_features_))
    return out


def eval_xgb(X_tr, X_te, y_tr, y_te, tree_method=None):
    params = dict(base.XGB_PARAMS)
    if tree_method:
        params["tree_method"] = tree_method
    xm = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    fn = base.make_xgb_predict_fn(xm)
    cols = list(X_tr.columns)

    def phi_fn(A, B):
        te = shap.TreeExplainer(xm, data=pd.DataFrame(B, columns=cols), feature_perturbation="interventional")
        return np.asarray(te.shap_values(pd.DataFrame(A, columns=cols)), float)

    out = robustness(fn, phi_fn, X_tr, X_te)
    out["r2"] = float(r2_score(y_te, fn(X_te.to_numpy(float))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ca", default="california_housing.csv")
    ap.add_argument("--bike", default="hour.csv")
    ap.add_argument("--tuning", default="ebm_tuning_75fits.json")
    ap.add_argument("--out", default="ebm_capacity_ablation.json")
    a = ap.parse_args()
    tuned = json.loads(Path(a.tuning).read_text())["best"]["config"]
    res = {"original_config": ORIG, "tuned_config": tuned, "california": {}, "bike": {}}

    df = pd.read_csv(a.ca)
    F = [c for c in df.columns if c != "MedHouseVal"]
    X_tr, X_te, y_tr, y_te = train_test_split(df[F], df["MedHouseVal"].values, test_size=0.2, random_state=42)
    variants = {"tuned": tuned, "original": ORIG}
    revert = {"interactions": ["interactions"], "max_leaves": ["max_leaves"],
              "min_samples_leaf": ["min_samples_leaf"], "learning_rate+max_rounds": ["learning_rate", "max_rounds"]}
    for name, keys in revert.items():
        variants[f"tuned_revert_{name}"] = {**tuned, **{k: ORIG[k] for k in keys}}
    res["california"]["XGBoost"] = eval_xgb(X_tr, X_te, y_tr, y_te)
    print("CA XGBoost", res["california"]["XGBoost"], flush=True)
    for name, p in variants.items():
        res["california"][name] = {"params": p, **eval_ebm(p, X_tr, X_te, y_tr, y_te)}
        print("CA", name, {k: round(v, 4) for k, v in res["california"][name].items() if k != "params"}, flush=True)
        Path(a.out).write_text(json.dumps(res, indent=2))

    import run_bike_sharing_analysis as bk
    dfb = pd.read_csv(a.bike)
    X_tr, X_te, y_tr, y_te = train_test_split(dfb[bk.FEATURES], dfb[bk.TARGET].values.astype(float), test_size=0.2, random_state=42)
    res["bike"]["XGBoost_midpoint"] = eval_xgb(X_tr, X_te, y_tr, y_te, tree_method="exact")
    print("BIKE XGBoost", res["bike"]["XGBoost_midpoint"], flush=True)
    for name in ("original", "tuned"):
        res["bike"][name] = {"params": variants[name], **eval_ebm(variants[name], X_tr, X_te, y_tr, y_te)}
        print("BIKE", name, {k: round(v, 4) for k, v in res["bike"][name].items() if k != "params"}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
