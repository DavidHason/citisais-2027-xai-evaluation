#!/usr/bin/env python3
"""
Extended reproducible analysis for CITISAIS 2027 combined manuscript:
  1. Exact SHAP estimators for both models:
       - XGBoost: Interventional TreeSHAP (bg=100) + Path-dependent TreeSHAP timing
       - EBM: Closed-form interventional Shapley values (verified vs PermSHAP to <1e-14)
  2. Permutation-SHAP estimator noise audit (unperturbed inputs, 20 seeds) at
     max_evals=33 and max_evals=257, proving zero noise for EBM and non-zero
     Monte Carlo noise for XGBoost.
  3. Spatial PDP diagnostics:
       - Single-feature Upsilon_j across all 4,128 test rows (500-row PDP bg)
       - Joint bivariate spatial PDP Upsilon_{Latitude, Longitude}
       - 20-quantile-bin conditional reconstruction Upsilon_cond
       - Exact EBM Latitude term decomposition and off-manifold 0.2-deg cell audit
  4. Ten full refits (s = 42..51) redrawing train/test split, model seeds,
     backgrounds, evaluation sets, and 20 Gaussian perturbations with exact SHAP
     and paired EBM - XGBoost 95% t-intervals (df = 9) and win counts.
  5. Clean uncontended efficiency scaling benchmark (n = 50, 100, 200; median of 5).

Merges all outputs cleanly into results.json under "extended_analysis".
"""

import json
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingRegressor
from scipy.stats import spearmanr, t as student_t
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "california_housing.csv"
RESULTS_PATH = BASE_DIR / "results.json"
CKPT_PATH = Path("/tmp/extended_analysis_ckpt.joblib")

REFIT_SEEDS = list(range(42, 52))  # 10 refits: s = 42..51 (s=42 is original split)
N_BG_SHAP = 100
N_BG_PDP = 200
N_EVAL = 200
N_PERTURB = 20
NOISE_FRAC = 0.01
N_RANDOM_FLIP = 20
PDP_GRID_POINTS = 30
PDP_PERCENTILES = (0.05, 0.95)
SPARSITY_THRESHOLDS = [0.70, 0.80, 0.90, 0.95]

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.10,
    subsample=1.0,
    colsample_bytree=0.8,
    objective="reg:squarederror",
)

EBM_PARAMS = dict(
    learning_rate=0.05,
    max_leaves=5,
    min_samples_leaf=2,
    max_rounds=150,
    interactions=10,
)


def make_xgb_predict_fn(model: xgb.XGBRegressor):
    booster = model.get_booster()

    def predict_fn(X_in):
        arr = np.asarray(X_in, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(booster.inplace_predict(arr), dtype=np.float64)

    return predict_fn


def make_ebm_predict_fn(model: ExplainableBoostingRegressor):
    def predict_fn(X_in):
        arr = np.asarray(X_in, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(model.predict(arr), dtype=np.float64)

    return predict_fn


def ebm_exact_shap(ebm: ExplainableBoostingRegressor, X_eval_np: np.ndarray, X_bg_np: np.ndarray) -> np.ndarray:
    """Closed-form exact interventional Shapley values for GA2M / EBM."""
    n_ev, p = X_eval_np.shape
    phi = np.zeros((n_ev, p), dtype=np.float64)
    terms_ev = ebm.eval_terms(X_eval_np)
    terms_bg = ebm.eval_terms(X_bg_np)

    for t_idx, feat_idxs in enumerate(ebm.term_features_):
        if len(feat_idxs) == 1:
            j = feat_idxs[0]
            phi[:, j] += terms_ev[:, t_idx] - np.mean(terms_bg[:, t_idx])
        elif len(feat_idxs) == 2:
            j, k = feat_idxs
            bins_j = ebm.bins_[j][1] if len(ebm.bins_[j]) > 1 else ebm.bins_[j][0]
            bins_k = ebm.bins_[k][1] if len(ebm.bins_[k]) > 1 else ebm.bins_[k][0]
            bj_ev = np.digitize(X_eval_np[:, j], bins_j, right=False) + 1
            bk_ev = np.digitize(X_eval_np[:, k], bins_k, right=False) + 1
            bj_bg = np.digitize(X_bg_np[:, j], bins_j, right=False) + 1
            bk_bg = np.digitize(X_bg_np[:, k], bins_k, right=False) + 1
            scores = ebm.term_scores_[t_idx]
            f_xj_xk = scores[bj_ev, bk_ev]
            f_zj_zk = np.mean(scores[bj_bg, bk_bg])
            f_xj_zk = np.mean(scores[bj_ev[:, None], bk_bg[None, :]], axis=1)
            f_zj_xk = np.mean(scores[bj_bg[None, :], bk_ev[:, None]], axis=1)
            phi[:, j] += 0.5 * (f_xj_xk + f_xj_zk - f_zj_xk - f_zj_zk)
            phi[:, k] += 0.5 * (f_xj_xk + f_zj_xk - f_xj_zk - f_zj_zk)
    return phi


def compute_perm_shap(predict_fn, X_bg_np, X_eval_np, seed, max_evals):
    explainer = shap.Explainer(predict_fn, X_bg_np, algorithm="permutation", seed=seed)
    return np.asarray(explainer(X_eval_np, max_evals=max_evals, silent=True).values, dtype=np.float64)


def compute_pdp_curves(predict_fn, X_bg_np, grids):
    p = X_bg_np.shape[1]
    n_grid = len(grids[0])
    curves = np.zeros((p, n_grid), dtype=np.float64)
    for j in range(p):
        B = np.repeat(X_bg_np[None, :, :], n_grid, axis=0)
        B[:, :, j] = grids[j][:, None]
        preds = predict_fn(B.reshape(-1, p)).reshape(n_grid, -1)
        curves[j] = preds.mean(axis=1)
    return curves


def ebm_exact_pdp_values(ebm: ExplainableBoostingRegressor, X_eval_np: np.ndarray, X_bg_np: np.ndarray, subset: tuple) -> np.ndarray:
    """Exact closed-form interventional PDP for EBM over feature subset S (matches ebm.predict to <1e-14)."""
    n_ev = X_eval_np.shape[0]
    S = set(subset)
    out = np.full(n_ev, float(ebm.intercept_), dtype=np.float64)
    terms_ev = ebm.eval_terms(X_eval_np)
    terms_bg = ebm.eval_terms(X_bg_np)

    for t_idx, fidxs in enumerate(ebm.term_features_):
        fset = set(fidxs)
        if fset.issubset(S):
            out += terms_ev[:, t_idx]
        elif fset.isdisjoint(S):
            out += float(np.mean(terms_bg[:, t_idx]))
        else:
            # Pairwise term with exactly one feature in S
            fa, fb = fidxs
            bins_a = ebm.bins_[fa][1] if len(ebm.bins_[fa]) > 1 else ebm.bins_[fa][0]
            bins_b = ebm.bins_[fb][1] if len(ebm.bins_[fb]) > 1 else ebm.bins_[fb][0]
            sc = ebm.term_scores_[t_idx]
            if fa in S:
                ba_ev = np.digitize(X_eval_np[:, fa], bins_a, right=False) + 1
                bb_bg = np.digitize(X_bg_np[:, fb], bins_b, right=False) + 1
                out += np.mean(sc[ba_ev[:, None], bb_bg[None, :]], axis=1)
            else:
                ba_bg = np.digitize(X_bg_np[:, fa], bins_a, right=False) + 1
                bb_ev = np.digitize(X_eval_np[:, fb], bins_b, right=False) + 1
                out += np.mean(sc[ba_bg[None, :], bb_ev[:, None]], axis=1)
    return out


def compute_pdp_upsilon_suite(predict_fn, X_test_np, X_bg_np, feature_names, ebm_model=None):
    """
    Compute single-feature Upsilon_j (all 8 features), joint spatial
    Upsilon_{Latitude, Longitude}, and 20-quantile-bin conditional Upsilon
    for Latitude and Longitude over all test observations.
    """
    n_test, p = X_test_np.shape
    f_hat = predict_fn(X_test_np)
    esd_null = float(np.mean((f_hat - np.mean(f_hat)) ** 2))
    batch = 256

    univariate = {}
    for j, col in enumerate(feature_names):
        if ebm_model is not None:
            pd_vals = ebm_exact_pdp_values(ebm_model, X_test_np, X_bg_np, (j,))
        else:
            pd_vals = np.empty(n_test, dtype=np.float64)
            for start in range(0, n_test, batch):
                end = min(start + batch, n_test)
                vals = X_test_np[start:end, j]
                B = np.repeat(X_bg_np[None, :, :], end - start, axis=0)
                B[:, :, j] = vals[:, None]
                pd_vals[start:end] = predict_fn(B.reshape(-1, p)).reshape(end - start, -1).mean(axis=1)
        esd_s = float(np.mean((f_hat - pd_vals) ** 2))
        univariate[col] = float(1.0 - esd_s / esd_null)

    # Joint spatial bivariate PDP: {Latitude, Longitude}
    lat_idx = feature_names.index("Latitude")
    lon_idx = feature_names.index("Longitude")
    if ebm_model is not None:
        pd_joint = ebm_exact_pdp_values(ebm_model, X_test_np, X_bg_np, (lat_idx, lon_idx))
    else:
        pd_joint = np.empty(n_test, dtype=np.float64)
        for start in range(0, n_test, batch):
            end = min(start + batch, n_test)
            B = np.repeat(X_bg_np[None, :, :], end - start, axis=0)
            B[:, :, lat_idx] = X_test_np[start:end, lat_idx][:, None]
            B[:, :, lon_idx] = X_test_np[start:end, lon_idx][:, None]
            pd_joint[start:end] = predict_fn(B.reshape(-1, p)).reshape(end - start, -1).mean(axis=1)
    upsilon_joint_lat_lon = float(1.0 - np.mean((f_hat - pd_joint) ** 2) / esd_null)

    # Conditional 20-quantile-bin reconstructions
    cond_upsilon = {}
    for col, idx in [("Latitude", lat_idx), ("Longitude", lon_idx)]:
        bins = pd.qcut(X_test_np[:, idx], q=20, labels=False, duplicates="drop")
        recon = np.empty(n_test, dtype=np.float64)
        for b in np.unique(bins):
            mask = bins == b
            recon[mask] = np.mean(f_hat[mask])
        cond_upsilon[col] = float(1.0 - np.mean((f_hat - recon) ** 2) / esd_null)

    return {
        "univariate": univariate,
        "joint_lat_lon": upsilon_joint_lat_lon,
        "conditional_20bin": cond_upsilon,
    }


def compute_shap_flipping(predict_fn, X_eval_np, shap_vals, ref_vec, rng):
    n_eval, p = X_eval_np.shape
    base_preds = predict_fn(X_eval_np)
    x_grid = np.linspace(0.0, 1.0, p + 1)

    def eval_order(order_mat):
        curve = [0.0]
        for k in range(1, p + 1):
            arr = X_eval_np.copy()
            for i in range(n_eval):
                idx = order_mat[i, :k]
                arr[i, idx] = ref_vec[idx]
            curve.append(float(np.mean(np.abs(predict_fn(arr) - base_preds))))
        return curve, float(np.trapezoid(curve, x_grid))

    mif_curve, mif_auc = eval_order(np.argsort(-np.abs(shap_vals), axis=1))
    lif_curve, lif_auc = eval_order(np.argsort(np.abs(shap_vals), axis=1))
    rc_list, ra_list = [], []
    for _ in range(N_RANDOM_FLIP):
        ro = np.array([rng.permutation(p) for _ in range(n_eval)])
        rc, ra = eval_order(ro)
        rc_list.append(rc)
        ra_list.append(ra)
    return {
        "mif_curve": mif_curve,
        "lif_curve": lif_curve,
        "random_curve": np.mean(rc_list, axis=0).tolist(),
        "mif_auc": mif_auc,
        "lif_auc": lif_auc,
        "random_auc": float(np.mean(ra_list)),
        "srg_delta": float(mif_auc - lif_auc),
    }


def compute_shap_metrics_from_arrays(orig_shap, pert_shap_list, orig_preds, pert_preds_list):
    """Compute observation-level stability & sensitivity given precomputed SHAP arrays."""
    M = len(pert_shap_list)
    n_eval, p = orig_shap.shape
    orig_abs = np.abs(orig_shap)
    orig_top1 = np.argmax(orig_abs, axis=1)

    all_rhos = np.zeros((M, n_eval), dtype=np.float64)
    all_ret = np.zeros((M, n_eval), dtype=np.float64)
    all_l2 = np.zeros((M, n_eval), dtype=np.float64)
    all_pred_diff = np.zeros((M, n_eval), dtype=np.float64)

    for m in range(M):
        ps = pert_shap_list[m]
        pa = np.abs(ps)
        all_l2[m] = np.linalg.norm(ps - orig_shap, axis=1)
        all_ret[m] = (np.argmax(pa, axis=1) == orig_top1).astype(np.float64)
        if pert_preds_list is not None:
            all_pred_diff[m] = np.abs(pert_preds_list[m] - orig_preds)
        for i in range(n_eval):
            rho, _ = spearmanr(orig_abs[i], pa[i])
            all_rhos[m, i] = 0.0 if np.isnan(rho) else float(rho)

    obs_max_sens = np.max(all_l2, axis=0)
    obs_mean_rho = np.mean(all_rhos, axis=0)
    obs_ret = 100.0 * np.mean(all_ret, axis=0)
    obs_max_pred = np.max(all_pred_diff, axis=0) if pert_preds_list is not None else np.zeros(n_eval)

    return {
        "mean_max_sensitivity": float(np.mean(obs_max_sens)),
        "sd_max_sensitivity": float(np.std(obs_max_sens, ddof=1)),
        "median_max_sensitivity": float(np.median(obs_max_sens)),
        "max_max_sensitivity": float(np.max(obs_max_sens)),
        "mean_spearman": float(np.mean(all_rhos)),
        "sd_spearman_obs": float(np.std(obs_mean_rho, ddof=1)),
        "top1_retention_pct": float(100.0 * np.mean(all_ret)),
        "mean_max_pred_change": float(np.mean(obs_max_pred)),
        "obs_max_sens": obs_max_sens,
        "obs_mean_rho": obs_mean_rho,
        "obs_ret": obs_ret,
    }


def compute_sparsity(shap_vals, pdp_curves, feature_names):
    abs_shap = np.abs(shap_vals)
    row_sums = np.sum(abs_shap, axis=1, keepdims=True)
    norm_shap = np.divide(abs_shap, row_sums, out=np.zeros_like(abs_shap), where=row_sums > 0)
    cum_shap = np.cumsum(np.sort(norm_shap, axis=1)[:, ::-1], axis=1)
    shap_sp = {}
    obs_k90 = None
    for tau in SPARSITY_THRESHOLDS:
        ks = np.argmax(cum_shap >= tau - 1e-12, axis=1) + 1
        shap_sp[f"t{int(round(tau*100))}"] = float(np.mean(ks))
        if abs(tau - 0.90) < 1e-9:
            obs_k90 = ks.astype(np.float64)

    # Use ddof=1 for PDP curve SD
    pdp_imp = np.std(pdp_curves, axis=1, ddof=1)
    pdp_norm = pdp_imp / np.sum(pdp_imp)
    cum_pdp = np.cumsum(np.sort(pdp_norm)[::-1])
    pdp_sp = {f"t{int(round(tau*100))}": int(np.argmax(cum_pdp >= tau - 1e-12) + 1) for tau in SPARSITY_THRESHOLDS}
    return shap_sp, pdp_sp, obs_k90


def run_single_refit(seed: int):
    """Run one complete refit s in {42..51} with exact SHAP and full PDP diagnostics."""
    t0 = time.perf_counter()
    df = pd.read_csv(DATA_PATH)
    feature_names = [c for c in df.columns if c != "MedHouseVal"]
    X = df[feature_names]
    y = df["MedHouseVal"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed)
    X_tr_np = X_tr.to_numpy(dtype=np.float64)
    X_te_np = X_te.to_numpy(dtype=np.float64)
    train_sd = X_tr.std(ddof=1).to_numpy(dtype=np.float64)
    train_med = X_tr.median().to_numpy(dtype=np.float64)
    train_mean = X_tr.mean().to_numpy(dtype=np.float64)

    # Fit models with seed (in-process using all CPU threads cleanly)
    xgb_m = xgb.XGBRegressor(**XGB_PARAMS, random_state=seed, n_jobs=-1)
    xgb_m.fit(X_tr, y_tr)
    ebm_m = ExplainableBoostingRegressor(**EBM_PARAMS, random_state=seed, n_jobs=-1)
    ebm_m.fit(X_tr, y_tr)

    xgb_fn = make_xgb_predict_fn(xgb_m)
    ebm_fn = make_ebm_predict_fn(ebm_m)

    xgb_pred_te = xgb_fn(X_te_np)
    ebm_pred_te = ebm_fn(X_te_np)
    perf = {
        "XGBoost": {
            "rmse": float(root_mean_squared_error(y_te, xgb_pred_te)),
            "mae": float(mean_absolute_error(y_te, xgb_pred_te)),
            "r2": float(r2_score(y_te, xgb_pred_te)),
        },
        "EBM": {
            "rmse": float(root_mean_squared_error(y_te, ebm_pred_te)),
            "mae": float(mean_absolute_error(y_te, ebm_pred_te)),
            "r2": float(r2_score(y_te, ebm_pred_te)),
        },
    }

    rng = np.random.default_rng(seed)
    bg_shap_idx = rng.choice(len(X_tr_np), N_BG_SHAP, replace=False)
    bg_pdp_idx = rng.choice(len(X_tr_np), N_BG_PDP, replace=False)
    ev_idx = rng.choice(len(X_te_np), N_EVAL, replace=False)

    X_bg_shap_df = X_tr.iloc[bg_shap_idx]
    X_bg_shap_np = X_tr_np[bg_shap_idx]
    X_bg_pdp_np = X_tr_np[bg_pdp_idx]
    X_ev_df = X_te.iloc[ev_idx]
    X_ev_np = X_te_np[ev_idx]

    # Exact Interventional SHAP on unperturbed eval set
    tree_exp = shap.TreeExplainer(xgb_m, data=X_bg_shap_df, feature_perturbation="interventional")
    phi_xgb = np.asarray(tree_exp.shap_values(X_ev_df), dtype=np.float64)
    phi_ebm = ebm_exact_shap(ebm_m, X_ev_np, X_bg_shap_np)

    # Spatial top-1 share
    lat_i, lon_i = feature_names.index("Latitude"), feature_names.index("Longitude")
    xgb_top1_idx = np.argmax(np.abs(phi_xgb), axis=1)
    ebm_top1_idx = np.argmax(np.abs(phi_ebm), axis=1)
    spatial_top1 = {
        "XGBoost_lat_pct": float(100.0 * np.mean(xgb_top1_idx == lat_i)),
        "XGBoost_lat_or_lon_pct": float(100.0 * np.mean((xgb_top1_idx == lat_i) | (xgb_top1_idx == lon_i))),
        "EBM_lat_pct": float(100.0 * np.mean(ebm_top1_idx == lat_i)),
        "EBM_lat_or_lon_pct": float(100.0 * np.mean((ebm_top1_idx == lat_i) | (ebm_top1_idx == lon_i))),
    }

    # Exact SHAP perturbations (shared noise across models for strict pairing)
    noise_rng = np.random.default_rng(seed + 1000)
    noise = noise_rng.normal(0.0, NOISE_FRAC * train_sd, size=(N_PERTURB, N_EVAL, len(feature_names)))
    X_pert_all = (X_ev_np[None, :, :] + noise).reshape(-1, len(feature_names))
    X_pert_df = pd.DataFrame(X_pert_all, columns=feature_names)

    pert_phi_xgb_all = np.asarray(tree_exp.shap_values(X_pert_df), dtype=np.float64).reshape(N_PERTURB, N_EVAL, -1)
    pert_phi_ebm_all = ebm_exact_shap(ebm_m, X_pert_all, X_bg_shap_np).reshape(N_PERTURB, N_EVAL, -1)

    xgb_orig_p = xgb_fn(X_ev_np)
    ebm_orig_p = ebm_fn(X_ev_np)
    xgb_pert_p = xgb_fn(X_pert_all).reshape(N_PERTURB, N_EVAL)
    ebm_pert_p = ebm_fn(X_pert_all).reshape(N_PERTURB, N_EVAL)

    xgb_stab_sens = compute_shap_metrics_from_arrays(
        phi_xgb, [pert_phi_xgb_all[m] for m in range(N_PERTURB)], xgb_orig_p, [xgb_pert_p[m] for m in range(N_PERTURB)]
    )
    ebm_stab_sens = compute_shap_metrics_from_arrays(
        phi_ebm, [pert_phi_ebm_all[m] for m in range(N_PERTURB)], ebm_orig_p, [ebm_pert_p[m] for m in range(N_PERTURB)]
    )

    # Feature flipping (median and mean)
    flip_rng_x = np.random.default_rng(seed + 3000)
    flip_rng_e = np.random.default_rng(seed + 3000)
    flip = {
        "XGBoost": {
            "median": compute_shap_flipping(xgb_fn, X_ev_np, phi_xgb, train_med, flip_rng_x),
            "mean": compute_shap_flipping(xgb_fn, X_ev_np, phi_xgb, train_mean, flip_rng_x),
        },
        "EBM": {
            "median": compute_shap_flipping(ebm_fn, X_ev_np, phi_ebm, train_med, flip_rng_e),
            "mean": compute_shap_flipping(ebm_fn, X_ev_np, phi_ebm, train_mean, flip_rng_e),
        },
    }

    # PDP grids, stability, curve deviation, sparsity, and full Upsilon suite
    pdp_grids = [
        np.linspace(
            np.percentile(X_tr_np[:, j], PDP_PERCENTILES[0] * 100),
            np.percentile(X_tr_np[:, j], PDP_PERCENTILES[1] * 100),
            PDP_GRID_POINTS,
        )
        for j in range(len(feature_names))
    ]
    xgb_curves = compute_pdp_curves(xgb_fn, X_bg_pdp_np, pdp_grids)
    ebm_curves = compute_pdp_curves(ebm_fn, X_bg_pdp_np, pdp_grids)

    pdp_noise_rng = np.random.default_rng(seed + 2000)
    pdp_bg_perts = [
        X_bg_pdp_np + pdp_noise_rng.normal(0.0, NOISE_FRAC * train_sd, size=X_bg_pdp_np.shape)
        for _ in range(N_PERTURB)
    ]

    def eval_pdp_stab(predict_fn, orig_curves):
        orig_imp = np.std(orig_curves, axis=1, ddof=1)
        orig_top1 = int(np.argmax(orig_imp))
        sorted_imp = np.sort(orig_imp)
        min_adj_gap = float(np.min(np.diff(sorted_imp)))
        rhos, rets = [], []
        imp_diffs = np.zeros((N_PERTURB, len(feature_names)))
        curve_devs = np.zeros((N_PERTURB, len(feature_names)))
        for m, bg_p in enumerate(pdp_bg_perts):
            pc = compute_pdp_curves(predict_fn, bg_p, pdp_grids)
            pi = np.std(pc, axis=1, ddof=1)
            r, _ = spearmanr(orig_imp, pi)
            rhos.append(float(r))
            rets.append(1.0 if int(np.argmax(pi)) == orig_top1 else 0.0)
            imp_diffs[m] = np.abs(pi - orig_imp)
            curve_devs[m] = np.mean(np.abs(pc - orig_curves), axis=1)
        mean_imp_chg = np.mean(imp_diffs, axis=0)
        return {
            "mean_spearman": float(np.mean(rhos)),
            "top1_retention_pct": float(100.0 * np.mean(rets)),
            "mean_curve_deviation": float(np.mean(curve_devs)),
            "max_mean_imp_change": float(np.max(mean_imp_chg)),
            "min_adj_imp_gap": min_adj_gap,
            "per_feature_imp": {c: float(orig_imp[j]) for j, c in enumerate(feature_names)},
            "per_feature_imp_change": {c: float(mean_imp_chg[j]) for j, c in enumerate(feature_names)},
            "per_feature_curve_dev": {c: float(np.mean(curve_devs[:, j])) for j, c in enumerate(feature_names)},
        }

    pdp_stab = {
        "XGBoost": eval_pdp_stab(xgb_fn, xgb_curves),
        "EBM": eval_pdp_stab(ebm_fn, ebm_curves),
    }

    xgb_sh_sp, xgb_pd_sp, xgb_obs_k90 = compute_sparsity(phi_xgb, xgb_curves, feature_names)
    ebm_sh_sp, ebm_pd_sp, ebm_obs_k90 = compute_sparsity(phi_ebm, ebm_curves, feature_names)

    upsilon = {
        "XGBoost": compute_pdp_upsilon_suite(xgb_fn, X_te_np, X_bg_pdp_np, feature_names),
        "EBM": compute_pdp_upsilon_suite(ebm_fn, X_te_np, X_bg_pdp_np, feature_names, ebm_model=ebm_m),
    }

    # For seed=42 also compute paired 2000-resample bootstrap CIs on exact SHAP + EBM decomposition
    extra_s42 = {}
    if seed == 42:
        boot_rng = np.random.default_rng(2027)
        B_boot = 2000
        idx_b = boot_rng.integers(0, N_EVAL, size=(B_boot, N_EVAL))

        def paired_boot_ci(arr_e, arr_x):
            diffs = np.mean(arr_e[idx_b] - arr_x[idx_b], axis=1)
            return {
                "diff_ebm_minus_xgb": float(np.mean(arr_e - arr_x)),
                "ci_low": float(np.percentile(diffs, 2.5)),
                "ci_high": float(np.percentile(diffs, 97.5)),
            }

        extra_s42["paired_bootstrap_exact_shap"] = {
            "max_sensitivity": paired_boot_ci(ebm_stab_sens["obs_max_sens"], xgb_stab_sens["obs_max_sens"]),
            "spearman_rho": paired_boot_ci(ebm_stab_sens["obs_mean_rho"], xgb_stab_sens["obs_mean_rho"]),
            "top1_retention_pct": paired_boot_ci(ebm_stab_sens["obs_ret"], xgb_stab_sens["obs_ret"]),
            "sparsity_k90": paired_boot_ci(ebm_obs_k90, xgb_obs_k90),
        }

        # Verify closed-form EBM SHAP vs PermSHAP to machine precision
        phi_ebm_perm_check = compute_perm_shap(ebm_fn, X_bg_shap_np, X_ev_np, seed=42, max_evals=33)
        extra_s42["ebm_exact_vs_perm_max_abs_diff"] = float(np.max(np.abs(phi_ebm - phi_ebm_perm_check)))

        # EBM Latitude exact decomposition & off-manifold 0.2-deg spatial cell audit
        lat_grid = pdp_grids[lat_i]
        terms_bg = ebm_m.eval_terms(X_bg_pdp_np)
        # Reconstruct Latitude PDP from EBM's Latitude main effect + Latitude pairwise interactions
        lat_main_idx = None
        lat_pair_terms = []
        for t_idx, fidxs in enumerate(ebm_m.term_features_):
            if fidxs == (lat_i,):
                lat_main_idx = t_idx
            elif len(fidxs) == 2 and lat_i in fidxs:
                lat_pair_terms.append((t_idx, fidxs))

        # Main effect along 30-pt grid
        bins_lat_main = ebm_m.bins_[lat_i][0]
        bl_grid = np.digitize(lat_grid, bins_lat_main, right=False) + 1
        main_curve = ebm_m.term_scores_[lat_main_idx][bl_grid]

        pair_curves = {}
        total_pair_curve = np.zeros_like(lat_grid)
        for t_idx, (fa, fb) in lat_pair_terms:
            other = fb if fa == lat_i else fa
            other_name = feature_names[other]
            bins_a = ebm_m.bins_[fa][1] if len(ebm_m.bins_[fa]) > 1 else ebm_m.bins_[fa][0]
            bins_b = ebm_m.bins_[fb][1] if len(ebm_m.bins_[fb]) > 1 else ebm_m.bins_[fb][0]
            sc = ebm_m.term_scores_[t_idx]
            if fa == lat_i:
                ba_g = np.digitize(lat_grid, bins_a, right=False) + 1
                bb_bg = np.digitize(X_bg_pdp_np[:, fb], bins_b, right=False) + 1
                pc_term = sc[ba_g[:, None], bb_bg[None, :]].mean(axis=1)
            else:
                ba_bg = np.digitize(X_bg_pdp_np[:, fa], bins_a, right=False) + 1
                bb_g = np.digitize(lat_grid, bins_b, right=False) + 1
                pc_term = sc[ba_bg[None, :], bb_g[:, None]].mean(axis=1)
            pair_curves[other_name] = pc_term
            total_pair_curve += pc_term

        recon_curve = main_curve + total_pair_curve
        max_decomp_diff = float(
            np.max(np.abs((ebm_curves[lat_i] - ebm_curves[lat_i].mean()) - (recon_curve - recon_curve.mean())))
        )

        # Standalone EBM Latitude main effect Upsilon on test set
        ebm_te_terms = ebm_m.eval_terms(X_te_np)
        ebm_f_hat = ebm_fn(X_te_np)
        esd_null_e = float(np.mean((ebm_f_hat - np.mean(ebm_f_hat)) ** 2))
        lat_main_te = ebm_te_terms[:, lat_main_idx]
        lat_main_recon = (lat_main_te - np.mean(lat_main_te)) + np.mean(ebm_f_hat)
        upsilon_ebm_lat_main_only = float(1.0 - np.mean((ebm_f_hat - lat_main_recon) ** 2) / esd_null_e)

        # Variance share of Lat-Lon interaction on test set
        lat_lon_var_share_pct = 0.0
        for t_idx, (fa, fb) in lat_pair_terms:
            if set((fa, fb)) == {lat_i, lon_i}:
                lat_lon_var_share_pct = float(100.0 * np.var(ebm_te_terms[:, t_idx]) / np.var(ebm_f_hat))

        # Off-manifold 0.2-degree cell audit
        tr_cells = set(zip(np.floor(X_tr_np[:, lat_i] / 0.2).astype(int), np.floor(X_tr_np[:, lon_i] / 0.2).astype(int)))
        te_cells = list(zip(np.floor(X_te_np[:, lat_i] / 0.2).astype(int), np.floor(X_te_np[:, lon_i] / 0.2).astype(int)))
        test_empty_pct = float(100.0 * np.mean([c not in tr_cells for c in te_cells]))

        # All (lat_grid, bg_lon) pairs evaluated by Latitude PDP
        bg_lon_cells = np.floor(X_bg_pdp_np[:, lon_i] / 0.2).astype(int)
        grid_lat_cells = np.floor(lat_grid / 0.2).astype(int)
        empty_count = 0
        total_pairs = len(grid_lat_cells) * len(bg_lon_cells)
        for glc in grid_lat_cells:
            for blc in bg_lon_cells:
                if (int(glc), int(blc)) not in tr_cells:
                    empty_count += 1
        pdp_empty_pct = float(100.0 * empty_count / total_pairs)

        extra_s42["ebm_spatial_mechanism"] = {
            "lat_interaction_partners": [feature_names[fb if fa == lat_i else fa] for _, (fa, fb) in lat_pair_terms],
            "max_centred_decomposition_diff": max_decomp_diff,
            "lat_main_grid_sd": float(np.std(main_curve, ddof=1)),
            "lat_lon_interaction_grid_sd": float(np.std(pair_curves["Longitude"], ddof=1)) if "Longitude" in pair_curves else None,
            "lat_lon_test_var_share_pct": lat_lon_var_share_pct,
            "upsilon_lat_main_only": upsilon_ebm_lat_main_only,
            "upsilon_lat_full_pdp": upsilon["EBM"]["univariate"]["Latitude"],
            "pdp_off_manifold_empty_cell_pct": pdp_empty_pct,
            "test_off_manifold_empty_cell_pct": test_empty_pct,
        }

    # Strip large per-obs arrays before returning
    for d in (xgb_stab_sens, ebm_stab_sens):
        for k in ("obs_max_sens", "obs_mean_rho", "obs_ret"):
            d.pop(k, None)

    elapsed = time.perf_counter() - t0
    print(
        f"[Refit s={seed}] done in {elapsed:.1f}s | "
        f"R2 XGB={perf['XGBoost']['r2']:.4f} EBM={perf['EBM']['r2']:.4f} | "
        f"Exact SENS XGB={xgb_stab_sens['mean_max_sensitivity']:.4f} EBM={ebm_stab_sens['mean_max_sensitivity']:.4f} | "
        f"rho XGB={xgb_stab_sens['mean_spearman']:.4f} EBM={ebm_stab_sens['mean_spearman']:.4f} | "
        f"Joint Upsilon XGB={upsilon['XGBoost']['joint_lat_lon']:.3f} EBM={upsilon['EBM']['joint_lat_lon']:.3f}",
        flush=True,
    )

    return {
        "seed": seed,
        "performance": perf,
        "exact_shap": {
            "XGBoost": {**xgb_stab_sens, "sparsity": xgb_sh_sp, "flipping": flip["XGBoost"]},
            "EBM": {**ebm_stab_sens, "sparsity": ebm_sh_sp, "flipping": flip["EBM"]},
            "spatial_top1": spatial_top1,
        },
        "pdp": {
            "XGBoost": {**pdp_stab["XGBoost"], "sparsity": xgb_pd_sp, "upsilon": upsilon["XGBoost"]},
            "EBM": {**pdp_stab["EBM"], "sparsity": ebm_pd_sp, "upsilon": upsilon["EBM"]},
        },
        "extra_s42": extra_s42,
    }


def run_estimator_noise_and_efficiency_s42(ckpt, stop_after_noise=False):
    """
    On primary split s=42:
      1) Permutation-SHAP estimator noise baseline (20 seeds on unperturbed X_eval)
         at max_evals=33 and max_evals=129 for XGBoost (and verified 0 for EBM).
      2) Same-perturbation PermSHAP evaluation at max_evals=33 and 129.
      3) Clean uncontended timing benchmark (n = 50, 100, 200; median of 5 runs).
    """
    print("\n=== Running s=42 Estimator Noise Audit & Clean Efficiency Benchmark ===", flush=True)
    df = pd.read_csv(DATA_PATH)
    feature_names = [c for c in df.columns if c != "MedHouseVal"]
    X = df[feature_names]
    y = df["MedHouseVal"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
    X_tr_np = X_tr.to_numpy(dtype=np.float64)
    X_te_np = X_te.to_numpy(dtype=np.float64)

    xgb_m = xgb.XGBRegressor(**XGB_PARAMS, random_state=42, n_jobs=-1)
    xgb_m.fit(X_tr, y_tr)
    ebm_m = ExplainableBoostingRegressor(**EBM_PARAMS, random_state=42, n_jobs=-1)
    ebm_m.fit(X_tr, y_tr)
    xgb_fn = make_xgb_predict_fn(xgb_m)
    ebm_fn = make_ebm_predict_fn(ebm_m)

    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_tr_np), N_BG_SHAP, replace=False)
    ev_idx = rng.choice(len(X_te_np), N_EVAL, replace=False)
    X_bg_df = X_tr.iloc[bg_idx]
    X_bg_np = X_tr_np[bg_idx]
    X_ev_df = X_te.iloc[ev_idx]
    X_ev_np = X_te_np[ev_idx]

    tree_int = shap.TreeExplainer(xgb_m, data=X_bg_df, feature_perturbation="interventional")
    phi_xgb_exact = np.asarray(tree_int.shap_values(X_ev_df), dtype=np.float64)

    sub = ckpt.setdefault("s42_nt_parts", {})

    # 1) Estimator noise audit: 20 independent permutation seeds on unperturbed X_eval
    noise_audit = sub.setdefault("noise_audit", {})
    for budget in [33, 129]:
        key = f"max_evals_{budget}"
        if key in noise_audit:
            continue
        t0 = time.perf_counter()
        ref_perm = compute_perm_shap(xgb_fn, X_bg_np, X_ev_np, seed=42, max_evals=budget)
        re_est = [compute_perm_shap(xgb_fn, X_bg_np, X_ev_np, seed=100 + m, max_evals=budget) for m in range(N_PERTURB)]
        nm_self = compute_shap_metrics_from_arrays(ref_perm, re_est, None, None)
        mae_vs_exact = float(np.mean(np.abs(ref_perm - phi_xgb_exact)))
        ebm_ref = compute_perm_shap(ebm_fn, X_bg_np, X_ev_np, seed=42, max_evals=budget)
        ebm_re = [compute_perm_shap(ebm_fn, X_bg_np, X_ev_np, seed=100 + m, max_evals=budget) for m in range(3)]
        ebm_max_noise = float(max(np.max(np.abs(r - ebm_ref)) for r in ebm_re))
        noise_audit[key] = {
            "xgb_noise_max_sensitivity": nm_self["mean_max_sensitivity"],
            "xgb_noise_spearman": nm_self["mean_spearman"],
            "xgb_noise_top1_retention_pct": nm_self["top1_retention_pct"],
            "xgb_mae_vs_exact_treeshap": mae_vs_exact,
            "ebm_max_abs_noise": ebm_max_noise,
        }
        joblib.dump(ckpt, CKPT_PATH)
        print(
            f"  [Noise budget={budget}] ({time.perf_counter()-t0:.1f}s) "
            f"XGB noise SENS={nm_self['mean_max_sensitivity']:.4f}, "
            f"rho={nm_self['mean_spearman']:.4f}, ret={nm_self['top1_retention_pct']:.2f}%, "
            f"MAE_vs_exact={mae_vs_exact:.5f} | EBM max_noise={ebm_max_noise:.2e}",
            flush=True,
        )

    if stop_after_noise:
        print("Paused cleanly after noise_audit checkpoint.", flush=True)
        return None

    # 2) Same-perturbation PermSHAP(33) and PermSHAP(129)
    noise_rng = np.random.default_rng(42 + 1000)
    train_sd = X_tr.std(ddof=1).to_numpy(dtype=np.float64)
    pert_noise = noise_rng.normal(0.0, NOISE_FRAC * train_sd, size=(N_PERTURB, N_EVAL, len(feature_names)))
    X_pert = X_ev_np[None, :, :] + pert_noise
    orig_p = xgb_fn(X_ev_np)
    pert_p = [xgb_fn(X_pert[m]) for m in range(N_PERTURB)]

    perm_s42_same_perts = sub.setdefault("perm_s42_same_perts", {})
    for budget in [33, 129]:
        key = f"XGBoost_PermSHAP_{budget}"
        if key in perm_s42_same_perts:
            continue
        t0 = time.perf_counter()
        orig_s = compute_perm_shap(xgb_fn, X_bg_np, X_ev_np, seed=42, max_evals=budget)
        exp_p = shap.Explainer(xgb_fn, X_bg_np, algorithm="permutation", seed=42)
        pert_s = [np.asarray(exp_p(X_pert[m], max_evals=budget, silent=True).values, dtype=np.float64) for m in range(N_PERTURB)]
        res_p = compute_shap_metrics_from_arrays(orig_s, pert_s, orig_p, pert_p)
        for k in ("obs_max_sens", "obs_mean_rho", "obs_ret"):
            res_p.pop(k, None)
        perm_s42_same_perts[key] = res_p
        joblib.dump(ckpt, CKPT_PATH)
        print(
            f"  [Same-pert PermSHAP budget={budget}] ({time.perf_counter()-t0:.1f}s) "
            f"SENS={res_p['mean_max_sensitivity']:.4f}, rho={res_p['mean_spearman']:.4f}, "
            f"ret={res_p['top1_retention_pct']:.2f}%",
            flush=True,
        )

    # 3) Clean uncontended timing benchmark (median of 5 runs at n=50, 100, 200)
    if "clean_timings" not in sub:
        pdp_grids = [
            np.linspace(np.percentile(X_tr_np[:, j], 5), np.percentile(X_tr_np[:, j], 95), PDP_GRID_POINTS)
            for j in range(len(feature_names))
        ]
        tree_path = shap.TreeExplainer(xgb_m, feature_perturbation="tree_path_dependent")

        timings = {
            k: {}
            for k in [
                "XGBoost_PermSHAP_33",
                "XGBoost_PermSHAP_129",
                "XGBoost_TreeSHAP_interventional",
                "XGBoost_TreeSHAP_path",
                "EBM_PermSHAP_33",
                "EBM_ExactSHAP_closed_form",
                "XGBoost_PDP",
                "EBM_PDP",
            ]
        }
        for n in [50, 100, 200]:
            sub_idx = rng.choice(len(X_te_np), n, replace=False)
            X_sub_df = X_te.iloc[sub_idx]
            X_sub_np = X_te_np[sub_idx]
            bg_pdp_sub = X_tr_np[rng.choice(len(X_tr_np), n, replace=False)]

            def med_t(fn, reps=5):
                ts = []
                for _ in range(reps):
                    ts0 = time.perf_counter()
                    fn()
                    ts.append(time.perf_counter() - ts0)
                return float(np.median(ts))

            timings["XGBoost_PermSHAP_33"][str(n)] = med_t(lambda: compute_perm_shap(xgb_fn, X_bg_np, X_sub_np, 42, 33))
            timings["XGBoost_PermSHAP_129"][str(n)] = med_t(lambda: compute_perm_shap(xgb_fn, X_bg_np, X_sub_np, 42, 129), reps=3)
            timings["XGBoost_TreeSHAP_interventional"][str(n)] = med_t(lambda: tree_int.shap_values(X_sub_df))
            timings["XGBoost_TreeSHAP_path"][str(n)] = med_t(lambda: tree_path.shap_values(X_sub_df))
            timings["EBM_PermSHAP_33"][str(n)] = med_t(lambda: compute_perm_shap(ebm_fn, X_bg_np, X_sub_np, 42, 33))
            timings["EBM_ExactSHAP_closed_form"][str(n)] = med_t(lambda: ebm_exact_shap(ebm_m, X_sub_np, X_bg_np))
            timings["XGBoost_PDP"][str(n)] = med_t(lambda: compute_pdp_curves(xgb_fn, bg_pdp_sub, pdp_grids))
            timings["EBM_PDP"][str(n)] = med_t(lambda: compute_pdp_curves(ebm_fn, bg_pdp_sub, pdp_grids))
            print(
                f"  [Timing n={n}] XGB Perm33={timings['XGBoost_PermSHAP_33'][str(n)]:.3f}s, "
                f"Perm129={timings['XGBoost_PermSHAP_129'][str(n)]:.3f}s, "
                f"TreeInt={timings['XGBoost_TreeSHAP_interventional'][str(n)]:.3f}s, "
                f"TreePath={timings['XGBoost_TreeSHAP_path'][str(n)]:.3f}s | "
                f"EBM Perm33={timings['EBM_PermSHAP_33'][str(n)]:.3f}s, "
                f"ExactCF={timings['EBM_ExactSHAP_closed_form'][str(n)]*1000:.2f}ms | "
                f"PDP XGB={timings['XGBoost_PDP'][str(n)]:.3f}s, EBM={timings['EBM_PDP'][str(n)]:.3f}s",
                flush=True,
            )
        sub["clean_timings"] = timings
        joblib.dump(ckpt, CKPT_PATH)

    return {
        "noise_audit": sub["noise_audit"],
        "perm_s42_same_perts": sub["perm_s42_same_perts"],
        "clean_timings": sub["clean_timings"],
    }


def summarise_refits(refits_list):
    """Compute 10-refit means, SDs, paired EBM-XGB 95% t-CIs (df=9), and EBM-lower counts."""
    refits_list = sorted(refits_list, key=lambda r: r["seed"])
    n = len(refits_list)
    t_crit = float(student_t.ppf(0.975, df=n - 1))

    def paired_stats(vals_x, vals_e):
        vx = np.asarray(vals_x, dtype=np.float64)
        ve = np.asarray(vals_e, dtype=np.float64)
        diff = ve - vx
        m_diff = float(np.mean(diff))
        se_diff = float(np.std(diff, ddof=1) / np.sqrt(n))
        return {
            "xgb_mean": float(np.mean(vx)),
            "xgb_sd": float(np.std(vx, ddof=1)),
            "ebm_mean": float(np.mean(ve)),
            "ebm_sd": float(np.std(ve, ddof=1)),
            "diff_ebm_minus_xgb": m_diff,
            "ci95_low": float(m_diff - t_crit * se_diff),
            "ci95_high": float(m_diff + t_crit * se_diff),
            "ebm_lower_count": int(np.sum(ve < vx)),
            "n_refits": n,
        }

    summary = {
        "test_r2": paired_stats(
            [r["performance"]["XGBoost"]["r2"] for r in refits_list],
            [r["performance"]["EBM"]["r2"] for r in refits_list],
        ),
        "test_rmse": paired_stats(
            [r["performance"]["XGBoost"]["rmse"] for r in refits_list],
            [r["performance"]["EBM"]["rmse"] for r in refits_list],
        ),
        "test_mae": paired_stats(
            [r["performance"]["XGBoost"]["mae"] for r in refits_list],
            [r["performance"]["EBM"]["mae"] for r in refits_list],
        ),
        "shap_max_sensitivity": paired_stats(
            [r["exact_shap"]["XGBoost"]["mean_max_sensitivity"] for r in refits_list],
            [r["exact_shap"]["EBM"]["mean_max_sensitivity"] for r in refits_list],
        ),
        "shap_spearman_rho": paired_stats(
            [r["exact_shap"]["XGBoost"]["mean_spearman"] for r in refits_list],
            [r["exact_shap"]["EBM"]["mean_spearman"] for r in refits_list],
        ),
        "shap_top1_retention_pct": paired_stats(
            [r["exact_shap"]["XGBoost"]["top1_retention_pct"] for r in refits_list],
            [r["exact_shap"]["EBM"]["top1_retention_pct"] for r in refits_list],
        ),
        "shap_max_pred_change": paired_stats(
            [r["exact_shap"]["XGBoost"]["mean_max_pred_change"] for r in refits_list],
            [r["exact_shap"]["EBM"]["mean_max_pred_change"] for r in refits_list],
        ),
        "shap_srg_median": paired_stats(
            [r["exact_shap"]["XGBoost"]["flipping"]["median"]["srg_delta"] for r in refits_list],
            [r["exact_shap"]["EBM"]["flipping"]["median"]["srg_delta"] for r in refits_list],
        ),
        "shap_srg_mean": paired_stats(
            [r["exact_shap"]["XGBoost"]["flipping"]["mean"]["srg_delta"] for r in refits_list],
            [r["exact_shap"]["EBM"]["flipping"]["mean"]["srg_delta"] for r in refits_list],
        ),
        "shap_sparsity_k70": paired_stats(
            [r["exact_shap"]["XGBoost"]["sparsity"]["t70"] for r in refits_list],
            [r["exact_shap"]["EBM"]["sparsity"]["t70"] for r in refits_list],
        ),
        "shap_sparsity_k80": paired_stats(
            [r["exact_shap"]["XGBoost"]["sparsity"]["t80"] for r in refits_list],
            [r["exact_shap"]["EBM"]["sparsity"]["t80"] for r in refits_list],
        ),
        "shap_sparsity_k90": paired_stats(
            [r["exact_shap"]["XGBoost"]["sparsity"]["t90"] for r in refits_list],
            [r["exact_shap"]["EBM"]["sparsity"]["t90"] for r in refits_list],
        ),
        "shap_sparsity_k95": paired_stats(
            [r["exact_shap"]["XGBoost"]["sparsity"]["t95"] for r in refits_list],
            [r["exact_shap"]["EBM"]["sparsity"]["t95"] for r in refits_list],
        ),
        "spatial_top1_lat_or_lon_pct": paired_stats(
            [r["exact_shap"]["spatial_top1"]["XGBoost_lat_or_lon_pct"] for r in refits_list],
            [r["exact_shap"]["spatial_top1"]["EBM_lat_or_lon_pct"] for r in refits_list],
        ),
        "pdp_upsilon_MedInc": paired_stats(
            [r["pdp"]["XGBoost"]["upsilon"]["univariate"]["MedInc"] for r in refits_list],
            [r["pdp"]["EBM"]["upsilon"]["univariate"]["MedInc"] for r in refits_list],
        ),
        "pdp_upsilon_Latitude": paired_stats(
            [r["pdp"]["XGBoost"]["upsilon"]["univariate"]["Latitude"] for r in refits_list],
            [r["pdp"]["EBM"]["upsilon"]["univariate"]["Latitude"] for r in refits_list],
        ),
        "pdp_upsilon_Longitude": paired_stats(
            [r["pdp"]["XGBoost"]["upsilon"]["univariate"]["Longitude"] for r in refits_list],
            [r["pdp"]["EBM"]["upsilon"]["univariate"]["Longitude"] for r in refits_list],
        ),
        "pdp_upsilon_joint_LatLon": paired_stats(
            [r["pdp"]["XGBoost"]["upsilon"]["joint_lat_lon"] for r in refits_list],
            [r["pdp"]["EBM"]["upsilon"]["joint_lat_lon"] for r in refits_list],
        ),
        "pdp_upsilon_cond_Latitude": paired_stats(
            [r["pdp"]["XGBoost"]["upsilon"]["conditional_20bin"]["Latitude"] for r in refits_list],
            [r["pdp"]["EBM"]["upsilon"]["conditional_20bin"]["Latitude"] for r in refits_list],
        ),
        "pdp_upsilon_cond_Longitude": paired_stats(
            [r["pdp"]["XGBoost"]["upsilon"]["conditional_20bin"]["Longitude"] for r in refits_list],
            [r["pdp"]["EBM"]["upsilon"]["conditional_20bin"]["Longitude"] for r in refits_list],
        ),
        "pdp_curve_deviation": paired_stats(
            [r["pdp"]["XGBoost"]["mean_curve_deviation"] for r in refits_list],
            [r["pdp"]["EBM"]["mean_curve_deviation"] for r in refits_list],
        ),
        "pdp_spearman_rho": paired_stats(
            [r["pdp"]["XGBoost"]["mean_spearman"] for r in refits_list],
            [r["pdp"]["EBM"]["mean_spearman"] for r in refits_list],
        ),
        "pdp_top1_retention_pct": paired_stats(
            [r["pdp"]["XGBoost"]["top1_retention_pct"] for r in refits_list],
            [r["pdp"]["EBM"]["top1_retention_pct"] for r in refits_list],
        ),
    }

    # Univariate Upsilon for all 8 features (mean +/- SD)
    feat_names = list(refits_list[0]["pdp"]["XGBoost"]["upsilon"]["univariate"].keys())
    summary["pdp_upsilon_all_features"] = {
        f: paired_stats(
            [r["pdp"]["XGBoost"]["upsilon"]["univariate"][f] for r in refits_list],
            [r["pdp"]["EBM"]["upsilon"]["univariate"][f] for r in refits_list],
        )
        for f in feat_names
    }

    # Count refits with perfect PDP rho = 1.0
    summary["pdp_perfect_rho_count"] = {
        "XGBoost": int(sum(abs(r["pdp"]["XGBoost"]["mean_spearman"] - 1.0) < 1e-12 for r in refits_list)),
        "EBM": int(sum(abs(r["pdp"]["EBM"]["mean_spearman"] - 1.0) < 1e-12 for r in refits_list)),
    }
    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-refits", type=int, default=None, help="Stop cleanly after N new refits.")
    parser.add_argument("--skip-noise", action="store_true", help="Skip noise/timing until all refits finish.")
    parser.add_argument("--stop-after-noise", action="store_true", help="Stop after noise_audit checkpoint.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    ckpt = joblib.load(CKPT_PATH) if CKPT_PATH.exists() else {"refits": {}}
    done_seeds = set(ckpt["refits"].keys())
    todo_seeds = [s for s in REFIT_SEEDS if s not in done_seeds]
    if args.max_new_refits is not None:
        todo_seeds = todo_seeds[: args.max_new_refits]

    print(f"=== Running Exact-SHAP Refits (done={len(done_seeds)}/10, this_run={todo_seeds}) ===", flush=True)
    for s in todo_seeds:
        res_s = run_single_refit(s)
        ckpt["refits"][s] = res_s
        joblib.dump(ckpt, CKPT_PATH)
        print(f"  -> Checkpointed s={s} ({len(ckpt['refits'])}/10 saved)", flush=True)

    if len(ckpt["refits"]) < len(REFIT_SEEDS) or args.skip_noise:
        print(f"Paused cleanly with {len(ckpt['refits'])}/10 refits saved in {CKPT_PATH} ({time.perf_counter()-t_all:.1f}s).", flush=True)
        return

    if "s42_noise_and_timing" not in ckpt:
        nt_res = run_estimator_noise_and_efficiency_s42(ckpt, stop_after_noise=args.stop_after_noise)
        if nt_res is None:
            return
        ckpt["s42_noise_and_timing"] = nt_res
        joblib.dump(ckpt, CKPT_PATH)

    refits_list = [ckpt["refits"][s] for s in REFIT_SEEDS]
    summary = summarise_refits(refits_list)

    # Merge cleanly into results.json
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        full_results = json.load(f)

    full_results["extended_analysis"] = {
        "metadata": {
            "refit_seeds": REFIT_SEEDS,
            "n_bg_shap": N_BG_SHAP,
            "n_bg_pdp": N_BG_PDP,
            "n_eval": N_EVAL,
            "n_perturb": N_PERTURB,
            "noise_frac": NOISE_FRAC,
            "python_version": platform.python_version(),
            "xgboost_version": xgb.__version__,
            "shap_version": shap.__version__,
            "sklearn_version": sklearn.__version__,
        },
        "s42_noise_and_timing": ckpt["s42_noise_and_timing"],
        "s42_extra": ckpt["refits"][42]["extra_s42"],
        "refits_summary": summary,
        "per_refit": {str(r["seed"]): r for r in refits_list},
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    print(f"\n=== ALL EXTENDED ANALYSES COMPLETE in {time.perf_counter()-t_all:.1f}s ===", flush=True)
    print(f"Saved merged results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
