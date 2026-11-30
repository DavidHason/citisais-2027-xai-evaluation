"""Share of test predictions that change under a -0.001 / +0.001 nudge of one predictor (s = 42 models)."""
import sys, json, numpy as np, pandas as pd, xgboost as xgb
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import run_extended_analysis as base
from sklearn.model_selection import train_test_split
out = {}
sets = {
  'bike': (pd.read_csv('hour.csv'), ["season","yr","mnth","hr","holiday","weekday","workingday","weathersit","temp","hum","windspeed"], 'cnt'),
  'california': (pd.read_csv('california_housing.csv'), None, 'MedHouseVal'),
}
for name, (df, F, tgt) in sets.items():
    F = F or [c for c in df.columns if c != tgt]
    Xtr, Xte, ytr, yte = train_test_split(df[F], df[tgt].values, test_size=0.2, random_state=42)
    X0 = Xte.to_numpy(np.float32)
    for tm in ('hist', 'exact'):
        m = xgb.XGBRegressor(**{**base.XGB_PARAMS, 'tree_method': tm}, random_state=42, n_jobs=-1).fit(Xtr, ytr)
        b = m.get_booster(); p0 = b.inplace_predict(X0)
        per = {}
        anyc = np.zeros(len(X0), bool)
        for j, f in enumerate(F):
            ch = np.zeros(len(X0), bool)
            for eps in (-1e-3, 1e-3):
                X1 = X0.copy(); X1[:, j] += eps
                ch |= np.abs(b.inplace_predict(X1) - p0) > 1e-6
            per[f] = float(100 * ch.mean()); anyc |= ch
        out[f'{name}_{tm}'] = {'pct_rows_changed_by_any_single_feature_nudge': float(100 * anyc.mean()), 'per_feature_pct': per}
        print(name, tm, round(100 * anyc.mean(), 1), {k: round(v, 1) for k, v in per.items()}, flush=True)
json.dump(out, open('tie_diagnostic.json', 'w'), indent=1)
