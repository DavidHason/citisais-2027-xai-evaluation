#!/usr/bin/env python3
"""California Housing, s = 42: full exact-SHAP refit with XGBoost histogram (default) vs.
exact-greedy (midpoint) split thresholds. Run from the repository root:
    python3 scripts_revision/ca_s42_midpoint_threshold_control.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_extended_analysis as base  # noqa: E402

base.DATA_PATH = Path("california_housing.csv").resolve()
out = {}
for tm in ["hist", "exact"]:
    base.XGB_PARAMS["tree_method"] = tm
    r = base.run_single_refit(42)
    out[tm] = {
        "perf": r["performance"],
        "XGB": {k: r["exact_shap"]["XGBoost"][k] for k in
                ["mean_max_sensitivity", "mean_spearman", "top1_retention_pct", "mean_max_pred_change"]},
        "EBM": {k: r["exact_shap"]["EBM"][k] for k in ["mean_max_sensitivity", "mean_spearman", "top1_retention_pct"]},
        "pdp_dev": {m: r["pdp"][m]["mean_curve_deviation"] for m in ["XGBoost", "EBM"]},
    }
Path("results_revision").mkdir(exist_ok=True)
Path("results_revision/ca_s42_midpoint_threshold_control.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
