"""
Score one new applicant and explain the result.

Usage:  python src/score_applicant.py examples/applicant.json
The JSON holds the model features (see examples/applicant.json) plus "sector".
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import build_X, to_score, reason_codes  # noqa: E402


def score(applicant: dict) -> dict:
    bundle = joblib.load(ROOT / "outputs" / "msme_credit_model.joblib")
    X = build_X(pd.DataFrame([applicant]))[bundle["columns"]]
    pd_ = float(bundle["model"].predict_proba(X)[:, 1][0])
    sv = shap.TreeExplainer(bundle["model"]).shap_values(X)[0]
    risks, strengths = reason_codes(sv, X.iloc[0])
    s = int(to_score(np.array([pd_]))[0])
    # Approval cutoff = score that kept test-set defaults at the 5% target.
    metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    cutoff = metrics["backtest"]["model_5pct_default_target"]["score_cutoff"]
    decision = ("Approve" if s >= cutoff
                else "Refer to loan officer" if s >= cutoff - 30 else "Decline")
    return {"score": s, "probability_of_default": round(pd_, 4), "suggested_decision": decision,
            "main_risk_factors": risks, "main_strengths": strengths}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "examples" / "applicant.json"
    print(json.dumps(score(json.loads(Path(path).read_text())), indent=2))
