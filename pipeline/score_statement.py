"""
Drop in raw statement file(s), get a credit score and reasons out. No manual steps.

Usage:
  python pipeline/score_statement.py STATEMENT [STATEMENT ...] [--application APP.json] [--html report.html]

- STATEMENT: CSV, Excel or PDF from bKash, Nagad, Rocket or a bank, in any column layout.
  Several files for the same business (e.g. bKash + bank) are merged automatically.
- APP.json: loan request and basic business info (loan amount, tenure, sector, business
  age, trade licence, prior microfinance loans). Optional, but the score is weaker without it.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from parser import read_statement      # noqa: E402
from features import compute_features  # noqa: E402

MIN_MONTHS, MIN_CUSTOMER_TXNS = 6, 20


def to_score(p):
    odds = (1 - p) / max(p, 1e-6)
    return int(np.clip(round(600 + 50 / np.log(2) * np.log(odds / 20)), 300, 900))


def load_bundle():
    """Pick a model file that is safe for the installed XGBoost.

    1. statement_model.joblib, if it was trained with this same XGBoost version
    2. else the portable JSON copy (identical results on XGBoost 2.x and 3.x)
    3. else a joblib trained on this computer by an older train.py
    """
    import warnings as _w
    import joblib
    mdir = ROOT / "models"
    jl, js, meta_p = mdir / "statement_model.joblib", mdir / "statement_model.json", mdir / "statement_model_meta.json"

    def from_joblib():
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            b = joblib.load(jl)
        m = b.pop("model")
        b["booster"] = m.get_booster()[: m.best_iteration + 1]
        b["reasons"] = {k: list(v) for k, v in b["reasons"].items()}
        return b

    def from_json():
        booster = xgb.Booster()
        booster.load_model(str(js))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["booster"] = booster
        return meta

    saved_version = None
    if jl.exists():
        try:
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                saved_version = joblib.load(jl).get("xgboost_version")
        except Exception:
            saved_version = "unreadable"
    if jl.exists() and saved_version == xgb.__version__:
        return from_joblib()
    if js.exists() and meta_p.exists():
        return from_json()
    return from_joblib()


TENURES = [6, 12, 18, 24]
MIN_DSCR = 1.0   # policy rule: monthly instalment must not exceed average monthly net cash flow
MIN_LOAN, STEP = 10_000, 1_000


def affordability(bundle, feats, avg_in, net_month, requested, req_tenure):
    """Largest loan at each tenure that still scores at or above the approval cutoff.

    An option must pass both the model cutoff and the cash-flow rule (DSCR >= MIN_DSCR).
    Only the three loan-dependent features change (instalment burden, loan size vs
    income, tenure); everything learned from the statement stays fixed. The model is
    monotone in loan burden, so a smaller loan can never score worse.
    """
    from features import emi
    rate = bundle.get("annual_rate", 0.24)
    if net_month <= 0:
        return {"options": [], "suggestion": "Average monthly net cash flow is zero or negative, "
                "so the business cannot service any instalment from its current cash flow."}
    max_inst = net_month / MIN_DSCR
    upper = max(int(requested * 2), 50_000)
    amounts = np.arange(MIN_LOAN, upper + STEP, STEP, dtype=float)
    rows = []
    for t in TENURES:
        inst = np.array([emi(a, t, rate) for a in amounts])
        X = pd.DataFrame([feats] * len(amounts))[bundle["features"]].astype(float)
        X["emi_to_net_cashflow"] = np.clip(inst / max(net_month, 500), 0, 20)
        X["loan_to_avg_inflow"] = amounts / max(avg_in, 1)
        X["tenure_months"] = t
        scores = np.array([to_score(p) for p in bundle["booster"].predict(xgb.DMatrix(X))])
        ok = np.where((scores >= bundle["cutoff"]) & (inst <= max_inst))[0]
        if len(ok):
            i = ok.max()
            rows.append({"tenure_months": t, "max_loan_bdt": int(amounts[i]),
                         "monthly_instalment_bdt": int(round(inst[i])), "score": int(scores[i])})
    if not rows:
        return {"options": [], "suggestion": (
            f"No loan from Tk {MIN_LOAN:,} to Tk {upper:,} passes both the score cutoff and the "
            f"cash-flow rule (instalment up to Tk {int(max_inst):,}/month). The risk comes from the "
            "business's cash-flow pattern, not only the loan size.")}
    same = [r for r in rows if r["tenure_months"] == req_tenure]
    best = same[0] if same and same[0]["max_loan_bdt"] >= 0.5 * max(r["max_loan_bdt"] for r in rows) \
        else max(rows, key=lambda r: r["max_loan_bdt"])
    capped = best["max_loan_bdt"] >= upper
    amt = f"Tk {best['max_loan_bdt']:,}{'+' if capped else ''}"
    stretch = sorted([r for r in rows if r["max_loan_bdt"] >= requested and r["tenure_months"] > req_tenure],
                     key=lambda r: r["tenure_months"])
    same_ok = same and same[0]["max_loan_bdt"] >= requested
    if same_ok:
        text = (f"Requested loan is affordable; up to Tk {same[0]['max_loan_bdt']:,}"
                f"{'+' if same[0]['max_loan_bdt'] >= upper else ''} over {req_tenure} months would still pass.")
    elif stretch:
        t = stretch[0]["tenure_months"]
        inst = int(round(emi(requested, t, rate)))
        text = (f"The requested Tk {int(requested):,} is approvable if spread over {t} months "
                f"(instalment about Tk {inst:,}) instead of {req_tenure}. "
                f"Alternatively, up to {amt} over {best['tenure_months']} months.")
    else:
        text = (f"Approvable at {amt} over {best['tenure_months']} months "
                f"(instalment Tk {best['monthly_instalment_bdt']:,}, score {best['score']}), "
                f"instead of the requested Tk {int(requested):,} over {req_tenure} months.")
    return {"options": rows, "suggestion": text}


def score_files(paths, application=None, bundle=None):
    bundle = bundle or load_bundle()
    application = dict(application or {})
    warnings, sources = [], []

    frames = []
    for p in paths:
        df, info = read_statement(p)
        frames.append(df)
        sources.append(info)
        warnings += [f"{info['file']}: {w}" for w in info["warnings"]]
    tx = pd.concat(frames, ignore_index=True)
    has_id = tx.txn_id.astype(str).str.len() > 3
    dup = tx[has_id].duplicated("txn_id").sum()
    tx = pd.concat([tx[has_id].drop_duplicates("txn_id"), tx[~has_id]]).sort_values("timestamp")
    if dup:
        warnings.append(f"{dup} duplicate transactions across files were removed")

    required = ["loan_amount_bdt", "tenure_months", "sector", "business_age_years",
                "has_trade_license", "prior_mfi_loans", "prior_mfi_late_payments"]
    missing = [k for k in required if k not in application]
    if missing:
        warnings.append("Application fields missing (score is less reliable): " + ", ".join(missing))
    application.setdefault("tenure_months", 12)

    feats, diag = compute_features(tx, application, application.get("application_date"))
    X = pd.DataFrame([feats])[bundle["features"]].astype(float)
    pd_ = float(bundle["booster"].predict(xgb.DMatrix(X))[0])
    score = to_score(pd_)

    sv = np.asarray(bundle["booster"].predict(xgb.DMatrix(X), pred_contribs=True))[0][:-1]
    contrib = sorted(zip(bundle["features"], sv), key=lambda t: -abs(t[1]))
    R = bundle["reasons"]
    risks = [R[f][1] for f, v in contrib if f in R and v > 0.05][:3]
    strengths = [R[f][2] for f, v in contrib if f in R and v < -0.05][:3]

    cutoff, band = bundle["cutoff"], bundle["refer_band"]
    cust_txns = diag["by_category"].get("customer_payment", 0)
    if diag["months_of_history"] < MIN_MONTHS or cust_txns < MIN_CUSTOMER_TXNS:
        decision = "Refer to loan officer (not enough statement history)"
        warnings.append(f"Only {diag['months_of_history']} months / {cust_txns} customer payments; "
                        f"need {MIN_MONTHS}+ months and {MIN_CUSTOMER_TXNS}+ payments")
    elif "loan_amount_bdt" not in application:
        decision = "Indicative score only (add the loan amount for a decision)"
    elif score >= cutoff:
        decision = "Approve"
    elif score >= cutoff - band:
        decision = "Refer to loan officer"
    else:
        decision = "Decline"

    afford = None
    req_inst = diag["estimated_monthly_instalment_bdt"]
    net_m = diag["avg_monthly_net_cashflow_bdt"]
    if "loan_amount_bdt" in application and req_inst > max(net_m, 0) / MIN_DSCR:
        warnings.append(f"Policy check: requested instalment Tk {req_inst:,} is more than average monthly "
                        f"net cash flow Tk {net_m:,} (DSCR {net_m / req_inst:.2f} < {MIN_DSCR})")
        if decision == "Approve":
            decision = "Refer to loan officer (instalment above net cash flow)"
    if "loan_amount_bdt" in application:
        afford = affordability(bundle, feats, feats["mfs_avg_monthly_inflow"], diag["avg_monthly_net_cashflow_bdt"],
                               float(application["loan_amount_bdt"]), int(application["tenure_months"]))

    return {
        "applicant_id": application.get("applicant_id"),
        "score": score,
        "probability_of_default": round(pd_, 4),
        "decision": decision,
        "approval_cutoff": cutoff,
        "main_risk_factors": risks,
        "main_strengths": strengths,
        "affordability": afford,
        "loan_request": ({"amount": float(application["loan_amount_bdt"]),
                          "tenure": int(application["tenure_months"])} if "loan_amount_bdt" in application else None),
        "cash_flow_summary": {k: diag[k] for k in ["statement_period", "months_of_history",
                              "monthly_business_inflow_bdt", "avg_monthly_net_cashflow_bdt",
                              "estimated_monthly_instalment_bdt"]},
        "transactions_by_type": diag["by_category"],
        "data_quality": {"sources": sources, "warnings": warnings},
        "model_version": bundle["version"],
    }


def html_report(r: dict) -> str:
    from report_ui import report_page
    return report_page(r, fonts="embed")   # standalone file: fonts inlined so it works offline and by email


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("statements", nargs="+")
    ap.add_argument("--application")
    ap.add_argument("--html")
    ap.add_argument("--json")
    a = ap.parse_args()
    app = json.loads(Path(a.application).read_text()) if a.application else {}
    r = score_files(a.statements, app)
    out = json.dumps(r, indent=2, ensure_ascii=False, default=str)
    print(out)
    if a.json:
        Path(a.json).write_text(out, encoding="utf-8")
    if a.html:
        Path(a.html).write_text(html_report(r), encoding="utf-8")


if __name__ == "__main__":
    main()
