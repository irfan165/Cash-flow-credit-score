"""
Build features from raw simulated statements and train the statement-based model.

Run:  python pipeline/train.py
Writes models/statement_model.joblib, outputs/pipeline_metrics.json,
outputs/pipeline_features.parquet
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from parser import categorize          # noqa: E402
from features import compute_features  # noqa: E402
from portable import save_portable      # noqa: E402

# feature -> (monotone risk direction, reason when it hurts, strength when it helps)
REASONS = {
    "emi_to_net_cashflow":        (+1, "Loan instalment is large compared with monthly net cash flow",
                                       "Instalment is comfortably covered by net cash flow"),
    "loan_to_avg_inflow":         (+1, "Loan is large compared with monthly business income",
                                       "Loan size is modest for the business's income"),
    "mfs_inflow_cv":              (+1, "Monthly business income is very irregular",
                                       "Steady monthly business income"),
    "mfs_low_months":             (+1, "Some months with almost no business income",
                                       "No months where income collapsed"),
    "mfs_net_cashflow_ratio":     (-1, "Spends almost everything the business earns",
                                       "Keeps a healthy surplus after expenses"),
    "mfs_min_balance_ratio":      (-1, "Wallet balance often runs close to zero",
                                       "Keeps a cash buffer in the wallet"),
    "mfs_low_balance_day_share":  (+1, "Many days with a near-empty wallet",
                                       "Rarely runs the wallet down to empty"),
    "mfs_inflow_trend":           (-1, "Business income is declining",
                                       "Business income is growing"),
    "mfs_unique_payers":          (-1, "Few different customers pay into the wallet",
                                       "Broad customer base"),
    "mfs_top_payer_share":        (+1, "Income depends heavily on one customer",
                                       "Income is spread across many customers"),
    "mfs_cash_in_reliance":       (+1, "Relies on cash top-ups to keep the wallet running",
                                       "Wallet runs on business income, not cash top-ups"),
    "bill_payment_month_ratio":   (-1, "Utility bills are skipped in some months",
                                       "Pays utility bills every month"),
    "bill_day_std":               (+1, "Utility bills are paid at irregular times",
                                       "Pays utility bills at a consistent time each month"),
    "topup_month_ratio":          (-1, "Irregular mobile top-up pattern",
                                       "Regular mobile top-up pattern"),
    "supplier_payment_regularity": (-1, "Pays main suppliers irregularly",
                                        "Pays main suppliers regularly"),
    "n_regular_suppliers":        (-1, "No regular supplier relationships",
                                       "Has regular supplier relationships"),
    "business_age_years":         (-1, "Business is very new", "Established business"),
    "has_trade_license":          (-1, "No trade licence", "Holds a trade licence"),
    "prior_mfi_late_payments":    (+1, "Late payments on previous microfinance loans",
                                       "Clean repayment record on previous loans"),
    "prior_mfi_loans":            (0,  "Limited borrowing history", "Experienced borrower"),
    "mfs_avg_monthly_inflow":     (0,  "Low business turnover", "Strong business turnover"),
    "mfs_avg_txn_count":          (0,  "Few customer transactions", "High customer transaction volume"),
    "mfs_seasonal_peak_ratio":    (0,  "Income depends on a peak season", "Income is spread across the year"),
    "topup_per_month":            (0,  "Very low phone activity", "Active phone usage"),
    "tenure_months":              (0,  "Long tenure for this business", "Tenure suits the business"),
}
TARGET_DR = 0.05


def to_score(p):
    odds = (1 - p) / np.clip(p, 1e-6, None)
    return np.clip(600 + 50 / np.log(2) * np.log(odds / 20), 300, 900).round().astype(int)


def _one(bid, g, app, cat_map):
    g = g.rename(columns={"type": "description", "sign": "direction"})
    g = g.assign(category=g.description.map(cat_map))
    f, _ = compute_features(g, app, app["application_date"])
    f["borrower_id"] = bid
    return f


def build_feature_table():
    tx = pd.read_parquet(ROOT / "data" / "raw" / "transactions.parquet")
    apps = pd.read_csv(ROOT / "data" / "raw" / "applications.csv")
    app_map = apps.set_index("borrower_id").to_dict("index")
    cat_map = {t: categorize(t) for t in tx.type.unique()}
    rows = Parallel(n_jobs=2, batch_size=64)(
        delayed(_one)(b, g, {**app_map[b], "borrower_id": b}, cat_map)
        for b, g in tx.groupby("borrower_id", sort=False))
    feats = pd.DataFrame(rows)
    keep = ["borrower_id", "application_date", "sector", "division", "owner_female",
            "loan_amount_bdt", "default_12m"]
    return apps[keep].merge(feats, on="borrower_id")


def main():
    path = ROOT / "outputs" / "pipeline_features.parquet"
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    if path.exists():
        df = pd.read_parquet(path)
    else:
        print("Building features from raw transactions...")
        df = build_feature_table()
        df.to_parquet(path, index=False)

    feat_cols = list(REASONS) + [c for c in df.columns if c.startswith("sector_")]
    mono = tuple(REASONS[c][0] if c in REASONS else 0 for c in feat_cols)
    train = df[df.application_date < "2026-08-01"].reset_index(drop=True)
    test = df[df.application_date >= "2026-08-01"].reset_index(drop=True)
    rng = np.random.default_rng(0)
    val = rng.random(len(train)) < 0.15

    model = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=3, min_child_weight=15,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, monotone_constraints=mono,
        eval_metric="auc", early_stopping_rounds=100, n_jobs=2, random_state=0)
    model.fit(train.loc[~val, feat_cols], train.default_12m[~val],
              eval_set=[(train.loc[val, feat_cols], train.default_12m[val])], verbose=False)

    p = model.predict_proba(test[feat_cols])[:, 1]
    y = test.default_12m.values
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    order = np.argsort(p)
    cum_dr = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    n_ok = int(np.where(cum_dr <= TARGET_DR)[0].max() + 1)
    cutoff = int(to_score(p[order[:n_ok]]).min())

    score = to_score(p)
    bands = pd.qcut(score, 5, duplicates="drop")
    band_tbl = (pd.DataFrame({"band": bands, "pd": p, "y": y}).groupby("band", observed=True)
                .agg(applicants=("y", "size"), avg_pd=("pd", "mean"), actual=("y", "mean")).round(4))

    metrics = {
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_default_rate": round(float(y.mean()), 4),
        "auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(float(np.max(tpr - fpr)), 4),
        "approval_rate_at_5pct_default": round(n_ok / len(y), 4),
        "score_cutoff_5pct_default": cutoff,
        "women_vs_men_approval": [round(float((score[test.owner_female == 1] >= cutoff).mean()), 4),
                                  round(float((score[test.owner_female == 0] >= cutoff).mean()), 4)],
        "best_iteration": int(model.best_iteration),
        "score_quintiles": {str(k): v for k, v in band_tbl.to_dict("index").items()},
    }
    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    metrics["top_features_by_gain"] = imp.head(10).round(2).to_dict()
    joblib.dump({"model": model, "features": feat_cols, "reasons": REASONS, "cutoff": cutoff,
                 "refer_band": 30, "annual_rate": 0.24, "version": "0.2-synthetic",
                 "xgboost_version": xgb.__version__},
                ROOT / "models" / "statement_model.joblib")
    # portable copy used by score_statement.py (loads on any XGBoost version)
    save_portable(model.get_booster()[: model.best_iteration + 1], ROOT / "models" / "statement_model.json")
    meta = {"features": feat_cols, "reasons": {k: list(v) for k, v in REASONS.items()},
            "cutoff": cutoff, "refer_band": 30, "annual_rate": 0.24, "version": "0.2-synthetic"}
    (ROOT / "models" / "statement_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (ROOT / "outputs" / "pipeline_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
