"""
Train and evaluate the MSME credit scoring model.

- Out-of-time split: applications from months 0-15 train, months 16-23 test.
- Baseline: logistic regression on the same features.
- Main model: XGBoost with monotonic constraints, so the score always moves in the
  direction a loan officer expects (e.g. more late payments never improves a score).
- Score scale: 300-900, 600 = 20:1 good:bad odds, every 50 points doubles the odds.
- SHAP reason codes: the top drivers behind each applicant's score, in plain words.
- Backtest: compares the model with a collateral-only lending rule.

Owner gender, owner age, urban/rural location and land collateral are excluded from
the features on purpose, so the score is not driven by who or where the owner is.
Run:  python src/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"

# feature: (monotone direction for risk, plain-language reason when it hurts, when it helps)
FEATURES = {
    "emi_to_net_cashflow":        (+1, "Loan instalment is large relative to monthly net cash flow",
                                       "Instalment is comfortably covered by net cash flow"),
    "mfs_inflow_cv":              (+1, "Monthly wallet inflows are very irregular",
                                       "Steady monthly wallet inflows"),
    "mfs_low_months":             (+1, "Several months with very low business inflows",
                                       "No months with collapsed inflows"),
    "prior_mfi_late_payments":    (+1, "Late payments on previous microfinance loans",
                                       "Clean repayment record on previous loans"),
    "mfs_net_cashflow_ratio":     (-1, "Spends most of what the business earns",
                                       "Keeps a healthy share of inflows as surplus"),
    "mfs_min_balance_ratio":      (-1, "Wallet balance often runs close to zero",
                                       "Maintains a cash buffer in the wallet"),
    "mfs_inflow_trend":           (-1, "Business inflows are declining",
                                       "Business inflows are growing"),
    "utility_on_time_ratio":      (-1, "Utility bills often paid late",
                                       "Pays utility bills on time"),
    "mobile_topup_regularity":    (-1, "Irregular mobile top-up pattern",
                                       "Regular mobile top-up pattern"),
    "supplier_payment_regularity":(-1, "Irregular payments to suppliers",
                                       "Pays suppliers regularly"),
    "business_age_years":         (-1, "Business is very new",
                                       "Established business"),
    "mfs_unique_payers":          (-1, "Few distinct customers paying into the wallet",
                                       "Broad customer base paying into the wallet"),
    "mfs_avg_monthly_inflow":     (0,  "Low business turnover", "Strong business turnover"),
    "mfs_avg_txn_count":          (0,  "Low transaction volume", "High transaction volume"),
    "mfs_seasonal_peak_ratio":    (0,  "Income depends heavily on a peak season",
                                       "Income is spread across the year"),
    "has_trade_license":          (-1, "No trade licence", "Holds a trade licence"),
    "tenure_months":              (0,  "Loan tenure is long for this business", "Loan tenure suits the business"),
    "prior_mfi_loans":            (0,  "Limited borrowing history", "Experienced borrower"),
}
SECTORS = ["grocery_retail", "tailoring_garments", "agri_trading", "food_vendor",
           "electronics_repair", "transport", "handicrafts", "poultry_fisheries"]


def build_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[list(FEATURES)].astype(float).copy()
    for s in SECTORS[1:]:                       # grocery_retail is the reference
        X[f"sector_{s}"] = (df["sector"] == s).astype(float)
    return X


def to_score(p):
    """PD -> 300..900 score. 600 at 20:1 good:bad odds, 50 points to double odds."""
    odds = (1 - p) / np.clip(p, 1e-6, None)
    return np.clip(600 + 50 / np.log(2) * np.log(odds / 20), 300, 900).round().astype(int)


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def reason_codes(shap_row, x_row, k=3, min_effect=0.05):
    """Top risk drivers and strengths. Small effects (< min_effect log-odds) are skipped."""
    pairs = [(n, v) for n, v in zip(x_row.index, shap_row) if n in FEATURES]
    hurts = sorted([p for p in pairs if p[1] > min_effect], key=lambda t: -t[1])[:k]
    helps = sorted([p for p in pairs if p[1] < -min_effect], key=lambda t: t[1])[:2]
    return ([FEATURES[n][1] for n, _ in hurts], [FEATURES[n][2] for n, _ in helps])


def main():
    df = pd.read_csv(ROOT / "data" / "msme_applications.csv")
    train = df[df.application_month < 16].reset_index(drop=True)
    test = df[df.application_month >= 16].reset_index(drop=True)
    Xtr, Xte = build_X(train), build_X(test)
    ytr, yte = train.default_12m.values, test.default_12m.values

    # ---- Baseline: logistic regression -----------------------------------
    lr_X = lambda X: X.assign(emi_to_net_cashflow=np.log1p(X.emi_to_net_cashflow),
                              mfs_avg_monthly_inflow=np.log(X.mfs_avg_monthly_inflow + 1))
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    lr.fit(lr_X(Xtr), ytr)
    p_lr = lr.predict_proba(lr_X(Xte))[:, 1]

    # ---- XGBoost with monotone constraints ---------------------------------
    mono = [FEATURES[c][0] if c in FEATURES else 0 for c in Xtr.columns]
    rng = np.random.default_rng(0)
    val_mask = rng.random(len(Xtr)) < 0.15
    model = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=4, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        monotone_constraints=tuple(mono), eval_metric="auc",
        early_stopping_rounds=100, n_jobs=2, random_state=0)
    model.fit(Xtr[~val_mask], ytr[~val_mask],
              eval_set=[(Xtr[val_mask], ytr[val_mask])], verbose=False)
    p_xgb = model.predict_proba(Xte)[:, 1]

    metrics = {}
    for name, p in [("logistic_regression", p_lr), ("xgboost_monotone", p_xgb)]:
        auc = roc_auc_score(yte, p)
        metrics[name] = {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4),
                         "ks": round(ks_stat(yte, p), 4),
                         "brier": round(brier_score_loss(yte, p), 4)}
    metrics["test_rows"] = int(len(test))
    metrics["test_default_rate"] = round(float(yte.mean()), 4)
    metrics["best_iteration"] = int(model.best_iteration)

    # ---- Scores, deciles, reason codes -------------------------------------
    test["pd"] = p_xgb
    test["score"] = to_score(p_xgb)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xte)
    rc = [reason_codes(sv[i], Xte.iloc[i]) for i in range(len(Xte))]
    test["risk_reasons"] = [" | ".join(r[0]) for r in rc]
    test["strengths"] = [" | ".join(r[1]) for r in rc]

    test["score_band"] = pd.qcut(test.score, 10, labels=False, duplicates="drop")
    bands = (test.groupby("score_band")
             .agg(min_score=("score", "min"), max_score=("score", "max"),
                  applicants=("score", "size"), avg_pd=("pd", "mean"),
                  actual_default_rate=("default_12m", "mean"))
             .round(4).reset_index(drop=True))
    bands.to_csv(OUT / "score_band_table.csv", index=False)

    # ---- Backtest vs collateral rule ---------------------------------------
    coll = test.has_land_collateral == 1
    coll_rate, coll_dr = coll.mean(), test.default_12m[coll].mean()
    order = np.argsort(p_xgb)
    n_same = int(round(coll_rate * len(test)))
    approved_same_rate = np.zeros(len(test), bool); approved_same_rate[order[:n_same]] = True
    dr_same_rate = test.default_12m[approved_same_rate].mean()
    # largest approval rate whose default rate <= a 5% portfolio target
    TARGET_DR = 0.05
    cum_dr = np.cumsum(yte[order]) / np.arange(1, len(test) + 1)
    ok = np.where(cum_dr <= TARGET_DR)[0]
    n_same_risk = int(ok.max() + 1) if len(ok) else 0
    approved_same_risk = np.zeros(len(test), bool); approved_same_risk[order[:n_same_risk]] = True
    cutoff_same_risk = int(test.score[approved_same_risk].min())

    def women_rate(mask):
        f = test.owner_female == 1
        return round(float(mask[f].mean()), 4), round(float(mask[~f].mean()), 4)

    backtest = {
        "collateral_rule": {"approval_rate": round(coll_rate, 4),
                            "default_rate_of_approved": round(coll_dr, 4),
                            "approval_women_vs_men": women_rate(coll.values)},
        "model_same_approval_rate": {"approval_rate": round(approved_same_rate.mean(), 4),
                                     "default_rate_of_approved": round(dr_same_rate, 4),
                                     "approval_women_vs_men": women_rate(approved_same_rate)},
        "model_5pct_default_target": {"approval_rate": round(approved_same_risk.mean(), 4),
                                    "default_rate_of_approved": round(float(yte[approved_same_risk].mean()), 4),
                                    "score_cutoff": cutoff_same_risk,
                                    "approval_women_vs_men": women_rate(approved_same_risk)},
    }
    metrics["backtest"] = backtest
    imp = pd.Series(np.abs(sv).mean(0), index=Xte.columns).sort_values(ascending=False)
    metrics["top_drivers_mean_abs_shap"] = imp.head(10).round(4).to_dict()

    # ---- Save artefacts ------------------------------------------------------
    cols = ["borrower_id", "sector", "division", "loan_amount_bdt", "score", "pd",
            "risk_reasons", "strengths", "default_12m"]
    test[cols].round({"pd": 4}).to_csv(OUT / "scored_test_applicants.csv", index=False)
    joblib.dump({"model": model, "columns": list(Xtr.columns), "features": FEATURES},
                OUT / "msme_credit_model.joblib")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- Charts ---------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc",
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    for name, p, c in [("XGBoost (monotone)", p_xgb, BLUE), ("Logistic regression", p_lr, ORANGE)]:
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name}  AUC {roc_auc_score(yte, p):.3f}")
    ax.plot([0, 1], [0, 1], color="#cccccc", lw=1, ls="--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title("ROC curve, out-of-time test set", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right"); ax.grid(alpha=0.25)

    ax = axes[1]
    bins = np.arange(300, 905, 20)
    ax.hist([test.score[yte == 1], test.score[yte == 0]], bins=bins, stacked=True,
            color=[ORANGE, BLUE], label=["Defaulted", "Repaid"], edgecolor="white", linewidth=1)
    ax.axvline(cutoff_same_risk, color=INK2, lw=1, ls="--")
    ax.text(cutoff_same_risk + 6, ax.get_ylim()[1] * 0.97, f"approval cutoff {cutoff_same_risk}",
            color=INK2, fontsize=9)
    ax.set(xlabel="Credit score (300 to 900)", ylabel="Applicants")
    ax.set_title("Score distribution by outcome", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left"); ax.grid(alpha=0.25, axis="y")

    ax = axes[2]
    appr = np.arange(1, len(test) + 1) / len(test)
    ax.plot(appr * 100, cum_dr * 100, color=BLUE, lw=2, label="Score-based lending")
    ax.scatter([coll_rate * 100], [coll_dr * 100], s=70, color=ORANGE, zorder=3,
               edgecolor="white", linewidth=2, label="Collateral-only rule")
    ax.scatter([approved_same_risk.mean() * 100], [TARGET_DR * 100], s=70, color=BLUE,
               zorder=3, edgecolor="white", linewidth=2)
    ax.annotate(f"{approved_same_risk.mean():.0%} approved\nat a 5% default target",
                (approved_same_risk.mean() * 100, TARGET_DR * 100), xytext=(-125, 22),
                textcoords="offset points", color=INK2, fontsize=9)
    ax.annotate(f"Collateral rule: {coll_rate:.0%} approved,\n{coll_dr:.1%} default",
                (coll_rate * 100, coll_dr * 100), xytext=(8, 8), textcoords="offset points", color=INK2, fontsize=9)
    ax.set(xlabel="Share of applicants approved (%)", ylabel="Default rate of approved loans (%)",
           xlim=(0, 100))
    ax.set_title("Approval vs default trade-off", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left"); ax.grid(alpha=0.25)
    ax.set_ylim(0, 15)
    fig.suptitle("MSME credit scoring prototype (synthetic data)", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "model_performance.png", dpi=150)

    print(json.dumps(metrics, indent=2))
    print(bands.to_string())


if __name__ == "__main__":
    main()
