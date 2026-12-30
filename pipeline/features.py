"""
Automatic feature engine: standard transactions + loan application -> model features.

Everything is computed from the raw statement over the 12 months before the
reference date (the application date, or the last transaction if none is given).
The same function is used for training and for scoring new statements, so the
model always sees features built exactly the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTH = 30.42
OUT_CATS = {"supplier_or_transfer", "cash_out", "bill", "recharge", "loan_repayment", "other"}
SECTORS = ["grocery_retail", "tailoring_garments", "agri_trading", "food_vendor",
           "electronics_repair", "transport", "handicrafts", "poultry_fisheries"]
ANNUAL_RATE = 0.24


def emi(loan, tenure, annual_rate=ANNUAL_RATE):
    r = annual_rate / 12
    return loan * r / (1 - (1 + r) ** -tenure)


def compute_features(tx: pd.DataFrame, app: dict, ref_date=None) -> tuple[dict, dict]:
    """tx needs: timestamp, amount (>0), direction (+1/-1), category, counterparty, balance."""
    ref = pd.Timestamp(ref_date) if ref_date is not None else tx.timestamp.max() + pd.Timedelta(seconds=1)
    tx = tx[(tx.timestamp < ref) & (tx.timestamp >= ref - pd.Timedelta(days=365))].copy()
    age_days = (ref - tx.timestamp).dt.total_seconds() / 86400
    tx["k"] = (age_days // MONTH).astype(int).clip(0, 11)      # 0 = most recent month

    first = tx.timestamp.min() if len(tx) else ref
    history_days = float((ref - first).days)
    n_months = int(min(12, max(1, np.ceil(history_days / MONTH))))
    months = np.arange(n_months)

    def monthly(mask):
        s = tx[mask].groupby("k").amount.sum().reindex(months, fill_value=0.0)
        return s.values[::-1]                                   # chronological order

    cust = tx.category == "customer_payment"
    out = tx.category.isin(OUT_CATS) & (tx.direction < 0)
    inflow = monthly(cust)
    outflow = monthly(out)
    cash_in = monthly(tx.category == "cash_in")

    avg_in = float(inflow.mean())
    safe_in = max(avg_in, 1.0)
    net_month = float((inflow - outflow).mean())
    f = {}
    f["mfs_avg_monthly_inflow"] = avg_in
    f["mfs_inflow_cv"] = float(inflow.std() / safe_in)
    f["mfs_inflow_trend"] = float(np.polyfit(np.arange(n_months), np.log(inflow + 1), 1)[0]) if n_months >= 3 else 0.0
    med = np.median(inflow)
    f["mfs_low_months"] = int((inflow < 0.25 * med).sum()) if med > 0 else n_months
    f["mfs_seasonal_peak_ratio"] = float(inflow.max() / med) if med > 0 else 0.0
    f["mfs_avg_txn_count"] = float(cust.sum() / n_months)
    payers = tx.loc[cust, "counterparty"]
    f["mfs_unique_payers"] = int(payers.nunique())
    f["mfs_top_payer_share"] = float(tx[cust].groupby("counterparty").amount.sum().max() / max(inflow.sum(), 1)) if cust.any() else 1.0
    f["mfs_net_cashflow_ratio"] = float(net_month / safe_in)
    f["mfs_cash_in_reliance"] = float(cash_in.sum() / max(inflow.sum(), 1))

    # balance behaviour (end-of-day balance)
    if tx.balance.notna().mean() > 0.8:
        daily = tx.dropna(subset=["balance"]).groupby(tx.timestamp.dt.date).balance.last()
        f["mfs_min_balance_ratio"] = float(daily.min() / safe_in)
        f["mfs_low_balance_day_share"] = float((daily < 0.05 * safe_in).mean())
    else:
        f["mfs_min_balance_ratio"] = np.nan
        f["mfs_low_balance_day_share"] = np.nan

    # bills, top-ups, suppliers
    bills = tx[tx.category == "bill"]
    f["bill_payment_month_ratio"] = float(bills.k.nunique() / n_months)
    f["bill_day_std"] = float(bills.timestamp.dt.day.std()) if len(bills) >= 3 else 15.0
    topups = tx[tx.category == "recharge"]
    f["topup_month_ratio"] = float(topups.k.nunique() / n_months)
    f["topup_per_month"] = float(len(topups) / n_months)
    sup = tx[(tx.category == "supplier_or_transfer") & (tx.direction < 0)]
    if len(sup):
        top = sup.groupby("counterparty").amount.sum().nlargest(3).index
        cover = sup[sup.counterparty.isin(top)].groupby("counterparty").k.nunique() / n_months
        f["supplier_payment_regularity"] = float(cover.mean())
        f["n_regular_suppliers"] = int((sup.groupby("counterparty").k.nunique() / n_months >= 0.5).sum())
    else:
        f["supplier_payment_regularity"] = 0.0
        f["n_regular_suppliers"] = 0

    # loan burden + application fields
    loan, tenure = float(app.get("loan_amount_bdt", 0)), int(app.get("tenure_months", 12))
    instalment = emi(loan, tenure) if loan > 0 else 0.0
    f["emi_to_net_cashflow"] = float(np.clip(instalment / max(net_month, 500), 0, 20))
    f["loan_to_avg_inflow"] = float(loan / safe_in)
    f["tenure_months"] = tenure
    f["business_age_years"] = float(app.get("business_age_years", np.nan))
    f["has_trade_license"] = float(app.get("has_trade_license", np.nan))
    f["prior_mfi_loans"] = float(app.get("prior_mfi_loans", np.nan))
    f["prior_mfi_late_payments"] = float(app.get("prior_mfi_late_payments", np.nan))
    for s in SECTORS[1:]:
        f[f"sector_{s}"] = float(app.get("sector") == s)

    diag = {
        "statement_period": f"{first.date()} to {(ref - pd.Timedelta(seconds=1)).date()}",
        "months_of_history": round(history_days / MONTH, 1),
        "transactions_used": int(len(tx)),
        "by_category": tx.category.value_counts().to_dict(),
        "monthly_business_inflow_bdt": [round(float(v)) for v in inflow],
        "estimated_monthly_instalment_bdt": round(instalment),
        "avg_monthly_net_cashflow_bdt": round(net_month),
    }
    return f, diag
