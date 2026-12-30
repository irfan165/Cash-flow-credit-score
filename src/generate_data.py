"""
Synthetic Bangladesh MSME borrower dataset.

Each row is a loan application from a micro/small business. For each applicant we
simulate 12 months of mobile financial services (MFS) wallet activity (bKash/Nagad
style), utility and mobile top-up behaviour, prior microfinance history, and
business profile. Default (90+ days past due within 12 months) is driven by a
hidden "true risk" built mostly from cash-flow behaviour, so a good model has to
learn from transactions rather than collateral.

Deliberate realism choices:
- Land collateral is only weakly related to repayment, and women own it far less
  often, which is why collateral-based lending excludes many good borrowers.
- Owner gender is NOT used as a model feature; it is kept only for fairness checks.
- Seasonality: Eid months and harvest months create inflow spikes that vary by sector.

Run:  python src/generate_data.py --n 20000 --seed 42
"""
import argparse
import numpy as np
import pandas as pd

DIVISIONS = {  # name: (share of applicants, urban share)
    "Dhaka": (0.30, 0.70), "Chattogram": (0.18, 0.55), "Rajshahi": (0.10, 0.30),
    "Khulna": (0.09, 0.35), "Sylhet": (0.07, 0.30), "Rangpur": (0.09, 0.20),
    "Barishal": (0.07, 0.25), "Mymensingh": (0.10, 0.25),
}
SECTORS = {  # name: (share, base monthly inflow BDT, volatility, seasonal profile, base risk)
    "grocery_retail":     (0.22,  90_000, 0.20, "eid",     0.00),
    "tailoring_garments": (0.12,  60_000, 0.30, "eid",     0.10),
    "agri_trading":       (0.12, 110_000, 0.45, "harvest", 0.25),
    "food_vendor":        (0.12,  45_000, 0.25, "eid",     0.15),
    "electronics_repair": (0.08,  55_000, 0.25, "flat",    0.00),
    "transport":          (0.10,  70_000, 0.30, "eid",     0.20),
    "handicrafts":        (0.08,  35_000, 0.40, "eid",     0.20),
    "poultry_fisheries":  (0.16,  80_000, 0.40, "harvest", 0.30),
}
# Month index 0..11 of the 12 months before application. Fixed calendar positions
# are a simplification: two Eid peaks and two harvest (Aman/Boro) peaks.
SEASONAL = {
    "eid":     np.array([1, 1, 1.5, 1, 1, 1, 1, 1.35, 1, 1, 1, 1]),
    "harvest": np.array([1.4, 1, 0.8, 0.8, 1.35, 1, 1, 0.8, 0.8, 1, 1, 1]),
    "flat":    np.ones(12),
}


def simulate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    div_names = list(DIVISIONS)
    division = rng.choice(div_names, n, p=[DIVISIONS[d][0] for d in div_names])
    urban = rng.random(n) < np.array([DIVISIONS[d][1] for d in division])

    sec_names = list(SECTORS)
    sector = rng.choice(sec_names, n, p=[SECTORS[s][0] for s in sec_names])
    base_inflow = np.array([SECTORS[s][1] for s in sector], float)
    vol = np.array([SECTORS[s][2] for s in sector])
    sector_risk = np.array([SECTORS[s][4] for s in sector])

    female_owner = rng.random(n) < 0.28
    owner_age = rng.integers(20, 63, n)
    business_age = np.clip(rng.gamma(2.0, 2.5, n), 0.3, 30).round(1)
    trade_license = rng.random(n) < np.clip(0.25 + 0.04 * business_age + 0.15 * urban, 0, 0.92)
    # Land collateral: driven by age/wealth/rurality and much rarer for women.
    land_p = 0.10 + 0.006 * (owner_age - 20) + 0.08 * (~urban) - 0.13 * female_owner
    land_collateral = rng.random(n) < np.clip(land_p, 0.02, 0.6)

    # Hidden borrower quality (discipline, management skill). Weakly tied to land.
    quality = rng.normal(0, 1, n) + 0.15 * land_collateral + 0.05 * np.log1p(business_age)

    # ---- 12 months of MFS inflows -------------------------------------------
    scale = base_inflow * np.exp(rng.normal(0, 0.55, n)) * (1 + 0.25 * urban)
    trend = rng.normal(0.0, 0.025, n) + 0.012 * quality        # monthly growth rate
    months = np.arange(12)
    seas = np.stack([SEASONAL[SECTORS[s][3]] for s in sector])
    noise_sd = (vol * (1.15 - 0.25 * np.tanh(quality)))[:, None]
    inflow = (scale[:, None] * seas * np.exp(trend[:, None] * (months - 11))
              * np.exp(rng.normal(0, 1, (n, 12)) * noise_sd))
    # Dead months (shop closed, shocks): more likely for weaker borrowers.
    dead = rng.random((n, 12)) < np.clip(0.03 - 0.02 * quality, 0.002, 0.15)[:, None]
    inflow[dead] *= rng.uniform(0, 0.15, dead.sum())

    # Outflows: supplier payments, rent, household draw. Weak borrowers spend
    # a larger share of what comes in.
    spend_ratio = np.clip(0.80 - 0.05 * quality + rng.normal(0, 0.05, n), 0.55, 1.08)
    outflow = inflow * spend_ratio[:, None] * np.exp(rng.normal(0, 0.08, (n, 12)))

    txn_count = rng.poisson(np.clip(inflow / 1_500, 3, None))
    unique_payers = np.clip(rng.poisson(8 + 20 * np.log1p(scale / 50_000) + 3 * quality), 1, None)
    end_balance = np.clip(np.cumsum(inflow - outflow, axis=1)
                          + scale[:, None] * rng.uniform(0.05, 0.4, (n, 1)), 0, None)

    # ---- Other alternative data ---------------------------------------------
    utility_on_time = np.clip(rng.beta(6 + 3 * quality.clip(-1.5, 2), 2), 0, 1)
    topup_regular = np.clip(rng.beta(5 + 2 * quality.clip(-1.5, 2), 2.5), 0, 1)
    supplier_regular = np.clip(0.6 + 0.12 * quality + rng.normal(0, 0.12, n), 0, 1)
    prior_mfi_loans = rng.poisson(1.2 + 0.1 * business_age.clip(0, 10))
    prior_late = rng.binomial(prior_mfi_loans * 12,
                              np.clip(0.04 - 0.03 * quality, 0.002, 0.25))
    prior_late = np.where(prior_mfi_loans == 0, 0, prior_late)

    # ---- Loan request --------------------------------------------------------
    tenure = rng.choice([6, 12, 18, 24], n, p=[0.15, 0.5, 0.2, 0.15])
    loan_amount = (scale * rng.uniform(1.0, 4.5, n)).round(-3)
    monthly_rate = 0.24 / 12  # ~24% annual, typical for MFI/NBFI SME lending
    emi = loan_amount * monthly_rate / (1 - (1 + monthly_rate) ** -tenure)

    # ---- Derived features (what a lender would compute) ---------------------
    avg_in = inflow.mean(1)
    net_cf = (inflow - outflow).mean(1)
    slope = np.polyfit(months, np.log(inflow.T + 1), 1)[0]
    df = pd.DataFrame({
        "borrower_id": [f"BD{100000 + i}" for i in range(n)],
        "application_month": rng.integers(0, 24, n),     # for out-of-time split
        "division": division,
        "urban": urban.astype(int),
        "sector": sector,
        "owner_female": female_owner.astype(int),       # fairness checks only
        "owner_age": owner_age,
        "business_age_years": business_age,
        "has_trade_license": trade_license.astype(int),
        "has_land_collateral": land_collateral.astype(int),  # baseline rule only
        "loan_amount_bdt": loan_amount,
        "tenure_months": tenure,
        "emi_bdt": emi.round(0),
        "mfs_avg_monthly_inflow": avg_in.round(0),
        "mfs_inflow_cv": (inflow.std(1) / avg_in).round(3),
        "mfs_inflow_trend": slope.round(4),
        "mfs_low_months": (inflow < 0.25 * np.median(inflow, 1, keepdims=True)).sum(1),
        "mfs_avg_txn_count": txn_count.mean(1).round(1),
        "mfs_unique_payers": unique_payers,
        "mfs_net_cashflow_ratio": (net_cf / avg_in).round(3),
        "mfs_min_balance_ratio": (end_balance.min(1) / avg_in).round(3),
        "mfs_seasonal_peak_ratio": (inflow.max(1) / np.median(inflow, 1)).round(3),
        "emi_to_net_cashflow": np.clip(emi / np.maximum(net_cf, 500), 0, 20).round(3),
        "utility_on_time_ratio": utility_on_time.round(3),
        "mobile_topup_regularity": topup_regular.round(3),
        "supplier_payment_regularity": supplier_regular.round(3),
        "prior_mfi_loans": prior_mfi_loans,
        "prior_mfi_late_payments": prior_late,
    })

    # ---- True default process -----------------------------------------------
    # Hidden quality and repayment burden dominate; some sector and shock risk.
    burden = np.log(df["emi_to_net_cashflow"].clip(0.05, 20))
    logit = (-3.45
             - 0.95 * quality
             + 0.75 * burden
             + 1.2 * df["mfs_inflow_cv"].clip(0, 1.5)
             + 0.25 * df["mfs_low_months"]
             + 0.20 * df["prior_mfi_late_payments"].clip(0, 8)
             - 0.12 * np.log1p(df["business_age_years"])
             + sector_risk
             + 0.10 * (~urban)
             + rng.normal(0, 0.45, n))                   # unobservable shocks
    df["default_12m"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/msme_applications.csv")
    a = ap.parse_args()
    d = simulate(a.n, a.seed)
    d.to_csv(a.out, index=False)
    print(f"Wrote {len(d):,} rows to {a.out}")
    print(f"Default rate: {d.default_12m.mean():.1%}")
    print(d.groupby("has_land_collateral").default_12m.agg(["mean", "size"]))
    print(d.groupby("owner_female")[["default_12m", "has_land_collateral"]].mean())
    print(d.groupby("sector").default_12m.mean().round(3))
