"""
Simulate raw, transaction-level MFS statements for synthetic MSME borrowers.

Unlike src/generate_data.py (monthly summaries), this produces individual wallet
transactions the way a bKash statement lists them: date/time, transaction ID, type,
counterparty, amount and running balance. Each borrower also has a short loan
application (loan size, tenure, sector, business age, licence, prior loans) and a
12-month default outcome.

Realism choices:
- Real 2025-2026 calendar: Eid ul-Fitr (Mar 2025, Mar 2026), Eid ul-Adha (Jun 2025,
  May 2026), Boro harvest (Apr-May), Aman harvest (Nov-Dec), lean season (Sep-Oct).
- Customers pay through Received Money / Payment Received; suppliers are paid with
  Send Money / Payment; plus Cash In, Cash Out, Pay Bill and Mobile Recharge.
- Default depends on hidden borrower quality and true cash flow, so the model has
  to recover risk from raw transactions.

Run:  python pipeline/simulate_statements.py --n 6000
Outputs data/raw/transactions.parquet and data/raw/applications.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SECTORS = {  # share, base monthly inflow BDT, volatility, season, risk, avg ticket BDT
    "grocery_retail":     (0.22,  90_000, 0.20, "eid",     0.00,  900),
    "tailoring_garments": (0.12,  60_000, 0.30, "eid",     0.10, 1500),
    "agri_trading":       (0.12, 110_000, 0.45, "harvest", 0.25, 4000),
    "food_vendor":        (0.12,  45_000, 0.25, "eid",     0.15,  400),
    "electronics_repair": (0.08,  55_000, 0.25, "flat",    0.00, 1200),
    "transport":          (0.10,  70_000, 0.30, "eid",     0.20,  800),
    "handicrafts":        (0.08,  35_000, 0.40, "eid",     0.20, 1800),
    "poultry_fisheries":  (0.16,  80_000, 0.40, "harvest", 0.30, 3000),
}
DIVISIONS = {"Dhaka": (0.30, 0.70, "DESCO"), "Chattogram": (0.18, 0.55, "BPDB"),
             "Rajshahi": (0.10, 0.30, "NESCO"), "Khulna": (0.09, 0.35, "WZPDCL"),
             "Sylhet": (0.07, 0.30, "BPDB"), "Rangpur": (0.09, 0.20, "NESCO"),
             "Barishal": (0.07, 0.25, "WZPDCL"), "Mymensingh": (0.10, 0.25, "BREB")}
EID = {(2025, 3): 1.45, (2025, 6): 1.30, (2026, 3): 1.45, (2026, 5): 1.30}
HARVEST = {4: 1.3, 5: 1.35, 11: 1.3, 12: 1.35, 9: 0.8, 10: 0.8}
OPS = ["3", "4", "5", "6", "7", "8", "9"]
TELCO = ["Grameenphone", "Robi", "Banglalink", "Teletalk"]
ALNUM = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"))


def season_factor(kind, ts):
    if kind == "eid":
        return EID.get((ts.year, ts.month), 1.0)
    if kind == "harvest":
        return HARVEST.get(ts.month, 1.0)
    return 1.0


def phone(rng, n):
    ops = rng.choice(OPS, n)
    tail = rng.integers(0, 1000, n)
    return [f"01{o}XXXXX{t:03d}" for o, t in zip(ops, tail)]


def simulate_borrower(rng, i):
    bid = f"BD{200000 + i}"
    sec_names = list(SECTORS)
    sector = rng.choice(sec_names, p=[SECTORS[s][0] for s in sec_names])
    share, base, vol, season, sec_risk, ticket = SECTORS[sector]
    div_names = list(DIVISIONS)
    division = rng.choice(div_names, p=[DIVISIONS[d][0] for d in div_names])
    urban = rng.random() < DIVISIONS[division][1]
    utility = DIVISIONS[division][2]

    female = rng.random() < 0.28
    business_age = float(np.clip(rng.gamma(2.0, 2.5), 0.3, 30).round(1))
    q = rng.normal() + 0.05 * np.log1p(business_age)          # hidden quality
    licence = rng.random() < np.clip(0.25 + 0.04 * business_age + 0.15 * urban, 0, 0.92)

    app_date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 365)))
    start = app_date - pd.Timedelta(days=365)
    edges = [start + pd.Timedelta(days=30.42 * k) for k in range(13)]

    scale = base * np.exp(rng.normal(0, 0.55)) * (1 + 0.25 * urban)
    trend = rng.normal(0, 0.025) + 0.012 * q
    noise_sd = vol * (1.15 - 0.25 * np.tanh(q))
    p_dead = np.clip(0.03 - 0.02 * q, 0.002, 0.15)
    spend_ratio = np.clip(0.80 - 0.05 * q + rng.normal(0, 0.05), 0.55, 1.08)
    p_supplier = np.clip(0.60 + 0.15 * q, 0.2, 0.97)
    p_bill = np.clip(0.80 + 0.10 * q, 0.35, 0.99)
    bill_day, bill_sd = int(rng.integers(3, 20)), 1.5 + 3.5 * (1 - np.clip(0.5 + 0.3 * q, 0, 1))
    topup_rate = np.clip(2.5 + 1.2 * q, 0.3, 6)
    n_suppliers = int(rng.integers(2, 7))
    suppliers = phone(rng, n_suppliers)
    pool = max(3, int(rng.poisson(10 + 25 * np.log1p(scale / 50_000) + 4 * q)))
    customers = phone(rng, pool)
    cust_w = 1 / np.arange(1, pool + 1) ** 0.9
    cust_w /= cust_w.sum()
    own = phone(rng, 1)[0]

    rows, true_in, true_out = [], [], []

    def add(ts, typ, cp, amt, sign):
        rows.append((ts, typ, cp, round(float(amt), 2), sign))

    for k in range(12):
        a, b = edges[k], edges[k + 1]
        mid = a + (b - a) / 2
        days = max(int((b - a).days), 1)
        day0 = a.normalize()

        def rand_ts(n):  # business hours 08:00-22:00, whole seconds
            secs = rng.integers(0, days, n) * 86400 + rng.integers(8 * 3600, 22 * 3600, n)
            ts = day0 + pd.to_timedelta(np.sort(secs), unit="s")
            return list(pd.Series(ts).clip(a, b - pd.Timedelta(seconds=1)))
        inflow = scale * season_factor(season, mid) * np.exp(trend * (k - 11)) * np.exp(rng.normal(0, noise_sd))
        if rng.random() < p_dead:
            inflow *= rng.uniform(0, 0.15)
        true_in.append(inflow)

        # customer payments
        n_in = int(np.clip(rng.poisson(max(inflow / ticket, 1)), 1, 45))
        amts = inflow * rng.dirichlet(np.full(n_in, 2.0))
        payers = rng.choice(pool, n_in, p=cust_w)
        merchant = rng.random() < 0.5
        for ts, amt, p in zip(rand_ts(n_in), amts, payers):
            add(ts, "Payment Received" if merchant and rng.random() < 0.6 else "Received Money",
                customers[p], amt, +1)

        # own cash deposits at agent points
        for ts in rand_ts(rng.poisson(1.0)):
            add(ts, "Cash In", phone(rng, 1)[0], inflow * rng.uniform(0.03, 0.12), +1)

        outflow = inflow * spend_ratio * np.exp(rng.normal(0, 0.08))
        true_out.append(outflow)
        # suppliers
        paid = [s for s in range(n_suppliers) if rng.random() < p_supplier] or [0]
        sup_total = 0.58 * outflow
        sup_split = sup_total * rng.dirichlet(np.ones(len(paid)) * 3)
        for s, tot in zip(paid, sup_split):
            n_pay = int(rng.integers(1, 4))
            for ts, amt in zip(rand_ts(n_pay), tot * rng.dirichlet(np.ones(n_pay) * 2)):
                add(ts, "Send Money" if rng.random() < 0.7 else "Payment", suppliers[s], amt, -1)
        # cash out
        n_co = 1 + rng.poisson(2)
        for ts, amt in zip(rand_ts(n_co), 0.36 * outflow * rng.dirichlet(np.ones(n_co) * 2)):
            add(ts, "Cash Out", phone(rng, 1)[0], amt, -1)
        # utility bill
        if rng.random() < p_bill:
            day = int(np.clip(round(bill_day + rng.normal(0, bill_sd)), 1, 28))
            ts = pd.Timestamp(year=mid.year, month=mid.month, day=day, hour=int(rng.integers(9, 21)))
            ts = min(max(ts, a), b - pd.Timedelta(minutes=1))
            add(ts, "Pay Bill", utility, rng.uniform(700, 3500) * (1 + 0.5 * urban), -1)
        # mobile recharge
        for ts in rand_ts(rng.poisson(topup_rate)):
            add(ts, "Mobile Recharge", own if rng.random() < 0.8 else rng.choice(TELCO),
                rng.choice([20, 50, 100, 149, 199, 299, 499]), -1)

    tx = pd.DataFrame(rows, columns=["timestamp", "type", "counterparty", "amount", "sign"])
    tx = tx.sort_values("timestamp").reset_index(drop=True)
    cum = (tx.amount * tx.sign).cumsum()
    buffer = scale * rng.uniform(0.02, 0.3) * (1 + 0.5 * np.tanh(q))
    tx["balance"] = (cum + max(0.0, -cum.min()) + buffer).round(2)
    tx["txn_id"] = ["".join(rng.choice(ALNUM, 10)) for _ in range(len(tx))]
    tx.insert(0, "borrower_id", bid)

    # loan application
    tenure = int(rng.choice([6, 12, 18, 24], p=[0.15, 0.5, 0.2, 0.15]))
    loan = float(round(scale * rng.uniform(1.0, 4.5), -3))
    r = 0.24 / 12
    emi = loan * r / (1 - (1 + r) ** -tenure)
    prior_loans = int(rng.poisson(1.2 + 0.1 * min(business_age, 10)))
    prior_late = int(rng.binomial(prior_loans * 12, np.clip(0.04 - 0.03 * q, 0.002, 0.25))) if prior_loans else 0

    true_in, true_out = np.array(true_in), np.array(true_out)
    net = max((true_in - true_out).mean(), 500)
    low = (true_in < 0.25 * np.median(true_in)).sum()
    logit = (-3.6 - 0.95 * q + 0.75 * np.log(np.clip(emi / net, 0.05, 20))
             + 1.2 * min(true_in.std() / true_in.mean(), 1.5) + 0.25 * low
             + 0.20 * min(prior_late, 8) - 0.12 * np.log1p(business_age)
             + sec_risk + 0.10 * (not urban) + rng.normal(0, 0.45))
    app = dict(borrower_id=bid, application_date=app_date.date().isoformat(), sector=sector,
               division=division, urban=int(urban), owner_female=int(female),
               business_age_years=business_age, has_trade_license=int(licence),
               loan_amount_bdt=loan, tenure_months=tenure,
               prior_mfi_loans=prior_loans, prior_mfi_late_payments=prior_late,
               default_12m=int(rng.random() < 1 / (1 + np.exp(-logit))))
    return tx, app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = ROOT / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    txs, apps = [], []
    for i in range(a.n):
        tx, app = simulate_borrower(rng, i)
        txs.append(tx); apps.append(app)
        if (i + 1) % 1000 == 0:
            print(f"  simulated {i + 1:,} borrowers")
    tx = pd.concat(txs, ignore_index=True)
    tx.to_parquet(out / "transactions.parquet", index=False)
    apps = pd.DataFrame(apps)
    apps.to_csv(out / "applications.csv", index=False)
    print(f"{len(apps):,} borrowers, {len(tx):,} transactions "
          f"({len(tx) / len(apps):.0f} per borrower), default rate {apps.default_12m.mean():.1%}")


if __name__ == "__main__":
    main()
