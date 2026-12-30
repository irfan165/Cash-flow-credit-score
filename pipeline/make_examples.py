"""
Write example statements in three different real-world formats, taken from
borrowers in the test period (the model never trained on them):

  examples/statements/bkash_style_<id>.csv   English, unsigned amounts, info lines on top
  examples/statements/nagad_style_<id>.xlsx  Bangla headers, Debit/Credit columns, Bangla digits
  examples/statements/bank_style_<id>.pdf    Bank narrations, Debit/Credit, multi-page PDF

and a matching application JSON for each borrower.
Run:  python pipeline/make_examples.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "statements"
BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
NAGAD_TYPES = {"Received Money": "Receive Money", "Payment Received": "Merchant Payment Received",
               "Send Money": "Send Money", "Payment": "Merchant Pay", "Cash In": "Cash In",
               "Cash Out": "Cash Out", "Pay Bill": "Bill Pay", "Mobile Recharge": "Recharge"}


def bank_narration(row):
    cp = row.counterparty
    return {"Received Money": f"NPSB TRANSFER FROM {cp}", "Payment Received": f"BEFTN TRANSFER FROM {cp}",
            "Send Money": f"FUND TRANSFER TO {cp}", "Payment": f"FUND TRANSFER TO {cp}",
            "Cash In": "CASH DEPOSIT BRANCH", "Cash Out": "ATM WITHDRAWAL",
            "Pay Bill": f"{cp} ELECTRICITY BILL", "Mobile Recharge": "MOBILE RECHARGE GP"}[row.type]


def write_bkash(tx, bid, path):
    lines = ["bKash Customer Statement", f"Account Number,{tx.counterparty.iloc[0][:5]}XXXXX99",
             f"Statement Period,{tx.timestamp.min():%d %b %Y} - {tx.timestamp.max():%d %b %Y}", ""]
    body = pd.DataFrame({
        "Date & Time": tx.timestamp.dt.strftime("%d/%m/%Y %I:%M %p"),
        "Transaction ID": tx.txn_id, "Transaction Type": tx.type, "From/To": tx.counterparty,
        "Amount (BDT)": tx.amount.map(lambda v: f"{v:,.2f}"),
        "Balance": tx.balance.map(lambda v: f"{v:,.2f}")})
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
        body.to_csv(fh, index=False)


def write_nagad(tx, bid, path):
    debit = np.where(tx.sign < 0, tx.amount, np.nan)
    credit = np.where(tx.sign > 0, tx.amount, np.nan)
    df = pd.DataFrame({
        "তারিখ": tx.timestamp.dt.strftime("%Y-%m-%d %H:%M"),
        "লেনদেন আইডি": tx.txn_id,
        "বিবরণ": tx.type.map(NAGAD_TYPES),
        "নম্বর": tx.counterparty,
        "ডেবিট": [f"৳{v:,.2f}".translate(BN) if v == v else "" for v in debit],
        "ক্রেডিট": [f"{v:,.2f}" if v == v else "" for v in credit],
        "ব্যালেন্স": tx.balance.round(2)})
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame({"Nagad": ["Nagad Account Statement", f"Customer ID {bid}", ""]}).to_excel(
            xw, sheet_name="Summary", index=False, header=False)
        df.to_excel(xw, sheet_name="Transactions", index=False, startrow=2)


def write_bank_pdf(tx, bid, path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    rows = [["Date", "Particulars", "Debit", "Credit", "Balance"]]
    for r in tx.itertuples():
        amt = f"{r.amount:,.2f}"
        rows.append([f"{r.timestamp:%d-%b-%y}", bank_narration(r)[:38],
                     amt if r.sign < 0 else "", amt if r.sign > 0 else "", f"{r.balance:,.2f}"])
    st = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=36, bottomMargin=36)
    t = Table(rows, repeatRows=1, colWidths=[60, 220, 70, 70, 80])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.5),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                           ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                           ("ALIGN", (2, 1), (-1, -1), "RIGHT")]))
    doc.build([Paragraph("Example Bank PLC - Current Account Statement", st["Title"]),
               Paragraph(f"Customer reference: {bid}<br/>Branch: Motijheel, Dhaka", st["Normal"]),
               Spacer(1, 12), t])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    apps = pd.read_csv(ROOT / "data" / "raw" / "applications.csv")
    test = apps[apps.application_date >= "2026-08-01"]
    feats = pd.read_parquet(ROOT / "outputs" / "pipeline_features.parquet")
    import joblib
    b = joblib.load(ROOT / "models" / "statement_model.joblib")
    f = feats.set_index("borrower_id").loc[test.borrower_id, b["features"]]
    p = pd.Series(b["model"].predict_proba(f)[:, 1], index=f.index)
    # one low-risk repaid, one mid, one high-risk defaulted borrower
    lab = test.set_index("borrower_id").default_12m
    picks = {"bkash": p[lab == 0].sort_values().index[len(p[lab == 0]) // 10],
             "nagad": p.sort_values().index[int(len(p) * 0.6)],
             "bank": p[lab == 1].sort_values().index[-5]}
    ids = list(picks.values())
    tx = pd.read_parquet(ROOT / "data" / "raw" / "transactions.parquet",
                         filters=[("borrower_id", "in", ids)])
    for kind, bid in picks.items():
        app = test.set_index("borrower_id").loc[bid]
        t = tx[(tx.borrower_id == bid) & (tx.timestamp < app.application_date)]
        writer = {"bkash": write_bkash, "nagad": write_nagad, "bank": write_bank_pdf}[kind]
        ext = {"bkash": "csv", "nagad": "xlsx", "bank": "pdf"}[kind]
        writer(t, bid, OUT / f"{kind}_style_{bid}.{ext}")
        application = {"applicant_id": bid, "application_date": app.application_date,
                       "sector": app.sector, "loan_amount_bdt": float(app.loan_amount_bdt),
                       "tenure_months": int(app.tenure_months),
                       "business_age_years": float(app.business_age_years),
                       "has_trade_license": int(app.has_trade_license),
                       "prior_mfi_loans": int(app.prior_mfi_loans),
                       "prior_mfi_late_payments": int(app.prior_mfi_late_payments)}
        (OUT / f"application_{bid}.json").write_text(json.dumps(application, indent=2))
        print(f"{kind:6s} {bid}  model PD {p[bid]:.3f}  actual default {lab[bid]}  rows {len(t)}")


if __name__ == "__main__":
    main()
