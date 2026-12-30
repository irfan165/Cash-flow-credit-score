"""
Read any MFS or bank statement and turn it into one standard transaction table.

Handles, with no manual mapping:
- File types: CSV, Excel (.xlsx/.xls), PDF (tables extracted with pdfplumber)
- Header rows that are not on the first line (logos, account info above the table)
- English or Bangla column names, and many naming styles (bKash, Nagad, Rocket, banks)
- One signed amount column, or separate Debit/Credit columns, or a Dr/Cr marker
- Amounts like "Tk 1,250.00", "৳১,২৫০", "(500)", "1,250 Dr"
- Day-first dates in mixed formats ("21/11/2025 14:05", "2025-11-21", "21-Nov-25")

Output columns: timestamp, description, counterparty, amount (always positive),
direction (+1 money in, -1 money out), balance, category.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

HEADER_SYNONYMS = {
    "date": ["date & time", "date and time", "datetime", "transaction date", "txn date",
             "trans date", "value date", "posting date", "date", "time", "তারিখ", "সময়"],
    "description": ["transaction type", "txn type", "trans type", "type", "particulars",
                    "description", "details", "narration", "remarks", "service", "বিবরণ", "ধরন"],
    "counterparty": ["counterparty", "from/to", "to/from", "sender/receiver", "receiver/sender",
                     "account no", "wallet", "number", "beneficiary", "recipient", "sender",
                     "receiver", "merchant", "প্রাপক", "প্রেরক", "নম্বর"],
    "amount": ["amount (bdt)", "amount(bdt)", "amount (tk)", "amount(tk)", "transaction amount",
               "amount", "taka", "টাকা", "পরিমাণ"],
    "debit": ["debit", "withdrawal", "withdraw", "dr amount", "money out", "out", "ডেবিট", "উত্তোলন"],
    "credit": ["credit", "deposit", "cr amount", "money in", "in", "ক্রেডিট", "জমা"],
    "balance": ["available balance", "closing balance", "running balance", "balance", "ব্যালেন্স", "স্থিতি"],
    "drcr": ["dr/cr", "cr/dr", "debit/credit", "direction", "in/out"],
    "txn_id": ["transaction id", "txn id", "trx id", "trxid", "reference", "ref no", "ref"],
}

# Transaction categories. Order matters: first match wins.
CATEGORY_RULES = [
    ("bill",            +0, r"pay ?bill|bill ?pay|utility|desco|dpdc|bpdb|nesco|wzpdcl|breb|"
                            r"palli bidyut|titas|karnaphuli gas|wasa|electricity|বিদ্যুৎ|বিল"),
    ("recharge",        -1, r"recharge|top ?-?up|airtime|flexiload|grameenphone|robi|banglalink|teletalk|রিচার্জ"),
    ("cash_out",        -1, r"cash ?out|atm|withdrawal|ক্যাশ আউট"),
    ("cash_in",         +1, r"cash ?in|cash deposit|ক্যাশ ইন"),
    ("loan_repayment",  -1, r"loan repay|emi|installment|instalment|কিস্তি"),
    ("customer_payment", +1, r"payment received|received money|receive money|money received|"
                             r"merchant (payment )?received|transfer from|npsb.*from|beftn.*from|"
                             r"incoming|collection|add money|fund received|funds received|received from|"
                             r"credit received|remittance received|টাকা গ্রহণ"),
    ("supplier_or_transfer", -1, r"send money|payment|merchant pay|transfer to|npsb.*to|beftn.*to|"
                                 r"fund transfer|bkash to|outgoing|সেন্ড মানি|পেমেন্ট"),
]


def parse_dates(dates: pd.Series) -> pd.Series:
    """Year-first dates (2026-11-03) are read as year-month-day; everything else day-first
    (03/11/2026, 3-Nov-26), which is the Bangladeshi convention."""
    iso = dates.str.match(r"^\s*\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    if iso.any():
        out[iso] = pd.to_datetime(dates[iso].str.replace(r"[/.]", "-", regex=True),
                                  errors="coerce", format="mixed", dayfirst=False)
    if (~iso).any():
        out[~iso] = pd.to_datetime(dates[~iso], dayfirst=True, errors="coerce", format="mixed")
    return out


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def parse_amount(x) -> float:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).translate(BN_DIGITS).strip()
    if s in ("", "-", "--", "nan", "None"):
        return np.nan
    neg = s.startswith("(") and s.endswith(")") or s.startswith("-") or s.lower().endswith("dr")
    s = re.sub(r"(?i)tk\.?|bdt|৳|dr|cr|,|\s|\(|\)|\+", "", s).lstrip("-")
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return -v if neg else v


def _read_raw(path: Path) -> pd.DataFrame:
    """Read the file with no header assumption; header detection happens later."""
    suf = path.suffix.lower()
    if suf in (".csv", ".txt"):
        import csv
        for enc in ("utf-8-sig", "utf-16", "cp1252"):
            try:
                text = path.read_text(encoding=enc)
                break
            except (UnicodeError, UnicodeDecodeError):
                continue
        else:
            raise ValueError(f"Could not decode {path.name}")
        lines = text.splitlines()
        sample = "\n".join(lines[: min(len(lines), 60)])
        try:
            delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delim = ","
        rows = list(csv.reader(lines, delimiter=delim))   # ragged rows are fine (info lines on top)
        width = max(len(r) for r in rows)
        return pd.DataFrame([r + [None] * (width - len(r)) for r in rows], dtype=str)
    if suf in (".xlsx", ".xlsm", ".xls"):
        sheets = pd.read_excel(path, header=None, dtype=str, sheet_name=None)
        return max(sheets.values(), key=len)          # the transaction sheet is the biggest
    if suf == ".pdf":
        import pdfplumber
        rows = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                for table in page.extract_tables():
                    rows.extend(table)
        if not rows:
            raise ValueError("No tables found in PDF (scanned PDFs need OCR first)")
        width = max(len(r) for r in rows)
        return pd.DataFrame([list(r) + [None] * (width - len(r)) for r in rows], dtype=str)
    raise ValueError(f"Unsupported file type: {suf}")


def _match_header(cell: str):
    c = _norm(cell)
    if not c or c == "nan":
        return None
    for field, names in HEADER_SYNONYMS.items():
        for n in names:
            if c == n or (len(n) > 3 and n in c):
                return field
    return None


def _find_header_row(raw: pd.DataFrame, max_scan=40) -> int:
    best, best_row = 0, None
    for i in range(min(max_scan, len(raw))):
        fields = {_match_header(v) for v in raw.iloc[i].tolist()} - {None}
        score = len(fields) + (2 if "date" in fields else 0)
        if score > best:
            best, best_row = score, i
    if best_row is None or best < 4:
        raise ValueError("Could not find a transaction table header in this file")
    return best_row


def read_statement(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Return (standard transactions, info dict with detected mapping and warnings)."""
    path = Path(path)
    raw = _read_raw(path)
    h = _find_header_row(raw)
    header = [str(v) for v in raw.iloc[h].tolist()]
    body = raw.iloc[h + 1:].reset_index(drop=True)
    body.columns = range(body.shape[1])

    mapping = {}
    for j, cell in enumerate(header):
        f = _match_header(cell)
        if f and f not in mapping:
            mapping[f] = j
    warnings = []

    df = pd.DataFrame()
    dates = body[mapping["date"]].astype(str).str.translate(BN_DIGITS).str.strip()
    df["timestamp"] = parse_dates(dates)
    df["description"] = body[mapping["description"]].astype(str) if "description" in mapping else ""
    df["counterparty"] = body[mapping["counterparty"]].astype(str) if "counterparty" in mapping else ""
    df["txn_id"] = body[mapping["txn_id"]].astype(str) if "txn_id" in mapping else ""
    df["balance"] = body[mapping["balance"]].map(parse_amount) if "balance" in mapping else np.nan

    if "debit" in mapping or "credit" in mapping:
        dr = body[mapping["debit"]].map(parse_amount).abs() if "debit" in mapping else 0
        cr = body[mapping["credit"]].map(parse_amount).abs() if "credit" in mapping else 0
        dr, cr = pd.Series(dr).fillna(0), pd.Series(cr).fillna(0)
        df["amount"] = np.where(cr > 0, cr, dr)
        df["direction"] = np.where(cr > 0, 1, np.where(dr > 0, -1, 0))
        amount_style = "debit/credit columns"
    elif "amount" in mapping:
        amt = body[mapping["amount"]].map(parse_amount)
        df["amount"] = amt.abs()
        df["direction"] = np.sign(amt).astype(int)
        amount_style = "single amount column"
        if "drcr" in mapping:
            flag = body[mapping["drcr"]].astype(str).str.lower().str.strip()
            df.loc[flag.str.startswith(("dr", "debit", "out")), "direction"] = -1
            df.loc[flag.str.startswith(("cr", "credit", "in")), "direction"] = 1
            amount_style += " + Dr/Cr marker"
    else:
        raise ValueError("No amount, debit or credit column found")

    # drop totals, blank lines, page footers
    df = df[df.timestamp.notna() & df.amount.notna() & (df.amount > 0)].copy()
    if "counterparty" not in mapping:
        # bank narrations often carry the account or phone number: "NPSB TRANSFER FROM 0171XXXX123"
        extracted = df.description.str.extract(r"(01\d[\dX*]{5,9}\d{2,3}|\b\d{9,17}\b)", expand=False)
        df["counterparty"] = extracted.fillna(df.description.str.upper().str.replace(r"\d", "", regex=True).str.strip())
        warnings.append("No counterparty column; counterparties were extracted from descriptions")

    df["category"] = df.apply(lambda r: categorize(r.description), axis=1)
    # Unsigned amounts: infer direction from category, then from balance changes.
    unsigned = (df.direction >= 0) & ("debit" not in mapping) & ("credit" not in mapping) & ("drcr" not in mapping)
    if unsigned.all():
        df["direction"] = df.category.map(lambda c: dict((k, d) for k, d, _ in CATEGORY_RULES).get(c, 0))
        if df.balance.notna().mean() > 0.8:
            d = np.sign(df.balance.diff())
            fill = (df.direction == 0) & d.notna() & (d != 0)
            df.loc[fill, "direction"] = d[fill].astype(int)
        df.loc[df.category == "bill", "direction"] = -1
        amount_style += " (direction inferred from transaction type)"
    df.loc[(df.category == "bill") & (df.direction == 0), "direction"] = -1
    unknown = (df.direction == 0).sum()
    if unknown:
        warnings.append(f"{unknown} transactions with unknown direction were dropped")
        df = df[df.direction != 0]

    df = df.sort_values("timestamp").reset_index(drop=True)
    info = {"file": path.name, "header_row": int(h), "columns_detected": {k: header[v] for k, v in mapping.items()},
            "amount_style": amount_style, "transactions": int(len(df)), "warnings": warnings}
    return df, info


def categorize(description: str) -> str:
    d = _norm(description)
    for cat, _, pattern in CATEGORY_RULES:
        if re.search(pattern, d):
            return cat
    return "other"
