# MSME Credit Scoring Prototype (Bangladesh)

> **New in v0.2: raw statement pipeline.** Drop in a bKash, Nagad or bank statement
> (CSV, Excel or PDF, any layout) and get a score, decision and reasons. See
> "Statement pipeline" below. The original summary-data model (v0.1) is in `src/`.

Cash-flow based credit scoring for micro and small businesses, built for lenders
(MFIs, NBFIs, digital banks) who want to lend without land collateral.

**Important:** all data here is synthetic. The results show how the method works,
not how it will perform on a real loan book. Real performance must be measured on
a partner lender's historical data.

## What it does

1. **`src/generate_data.py`** creates 20,000 synthetic loan applications with 12 months
   of MFS wallet activity (bKash/Nagad style), utility and mobile top-up behaviour,
   supplier payments, prior microfinance history, sector seasonality (Eid, harvest)
   and a 12-month default outcome.
2. **`src/train.py`** trains a logistic regression baseline and an XGBoost model with
   monotonic constraints, using an out-of-time split (older applications train, newer
   ones test). It converts the probability of default into a 300 to 900 score, writes
   plain-language reason codes for every applicant (SHAP), and backtests against a
   collateral-only lending rule, including approval rates for women-led businesses.
3. **`src/score_applicant.py`** scores one new applicant from a JSON file and returns
   the score, probability of default, a suggested decision and the reasons.

## Run it

```bash
pip install -r requirements.txt
python src/generate_data.py          # writes data/msme_applications.csv
python src/train.py                  # writes everything in outputs/
python src/score_applicant.py examples/applicant.json
```

## Results on the synthetic test set (6,697 applications, 12.2% default)

| Model | AUC | Gini | KS |
|---|---|---|---|
| Logistic regression | 0.820 | 0.641 | 0.483 |
| XGBoost (monotone) | 0.815 | 0.630 | 0.473 |

| Lending policy | Approved | Default rate of approved | Women approved / men approved |
|---|---|---|---|
| Collateral only | 24% | 10.6% | 15% / 28% |
| Score, same approval rate | 24% | 1.5% | 25% / 24% |
| Score, 5% default target (cutoff 531) | 69% | 5.0% | 69% / 69% |

The two models score about the same here because the synthetic default process is
mostly linear. On real data with interactions (sector x season, for example) the
tree model usually pulls ahead; keep both and pick the champion on the partner's data.

## Score scale

600 = 20:1 good-to-bad odds. Every 50 points doubles the odds.
`outputs/score_band_table.csv` shows predicted vs actual default rate per score decile.

## Fairness design

- Owner gender, owner age, urban/rural location and land collateral are **not** model inputs.
- Gender is kept in the data only to check approval rates by group.
- Monotonic constraints stop the model from learning counter-intuitive rules
  (for example, more late payments can never raise a score).
- Every decline comes with up to three reasons a loan officer can explain to the applicant.

## Outputs

| File | Contents |
|---|---|
| `outputs/metrics.json` | Model metrics, backtest, top drivers |
| `outputs/model_performance.png` | ROC curve, score distribution, approval vs default trade-off |
| `outputs/score_band_table.csv` | Calibration by score decile |
| `outputs/scored_test_applicants.csv` | Score, PD and reason codes for each test applicant |
| `outputs/msme_credit_model.joblib` | Trained model |

## Next steps toward a real pilot

1. Map the features to what a partner lender actually has (MFS statements, loan
   ledgers, bill records). Most features can be computed from 6 to 12 months of
   wallet statements.
2. Retrain on the partner's historical loans and compare against their current
   approval decisions (backtest).
3. Run a shadow pilot: score new applications alongside the current process for
   3 months without affecting decisions.
4. Add monitoring (population stability, drift) and a reject-inference step before
   going live.

---

## Statement pipeline (v0.2)

```bash
python pipeline/score_statement.py examples/statements/bkash_style_BD201052.csv \
    --application examples/statements/application_BD201052.json \
    --html report.html
```

Several statements for one business can be passed together (for example bKash + bank);
duplicate transactions are removed.

### What happens, with no manual steps

1. **Read** (`pipeline/parser.py`): opens CSV, Excel or PDF; finds the table even when
   logos or account details sit above it; recognises English and Bangla column names;
   handles signed amounts, Debit/Credit columns or Dr/Cr markers; parses "Tk 1,250",
   "৳১,২৫০", "(500)" and day-first dates; extracts counterparties from bank narrations.
2. **Classify** each transaction: customer payment, cash in, supplier/transfer,
   cash out, bill, mobile recharge, loan repayment.
3. **Compute features** (`pipeline/features.py`) over the last 12 months: monthly income,
   irregularity, trend, dead months, customer concentration, net cash flow, balance stress,
   bill and top-up regularity, supplier relationships, instalment burden.
4. **Score** with a monotone XGBoost model, convert to 300 to 900, add SHAP reasons.
5. **Check data quality**: under 6 months of history or 20 customer payments goes to a
   loan officer; a missing loan amount gives an indicative score only.
6. **Report**: JSON for systems, a one-page HTML report for loan officers.

### Results (synthetic, out-of-time test: 1,979 applicants, 12.2% default)

| Metric | Value |
|---|---|
| AUC / Gini / KS | 0.790 / 0.581 / 0.449 |
| Approval rate at a 5% default target | 63% (cutoff 548) |
| Women / men approved at cutoff | 66% / 62% |

The example files reproduce the training-time predictions exactly (bKash example: PD 3.1%
in both), which confirms the parser and feature engine match what the model learned from.

### Example files (`examples/statements/`)

| File | Format | Result |
|---|---|---|
| `bkash_style_BD201052.csv` | English headers, unsigned amounts, info lines on top | 632, Approve (repaid) |
| `nagad_style_BD202770.xlsx` | Bangla headers, Debit/Credit, Bangla digits, 2 sheets | 549, Approve (repaid) |
| `bank_style_BD205294.pdf` | Bank narrations, multi-page PDF | 347, Decline (defaulted) |

Reports for each are in `examples/reports/`.

### Rebuild from scratch

```bash
python pipeline/simulate_statements.py --n 6000   # ~6 minutes, 3.5M transactions
python pipeline/train.py                          # ~1 minute
python pipeline/make_examples.py
```

### Affordability (v0.3)

Each report includes **What this business can afford**: for 6, 12, 18 and 24 months, the largest
loan that passes both the score cutoff and a cash-flow rule (instalment no more than average
monthly net cash flow, DSCR >= 1.0, set by `MIN_DSCR` in `score_statement.py`). If the requested
loan fails, it suggests a longer tenure for the same amount, or a smaller amount. A requested
instalment above net cash flow turns an Approve into a Refer.

### Web app for loan officers (v0.4)

```bash
py -m pip install flask
py webapp/app.py
```
Open http://localhost:5000. Upload one or more statements, enter the loan request, and the
report opens in the browser (print or save as PDF from there). The three example borrowers
are one click away for demos. Files are processed on your computer and deleted after scoring.
Other systems can call `POST /api/score` with the same form fields to get JSON back.

### Design (v0.5)

The web app and HTML reports share one design (`pipeline/report_ui.py`): ledger green, the
decision shown as an ink stamp, Hind Siliguri for English and Bangla labels (bundled in
`webapp/static/fonts`, SIL Open Font License, so it works offline). The form has drag and drop
upload, a live monthly instalment estimate and a progress state; the report has real month
names, the requested term highlighted in the affordability table, and the parsing details
folded away under "How the statement was read".

### Known limits

- Trained on simulated bKash-style wallets. Bank statements look different (fewer phone
  top-ups, for example), so "phone activity" reasons on bank-only files are unreliable until
  the model is trained on real bank data. Phone top-ups are also the strongest signal in this
  synthetic data, which a real loan book may not confirm.
- Scanned PDFs need OCR first; only text-based PDFs are read.
- Transaction categories use keyword rules. Real statements will need more rules, and later
  a small classifier trained on labelled transactions.
