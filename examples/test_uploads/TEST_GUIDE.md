# Test uploads for the MSME Credit Scoring web app

Start the app (`py webapp/app.py`), open http://localhost:5000, upload one file and type the
values below into the form. All borrowers are synthetic and were not used to train the model.

| File | Format | Applicant ID | Sector | Loan (Tk) | Tenure | Business age | Trade licence | Previous loans | Late payments | Expected result |
|---|---|---|---|---|---|---|---|---|---|---|
| 01_bkash_strong.csv | bKash CSV | BD203580 | Grocery / retail shop | 157000 | 12 | 2.9 | No | 1 | 0 | 642, Approve |
| 02_rocket_good.csv | Rocket CSV (Dr/Cr column) | BD202496 | Handicrafts | 55000 | 12 | 1.7 | No | 2 | 0 | 613, Approve |
| 03_nagad_bangla_medium.xlsx | Nagad Excel, Bangla headers | BD201807 | Grocery / retail shop | 424000 | 12 | 2.2 | Yes | 0 | 0 | 571, Approve |
| 04_bank_risky.pdf | Bank PDF, 2+ pages | BD200209 | Agricultural trading | 323000 | 12 | 1.1 | No | 0 | 0 | 475, Decline |
| 05_bkash_very_risky.csv | bKash CSV | BD203551 | Grocery / retail shop | 589000 | 12 | 2.9 | No | 1 | 3 | 392, Decline |
| 06_bkash_only_4_months.csv | bKash CSV, only 4 months | BD200937 | Food vendor / restaurant | 82000 | 12 | 3.6 | Yes | 0 | 0 | 641, Refer to loan officer (not enough statement history) |

## What actually happened to each borrower

| File | Model's estimate | Actual outcome |
|---|---|---|
| 01_bkash_strong.csv | Approve | Repaid |
| 02_rocket_good.csv | Approve | Repaid |
| 03_nagad_bangla_medium.xlsx | Approve | Defaulted |
| 04_bank_risky.pdf | Decline | Repaid |
| 05_bkash_very_risky.csv | Decline | Repaid |
| 06_bkash_only_4_months.csv | Refer to loan officer (not enough statement history) | Repaid |

The model gives probabilities, not certainties. A 10% default risk still means 1 in 10
such borrowers default, and a 40% risk means most still repay. That is why some outcomes
above do not match the decision; judge the model on many borrowers (AUC, default rate of
approved loans), never on one.

## Things to try

- Change the loan amount on 01 to 400000 and watch the decision and affordability table change.
- Upload 01 twice in one go: the duplicate transactions are detected and removed.
- Upload 06 to see the 'not enough statement history' check.
- Set late payments on 02 to 6 and see the score drop.
