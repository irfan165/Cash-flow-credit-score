"""
Loan officer web app: upload a statement, enter the loan request, get the credit report.

Run (from the msme_credit folder):
    py -m pip install flask
    py webapp/app.py
Then open http://localhost:5000 in your browser.

Runs only on your own computer. Uploaded files are processed in a temporary folder
and deleted straight after scoring.
"""
import html
import json
import sys
import tempfile
from pathlib import Path

from flask import Flask, Response, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from score_statement import load_bundle, score_files  # noqa: E402
import report_ui  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024        # 20 MB per request
ALLOWED = {".csv", ".txt", ".xlsx", ".xls", ".xlsm", ".pdf"}
EXAMPLES = ROOT / "examples" / "statements"
BUNDLE = load_bundle()                                      # load the model once at startup
SECTORS = {"grocery_retail": "Grocery / retail shop", "tailoring_garments": "Tailoring / garments",
           "agri_trading": "Agricultural trading", "food_vendor": "Food vendor / restaurant",
           "electronics_repair": "Electronics / mobile repair", "transport": "Transport",
           "handicrafts": "Handicrafts", "poultry_fisheries": "Poultry / fisheries"}

EXAMPLE_CARDS = [
    ("BD201052", "Grocery shop, bKash statement", "Strong cash flow. CSV, English."),
    ("BD202770", "Tailor, Nagad statement", "Asks for more than it can repay. Excel, Bangla headers."),
    ("BD205294", "Agri trader, bank statement", "Irregular income. Multi-page PDF."),
]


def form_page(error=None, values=None):
    examples = [(f"/example/{bid}", t, d) for bid, t, d in EXAMPLE_CARDS
                if any(EXAMPLES.glob(f"*_{bid}.*"))]
    return report_ui.form_page(SECTORS, examples, error, values)


def report_page(result):
    return report_ui.report_page(result, nav='<a href="/">Score another application</a>')


def parse_application(f):
    def num(name, cast=float, default=None):
        v = (f.get(name) or "").strip()
        return cast(v) if v else default
    app_ = {"applicant_id": (f.get("applicant_id") or "Applicant").strip() or "Applicant",
            "sector": f.get("sector", "grocery_retail"),
            "loan_amount_bdt": float(str(f.get("loan_amount_bdt") or "0").replace(",", "") or 0) or None,
            "tenure_months": num("tenure_months", int, 12),
            "business_age_years": num("business_age_years", float, 0.0),
            "has_trade_license": num("has_trade_license", int, 0),
            "prior_mfi_loans": num("prior_mfi_loans", int, 0),
            "prior_mfi_late_payments": num("prior_mfi_late_payments", int, 0)}
    if not app_["loan_amount_bdt"]:
        raise ValueError("Enter the loan amount to score this application.")
    return app_


@app.get("/")
def index():
    return form_page()


@app.post("/score")
def score():
    files = [f for f in request.files.getlist("statements") if f and f.filename]
    if not files:
        return form_page("Choose at least one statement file.", request.form)
    bad = [f.filename for f in files if Path(f.filename).suffix.lower() not in ALLOWED]
    if bad:
        return form_page(f"{', '.join(bad)} is not a supported file type. Upload a CSV, Excel or PDF statement.",
                         request.form)
    try:
        application = parse_application(request.form)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, f in enumerate(files):
                p = Path(tmp) / f"{i}_{Path(f.filename).name}"
                f.save(p)
                paths.append(p)
            result = score_files(paths, application, bundle=BUNDLE)
        for s in result["data_quality"]["sources"]:          # show original names, not temp names
            s["file"] = s["file"].split("_", 1)[1] if "_" in s["file"] else s["file"]
        result["data_quality"]["warnings"] = [w.split("_", 1)[1] if w[:1].isdigit() and "_" in w else w
                                              for w in result["data_quality"]["warnings"]]
    except Exception as e:  # show a readable message instead of a crash page
        msg = str(e) or e.__class__.__name__
        if "header" in msg:
            msg = ("No transaction table was found. Check that the file is a statement with columns for date, "
                   "description and amount. Scanned PDFs need to be converted to text first.")
        return form_page(msg, request.form)
    return report_page(result)


@app.get("/example/<bid>")
def example(bid):
    files = [p for p in EXAMPLES.glob(f"*_{bid}.*") if p.suffix.lower() in ALLOWED]
    app_file = EXAMPLES / f"application_{bid}.json"
    if not files or not app_file.exists():
        return form_page("Example not found.")
    application = json.loads(app_file.read_text())
    return report_page(score_files(files, application, bundle=BUNDLE))


@app.post("/api/score")
def api_score():
    """JSON API for other systems: multipart upload with the same field names as the form."""
    files = [f for f in request.files.getlist("statements") if f and f.filename]
    try:
        application = parse_application(request.form)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, f in enumerate(files):
                p = Path(tmp) / f"{i}_{Path(f.filename).name}"
                f.save(p)
                paths.append(p)
            result = score_files(paths, application, bundle=BUNDLE)
        return Response(json.dumps(result, ensure_ascii=False, default=str), mimetype="application/json")
    except Exception as e:
        return Response(json.dumps({"error": str(e)}), status=400, mimetype="application/json")


if __name__ == "__main__":
    print("\n  MSME Credit Scoring is running. Open http://localhost:5000 in your browser.\n"
          "  Press Ctrl+C here to stop.\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
