"""
Shared look for the loan officer screens: design tokens, the upload form and the credit report.

Concept: a lender's ledger. Ledger green for structure, plain paper for content, and the
decision applied like an ink stamp, the one bold element on the page.
"""
from __future__ import annotations

import html
from datetime import date, timedelta

esc = html.escape

from base64 import b64encode
from pathlib import Path

FONT_DIR = Path(__file__).resolve().parents[1] / "webapp" / "static" / "fonts"
RANGES = {"latin": "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2212,U+FEFF,U+FFFD",
          "bengali": "U+0951-0952,U+0964-0965,U+0980-09FE,U+1CD0-1CF9,U+200C-200D,U+20B9,U+25CC,U+A8F1"}


def font_css(mode: str = "static") -> str:
    """Hind Siliguri (SIL Open Font License), bundled so Bangla renders offline.
    mode "static": served by the web app. mode "embed": inlined, for standalone HTML reports."""
    rules = []
    weights = (400, 500, 600, 700) if mode == "static" else (400, 600, 700)
    for subset in ("latin", "bengali"):
        for w in weights if subset == "latin" else (400, 600):
            name = f"hind-siliguri-{subset}-{w}-normal.woff2"
            if mode == "static":
                src = f"/static/fonts/{name}"
            else:
                f = FONT_DIR / name
                if not f.exists():
                    continue
                src = "data:font/woff2;base64," + b64encode(f.read_bytes()).decode()
            rules.append(f"@font-face{{font-family:'Hind Siliguri';font-style:normal;font-display:swap;font-weight:{w};"
                         f"src:url({src}) format('woff2');unicode-range:{RANGES[subset]}}}")
    return "".join(rules)


BASE_CSS = """
:root{
  --ledger:#0e3b2e; --ledger-2:#1d5a47; --paper:#f7f8f5; --sheet:#ffffff;
  --ink:#1b211e; --ink-2:#56605b; --rule:#dfe5e1; --rule-blue:#d9e3ec;
  --approve:#1f7a4d; --refer:#b07800; --decline:#b3261e; --focus:#2f6fd6;
  --font:"Hind Siliguri",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 var(--font);font-feature-settings:"tnum" 1}
a{color:var(--ledger-2)}
:focus-visible{outline:3px solid var(--focus);outline-offset:2px;border-radius:4px}
.top{background:var(--ledger);color:#fff}
.top .in{max-width:1040px;margin:0 auto;padding:14px 24px;display:flex;align-items:center;justify-content:space-between;gap:16px}
.brand{font-weight:700;font-size:18px;letter-spacing:.2px;display:flex;align-items:baseline;gap:10px}
.brand small{font-weight:400;font-size:14px;opacity:.75}
.top a{color:#fff;font-size:15px;text-decoration:none;border-bottom:1px solid rgba(255,255,255,.4)}
.top a:hover{border-bottom-color:#fff}
.wrap{max-width:1040px;margin:0 auto;padding:28px 24px 56px}
h1{font-size:30px;line-height:1.2;margin:0 0 6px;font-weight:700}
h2{font-size:19px;line-height:1.3;margin:0 0 4px;font-weight:600}
.bn{font-weight:400;color:var(--ink-2);font-size:.82em;margin-left:8px}
.lede{color:var(--ink-2);margin:0 0 24px;max-width:62ch}
.sheet{background:var(--sheet);border:1px solid var(--rule);border-radius:6px}
.muted{color:var(--ink-2);font-size:14px}
.btn{font:600 16px/1 var(--font);border:0;border-radius:6px;padding:14px 22px;cursor:pointer;background:var(--ledger);color:#fff}
.btn:hover{background:var(--ledger-2)}
.btn[disabled]{opacity:.6;cursor:progress}
.link-btn{font:500 15px/1.3 var(--font);background:none;border:0;color:var(--ledger-2);cursor:pointer;padding:0;text-decoration:underline}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media (max-width:600px){.brand small{display:none}.wrap{padding:22px 16px 48px}h1{font-size:26px}}
@media print{.top,.no-print{display:none!important}body{background:#fff}.wrap{padding:0}}
"""

# ---------------------------------------------------------------------------- form
FORM_CSS = """
.grid{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:28px;align-items:start}
.step{padding:24px 26px;border-bottom:1px solid var(--rule)}
.step:last-child{border-bottom:0}
.step-head{display:flex;gap:14px;align-items:baseline;margin-bottom:16px}
.num{flex:none;width:28px;height:28px;border-radius:50%;background:var(--ledger);color:#fff;font-weight:600;
     display:grid;place-items:center;font-size:15px;transform:translateY(4px)}
.drop{position:relative;border:2px dashed #a9bdb4;border-radius:8px;padding:30px 20px;text-align:center;
      background:#fbfcfb;transition:border-color .15s,background-color .15s}
.drop.over{border-color:var(--ledger);background:#eef5f1}
.drop input{position:absolute;inset:0;opacity:0;cursor:pointer}
.drop strong{display:block;font-size:17px;margin-bottom:2px}
.chips{list-style:none;margin:14px 0 0;padding:0;display:grid;gap:8px}
.chip{display:flex;align-items:center;gap:12px;padding:10px 12px;border:1px solid var(--rule);border-radius:6px;background:#fff}
.chip .ext{flex:none;font-size:12px;font-weight:700;color:#fff;background:var(--ledger-2);border-radius:4px;padding:3px 6px}
.chip .name{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chip .size{color:var(--ink-2);font-size:14px}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:16px 18px}
.field label{display:block;font-weight:500;font-size:15px;margin-bottom:6px}
.field .hint{display:block;color:var(--ink-2);font-size:13px;margin-top:5px;min-height:1.2em}
.field input,.field select{width:100%;font:16px/1.3 var(--font);padding:11px 12px;border:1px solid #c5cfca;border-radius:6px;background:#fff;color:var(--ink)}
.field input:focus,.field select:focus{border-color:var(--ledger)}
.money{position:relative}
.money span{position:absolute;left:12px;top:50%;transform:translateY(-50%);color:var(--ink-2)}
.money input{padding-left:36px}
.seg{display:flex;border:1px solid #c5cfca;border-radius:6px;overflow:hidden}
.seg label{flex:1;margin:0;text-align:center;padding:10px 4px;cursor:pointer;font-weight:500;border-right:1px solid #c5cfca;background:#fff}
.seg label:last-child{border-right:0}
.seg input{position:absolute;opacity:0;pointer-events:none}
.seg input:checked+span{color:#fff}
.seg label:has(input:checked){background:var(--ledger);color:#fff}
.seg label:has(input:focus-visible){outline:3px solid var(--focus);outline-offset:-3px}
.submit{display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:20px 26px;background:#f2f5f3;border-top:1px solid var(--rule);border-radius:0 0 6px 6px}
.err{border:1px solid #e7b3ae;background:#fbeeed;color:#6f1712;border-radius:6px;padding:14px 16px;margin:0 0 20px}
.err b{display:block}
aside .sheet{padding:20px}
aside h2{font-size:17px}
.ex{display:block;width:100%;text-align:left;margin-top:12px;padding:12px 14px;border:1px solid var(--rule);border-radius:6px;
    background:#fff;text-decoration:none;color:var(--ink)}
.ex:hover{border-color:var(--ledger-2);background:#f4f8f6}
.ex b{display:block;font-weight:600}
.ex span{font-size:14px;color:var(--ink-2)}
.gets{margin:22px 0 0;padding:0;list-style:none;display:grid;gap:10px;font-size:15px}
.gets li{padding-left:18px;position:relative}
.gets li::before{content:"";position:absolute;left:0;top:.6em;width:8px;height:8px;border-radius:2px;background:var(--ledger-2)}
.busy{position:fixed;inset:0;background:rgba(247,248,245,.92);display:none;place-items:center;z-index:10}
.busy.on{display:grid}
.busy .box{text-align:center}
.spin{width:38px;height:38px;border-radius:50%;border:4px solid var(--rule);border-top-color:var(--ledger);margin:0 auto 14px;animation:s 1s linear infinite}
@keyframes s{to{transform:rotate(360deg)}}
@media (max-width:860px){.grid{grid-template-columns:1fr}.fields{grid-template-columns:1fr}}
"""

FORM_JS = """
(function(){
  const input=document.getElementById('files'), drop=document.getElementById('drop'), list=document.getElementById('chips');
  let store=new DataTransfer();
  const kb=n=>n>1048576?(n/1048576).toFixed(1)+' MB':Math.max(1,Math.round(n/1024))+' KB';
  function render(){
    list.innerHTML='';
    [...store.files].forEach((f,i)=>{
      const li=document.createElement('li'); li.className='chip';
      const ext=(f.name.split('.').pop()||'').toUpperCase().slice(0,4);
      li.innerHTML='<span class="ext"></span><span class="name"></span><span class="size"></span><button type="button" class="link-btn">Remove</button>';
      li.querySelector('.ext').textContent=ext; li.querySelector('.name').textContent=f.name; li.querySelector('.size').textContent=kb(f.size);
      li.querySelector('button').setAttribute('aria-label','Remove '+f.name);
      li.querySelector('button').onclick=()=>{const d=new DataTransfer();[...store.files].forEach((g,j)=>{if(j!==i)d.items.add(g)});store=d;input.files=store.files;render()};
      list.appendChild(li);
    });
    document.getElementById('dropmsg').textContent=store.files.length?'Add another statement':'Drop statement files here, or click to choose';
  }
  function add(files){[...files].forEach(f=>{if(![...store.files].some(g=>g.name===f.name&&g.size===f.size))store.items.add(f)});input.files=store.files;render()}
  input.addEventListener('change',()=>add(input.files));
  ['dragenter','dragover'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over')}));
  ['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over')}));
  drop.addEventListener('drop',ev=>add(ev.dataTransfer.files));

  const amt=document.getElementById('amount'), hint=document.getElementById('emi');
  function emi(){
    const v=parseFloat((amt.value||'').replace(/,/g,'')), t=parseInt(document.querySelector('input[name=tenure_months]:checked').value);
    if(!v){hint.textContent='';return}
    const r=0.24/12, m=v*r/(1-Math.pow(1+r,-t));
    hint.textContent='About Tk '+Math.round(m).toLocaleString('en-IN')+' a month over '+t+' months at 24% a year';
  }
  amt.addEventListener('input',emi); document.querySelectorAll('input[name=tenure_months]').forEach(r=>r.addEventListener('change',emi)); emi();

  const form=document.getElementById('form');
  form.addEventListener('submit',ev=>{
    if(!store.files.length&&!input.files.length){ev.preventDefault();document.getElementById('fileerr').textContent='Choose at least one statement file.';drop.focus();return}
    document.getElementById('busy').classList.add('on'); form.querySelector('button[type=submit]').disabled=true;
  });
  document.querySelectorAll('a.ex').forEach(a=>a.addEventListener('click',()=>document.getElementById('busy').classList.add('on')));
  window.addEventListener('pageshow',()=>{document.getElementById('busy').classList.remove('on');form.querySelector('button[type=submit]').disabled=false});
})();
"""


def top_bar(right_html=""):
    return (f'<header class="top"><div class="in"><div class="brand">Khata Credit<small>MSME cash-flow scoring</small></div>'
            f'{right_html}</div></header>')


def form_page(sectors: dict, examples: list, error: str | None = None, values: dict | None = None) -> str:
    v = values or {}
    opts = "".join(f'<option value="{k}"{" selected" if v.get("sector") == k else ""}>{esc(lbl)}</option>'
                   for k, lbl in sectors.items())
    tenure = str(v.get("tenure_months", "12"))
    seg = "".join(f'<label><input type="radio" name="tenure_months" value="{t}"{" checked" if tenure == str(t) else ""}>'
                  f'<span>{t} mo</span></label>' for t in (6, 12, 18, 24))
    lic = str(v.get("has_trade_license", "1"))
    lic_seg = "".join(f'<label><input type="radio" name="has_trade_license" value="{val}"{" checked" if lic == val else ""}>'
                      f'<span>{lbl}</span></label>' for val, lbl in (("1", "Yes"), ("0", "No")))
    ex_html = "".join(f'<a class="ex" href="{esc(href)}"><b>{esc(title)}</b><span>{esc(desc)}</span></a>'
                      for href, title, desc in examples)
    err = (f'<div class="err" role="alert"><b>This statement could not be scored.</b>{esc(error)}</div>' if error else "")
    val = lambda k, d="": esc(str(v.get(k, d)))
    body = f"""
{top_bar()}
<main class="wrap">
<h1>Score a loan application</h1>
<p class="lede">Upload the business's mobile wallet or bank statements and enter the loan request.
You get a credit score, the reasons behind it and the largest loan the business can afford.</p>
{err}
<div class="grid">
<form id="form" class="sheet" method="post" action="/score" enctype="multipart/form-data" novalidate>
  <section class="step">
    <div class="step-head"><span class="num">1</span><div><h2>Statements<span class="bn" lang="bn">স্টেটমেন্ট</span></h2>
      <div class="muted">bKash, Nagad, Rocket or bank. CSV, Excel or PDF, English or Bangla, 6 to 12 months.</div></div></div>
    <div class="drop" id="drop" tabindex="-1">
      <input id="files" type="file" name="statements" multiple accept=".csv,.xlsx,.xls,.pdf,.txt" aria-describedby="dropmsg fileerr">
      <strong id="dropmsg">Drop statement files here, or click to choose</strong>
      <span class="muted">Several files for one business are combined; repeated transactions are removed.</span>
    </div>
    <div id="fileerr" class="muted" role="status" style="color:var(--decline);margin-top:8px"></div>
    <ul class="chips" id="chips" aria-live="polite"></ul>
  </section>
  <section class="step">
    <div class="step-head"><span class="num">2</span><div><h2>Loan request<span class="bn" lang="bn">ঋণ আবেদন</span></h2>
      <div class="muted">From the application form.</div></div></div>
    <div class="fields">
      <div class="field"><label for="aid">Applicant name or ID</label><input id="aid" name="applicant_id" value="{val('applicant_id')}" placeholder="Rahim Tailors"></div>
      <div class="field"><label for="sector">Business type</label><select id="sector" name="sector">{opts}</select></div>
      <div class="field"><label for="amount">Loan amount</label><div class="money"><span>Tk</span>
        <input id="amount" name="loan_amount_bdt" inputmode="numeric" required value="{val('loan_amount_bdt')}" placeholder="100000" aria-describedby="emi"></div>
        <span class="hint" id="emi" aria-live="polite"></span></div>
      <div class="field"><label id="tl">Repay over</label><div class="seg" role="radiogroup" aria-labelledby="tl">{seg}</div></div>
      <div class="field"><label for="age">Years in business</label><input id="age" name="business_age_years" type="number" min="0" step="0.5" value="{val('business_age_years', '3')}"></div>
      <div class="field"><label id="ll">Trade licence</label><div class="seg" role="radiogroup" aria-labelledby="ll">{lic_seg}</div></div>
      <div class="field"><label for="pl">Previous microfinance loans</label><input id="pl" name="prior_mfi_loans" type="number" min="0" value="{val('prior_mfi_loans', '0')}"></div>
      <div class="field"><label for="lp">Late instalments on those loans</label><input id="lp" name="prior_mfi_late_payments" type="number" min="0" value="{val('prior_mfi_late_payments', '0')}"></div>
    </div>
  </section>
  <div class="submit"><button class="btn" type="submit">Score application</button>
    <span class="muted">Files are read on this computer and deleted after scoring.</span></div>
</form>
<aside>
  <div class="sheet"><h2>Try an example borrower</h2>
    <div class="muted">Synthetic borrowers the model has never seen.</div>{ex_html}
    <ul class="gets"><li>Score from 300 to 900 and default risk</li><li>Approve, refer or decline, with reasons</li>
    <li>Largest affordable loan for each term</li><li>Monthly income chart from the statement</li></ul>
  </div>
</aside>
</div>
</main>
<div class="busy" id="busy" role="status" aria-live="assertive"><div class="box"><div class="spin"></div>
<b>Reading statement</b><div class="muted">Sorting transactions and checking cash flow</div></div></div>
<script>{FORM_JS}</script>"""
    return page("Score a loan application", FORM_CSS, body)


# -------------------------------------------------------------------------- report
REPORT_CSS = """
.head{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;margin-bottom:18px}
.head .muted{margin-top:2px}
.verdict{display:grid;grid-template-columns:auto 1fr auto;gap:36px;align-items:center;padding:28px 30px}
.score{font-size:72px;line-height:.9;font-weight:700;letter-spacing:-1px}
.score-l{font-size:15px;color:var(--ink-2);margin-bottom:8px}
.scale{position:relative;height:56px;margin-top:6px}
.track{position:absolute;left:0;right:0;top:18px;height:8px;border-radius:4px;
       background:linear-gradient(90deg,#d9534a 0%,#e2a63b 38%,#7fb26a 62%,#1f7a4d 100%)}
.cut{position:absolute;top:8px;height:28px;border-left:2px solid var(--ink)}
.cut span{position:absolute;top:32px;transform:translateX(-50%);white-space:nowrap;font-size:13px;color:var(--ink-2)}
.pin{position:absolute;top:10px;width:24px;height:24px;margin-left:-12px;border-radius:50%;background:var(--sheet);border:5px solid var(--ink)}
.ends{display:flex;justify-content:space-between;font-size:13px;color:var(--ink-2);margin-top:-18px}
.pd{font-size:15px;color:var(--ink-2);margin-top:6px}
.pd b{color:var(--ink);font-size:20px}
.stamp{--c:var(--refer);color:var(--c);border:3px solid var(--c);border-radius:8px;padding:10px 18px 8px;text-align:center;
       transform:rotate(-4deg);box-shadow:inset 0 0 0 2px var(--sheet),inset 0 0 0 4px var(--c);min-width:170px;
       background:color-mix(in srgb,var(--c) 5%,#fff)}
.stamp b{display:block;font-size:30px;line-height:1.05;font-weight:700;letter-spacing:.5px}
.stamp span{display:block;font-size:13px;font-weight:500;margin-top:2px;max-width:200px}
.stamp.approve{--c:var(--approve)} .stamp.decline{--c:var(--decline)}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}
.pad{padding:22px 26px}
.why{list-style:none;margin:12px 0 0;padding:0;display:grid;gap:10px}
.why li{display:flex;gap:10px;align-items:flex-start}
.why i{flex:none;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-style:normal;font-weight:700;color:#fff;font-size:15px;line-height:1;margin-top:1px}
.why.minus i{background:var(--decline)} .why.plus i{background:var(--approve)}
.none{color:var(--ink-2);margin-top:12px}
.afford{margin-top:20px}
.offer{font-size:18px;line-height:1.45;margin:8px 0 18px;max-width:70ch}
table{border-collapse:collapse;width:100%;font-size:15px}
th{text-align:left;font-weight:500;color:var(--ink-2);font-size:14px;padding:8px 10px;border-bottom:1px solid var(--rule)}
td{padding:10px;border-bottom:1px solid var(--rule)}
td.n,th.n{text-align:right}
tr.req td{background:#eef5f1;font-weight:600}
tr.req td:first-child{box-shadow:inset 4px 0 0 var(--ledger)}
.barcell{width:38%}
.mini{height:10px;border-radius:2px;background:var(--ledger-2)}
.chart{margin-top:20px}
.chart svg{display:block;width:100%;height:auto;margin-top:6px;min-width:560px}
.scroll{overflow-x:auto}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin-top:12px;font-size:14px;color:var(--ink-2)}
.legend span{display:inline-flex;align-items:center;gap:7px}
.sw{width:12px;height:12px;border-radius:2px;background:#1d5a47;display:inline-block}.sw.low{background:#b3261e}
.dash{width:20px;border-top:2px dashed #1b211e;display:inline-block}
.chart .facts{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:18px;border-top:1px solid var(--rule);padding-top:16px}
.facts div{font-size:14px;color:var(--ink-2)} .facts b{display:block;font-size:20px;color:var(--ink)}
.facts .warn b{color:var(--decline)}
details{margin-top:20px}
summary{cursor:pointer;font-weight:600;padding:18px 26px;list-style:none}
summary::-webkit-details-marker{display:none}
summary::after{content:"Show";float:right;font-weight:500;color:var(--ledger-2);text-decoration:underline}
details[open] summary::after{content:"Hide"}
.dq{padding:0 26px 22px}
.dq ul{margin:6px 0 14px;padding-left:20px}
.foot{margin-top:24px;font-size:13px;color:var(--ink-2)}
td.n{white-space:nowrap}
@media (max-width:600px){.barcell,th.bc,.sc{display:none}.pad{padding:20px 18px}.verdict{padding:22px 18px}table{font-size:14px}td,th{padding:9px 6px}}
@media (max-width:860px){.verdict{grid-template-columns:1fr;gap:22px}.cols{grid-template-columns:1fr}.chart .facts{grid-template-columns:1fr}.stamp{justify-self:start}}
@media print{.verdict,.pad,details{break-inside:avoid}details .dq{display:block}}
"""


def _month_labels(period: str, n: int) -> list[str]:
    try:
        end = date.fromisoformat(period.split(" to ")[1])
    except Exception:
        return [f"M{i + 1}" for i in range(n)]
    labels = []
    for k in range(n - 1, -1, -1):           # bins are 30.42 days counted back from the end
        mid = end - timedelta(days=30.42 * k + 15)
        labels.append(mid.strftime("%b"))
    return labels


def _chart(inflow, labels, avg):
    if not inflow:
        return ""
    W, H, top_pad, bot = 720, 220, 18, 28
    n, gap = len(inflow), 10
    bw = (W - 56 - gap * (n - 1)) / n
    peak = max(max(inflow), 1)
    mag = 10 ** (len(str(int(peak))) - 1)
    vmax = next(m * mag for m in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * mag >= peak * 1.05)
    y = lambda v: top_pad + (H - top_pad - bot) * (1 - v / vmax)
    grid = "".join(f'<line x1="56" x2="{W}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="#e6ebe8"/>'
                   f'<text x="48" y="{y(t) + 4:.1f}" text-anchor="end" font-size="12" fill="#56605b">{t / 1000:g}k</text>'
                   for t in (0, vmax / 2, vmax))
    bars = ""
    for i, (v, lab) in enumerate(zip(inflow, labels)):
        x = 56 + i * (bw + gap)
        h = max((H - top_pad - bot) * v / vmax, 1.5)
        low = v < 0.25 * sorted(inflow)[len(inflow) // 2]
        bars += (f'<g><rect x="{x:.1f}" y="{y(v):.1f}" width="{bw:.1f}" height="{h:.1f}" rx="3" '
                 f'fill="{"#b3261e" if low else "#1d5a47"}"><title>{lab}: Tk {v:,}</title></rect>'
                 f'<text x="{x + bw / 2:.1f}" y="{H - 8}" text-anchor="middle" font-size="12" fill="#56605b">{lab}</text></g>')
    ay = y(avg)
    avg_line = f'<line x1="56" x2="{W}" y1="{ay:.1f}" y2="{ay:.1f}" stroke="#1b211e" stroke-width="1.5" stroke-dasharray="5 4"/>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Monthly income from customers, last {n} months">'
            f'{grid}{bars}{avg_line}</svg>')


def report_body(r: dict) -> str:
    dec = r["decision"]
    kind = "approve" if dec.startswith("Approve") else "decline" if dec.startswith("Decline") else "refer"
    word = {"approve": "Approve", "decline": "Decline"}.get(kind, "Indicative" if dec.startswith("Indicative") else "Refer")
    why_dec = dec[dec.find("(") + 1:dec.rfind(")")].capitalize() if "(" in dec else {
        "approve": "Meets score and cash-flow checks", "decline": "Risk is above the lender's limit",
        "refer": "Needs a loan officer's review"}[kind]
    pos = max(0, min(100, (r["score"] - 300) / 6))
    cut = (r["approval_cutoff"] - 300) / 6
    risks = "".join(f"<li><i aria-hidden='true'>&minus;</i><span>{esc(x)}</span></li>" for x in r["main_risk_factors"])
    goods = "".join(f"<li><i aria-hidden='true'>+</i><span>{esc(x)}</span></li>" for x in r["main_strengths"])
    cs = r["cash_flow_summary"]
    inflow = cs["monthly_business_inflow_bdt"]
    avg = sum(inflow) / len(inflow) if inflow else 0
    req = r.get("loan_request") or {}
    net, inst = cs["avg_monthly_net_cashflow_bdt"], cs["estimated_monthly_instalment_bdt"]

    af = r.get("affordability")
    afford = ""
    if af:
        opts = af["options"]
        mx = max([o["max_loan_bdt"] for o in opts] + [req.get("amount", 0), 1])
        rows = ""
        for o in opts:
            is_req = o["tenure_months"] == req.get("tenure")
            rows += (f'<tr class="{"req" if is_req else ""}"><td>{o["tenure_months"]} months'
                     f'{" (requested)" if is_req else ""}</td><td class="n">Tk {o["max_loan_bdt"]:,}</td>'
                     f'<td class="barcell"><div class="mini" style="width:{o["max_loan_bdt"] / mx * 100:.0f}%"></div></td>'
                     f'<td class="n">Tk {o["monthly_instalment_bdt"]:,}</td><td class="n sc">{o["score"]}</td></tr>')
        table = (f'<table><thead><tr><th>Term</th><th class="n">Largest loan</th><th class="bc"><span class="sr">Relative size</span></th>'
                 f'<th class="n">Monthly instalment</th><th class="n sc">Score</th></tr></thead><tbody>{rows}</tbody></table>'
                 if opts else "")
        ask = (f'<div class="muted">Requested: Tk {int(req["amount"]):,} over {req["tenure"]} months, '
               f'about Tk {inst:,} a month.</div>' if req.get("amount") else "")
        afford = (f'<section class="sheet pad afford"><h2>What this business can afford<span class="bn" lang="bn">পরিশোধ সক্ষমতা</span></h2>'
                  f'{ask}<p class="offer">{esc(af["suggestion"])}</p>{table}'
                  + ('<p class="muted" style="margin:12px 0 0">Each option passes the score cutoff and keeps the instalment '
                     'within the business\'s average monthly net cash flow.</p>' if opts else '') + '</section>')

    src = "".join(f"<li>{esc(s['file'])}: {s['transactions']} transactions. Columns found: "
                  f"{esc(', '.join(f'{k} = “{v}”' for k, v in s['columns_detected'].items()))}. Amounts: {esc(s['amount_style'])}.</li>"
                  for s in r["data_quality"]["sources"])
    warns = "".join(f"<li>{esc(w)}</li>" for w in r["data_quality"]["warnings"]) or "<li>No issues found.</li>"
    types = {"customer_payment": "Customer payments", "supplier_or_transfer": "Supplier payments and transfers",
             "cash_out": "Cash out", "cash_in": "Cash in", "bill": "Utility bills", "recharge": "Mobile recharges",
             "loan_repayment": "Loan repayments", "other": "Other"}
    counts = "".join(f"<li>{types.get(k, k)}: {v}</li>" for k, v in r["transactions_by_type"].items())
    labels = _month_labels(cs["statement_period"], len(inflow))
    def nice_date(d):
        try:
            x = date.fromisoformat(d)
            return f"{x.day} {x:%b %Y}"   # %-d does not work on Windows
        except Exception:
            return d
    a_, _, b_ = cs["statement_period"].partition(" to ")
    period = f"{nice_date(a_)} to {nice_date(b_)}"
    months = f"{cs['months_of_history']:g}"
    return f"""
<div class="head"><div><h1>{esc(str(r.get('applicant_id') or 'Applicant'))}</h1>
<div class="muted">Statement from {esc(period)} ({months} months)</div></div>
<button class="link-btn no-print" onclick="window.print()">Print or save as PDF</button></div>

<section class="sheet verdict" aria-label="Decision">
  <div><div class="score-l">Credit score<span class="bn" lang="bn">ক্রেডিট স্কোর</span></div>
    <div class="score">{r['score']}</div>
    <div class="pd">Chance of default in 12 months: <b>{r['probability_of_default']:.1%}</b></div></div>
  <div><div class="scale" aria-hidden="true"><div class="track"></div>
      <div class="cut" style="left:{cut:.1f}%"><span>Approval cutoff {r['approval_cutoff']}</span></div>
      <div class="pin" style="left:{pos:.1f}%"></div></div>
    <div class="ends"><span>300</span><span>900</span></div></div>
  <div class="stamp {kind}" role="status"><b>{word}</b><span>{esc(why_dec)}</span></div>
</section>

<div class="cols">
  <section class="sheet pad"><h2>Holding the score down</h2>
    {f'<ul class="why minus">{risks}</ul>' if risks else '<p class="none">Nothing significant.</p>'}</section>
  <section class="sheet pad"><h2>Working in their favour</h2>
    {f'<ul class="why plus">{goods}</ul>' if goods else '<p class="none">Nothing significant.</p>'}</section>
</div>

{afford}

<section class="sheet pad chart"><h2>Monthly income from customers</h2>
  <div class="muted">Payments received from customers in the statement.</div>
  <div class="legend"><span><i class="sw"></i>Income</span><span><i class="sw low"></i>Month with very little income</span>
    <span><i class="dash"></i>Average Tk {int(avg):,} a month</span></div>
  <div class="scroll">{_chart(inflow, labels, avg)}</div>
  <div class="facts"><div>Average monthly net cash flow<b>Tk {net:,}</b></div>
    <div class="{'warn' if inst > max(net, 0) else ''}">Requested monthly instalment<b>Tk {inst:,}</b></div>
    <div>Statement history<b>{months} months</b></div></div>
</section>

<details class="sheet"><summary>How the statement was read</summary><div class="dq">
  <b>Files</b><ul>{src}</ul><b>Checks</b><ul>{warns}</ul><b>Transactions by type</b><ul>{counts}</ul>
  <div class="muted">Model {esc(r.get('model_version', ''))}. Score 600 means 20 to 1 odds of repaying; every 50 points doubles the odds.</div>
</div></details>

<p class="foot">Prototype trained on synthetic data. This is decision support: the final credit decision rests with the lender's policy and loan officer.</p>"""


def report_page(r: dict, nav: str = "", fonts: str = "static") -> str:
    body = f'{top_bar(nav)}<main class="wrap">{report_body(r)}</main>'
    return page(f"Credit report {r.get('applicant_id') or ''}", REPORT_CSS + ".sr{position:absolute;left:-9999px}",
                body, fonts)


def page(title: str, css: str, body: str, fonts: str = "static") -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{esc(title)}</title>'
            f'<style>{font_css(fonts)}{BASE_CSS}{css}</style></head><body>{body}</body></html>')
