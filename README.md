# UPI Expense Intelligence Engine

A personal finance analyser for Indian bank statements. Upload a PDF, CSV, or Excel statement from HDFC, ICICI, SBI, Axis, or Kotak — get a full interactive dashboard in seconds.

> **Privacy first:** All processing runs locally. No data is sent to any server. An Anthropic API key is optional (only used for the AI coach and LLM categorisation fallback).

---

## Features

### Core Analysis
- **Automatic categorisation** — 5-step pipeline: keyword rules → UPI merchant lookup → MultinomialNB char-ngram classifier → TF-IDF cosine → `paraphrase-MiniLM-L6-v2` semantic embeddings → Claude fallback
- **Financial health score** (0–100, Grade A–F) across 6 dimensions: Savings Rate, Subscription Control, Impulse Control, Spending Consistency, Category Balance, Debt Signal
- **Anomaly detection** — Isolation Forest × LOF ensemble (both models must agree) on 5 features + rule-based late-night / burst / weekend spike passes
- **Subscription detector** — Bayesian-regularised CV cycle detection (weekly/monthly/quarterly/annual), price creep alerts, Gaussian HMM confidence scoring, next due date
- **Transfer loop detection** — debit↔credit pairs excluded from income/expense totals

### ML & Statistical Engines
- **IF × LOF ensemble** — Isolation Forest and Local Outlier Factor must both flag a transaction; reduces false positives significantly vs either model alone
- **Holt + SARIMA forecasting** — per-category spend forecast uses Holt double exponential smoothing (≥4 months) or linear regression; 30-day cashflow uses SARIMA(1,1,1)(1,1,0,12) for seasonality-aware daily rate
- **Two-pass merchant normaliser** — pass 1: TF-IDF char (2,4)-ngram DBSCAN (replaces O(n²) SequenceMatcher); pass 2: `paraphrase-MiniLM-L6-v2` semantic DBSCAN for lexically-different but identical names
- **Gaussian HMM subscriptions** — 2-state active/paused model on payment intervals
- **MultinomialNB categoriser** — char-ngram pipeline trained per-keyword (not per-category) giving ~10× more training signal

### Dashboard
- **KPI strip** — health score (grade A–F), monthly spend + net/month, savings rate, subscriptions/mo
- **30-day cashflow projection** — forward balance line chart, SARIMA seasonality-aware rate, fixed outflow detection, salary-day credits; card border turns red/yellow when stress or critical days ahead
- **Unusual spending** — Isolation Forest × LOF ensemble anomalies with severity, z-score context, and "show more" pagination
- **Impulse patterns** — late-night / weekend spike / burst transactions; only shown when data warrants it
- **Spend forecast + budget tracker** — merged tabbed card; forecast uses Holt/linear regression per category with trend badges; budget tracker uses historical median × 1.10 buffer with progress bars
- **Financial health dimensions** — 6-dimension score breakdown (bars + grade badges + top 3 recommendations), no decorative ring
- **Subscriptions** — active list with billing cycle, next due date, new/price-creep badges, total % of income
- **Charts** — By Category (default doughnut), Monthly Trend, Category Breakdown stacked bar, MoM Change grouped bar; all in one tabbed card
- **Transaction table** — search, category filter, type filter, sortable Date/Amount columns, pagination, inline category correction (click badge to fix; remembered for future uploads)
- **AI financial coach** — data-aware suggestion chips pre-filled with your actual numbers; Claude Haiku + full rule-based fallback; context includes top categories, impulse spend, and cashflow outlook
- **CSV export** — topbar button, pure client-side generation (no server round-trip)

---

## Quick Start

```bash
git clone https://github.com/narendraparigi1987/upi-expense-engine.git
cd upi-expense-engine
./start.sh
```

Then open [http://localhost:8000](http://localhost:8000).

`start.sh` creates a `.venv`, installs dependencies, and starts the server on port 8000.

### Manual setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

---

## Configuration

Copy `.env.example` to `.env`:

```bash
cp backend/.env.example backend/.env
```

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | _(empty)_ | Optional. Enables Claude-powered categorisation and AI Coach. App works fully offline without it. |

---

## Supported Banks & Formats

| Bank | PDF | CSV | Excel |
|------|-----|-----|-------|
| HDFC | ✓ | ✓ | ✓ |
| ICICI | ✓ | ✓ | ✓ |
| SBI | ✓ | ✓ | ✓ |
| Axis | ✓ | ✓ | — |
| Kotak | ✓ | ✓ | — |

Sample format files are included in the repo root (`hdfc_sample_format.csv`, `icici_sample_format.csv`, `sbi_sample_format.csv`) with fictional data.

---

## Project Structure

```
upi-expense-engine/
├── backend/
│   ├── main.py                    # FastAPI app entry point
│   ├── requirements.txt
│   ├── .env.example
│   ├── api/
│   │   ├── routes.py              # GET /, POST /analyze (async ThreadPoolExecutor)
│   │   └── features.py            # /api/ask, /api/recategorize, /api/corrections
│   ├── engine/
│   │   ├── categorizer.py         # 5-step pipeline: keyword → NB → TF-IDF → embedding → LLM
│   │   ├── ml_anomaly.py          # Isolation Forest × LOF ensemble
│   │   ├── anomaly_detector.py    # Late-night / burst / weekend passes + confidence
│   │   ├── scorer.py              # Financial health score (6 dimensions)
│   │   ├── subscription_detector.py  # Bayesian-regularised CV cycle detection
│   │   ├── hmm_subscriptions.py   # Gaussian HMM confidence scoring
│   │   ├── spend_forecaster.py    # Holt exponential smoothing + linear regression
│   │   ├── cashflow_predictor.py  # SARIMA + day-by-day 30-day projection
│   │   ├── merchant_normalizer.py # Two-pass DBSCAN (TF-IDF + embeddings)
│   │   ├── transfer_detector.py   # Debit↔credit loop detection
│   │   ├── payday_analyzer.py     # Post-salary drain buckets
│   │   ├── balance_analyzer.py    # Balance drift / stress days
│   │   ├── mom_deltas.py          # Month-over-month deltas
│   │   ├── budget_planner.py      # Natural budget computation
│   │   └── peer_benchmarks.py     # India RBI/NSSO benchmark data
│   ├── parsers/
│   │   ├── pdf_parser.py          # pdfplumber + pytesseract OCR fallback
│   │   ├── csv_parser.py          # Auto-detects HDFC/SBI/ICICI/Axis/Kotak layouts
│   │   └── models.py              # Transaction dataclass
│   ├── static/
│   │   ├── css/app.css
│   │   └── js/app.js
│   └── templates/
│       ├── base.html
│       ├── upload.html
│       └── dashboard.html
├── start.sh
├── hdfc_sample_format.csv
├── icici_sample_format.csv
└── sbi_sample_format.csv
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Upload page |
| `POST` | `/analyze` | Parse + analyse statement, return dashboard HTML |
| `POST` | `/api/ask` | AI financial coach (Claude + rule-based fallback) |
| `POST` | `/api/recategorize` | Store category correction override |
| `GET` | `/api/corrections` | List all stored overrides |
| `GET` | `/api/health` | JSON health check |

---

## Dependencies

### Required (installed by `pip install -r requirements.txt`)

| Package | Used for |
|---------|----------|
| `fastapi` + `uvicorn` | Web server |
| `pdfplumber` + `pytesseract` + `pdf2image` | PDF parsing + OCR |
| `pandas` + `openpyxl` | CSV/Excel parsing |
| `scikit-learn` | MultinomialNB, TF-IDF, Isolation Forest, LOF, DBSCAN |
| `numpy` | Feature matrices |
| `statsmodels` | Holt exponential smoothing, SARIMA cashflow forecasting |
| `anthropic` | LLM categorisation + AI coach (optional at runtime) |

### Optional (graceful degradation without them)

| Package | Used for |
|---------|----------|
| `sentence-transformers` | `paraphrase-MiniLM-L6-v2` semantic categorisation and merchant clustering (~90MB download on first run) |
| `hmmlearn` | Gaussian HMM subscription confidence scoring |

---

## Security & Privacy

- **No data leaves your machine.** All analysis runs as local Python.
- API keys are loaded from environment variables — never hardcoded.
- `.env` is in `.gitignore`. Only `.env.example` (with no real values) is committed.
- `.gitignore` excludes `*.db`, `*.sqlite`, `*.pkl`, `*.joblib`, `*.csv`, `*.xlsx` and `category_corrections.json` — all files that could contain personal financial data.
