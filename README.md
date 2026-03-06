# UPI Expense Intelligence Engine

A personal finance analyser for Indian bank statements. Upload a PDF, CSV, or Excel statement from HDFC, ICICI, SBI, Axis, or Kotak — get a full interactive dashboard in seconds.

> **Privacy first:** All processing runs locally. No data is sent to any server. An Anthropic API key is optional (only used for the AI coach and LLM categorisation fallback).

---

## Features

### Core Analysis
- **Automatic categorisation** — keyword rules → UPI merchant lookup → TF-IDF NLP → sentence-transformer embeddings → Claude fallback
- **Financial health score** (0–100, Grade A–F) across 6 dimensions: Savings Rate, Subscription Control, Impulse Control, Spending Consistency, Category Balance, Debt Signal
- **Anomaly detection** — Isolation Forest on 5 features (amount, hour, day-of-week, merchant recency, category z-score) + late-night / frequency burst / weekend spike passes
- **Subscription detector** — cycle detection (weekly/monthly/quarterly/annual), price creep alerts, HMM confidence scoring, next due date
- **Transfer loop detection** — debit↔credit pairs excluded from income/expense totals

### ML Engines
- **Isolation Forest** — multi-feature anomaly detection; flags unusual transactions invisible to per-category z-scores alone
- **Linear regression forecaster** — projects next month's spend per category with trend indicators (↑/↓/→)
- **30-day cashflow predictor** — fixed outflow detection, salary day, stress days (< ₹5k) and critical days (< ₹1k)
- **DBSCAN merchant normaliser** — clusters name variants (`SWIGGY*TXN123`, `swiggy order`) into canonical names
- **Gaussian HMM subscriptions** — 2-state active/paused model on payment intervals
- **Sentence-transformer embeddings** — optional 90MB model for better categorisation of novel merchants (opt-in)

### Dashboard
- Month-over-month spend delta strip
- Budget planner (median historical × 1.10 buffer) with progress bars
- Peer benchmarks (India RBI/NSSO income-band data, 5 bands)
- Payday drain analysis — post-salary 4-week spend buckets
- Recurring habits detection
- Balance drift — stress days, critical days, month-end trend
- AI financial coach (Claude Haiku + full rule-based fallback)
- Goals tracker — months-to-goal arithmetic
- Transaction table with search, category filter, pagination
- **Inline category correction** — click any category badge to fix it; remembered for future uploads
- CSV export
- Charts: trend line, doughnut, stacked bar, MoM grouped bar, forecast bar, cashflow projection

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

Copy `.env.example` to `.env` and set values:

```bash
cp backend/.env.example backend/.env
```

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | _(empty)_ | Optional. Enables Claude-powered categorisation and AI Coach. App works fully offline without it. |
| `USE_EMBEDDINGS` | `false` | Set `true` to use sentence-transformer embeddings for categorisation. Downloads ~90MB model on first run. |
| `SESSION_DB_PATH` | `backend/sessions.db` | Path to SQLite file for persistent multi-account sessions. |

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
│   ├── main.py                    # FastAPI app, lifespan (SQLite init)
│   ├── requirements.txt
│   ├── .env.example
│   ├── api/
│   │   ├── routes.py              # GET /, POST /analyze (async ThreadPoolExecutor)
│   │   └── features.py            # /api/ask, /api/export-csv, /api/recategorize, sessions
│   ├── engine/
│   │   ├── categorizer.py         # Keyword → UPI → embeddings → TF-IDF → LLM pipeline
│   │   ├── embedding_categorizer.py   # Sentence-transformer layer (optional)
│   │   ├── ml_anomaly.py          # Isolation Forest anomaly detection
│   │   ├── anomaly_detector.py    # Late-night / burst / weekend passes + confidence
│   │   ├── scorer.py              # Financial health score (6 dimensions)
│   │   ├── subscription_detector.py
│   │   ├── hmm_subscriptions.py   # HMM confidence scoring
│   │   ├── spend_forecaster.py    # Linear regression per-category forecast
│   │   ├── cashflow_predictor.py  # 30-day balance projection
│   │   ├── merchant_normalizer.py # DBSCAN name clustering
│   │   ├── transfer_detector.py   # Loop detection
│   │   ├── payday_analyzer.py     # Post-salary drain buckets
│   │   ├── recurring_habits.py    # Non-subscription recurring payments
│   │   ├── balance_analyzer.py    # Balance drift / stress days
│   │   ├── mom_deltas.py          # Month-over-month deltas
│   │   ├── budget_planner.py      # Natural budget computation
│   │   ├── peer_benchmarks.py     # India RBI/NSSO benchmark data
│   │   └── session_store.py       # Async SQLite session persistence
│   ├── parsers/
│   │   ├── pdf_parser.py
│   │   ├── csv_parser.py
│   │   └── models.py              # Transaction dataclass
│   ├── static/
│   │   ├── css/app.css
│   │   └── js/app.js              # Chart.js helpers, category correction, forecast/cashflow charts
│   └── templates/
│       ├── base.html
│       ├── upload.html
│       └── dashboard.html
├── start.sh
├── hdfc_sample_format.csv         # Fictional sample data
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
| `POST` | `/api/export-csv` | Stream transactions as CSV download |
| `POST` | `/api/goal-progress` | Months-to-goal arithmetic |
| `POST` | `/api/recategorize` | Store category correction override |
| `GET` | `/api/corrections` | List all stored overrides |
| `POST` | `/api/add-account` | Append second statement to session |
| `GET` | `/api/session-clear` | Clear a session |
| `GET` | `/api/sessions` | List all sessions |
| `GET` | `/api/health` | JSON health check |

---

## Security & Privacy

- **No data leaves your machine.** All analysis is local Python.
- API keys are loaded from environment variables — never hardcoded.
- `.env` is in `.gitignore`. Only `.env.example` (with no real values) is committed.
- `.gitignore` also excludes `*.db`, `*.sqlite`, `*.pkl`, `*.joblib`, `*.csv`, `*.xlsx` — all files that could contain personal financial data.
- `category_corrections.json` (created locally when you fix a category) is also excluded from git.

---

## Optional ML Dependencies

Install after the base requirements if needed:

```bash
# Persistent sessions (strongly recommended)
pip install aiosqlite

# HMM subscription scoring
pip install hmmlearn

# Sentence-transformer embeddings (better categorisation, ~90MB download)
pip install sentence-transformers
# Then set USE_EMBEDDINGS=true in .env
```

---

## Branches

| Branch | Description |
|--------|-------------|
| `main` | Stable release |
| `ml-improvements` | ML engines: Isolation Forest, forecaster, cashflow predictor, DBSCAN normaliser, HMM subscriptions, async pipeline, SQLite sessions, inline corrections |
