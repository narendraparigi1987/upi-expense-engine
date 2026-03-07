"""
Routes for the UPI Expense Intelligence Engine.

GET  /          → upload page
POST /analyze   → run analysis, return rendered dashboard HTML
GET  /api/health → JSON health check (keep for dev use)

Analysis pipeline runs in a ThreadPoolExecutor so the FastAPI event loop
is never blocked by heavy CPU work (ML models, pandas, numpy).
"""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from parsers.pdf_parser import PDFParser
from parsers.csv_parser import CSVParser
from engine.categorizer import categorize_transactions
from engine.subscription_detector import detect_subscriptions, subscription_summary
from engine.ml_anomaly import detect_anomalies_ml
from engine.anomaly_detector import monthly_spending_patterns, impulse_summary
from engine.scorer import calculate_health_score
from engine.transfer_detector import detect_transfer_loops
from engine.mom_deltas import compute_mom_deltas
from engine.budget_planner import compute_budgets
from engine.spend_forecaster import compute_spend_forecast
from engine.cashflow_predictor import predict_cashflow
from engine.merchant_normalizer import normalize_merchants
from engine.hmm_subscriptions import score_subscription_confidence

log = logging.getLogger(__name__)

router = APIRouter()

BASE_DIR  = Path(__file__).parent.parent
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Shared executor — reused across requests (avoids thread-spawn overhead)
_EXECUTOR = ThreadPoolExecutor(max_workers=4)

# ── Template filters & helpers ────────────────────────────────────────────────

GRADE_COLORS = {"A": "#34d399", "B": "#60a5fa", "C": "#fbbf24", "D": "#fb923c", "F": "#f87171"}
CAT_COLORS = {
    "Food & Dining": "#f97316", "Groceries": "#34d399", "Transportation": "#60a5fa",
    "Shopping": "#c084fc", "Entertainment": "#f472b6", "Utilities": "#22d3ee",
    "Health": "#f87171", "Education": "#fbbf24", "Finance": "#818cf8",
    "Travel": "#2dd4bf", "Income": "#34d399", "Transfer": "#94a3b8",
    "Housing": "#a78bfa", "Personal Care": "#fb923c", "Other": "#6b7280",
}
DIM_ICONS = {
    "Savings Rate": "💰", "Subscription Control": "📺", "Impulse Control": "🛒",
    "Spending Consistency": "📊", "Category Balance": "⚖️", "Debt Signal": "💳",
}
ANOMALY_LABELS = {
    "high_amount": "High Amount", "late_night": "Late Night",
    "frequency_burst": "Burst", "weekend_spike": "Weekend Spike",
}


def _severity_badge(severity: str) -> str:
    return {"high": "red", "medium": "yellow", "low": "blue"}.get(severity, "muted")


def _format_date(date_str: str) -> str:
    from datetime import datetime
    try:
        return datetime.fromisoformat(date_str).strftime("%-d %b")
    except Exception:
        return date_str[:10]


templates.env.filters["severity_badge"] = _severity_badge
templates.env.filters["format_date"]   = _format_date
templates.env.filters["abs"]           = abs
templates.env.filters["min"]           = min

# ── Constants ─────────────────────────────────────────────────────────────────

ALLOWED_EXTENSIONS = {"pdf", "csv", "xlsx", "xls"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


def _ext(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


# ── CPU-bound analysis — runs in thread pool ──────────────────────────────────

def _run_analysis(file_bytes: bytes, ext: str) -> dict:
    """
    All CPU-bound work isolated here so it can run in a thread.
    Returns the full template context dict.
    """
    # Parse
    if ext == "pdf":
        transactions = PDFParser().parse(file_bytes)
    else:
        transactions = CSVParser().parse(file_bytes, f"upload.{ext}")

    if not transactions:
        raise ValueError("No transactions found in the uploaded file.")

    # Categorize
    transactions = categorize_transactions(transactions)

    # Apply persistent category corrections (stored via /api/recategorize)
    _corrections_path = Path(__file__).parent.parent / "category_corrections.json"
    if _corrections_path.exists():
        try:
            corrections = json.loads(_corrections_path.read_text())
            for txn in transactions:
                key = (txn.merchant or "").lower().strip()
                if key and key in corrections:
                    txn.category = corrections[key]
        except Exception:
            pass

    # Merchant normalization (DBSCAN clustering)
    try:
        transactions = normalize_merchants(transactions)
    except Exception as e:
        log.warning("normalize_merchants failed: %s", e)

    # Transfer loop detection — must run before income aggregation
    transfer_info = {}
    try:
        transactions, transfer_info = detect_transfer_loops(transactions)
    except Exception as e:
        log.warning("detect_transfer_loops failed: %s", e)

    monthly_income = sum(
        t.amount for t in transactions
        if t.transaction_type == "credit" and t.category != "Transfer"
    ) / max(len(set(t.date.strftime("%Y-%m") for t in transactions)), 1)

    # Core engines — each isolated so one failure doesn't kill the whole report
    subscriptions = []
    try:
        subscriptions = detect_subscriptions(transactions)
        subscriptions = score_subscription_confidence(subscriptions)
    except Exception as e:
        log.warning("subscription detection failed: %s", e)

    sub_sum = {}
    try:
        sub_sum = subscription_summary(subscriptions, monthly_income)
    except Exception as e:
        log.warning("subscription_summary failed: %s", e)

    anomalies = []
    try:
        anomalies = detect_anomalies_ml(transactions)
    except Exception as e:
        log.warning("detect_anomalies_ml failed: %s", e)

    monthly_pats = []
    try:
        monthly_pats = monthly_spending_patterns(transactions)
    except Exception as e:
        log.warning("monthly_spending_patterns failed: %s", e)

    health = None
    try:
        health = calculate_health_score(transactions, subscriptions, anomalies, monthly_pats)
    except Exception as e:
        log.warning("calculate_health_score failed: %s", e)
        raise ValueError(f"Health score calculation failed: {e}") from e

    mom = {"available": False}
    try:
        mom = compute_mom_deltas(transactions)
    except Exception as e:
        log.warning("compute_mom_deltas failed: %s", e)

    budgets = {}
    try:
        budgets = compute_budgets(transactions)
    except Exception as e:
        log.warning("compute_budgets failed: %s", e)

    forecast = {}
    try:
        forecast = compute_spend_forecast(transactions)
    except Exception as e:
        log.warning("compute_spend_forecast failed: %s", e)

    cashflow = {}
    try:
        cashflow = predict_cashflow(transactions)
    except Exception as e:
        log.warning("predict_cashflow failed: %s", e)

    # Serialise
    txn_list   = [_ser_txn(t) for t in transactions]
    sub_list   = [_ser_sub(s) for s in subscriptions]
    real_anomalies = [a for a in anomalies if a.confidence >= 0.35]
    anom_list      = [_ser_anom(a) for a in real_anomalies[:20]]

    data       = {"transaction_count": len(transactions), "transactions": txn_list}
    subs       = {"summary": sub_sum, "list": sub_list}
    hs         = _ser_health(health)
    chart_data = _build_chart_data(monthly_pats)
    categories = sorted({t["category"] for t in txn_list if t["category"]})
    impulse    = impulse_summary(transactions, anomalies)

    return {
        "data":             data,
        "subs":             subs,
        "anomalies":        anom_list,
        "hs":               hs,
        "chart_data":       chart_data,
        "categories":       categories,
        "impulse":          impulse,
        "transfer_info":    transfer_info,
        "mom":              mom,
        "budgets":          budgets,
        "forecast":         forecast,
        "cashflow":         cashflow,
        "grade_color":      GRADE_COLORS.get(hs["grade"], "#94a3b8"),
        "grade_colors":     GRADE_COLORS,
        "cat_colors":       CAT_COLORS,
        "dim_icons":        DIM_ICONS,
        "anomaly_labels":   ANOMALY_LABELS,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("/", response_class=HTMLResponse)
async def upload_page(request: Request):
    return templates.TemplateResponse("upload.html", {"request": request})


@router.post("/analyze", response_class=HTMLResponse)
async def analyze_statement(request: Request, file: UploadFile = File(...)):
    filename = file.filename or "upload"
    ext = _ext(filename)

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Upload PDF, CSV, or Excel.",
        )

    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 20MB).")

    loop = asyncio.get_event_loop()
    try:
        ctx = await loop.run_in_executor(_EXECUTOR, _run_analysis, file_bytes, ext)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not analyse statement: {e}")

    ctx["request"] = request
    return templates.TemplateResponse("dashboard.html", ctx)


@router.get("/api/health")
def health_check():
    return {"status": "ok", "version": "2.0.0"}


# ── Serialisers ───────────────────────────────────────────────────────────────

def _ser_txn(t) -> dict:
    return {
        "date":        t.date.isoformat(),
        "description": t.description,
        "amount":      t.amount,
        "type":        t.transaction_type,
        "category":    t.category or "Other",
        "merchant":    t.merchant or "",
        "upi_id":      t.upi_id,
        "balance":     t.balance,
    }


def _ser_sub(s) -> dict:
    return {
        "merchant":           s.merchant,
        "category":           s.category,
        "cycle":              s.cycle,
        "avg_amount":         s.avg_amount,
        "latest_amount":      s.latest_amount,
        "total_spent":        s.total_spent,
        "first_seen":         s.first_seen.isoformat(),
        "last_seen":          s.last_seen.isoformat(),
        "next_expected":      s.next_expected.strftime("%-d %b") if s.next_expected else "—",
        "is_new":             s.is_new,
        "has_price_increase": s.has_price_increase,
        "price_increase_pct": s.price_increase_pct,
        "occurrences":        len(s.amounts),
        "hmm_confidence":     getattr(s, "hmm_confidence", None),
        "hmm_state":          getattr(s, "hmm_state", None),
    }


def _ser_anom(a) -> dict:
    return {
        "date":          a.date.isoformat(),
        "merchant":      a.merchant,
        "category":      a.category,
        "amount":        a.amount,
        "anomaly_types": a.anomaly_types,
        "severity":      a.severity,
        "context":       a.context.strip(),
        "confidence":    a.confidence,
        "z_score":       a.z_score,
    }


def _ser_health(h) -> dict:
    return {
        "score":              h.total,
        "grade":              h.grade,
        "savings_rate":       h.savings_rate,
        "monthly_income":     h.monthly_income,
        "monthly_expense":    h.monthly_expense,
        "top_categories":     h.top_spending_categories,
        "insights":           h.insights,
        "recommendations":    h.recommendations,
        "income_reliability": h.income_reliability,
        "dimensions": [
            {
                "name":    d.name,
                "score":   d.score,
                "max":     d.max_points,
                "pct":     d.pct,
                "grade":   d.grade,
                "insight": d.insight,
            }
            for d in h.dimensions
        ],
    }


def _build_chart_data(monthly_pats) -> dict:
    labels    = [m.month[5:] for m in monthly_pats]
    values    = [m.total_spend for m in monthly_pats]
    anomalies = [bool(m.anomalous_months) for m in monthly_pats]

    cat_totals: dict[str, float] = {}
    for m in monthly_pats:
        for cat, amt in m.category_breakdown.items():
            cat_totals[cat] = cat_totals.get(cat, 0) + amt

    sorted_cats = sorted(cat_totals.items(), key=lambda x: x[1], reverse=True)[:8]
    pie_labels  = [c[0] for c in sorted_cats]
    pie_values  = [round(c[1], 2) for c in sorted_cats]

    last6   = monthly_pats[-6:]
    s_labels = [m.month[5:] for m in last6]
    all_cats = list({cat for m in last6 for cat in m.category_breakdown})
    stacked_datasets = [
        {
            "label": cat,
            "data":  [round(m.category_breakdown.get(cat, 0), 2) for m in last6],
        }
        for cat in all_cats[:8]
    ]

    return {
        "trend_labels":     labels,
        "trend_values":     values,
        "trend_anomalies":  anomalies,
        "pie_labels":       pie_labels,
        "pie_values":       pie_values,
        "stacked_labels":   s_labels,
        "stacked_datasets": stacked_datasets,
    }
