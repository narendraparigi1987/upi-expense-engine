"""
Feature routes: AI Coach, category corrections.

POST /api/ask              → AI financial coach (Claude)
POST /api/recategorize     → Override a transaction's category (persistent)
GET  /api/corrections      → List stored category corrections
"""

import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

feature_router = APIRouter()


# ── AI Coach ─────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    context: dict   # hs / impulse / subs / mom / top_categories / anomalies / cashflow


@feature_router.post("/api/ask")
async def ask_coach(body: AskRequest):
    """
    Natural-language Q&A over the user's financial summary.
    Uses Claude claude-haiku-4-5-20251001 for speed and low cost.
    Falls back to a rule-based answer if no API key is present.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        # Rule-based fallback — still useful without API key
        answer = _rule_based_answer(body.question, body.context)
        return {"answer": answer, "source": "rules"}

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        ctx = body.context
        system_prompt = (
            "You are a friendly, concise Indian personal finance coach. "
            "You have access to the user's financial summary. "
            "Answer in 2–4 sentences max. Use ₹ for amounts. Be specific and actionable. "
            "Never ask for more information — answer from what you have."
        )

        summary = _build_context_summary(ctx)
        user_msg = f"Financial summary:\n{summary}\n\nQuestion: {body.question}"

        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            system=system_prompt,
            messages=[{"role": "user", "content": user_msg}],
        )
        answer = msg.content[0].text.strip()
        return {"answer": answer, "source": "llm"}

    except Exception as e:
        answer = _rule_based_answer(body.question, body.context)
        return {"answer": answer, "source": "rules"}


def _build_context_summary(ctx: dict) -> str:
    lines = []
    hs = ctx.get("hs", {})
    if hs:
        lines.append(f"Health score: {hs.get('score')}/100 (Grade {hs.get('grade')})")
        lines.append(f"Monthly income: ₹{hs.get('monthly_income', 0):,.0f}")
        lines.append(f"Monthly spend: ₹{hs.get('monthly_expense', 0):,.0f}")
        lines.append(f"Savings rate: {hs.get('savings_rate', 0)}%")
        for d in hs.get("dimensions", []):
            lines.append(f"{d['name']}: {d['score']}/{d['max']} ({d['grade']})")

    # Top spending categories
    top_cats = ctx.get("top_categories", [])
    if top_cats:
        lines.append("Top spending categories:")
        for c in top_cats[:5]:
            lines.append(f"  {c['category']}: ₹{c['amount']:,.0f} ({c['pct']}%)")

    mom = ctx.get("mom", {})
    if mom.get("available"):
        lines.append(f"MoM total spend change: {mom.get('total_delta_pct', 0):+.1f}%")
        for row in mom.get("categories", [])[:5]:
            lines.append(f"  {row['category']}: {row['delta_pct']:+.1f}%")

    subs = ctx.get("subs", {}).get("summary", {})
    if subs:
        lines.append(f"Subscriptions: {subs.get('total_subscriptions', 0)} active, "
                     f"₹{subs.get('estimated_monthly_cost', 0):,.0f}/mo ({subs.get('income_percentage', 0)}% of income)")

    # Anomalies / impulse
    impulse = ctx.get("impulse", {})
    if impulse:
        lines.append(f"Impulse spend: ₹{impulse.get('total_impulse_amount', 0):,.0f} "
                     f"({impulse.get('impulse_count', 0)} transactions, "
                     f"{impulse.get('impulse_pct', 0)}% of total)")

    # Cashflow outlook
    cashflow = ctx.get("cashflow", {})
    if cashflow and cashflow.get("days_of_runway") is not None:
        lines.append(f"Cashflow runway: {cashflow.get('days_of_runway')} days")
        lines.append(f"30-day projected balance: ₹{cashflow.get('projected_balance_30d', 0):,.0f}")
        stress = cashflow.get("stress_days_count", 0)
        if stress:
            lines.append(f"Projected low-balance days in next 30: {stress}")

    return "\n".join(lines)


def _rule_based_answer(question: str, ctx: dict) -> str:
    q = question.lower()
    hs = ctx.get("hs", {})
    score = hs.get("score", 0)
    savings = hs.get("savings_rate", 0)
    income = hs.get("monthly_income", 0)
    expense = hs.get("monthly_expense", 0)

    if any(w in q for w in ["score", "grade", "health"]):
        grade = hs.get("grade", "?")
        return (f"Your health score is {score}/100 (Grade {grade}). "
                f"{'Great work — keep saving consistently.' if score >= 70 else 'Focus on increasing your savings rate and reducing impulse purchases to improve it.'}")

    if any(w in q for w in ["sav", "save"]):
        return (f"You're saving {savings}% of your income. "
                f"{'That meets the 20% target — well done.' if savings >= 20 else 'The 50/30/20 rule suggests saving at least 20%. Try automating a transfer on salary day.'}")

    if any(w in q for w in ["spend", "expense", "cost"]):
        net = income - expense
        return (f"You spend ₹{expense:,.0f}/month on average. "
                f"That's ₹{net:,.0f} {'left over' if net >= 0 else 'over budget'} each month. "
                f"{'Good headroom.' if net > 0 else 'Review your top spending categories to find cuts.'}")

    if any(w in q for w in ["subscr", "netflix", "streaming"]):
        subs = ctx.get("subs", {}).get("summary", {})
        total = subs.get("estimated_monthly_cost", 0)
        pct = subs.get("income_percentage", 0)
        return (f"Your subscriptions cost ₹{total:,.0f}/month ({pct}% of income). "
                f"{'That is within the healthy 15% limit.' if pct <= 15 else 'Consider cancelling 1–2 services you use less than once a week.'}")

    if any(w in q for w in ["impuls", "late", "night"]):
        return "Check the Impulse Spend section — it shows transactions after 10 PM and weekend spending spikes. A 30-second pause before confirming unplanned purchases can help."

    return (f"Based on your report: health score {score}/100, savings rate {savings}%, "
            f"₹{expense:,.0f}/month spend. "
            "Ask me about savings, subscriptions, impulse spending, or your health score for specific advice.")


# ── Category correction (persistent overrides) ────────────────────────────────

_CORRECTIONS_PATH = Path(__file__).parent.parent / "category_corrections.json"


def _load_corrections() -> dict:
    if _CORRECTIONS_PATH.exists():
        try:
            return json.loads(_CORRECTIONS_PATH.read_text())
        except Exception:
            pass
    return {}


def _save_corrections(corrections: dict) -> None:
    _CORRECTIONS_PATH.write_text(json.dumps(corrections, indent=2))


class RecategorizeRequest(BaseModel):
    transaction_id: str   # date|merchant key
    merchant: str
    new_category: str


@feature_router.post("/api/recategorize")
async def recategorize(body: RecategorizeRequest):
    """
    Store a user category override.
    The categorizer checks these on next upload to auto-apply known corrections.
    """
    from engine.categorizer import CATEGORIES
    if body.new_category not in CATEGORIES and body.new_category != "Other":
        raise HTTPException(
            status_code=400,
            detail=f"Unknown category '{body.new_category}'. Valid: {sorted(CATEGORIES)}",
        )
    corrections = _load_corrections()
    key = body.merchant.lower().strip()
    corrections[key] = body.new_category
    _save_corrections(corrections)
    return {"merchant": body.merchant, "category": body.new_category, "stored": True}


@feature_router.get("/api/corrections")
async def list_corrections():
    return {"corrections": _load_corrections()}
