"""
Financial Health Score Calculator.

Score: 0–100, graded A–F.

Dimensions (weighted):
  1. Savings Rate         (30 pts) — income minus expenses / income
  2. Subscription Control (15 pts) — subscriptions as % of income
  3. Impulse Control      (20 pts) — anomaly count and severity
  4. Spending Consistency (15 pts) — low month-over-month variance
  5. Category Balance     (10 pts) — no single category dominates spend
  6. Debt Signal          (10 pts) — EMI/loan payments as % of income

Grade thresholds: A≥85, B≥70, C≥55, D≥40, F<40
"""

from dataclasses import dataclass, field
from typing import Optional
import statistics
from collections import defaultdict


ESSENTIAL_CATEGORIES = {
    "Groceries", "Utilities", "Transportation", "Health", "Finance"
}

DISCRETIONARY_CATEGORIES = {
    "Food & Dining", "Shopping", "Entertainment", "Travel", "Personal Care"
}


@dataclass
class ScoreDimension:
    name: str
    score: float        # 0–max_points
    max_points: float
    pct: float          # 0–100
    grade: str
    insight: str


@dataclass
class HealthScore:
    total: float                           # 0–100
    grade: str                             # A | B | C | D | F
    dimensions: list[ScoreDimension]
    savings_rate: float                    # %
    monthly_income: float
    monthly_expense: float
    top_spending_categories: list[dict]
    insights: list[str]
    recommendations: list[str]
    income_reliability: dict = field(default_factory=dict)


def _grade(pct: float) -> str:
    if pct >= 85:
        return "A"
    if pct >= 70:
        return "B"
    if pct >= 55:
        return "C"
    if pct >= 40:
        return "D"
    return "F"


def calculate_health_score(
    transactions,
    subscriptions,
    anomalies,
    monthly_patterns,
) -> HealthScore:

    # ── Basic aggregates ─────────────────────────────────────────────────────
    income_txns = [t for t in transactions if t.transaction_type == "credit"]
    debit_txns  = [t for t in transactions if t.transaction_type == "debit"]

    total_income  = sum(t.amount for t in income_txns)
    total_expense = sum(t.amount for t in debit_txns)

    months = len(set(t.date.strftime("%Y-%m") for t in transactions)) or 1
    monthly_income  = total_income / months
    monthly_expense = total_expense / months

    # ── 1. Savings Rate (30 pts) ─────────────────────────────────────────────
    if monthly_income > 0:
        savings_rate = max(0, (monthly_income - monthly_expense) / monthly_income * 100)
    else:
        savings_rate = 0

    # 30% savings → full score; <0% → 0
    savings_score = min(30, savings_rate / 30 * 30)
    if savings_rate >= 30:
        savings_insight = f"You save {savings_rate:.1f}% of your income — excellent! Full marks. Keep building your emergency fund and investments."
    elif savings_rate >= 20:
        savings_insight = f"You save {savings_rate:.1f}% of income. Good — above the 20% recommended minimum. Pushing to 30%+ would earn full marks."
    elif savings_rate >= 10:
        savings_insight = f"You save {savings_rate:.1f}% of income. Below the 20% target. Try the 50/30/20 rule: 50% needs, 30% wants, 20% savings."
    elif savings_rate > 0:
        savings_insight = f"You save only {savings_rate:.1f}% of income. Most of your earnings are being spent. Look for the biggest expense category and trim 10–15%."
    else:
        savings_insight = "Your expenses match or exceed your income this period. Review where money is going — start with Housing, Food, and Shopping."

    # ── 2. Subscription Control (15 pts) ────────────────────────────────────
    monthly_sub_cost = sum(
        s.avg_amount for s in subscriptions if s.cycle == "monthly"
    ) + sum(
        s.avg_amount / 3 for s in subscriptions if s.cycle == "quarterly"
    ) + sum(
        s.avg_amount / 12 for s in subscriptions if s.cycle == "annual"
    )

    sub_pct = (monthly_sub_cost / monthly_income * 100) if monthly_income > 0 else 0
    # Target: <10% of income on subscriptions
    sub_score = max(0, 15 - (sub_pct / 10) * 15) if sub_pct <= 30 else 0
    price_creep_count = len([s for s in subscriptions if s.has_price_increase])
    if sub_pct == 0:
        sub_insight = "No recurring subscriptions detected. Full marks on this dimension."
    elif sub_pct < 5:
        sub_insight = (
            f"Subscriptions cost ₹{monthly_sub_cost:,.0f}/month ({sub_pct:.1f}% of income) — very low. "
            + (f"{price_creep_count} service(s) quietly raised their price." if price_creep_count else "No price increases detected.")
        )
    elif sub_pct < 10:
        sub_insight = (
            f"Subscriptions cost ₹{monthly_sub_cost:,.0f}/month ({sub_pct:.1f}% of income) — healthy range. "
            + (f"Watch out: {price_creep_count} have increased in price." if price_creep_count else "No price creep detected.")
        )
    elif sub_pct < 15:
        sub_insight = (
            f"Subscriptions at ₹{monthly_sub_cost:,.0f}/month ({sub_pct:.1f}% of income) — approaching the 15% caution zone. "
            "Review seldom-used services."
            + (f" {price_creep_count} service(s) raised prices." if price_creep_count else "")
        )
    else:
        sub_insight = (
            f"Subscriptions at ₹{monthly_sub_cost:,.0f}/month ({sub_pct:.1f}% of income) — above the recommended 15% limit. "
            f"Cancel at least {max(1, len(subscriptions)//3)} unused services to improve this score."
            + (f" {price_creep_count} service(s) have also raised their price." if price_creep_count else "")
        )

    # ── 3. Impulse Control (20 pts) ──────────────────────────────────────────
    # Use anomaly RATE per month (not raw count) so statements with many
    # transactions or no time-data (all stamped 12:00 AM) are not unfairly penalised.
    high_severity   = sum(1 for a in anomalies if a.severity == "high")
    medium_severity = sum(1 for a in anomalies if a.severity == "medium")
    # Weighted penalty per month: high = 3, medium = 1
    penalty_per_month = (high_severity * 3 + medium_severity * 1) / months
    # ≤1 penalty/month → full score; ≥6/month → 0
    impulse_score = max(0, 20 - penalty_per_month * (20 / 5))
    total_anomalies = len(anomalies)
    if total_anomalies == 0:
        impulse_insight = "No spending anomalies detected — excellent impulse control. Full marks."
    elif high_severity == 0 and penalty_per_month < 2:
        impulse_insight = (
            f"{total_anomalies} anomalies flagged ({medium_severity} medium), averaging "
            f"{penalty_per_month:.1f} per month — well within control. "
            "Many may be CSV entries with no time data (logged as 12:00 AM)."
        )
    elif high_severity > 0:
        impulse_insight = (
            f"{total_anomalies} anomalies: {high_severity} high-severity (unusual large spends) "
            f"and {medium_severity} medium. High-severity ones are worth reviewing individually."
        )
    else:
        impulse_insight = (
            f"{total_anomalies} medium-severity anomalies detected ({penalty_per_month:.1f}/month). "
            "These are likely late-night or weekend purchases — check if they were planned or impulsive."
        )

    # ── 4. Spending Consistency (15 pts) ─────────────────────────────────────
    if len(monthly_patterns) >= 2:
        totals = [p.total_spend for p in monthly_patterns]
        mean_t = statistics.mean(totals)
        std_t  = statistics.stdev(totals)
        cv     = (std_t / mean_t) if mean_t > 0 else 0
        # CV < 0.1 → full score; CV > 0.5 → 0
        consistency_score = max(0, 15 - cv * 30)
    else:
        consistency_score = 10  # Not enough data: partial credit
        cv = 0

    cv_pct = round(cv * 100)
    if cv < 0.10:
        consistency_insight = f"Your monthly spend varies by only {cv_pct}% — very consistent. Predictable spending makes budgeting easy."
    elif cv < 0.20:
        consistency_insight = f"Monthly spend varies by {cv_pct}% — reasonably stable. Some months are higher, but overall controlled."
    elif cv < 0.35:
        consistency_insight = (
            f"Monthly spend varies by {cv_pct}% — noticeable swings. "
            "This could mean irregular big purchases (travel, appliances). "
            "A sinking fund for planned large expenses helps smooth this out."
        )
    else:
        consistency_insight = (
            f"Monthly spend varies by {cv_pct}% — high volatility. "
            "Large uneven months can signal unplanned spending. "
            "Try setting a monthly spending limit and tracking it mid-month."
        )

    # ── 5. Category Balance (10 pts) ─────────────────────────────────────────
    category_totals: dict[str, float] = defaultdict(float)
    for txn in debit_txns:
        cat = txn.category or "Other"
        category_totals[cat] += txn.amount

    if category_totals:
        total_debit = sum(category_totals.values())
        max_cat_pct = max(v / total_debit * 100 for v in category_totals.values())
        # If no single category > 40%, full score
        balance_score = max(0, 10 - (max_cat_pct - 40) / 6) if max_cat_pct > 40 else 10
    else:
        max_cat_pct = 0
        balance_score = 10

    top_cat = max(category_totals, key=category_totals.get) if category_totals else "N/A"
    top_cat_pct_int = round(max_cat_pct)
    if max_cat_pct < 35:
        balance_insight = f"Spend is well diversified — '{top_cat}' is the top category at {top_cat_pct_int}%. No single area dominates your budget."
    elif max_cat_pct < 50:
        balance_insight = (
            f"'{top_cat}' is {top_cat_pct_int}% of total spend. "
            + ("Housing costs are often fixed, so this is expected." if top_cat == "Housing" else
               f"This is a large share — make sure it aligns with your priorities.")
        )
    else:
        balance_insight = (
            f"'{top_cat}' is {top_cat_pct_int}% of your total spend — very dominant. "
            + ("Housing this high often means rent is a large burden relative to income." if top_cat == "Housing" else
               f"Consider whether '{top_cat}' spending is in line with your goals.")
        )

    # ── 6. Debt Signal (10 pts) ───────────────────────────────────────────────
    debt_keywords = ["emi", "loan", "credit card", "bnpl"]
    debt_spend = sum(
        t.amount for t in debit_txns
        if any(kw in (t.description or "").lower() for kw in debt_keywords)
        or (t.category or "").lower() == "finance"
    )
    monthly_debt = debt_spend / months
    debt_pct = (monthly_debt / monthly_income * 100) if monthly_income > 0 else 0
    # Target: EMI < 30% of income
    debt_score = max(0, 10 - (debt_pct / 30) * 10) if debt_pct <= 60 else 0
    debt_pct_r = round(debt_pct, 1)
    if debt_pct == 0:
        debt_insight = "No EMI or loan payments detected. Full marks on debt signal."
    elif debt_pct < 15:
        debt_insight = f"EMI/debt payments ~₹{monthly_debt:,.0f}/month ({debt_pct_r}% of income) — well within safe limits. Keep it below 30%."
    elif debt_pct < 30:
        debt_insight = f"EMI/debt at ₹{monthly_debt:,.0f}/month ({debt_pct_r}% of income) — moderate. You have room, but avoid taking on additional loans."
    elif debt_pct < 50:
        debt_insight = (
            f"EMI/debt at ₹{monthly_debt:,.0f}/month ({debt_pct_r}% of income) — high. "
            "Above 30% of income in debt repayment is a financial stress signal. Prioritise paying off the highest-interest loan first."
        )
    else:
        debt_insight = (
            f"EMI/debt at ₹{monthly_debt:,.0f}/month ({debt_pct_r}% of income) — critical. "
            "Over half your income going to debt severely limits financial flexibility. Consider debt consolidation or speaking to a financial advisor."
        )

    # ── Final score ───────────────────────────────────────────────────────────
    total = (
        savings_score + sub_score + impulse_score +
        consistency_score + balance_score + debt_score
    )
    total = round(min(100, max(0, total)), 1)

    dimensions = [
        ScoreDimension("Savings Rate",         round(savings_score, 1),     30, round(savings_score/30*100, 1),     _grade(savings_score/30*100),     savings_insight),
        ScoreDimension("Subscription Control", round(sub_score, 1),         15, round(sub_score/15*100, 1),         _grade(sub_score/15*100),         sub_insight),
        ScoreDimension("Impulse Control",      round(impulse_score, 1),     20, round(impulse_score/20*100, 1),     _grade(impulse_score/20*100),     impulse_insight),
        ScoreDimension("Spending Consistency", round(consistency_score, 1), 15, round(consistency_score/15*100, 1), _grade(consistency_score/15*100), consistency_insight),
        ScoreDimension("Category Balance",     round(balance_score, 1),     10, round(balance_score/10*100, 1),     _grade(balance_score/10*100),     balance_insight),
        ScoreDimension("Debt Signal",          round(debt_score, 1),        10, round(debt_score/10*100, 1),        _grade(debt_score/10*100),        debt_insight),
    ]

    # ── Top spending categories ───────────────────────────────────────────────
    total_debit = sum(category_totals.values()) or 1
    top_cats = sorted(
        [{"category": k, "amount": round(v, 2), "pct": round(v / total_debit * 100, 1)}
         for k, v in category_totals.items()],
        key=lambda x: x["amount"],
        reverse=True,
    )[:6]

    # ── Recommendations ────────────────────────────────────────────────────────
    recs = []
    if savings_rate < 10:
        recs.append("Your savings rate is critically low. Aim to save at least 20% each month.")
    if savings_rate < 20:
        recs.append("Try automating savings transfers on salary day to hit 20% savings.")
    if sub_pct > 15:
        recs.append(f"Review your {len(subscriptions)} subscriptions — you're spending ₹{monthly_sub_cost:,.0f}/month.")
    if any(s.has_price_increase for s in subscriptions):
        creep = [s.merchant for s in subscriptions if s.has_price_increase]
        recs.append(f"Price increases detected: {', '.join(creep[:3])}. Consider downgrading.")
    if high_severity > 2:
        recs.append("Multiple high-value impulse purchases detected. Set a 24-hour rule for large purchases.")
    if debt_pct > 40:
        recs.append(f"EMI payments are {debt_pct:.0f}% of income. Focus on debt reduction.")
    if not recs:
        recs.append("Strong financial health! Stay consistent and consider increasing investment contributions.")

    # ── Income Reliability ─────────────────────────────────────────────────────
    # Per-month income totals → CV → stability label
    monthly_income_map: dict[str, float] = defaultdict(float)
    for t in income_txns:
        monthly_income_map[t.date.strftime("%Y-%m")] += t.amount

    income_months = list(monthly_income_map.values())
    if len(income_months) >= 2:
        inc_mean = statistics.mean(income_months)
        inc_std  = statistics.stdev(income_months)
        inc_cv   = (inc_std / inc_mean) if inc_mean > 0 else 0
        if inc_cv < 0.10:
            inc_label = "Very stable"
            inc_desc  = "Your income is very consistent month-to-month."
        elif inc_cv < 0.25:
            inc_label = "Mostly stable"
            inc_desc  = "Minor income variation — likely bonuses or freelance top-ups."
        elif inc_cv < 0.50:
            inc_label = "Variable"
            inc_desc  = "Significant income swings. Build a larger emergency buffer."
        else:
            inc_label = "Highly variable"
            inc_desc  = "Income varies a lot — gig/freelance pattern. Prioritise 6-month emergency fund."
    else:
        inc_cv    = 0
        inc_label = "Insufficient data"
        inc_desc  = "Need at least 2 months of data to assess income reliability."

    income_reliability = {
        "cv":            round(inc_cv * 100, 1),   # as percentage
        "label":         inc_label,
        "description":   inc_desc,
        "monthly_values": [round(v, 2) for v in income_months],
    }

    return HealthScore(
        total=total,
        grade=_grade(total),
        dimensions=dimensions,
        savings_rate=round(savings_rate, 1),
        monthly_income=round(monthly_income, 2),
        monthly_expense=round(monthly_expense, 2),
        top_spending_categories=top_cats,
        insights=[d.insight for d in dimensions],
        recommendations=recs,
        income_reliability=income_reliability,
    )
