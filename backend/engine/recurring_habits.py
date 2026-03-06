"""
Recurring Habits Detector.

Finds habitual but NON-subscription spending patterns:
  - Petrol top-ups at the same pump
  - Weekly vegetable vendor payments
  - Monthly domestic help / cook / maid salaries
  - Regular ATM withdrawals from same location
  - Habitual coffee / tea shop visits (same place, every few days)

Difference from subscriptions:
  - These are real-world, irregular-amount recurring payments
  - Identified by: same merchant, >3 occurrences, semi-regular interval, NOT in subscription list

Returns a list of HabitPattern objects with spend summary.
"""

from dataclasses import dataclass
from datetime import datetime
from collections import defaultdict
import statistics
import re


_HABIT_MIN_OCCURRENCES = 3
_HABIT_MAX_CV = 0.55       # allow more interval variance than subscriptions
_HABIT_MAX_AMOUNT_CV = 0.6 # amounts can vary (fuel fill-up amount varies)

# These are genuine subscription merchants — skip them here
_SUB_KEYWORDS = [
    "netflix", "hotstar", "spotify", "prime video", "disney",
    "zee5", "sonyliv", "jio", "airtel", "bsnl", "insurance",
    "lic", "emi", "loan",
]


@dataclass
class HabitPattern:
    merchant: str
    category: str
    occurrences: int
    avg_amount: float
    total_spent: float
    avg_interval_days: float
    last_seen: datetime
    habit_type: str   # "weekly" | "monthly" | "irregular"
    example_dates: list[str]


def _normalize(name: str) -> str:
    name = name.lower()
    name = re.sub(r"\d+", "", name)
    name = re.sub(r"[^a-z\s]", " ", name)
    return " ".join(name.split())


def _is_subscription(merchant: str) -> bool:
    m = merchant.lower()
    return any(kw in m for kw in _SUB_KEYWORDS)


def _classify_habit(avg_days: float, cv: float) -> str:
    if avg_days <= 10:
        return "weekly"
    if 20 <= avg_days <= 40:
        return "monthly"
    return "irregular"


def detect_recurring_habits(transactions) -> list[HabitPattern]:
    debits = [t for t in transactions if t.transaction_type == "debit"]

    # Group by normalized merchant
    groups: dict[str, list] = defaultdict(list)
    for txn in debits:
        key = _normalize(txn.merchant or txn.description)
        if key:
            groups[key].append(txn)

    habits = []
    for key, txns in groups.items():
        if len(txns) < _HABIT_MIN_OCCURRENCES:
            continue

        display_merchant = txns[0].merchant or key.title()
        if _is_subscription(display_merchant):
            continue

        sorted_txns = sorted(txns, key=lambda t: t.date)
        dates = [t.date for t in sorted_txns]
        amounts = [t.amount for t in sorted_txns]

        intervals = [
            (dates[i + 1] - dates[i]).days
            for i in range(len(dates) - 1)
        ]
        if not intervals:
            continue

        avg_interval = statistics.mean(intervals)
        interval_cv = (
            statistics.stdev(intervals) / avg_interval
            if len(intervals) >= 2 and avg_interval > 0
            else 0.0
        )
        amount_cv = (
            statistics.stdev(amounts) / statistics.mean(amounts)
            if len(amounts) >= 2 and statistics.mean(amounts) > 0
            else 0.0
        )

        # Reject if too irregular (likely unrelated transactions to same payee)
        if interval_cv > _HABIT_MAX_CV:
            continue
        # Reject if intervals are too short (< 3 days — likely burst, not habit)
        if avg_interval < 3:
            continue
        # Reject if amounts vary wildly (likely different purchases, not a habit)
        if amount_cv > _HABIT_MAX_AMOUNT_CV:
            continue

        habit_type = _classify_habit(avg_interval, interval_cv)

        habits.append(HabitPattern(
            merchant=display_merchant,
            category=txns[0].category or "Other",
            occurrences=len(txns),
            avg_amount=round(statistics.mean(amounts), 2),
            total_spent=round(sum(amounts), 2),
            avg_interval_days=round(avg_interval, 1),
            last_seen=dates[-1],
            habit_type=habit_type,
            example_dates=[d.strftime("%-d %b") for d in dates[-3:]],
        ))

    # Sort by total spent descending
    return sorted(habits, key=lambda h: h.total_spent, reverse=True)


def habits_summary(habits: list[HabitPattern], monthly_income: float = 0) -> dict:
    monthly_cost = sum(
        h.avg_amount * (30 / h.avg_interval_days)
        for h in habits
        if h.avg_interval_days > 0
    )
    income_pct = round(monthly_cost / monthly_income * 100, 1) if monthly_income > 0 else 0

    return {
        "total_habits": len(habits),
        "monthly_cost": round(monthly_cost, 2),
        "income_pct":   income_pct,
    }
