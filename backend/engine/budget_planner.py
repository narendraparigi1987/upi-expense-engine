"""
Budget Planner Engine.

Computes a "natural budget" per category from historical monthly spend,
then compares the current month against those limits.

Natural budget = median monthly spend × 1.10 (10% buffer above median).
This means users who stick to their usual patterns get a green light,
while genuine overruns are flagged.

Returns per-category budget objects and an overall budget health summary.
"""

from collections import defaultdict
from typing import Optional
import statistics


_BUFFER = 1.10          # natural budget = median × 1.10
_WARN_THRESHOLD = 0.80  # flag "approaching" when current >= 80% of budget


def compute_budgets(transactions) -> dict:
    """
    Returns
    -------
    dict:
      available       : bool
      current_month   : str  "YYYY-MM"
      categories      : list[dict]
        each: {
          category, budget, spent, remaining, pct_used,
          status: "ok" | "warning" | "over",
          history_months: int
        }
      total_budget    : float
      total_spent     : float
      over_budget_count: int
      warn_count      : int
    """
    debits = [
        t for t in transactions
        if t.transaction_type == "debit"
        and t.category not in {"Transfer", "Income"}
    ]
    if not debits:
        return {"available": False}

    months = sorted(set(t.date.strftime("%Y-%m") for t in debits))
    if len(months) < 2:
        return {"available": False}

    current_month = months[-1]
    history_months = months[:-1]   # everything except current

    # Per-category monthly totals in history
    monthly_by_cat: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for t in debits:
        m = t.date.strftime("%Y-%m")
        if m in history_months:
            monthly_by_cat[t.category or "Other"][m] += t.amount

    # Current month spend per category
    current_spend: dict[str, float] = defaultdict(float)
    for t in debits:
        if t.date.strftime("%Y-%m") == current_month:
            current_spend[t.category or "Other"] += t.amount

    # All categories that appear in either history or current month
    all_cats = set(monthly_by_cat.keys()) | set(current_spend.keys())

    rows = []
    for cat in sorted(all_cats):
        hist_vals = list(monthly_by_cat.get(cat, {}).values())
        if hist_vals:
            median_spend = statistics.median(hist_vals)
            budget = round(median_spend * _BUFFER, 2)
            history_n = len(hist_vals)
        else:
            # New category this month — use current spend × 1.5 as a suggested cap
            budget = round(current_spend.get(cat, 0) * 1.5, 2)
            history_n = 0

        spent = round(current_spend.get(cat, 0), 2)
        remaining = round(max(0, budget - spent), 2)
        pct_used = round(spent / budget * 100, 1) if budget > 0 else 0

        if pct_used > 100:
            status = "over"
        elif pct_used >= _WARN_THRESHOLD * 100:
            status = "warning"
        else:
            status = "ok"

        rows.append({
            "category":       cat,
            "budget":         budget,
            "spent":          spent,
            "remaining":      remaining,
            "pct_used":       pct_used,
            "status":         status,
            "history_months": history_n,
        })

    # Sort: over budget first, then warning, then by spent desc
    order = {"over": 0, "warning": 1, "ok": 2}
    rows.sort(key=lambda r: (order[r["status"]], -r["spent"]))

    total_budget = round(sum(r["budget"] for r in rows), 2)
    total_spent  = round(sum(r["spent"]  for r in rows), 2)

    return {
        "available":        True,
        "current_month":    current_month,
        "categories":       rows,
        "total_budget":     total_budget,
        "total_spent":      total_spent,
        "total_pct":        round(total_spent / total_budget * 100, 1) if total_budget > 0 else 0,
        "over_budget_count": sum(1 for r in rows if r["status"] == "over"),
        "warn_count":        sum(1 for r in rows if r["status"] == "warning"),
    }
