"""
Payday → Zero Analyzer.

Detects:
  1. Payday — the day each month with the largest single credit.
  2. Post-payday spend drain rate — how fast money leaves after salary.
  3. Four-week bucket breakdown — week-by-week spend after payday.
  4. Fastest drain month — which month burned through cash quickest.

Output feeds the "Payday Drain" card on the dashboard.
"""

from datetime import timedelta
from collections import defaultdict
import statistics


def _payday_for_month(credits, month_key: str):
    """Return the date of the largest credit in a given month."""
    month_credits = [t for t in credits if t.date.strftime("%Y-%m") == month_key]
    if not month_credits:
        return None
    return max(month_credits, key=lambda t: t.amount).date


def analyze_payday_drain(transactions) -> dict:
    """
    Returns
    -------
    dict with keys:
      detected          : bool
      payday_day        : int   — typical day-of-month salary arrives (median)
      monthly_salary    : float — median largest monthly credit
      drain_weeks       : list[dict]  — [{week, label, spend, pct_of_income}]
      fastest_drain_month : str
      days_to_half      : int   — median days to spend 50% of monthly income
      no_data_reason    : str | None
    """
    credits = [t for t in transactions if t.transaction_type == "credit"]
    debits  = [t for t in transactions if t.transaction_type == "debit"]

    if not credits or not debits:
        return {"detected": False, "no_data_reason": "No transactions found."}

    months = sorted(set(t.date.strftime("%Y-%m") for t in transactions))
    if len(months) < 2:
        return {"detected": False, "no_data_reason": "Need at least 2 months of data."}

    # ── Find payday per month ─────────────────────────────────────────────────
    payday_dates = []
    monthly_salaries = []
    for month in months:
        pd = _payday_for_month(credits, month)
        if pd:
            payday_dates.append(pd)
            month_credits = [t for t in credits if t.date.strftime("%Y-%m") == month]
            monthly_salaries.append(max(t.amount for t in month_credits))

    if not payday_dates:
        return {"detected": False, "no_data_reason": "Could not detect salary credits."}

    median_payday_day = int(statistics.median(pd.day for pd in payday_dates))
    median_salary = statistics.median(monthly_salaries)

    # ── Spend buckets: 4 weeks after payday ──────────────────────────────────
    week_buckets = defaultdict(float)   # week_index 0–3 → total spend
    month_drains: dict[str, list[float]] = {}  # month → cumulative spend list

    for i, month in enumerate(months[:-1]):   # skip last incomplete month
        pd = _payday_for_month(credits, month)
        if not pd:
            continue

        # Collect debits in the 28 days following payday
        period_end = pd + timedelta(days=28)
        period_debits = [
            t for t in debits
            if pd <= t.date <= period_end
            and t.category not in {"Transfer", "Income"}
        ]

        month_salary = monthly_salaries[i] if i < len(monthly_salaries) else median_salary

        running = 0.0
        cum = []
        for day_offset in range(29):
            day = pd + timedelta(days=day_offset)
            day_spend = sum(t.amount for t in period_debits if t.date.date() == day.date())
            running += day_spend
            cum.append(running)
            week = min(day_offset // 7, 3)
            week_buckets[week] += day_spend
        month_drains[month] = cum

    # Normalise week buckets to per-month average
    n_months = max(len(months) - 1, 1)
    drain_weeks = []
    labels = ["Week 1 (Days 1–7)", "Week 2 (Days 8–14)", "Week 3 (Days 15–21)", "Week 4 (Days 22–28)"]
    total_bucket_spend = sum(week_buckets.values()) or 1
    for week_idx, label in enumerate(labels):
        avg_spend = week_buckets[week_idx] / n_months
        pct = round(avg_spend / total_bucket_spend * 100, 1)
        drain_weeks.append({
            "week":      week_idx + 1,
            "label":     label,
            "spend":     round(avg_spend, 2),
            "pct":       pct,
        })

    # ── Days to spend 50% of salary ──────────────────────────────────────────
    days_to_half_list = []
    for month, cum in month_drains.items():
        idx = months.index(month)
        sal = monthly_salaries[idx] if idx < len(monthly_salaries) else median_salary
        half = sal / 2
        for day_offset, total in enumerate(cum):
            if total >= half:
                days_to_half_list.append(day_offset + 1)
                break

    days_to_half = int(statistics.median(days_to_half_list)) if days_to_half_list else None

    # ── Fastest drain month ───────────────────────────────────────────────────
    fastest = None
    fastest_days = 999
    for month, cum in month_drains.items():
        idx = months.index(month)
        sal = monthly_salaries[idx] if idx < len(monthly_salaries) else median_salary
        half = sal / 2
        for day_offset, total in enumerate(cum):
            if total >= half and day_offset + 1 < fastest_days:
                fastest_days = day_offset + 1
                fastest = month
                break

    return {
        "detected":            True,
        "payday_day":          median_payday_day,
        "monthly_salary":      round(median_salary, 2),
        "drain_weeks":         drain_weeks,
        "fastest_drain_month": fastest,
        "fastest_drain_days":  fastest_days if fastest else None,
        "days_to_half":        days_to_half,
        "no_data_reason":      None,
    }
