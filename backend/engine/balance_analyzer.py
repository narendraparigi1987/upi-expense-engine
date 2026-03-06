"""
Balance Drift Analyzer.

Uses the running balance column (if present in the parsed statement) to:
  1. Track daily closing balance.
  2. Count days where balance was below a "stress threshold" (₹2,000 by default).
  3. Detect the lowest balance point and the date it occurred.
  4. Compute month-end balances to measure net growth or decline.
  5. Identify "near-zero" events — days the balance dipped below ₹500.

If no balance data is available, returns {"available": False}.
"""

from collections import defaultdict
from datetime import datetime
import statistics


_STRESS_THRESHOLD = 2_000   # ₹2,000 — configurable
_CRITICAL_THRESHOLD = 500   # ₹500  — near-zero


def analyze_balance_drift(transactions) -> dict:
    """
    Returns
    -------
    dict:
      available         : bool
      stress_days       : int   — days balance < ₹2,000
      critical_days     : int   — days balance < ₹500
      lowest_balance    : float
      lowest_balance_date: str
      month_end_balances: list[dict]  — [{month, balance, trend}]
      avg_month_end     : float
      balance_trend     : "growing" | "declining" | "stable"
      stress_threshold  : int
    """
    # Filter to transactions that have balance data
    txns_with_balance = [
        t for t in transactions
        if t.balance is not None and t.balance > 0
    ]

    if len(txns_with_balance) < 5:
        return {"available": False}

    # ── Daily closing balance (last transaction of each day) ─────────────────
    daily_last: dict[str, float] = {}
    for txn in sorted(txns_with_balance, key=lambda t: t.date):
        day_key = txn.date.strftime("%Y-%m-%d")
        daily_last[day_key] = txn.balance   # overwrite → last txn of day wins

    if not daily_last:
        return {"available": False}

    balances = list(daily_last.values())
    dates    = list(daily_last.keys())

    # ── Stress / critical day counts ─────────────────────────────────────────
    stress_days   = sum(1 for b in balances if b < _STRESS_THRESHOLD)
    critical_days = sum(1 for b in balances if b < _CRITICAL_THRESHOLD)

    # ── Lowest point ─────────────────────────────────────────────────────────
    min_idx = balances.index(min(balances))
    lowest_balance      = balances[min_idx]
    lowest_balance_date = datetime.strptime(dates[min_idx], "%Y-%m-%d").strftime("%-d %b %Y")

    # ── Month-end balances ────────────────────────────────────────────────────
    monthly_last: dict[str, float] = {}
    for day_str, balance in daily_last.items():
        month = day_str[:7]
        if month not in monthly_last or day_str > max(
            d for d in daily_last if d[:7] == month
        ):
            monthly_last[month] = balance

    month_end_list = sorted(monthly_last.items())
    month_end_balances = []
    for i, (month, bal) in enumerate(month_end_list):
        trend = "—"
        if i > 0:
            prev = month_end_list[i - 1][1]
            diff = bal - prev
            trend = f"+₹{diff:,.0f}" if diff >= 0 else f"−₹{abs(diff):,.0f}"
        month_end_balances.append({"month": month[5:], "balance": round(bal, 2), "trend": trend})

    # ── Overall balance trend ─────────────────────────────────────────────────
    if len(month_end_list) >= 2:
        first_bal = month_end_list[0][1]
        last_bal  = month_end_list[-1][1]
        delta_pct = (last_bal - first_bal) / max(first_bal, 1) * 100
        if delta_pct > 5:
            balance_trend = "growing"
        elif delta_pct < -5:
            balance_trend = "declining"
        else:
            balance_trend = "stable"
    else:
        balance_trend = "stable"

    avg_month_end = round(statistics.mean(b for _, b in month_end_list), 2)

    return {
        "available":          True,
        "stress_days":        stress_days,
        "critical_days":      critical_days,
        "lowest_balance":     round(lowest_balance, 2),
        "lowest_balance_date": lowest_balance_date,
        "month_end_balances": month_end_balances,
        "avg_month_end":      avg_month_end,
        "balance_trend":      balance_trend,
        "stress_threshold":   _STRESS_THRESHOLD,
        "total_days_tracked": len(daily_last),
    }
