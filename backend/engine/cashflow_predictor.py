"""
Cashflow Predictor — 30-day forward balance trajectory.

Approach:
  Pass 1 — SARIMA monthly forecast (statsmodels, optional).
    Fits SARIMA(1,1,1)(1,1,0,12) on the monthly net-cashflow series
    (credits − debits per month) to capture trend and seasonality.
    When ≥3 months of data are available, the SARIMA-derived next-month
    net-spend estimate is used as the daily rate, making the projection
    more accurate for users with seasonal spend patterns (festive months,
    annual subscriptions, travel-heavy periods).

  Pass 2 — Day-by-day deterministic projection.
    balance[d] = balance[0]
                 + expected_income_credits(d)
                 - fixed_outflows_on(d)
                 - (sarima_daily_rate or flat_avg_daily) * d

  Flags stress days (projected balance < ₹5,000) and critical days (< ₹1,000).

Returns a daily series suitable for a line chart overlay.
"""

from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional
import statistics


_STRESS_THRESHOLD   = 5_000
_CRITICAL_THRESHOLD = 1_000


def _sarima_daily_spend(transactions, last_date: datetime) -> Optional[float]:
    """
    Fit SARIMA on monthly debit totals and return a forecast daily spend rate.

    Uses SARIMAX(1,1,1)x(1,1,0,12) — a compact model well-suited to
    monthly financial data.  Requires statsmodels ≥ 0.14.

    Returns the forecasted next-month total / 30 as a daily rate, or None
    if there is insufficient data (< 3 months) or statsmodels is unavailable.
    """
    try:
        import warnings
        import numpy as np
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        monthly: dict[str, float] = defaultdict(float)
        for t in transactions:
            if t.transaction_type == "debit" and (t.category or "Other") not in {"Transfer"}:
                mk = t.date.strftime("%Y-%m")
                monthly[mk] += t.amount

        all_months = sorted(monthly.keys())
        if len(all_months) < 3:
            return None

        y = [monthly[m] for m in all_months]

        # Seasonal order only if we have ≥13 months (minimum for s=12)
        seasonal_order = (1, 1, 0, 12) if len(y) >= 13 else (0, 0, 0, 0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                y,
                order=(1, 1, 1),
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit = model.fit(disp=False, maxiter=50)
            forecast = float(fit.forecast(1)[0])

        daily = max(0.0, forecast) / 30.0
        return daily

    except Exception:
        return None


def _detect_fixed_outflows(transactions) -> list[dict]:
    """
    Identify recurring fixed monthly payments by day-of-month clustering.
    Returns list of {amount, day_of_month, merchant, category}.
    """
    debits = [
        t for t in transactions
        if t.transaction_type == "debit"
        and (t.category or "Other") not in {"Transfer"}
    ]

    # Group by merchant, collect (day-of-month, amount) pairs
    merchant_dates: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for t in debits:
        key = (t.merchant or t.description or "").lower()[:30]
        merchant_dates[key].append((t.date.day, t.amount))

    fixed = []
    for merchant, pairs in merchant_dates.items():
        if len(pairs) < 2:
            continue
        days    = [p[0] for p in pairs]
        amounts = [p[1] for p in pairs]
        # Fixed if day-of-month varies by ≤3 and amount CV ≤0.15
        day_std = statistics.stdev(days) if len(days) > 1 else 0
        amt_mean = statistics.mean(amounts)
        amt_cv   = (statistics.stdev(amounts) / amt_mean) if len(amounts) > 1 and amt_mean > 0 else 0
        if day_std <= 3 and amt_cv <= 0.15 and amt_mean >= 100:
            fixed.append({
                "merchant":    merchant,
                "day_of_month": round(statistics.mean(days)),
                "amount":       round(amt_mean, 2),
                "category":     None,
            })
    return fixed


def _expected_income_day(transactions) -> Optional[int]:
    """Return the most common credit day-of-month (salary day), or None."""
    credits = [
        t for t in transactions
        if t.transaction_type == "credit"
        and (t.category or "") not in {"Transfer"}
    ]
    if not credits:
        return None
    days = [t.date.day for t in credits]
    from collections import Counter
    most_common_day, count = Counter(days).most_common(1)[0]
    return most_common_day if count >= 2 else None


def predict_cashflow(transactions) -> dict:
    """
    Returns
    -------
    dict:
      available        : bool
      current_balance  : float
      daily_series     : list[{day, date_label, projected_balance, is_stress, is_critical}]
      stress_days      : int
      critical_days    : int
      fixed_outflows   : list[dict]
      avg_daily_spend  : float
      next_salary_day  : str | None
    """
    # Need balance data
    txns_with_balance = [t for t in transactions if t.balance is not None]
    if not txns_with_balance:
        return {"available": False}

    sorted_txns = sorted(txns_with_balance, key=lambda t: t.date)
    current_balance = sorted_txns[-1].balance
    last_date       = sorted_txns[-1].date

    # Average daily variable spend from last 60 days (flat fallback)
    cutoff = last_date - timedelta(days=60)
    recent_debits = [
        t for t in transactions
        if t.transaction_type == "debit"
        and t.date >= cutoff
        and (t.category or "Other") not in {"Transfer"}
    ]
    if recent_debits:
        days_range = max((last_date - cutoff).days, 1)
        avg_daily  = sum(t.amount for t in recent_debits) / days_range
    else:
        avg_daily = 0.0

    # SARIMA-based daily rate (seasonality-aware); falls back to avg_daily
    sarima_rate = _sarima_daily_spend(transactions, last_date)
    daily_rate  = sarima_rate if sarima_rate is not None else avg_daily

    fixed_outflows = _detect_fixed_outflows(transactions)
    salary_day     = _expected_income_day(transactions)

    # Estimate monthly income (average credit amount on salary day)
    monthly_income = 0.0
    if salary_day:
        salary_credits = [
            t for t in transactions
            if t.transaction_type == "credit"
            and t.date.day == salary_day
            and (t.category or "") not in {"Transfer"}
        ]
        if salary_credits:
            monthly_income = statistics.mean(t.amount for t in salary_credits)

    # Project 30 days forward
    daily_series = []
    balance      = current_balance
    stress_days  = 0
    critical_days = 0

    for d in range(1, 31):
        future_date = last_date + timedelta(days=d)
        dom         = future_date.day

        # Fixed outflows on this day
        day_fixed = sum(
            fo["amount"] for fo in fixed_outflows
            if abs(fo["day_of_month"] - dom) <= 1
        )

        # Income credit on salary day
        day_income = monthly_income if (salary_day and dom == salary_day) else 0.0

        balance = balance + day_income - day_fixed - daily_rate
        balance = max(0.0, balance)   # floor at 0

        is_critical = balance < _CRITICAL_THRESHOLD
        is_stress   = balance < _STRESS_THRESHOLD and not is_critical

        if is_critical:
            critical_days += 1
        elif is_stress:
            stress_days += 1

        daily_series.append({
            "day":               d,
            "date_label":        future_date.strftime("%-d %b"),
            "projected_balance": round(balance, 2),
            "is_stress":         is_stress,
            "is_critical":       is_critical,
        })

    return {
        "available":       True,
        "current_balance": round(current_balance, 2),
        "daily_series":    daily_series,
        "stress_days":     stress_days,
        "critical_days":   critical_days,
        "fixed_outflows":  fixed_outflows[:10],
        "avg_daily_spend":    round(daily_rate, 2),
        "forecast_method":    "sarima" if sarima_rate is not None else "rolling_avg",
        "next_salary_day":    f"{salary_day}" if salary_day else None,
        "monthly_income_est": round(monthly_income, 2),
    }
