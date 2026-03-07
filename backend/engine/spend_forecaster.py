"""
Spend Forecaster — linear regression per category.

Uses numpy polyfit on per-category monthly spend history to project
the current or next month's expected spend.

Output per category:
  trend       : "up" | "down" | "flat"
  forecast    : float  — projected spend for next month
  last_month  : float
  avg_month   : float
  delta_pct   : float  — forecast vs last month %
  confidence  : "high" | "medium" | "low"  — based on # data points & R²
"""

from __future__ import annotations
from collections import defaultdict
from typing import Optional
import statistics


def _linear_forecast(x: list[float], y: list[float]) -> tuple[float, float]:
    """Return (forecast_next, r_squared) using least-squares linear fit."""
    import numpy as np
    coeffs = np.polyfit(x, y, 1)
    y_hat  = np.polyval(coeffs, x)
    ss_res = float(np.sum((np.array(y) - y_hat) ** 2))
    ss_tot = float(np.sum((np.array(y) - np.mean(y)) ** 2))
    r2     = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    forecast = float(np.polyval(coeffs, x[-1] + 1))
    return max(0.0, forecast), r2


def _holt_forecast(y: list[float]) -> tuple[float, float]:
    """
    Holt's double exponential smoothing (level + trend).

    Preferred over linear regression for monthly spend because recent
    months are weighted more heavily and a single spike doesn't permanently
    shift the trend.  R² is estimated from one-step-ahead in-sample residuals.

    Falls back to linear if statsmodels is unavailable.
    """
    try:
        from statsmodels.tsa.holtwinters import Holt
        import numpy as np

        model = Holt(y, initialization_method="estimated")
        fit   = model.fit(optimized=True, remove_bias=True)
        forecast = max(0.0, float(fit.forecast(1)[0]))

        resid  = fit.resid
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((np.array(y) - np.mean(y)) ** 2))
        r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        return forecast, r2

    except Exception:
        x = list(range(len(y)))
        return _linear_forecast(x, y)


def compute_spend_forecast(transactions) -> dict:
    """
    Returns
    -------
    dict:
      available        : bool
      categories       : list[dict]
        each: {category, forecast, last_month, avg_month, delta_pct, trend, confidence}
      total_forecast   : float
      total_last_month : float
      total_delta_pct  : float
    """
    debits = [
        t for t in transactions
        if t.transaction_type == "debit"
        and (t.category or "Other") not in {"Transfer", "Income"}
    ]
    if not debits:
        return {"available": False}

    # Monthly spend per category
    monthly: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for t in debits:
        mk = t.date.strftime("%Y-%m")
        monthly[t.category or "Other"][mk] += t.amount

    # Sort months globally
    all_months = sorted({mk for cat_data in monthly.values() for mk in cat_data})
    if len(all_months) < 2:
        return {"available": False}

    month_idx = {m: i for i, m in enumerate(all_months)}

    try:
        import numpy as np
    except ImportError:
        return {"available": False}

    rows = []
    total_forecast   = 0.0
    total_last_month = 0.0

    for cat, cat_monthly in monthly.items():
        months_present = sorted(cat_monthly.keys())
        if len(months_present) < 2:
            continue

        x = [float(month_idx[m]) for m in months_present]
        y = [cat_monthly[m] for m in months_present]

        # Use Holt exponential smoothing when enough data; linear for sparse series
        if len(y) >= 4:
            forecast, r2 = _holt_forecast(y)
        else:
            forecast, r2 = _linear_forecast(x, y)
        last_month   = cat_monthly[months_present[-1]]
        avg_month    = statistics.mean(y)
        delta_pct    = round((forecast - last_month) / last_month * 100, 1) if last_month > 0 else 0.0

        slope = (y[-1] - y[0]) / (len(y) - 1) if len(y) > 1 else 0.0
        if slope > avg_month * 0.05:
            trend = "up"
        elif slope < -avg_month * 0.05:
            trend = "down"
        else:
            trend = "flat"

        n = len(months_present)
        if n >= 4 and r2 >= 0.6:
            confidence = "high"
        elif n >= 2 and r2 >= 0.3:
            confidence = "medium"
        else:
            confidence = "low"

        total_forecast   += forecast
        total_last_month += last_month

        rows.append({
            "category":    cat,
            "forecast":    round(forecast, 2),
            "last_month":  round(last_month, 2),
            "avg_month":   round(avg_month, 2),
            "delta_pct":   delta_pct,
            "trend":       trend,
            "confidence":  confidence,
            "r2":          round(r2, 3),
        })

    rows.sort(key=lambda r: r["forecast"], reverse=True)

    total_delta_pct = (
        round((total_forecast - total_last_month) / total_last_month * 100, 1)
        if total_last_month > 0 else 0.0
    )

    return {
        "available":        True,
        "categories":       rows,
        "total_forecast":   round(total_forecast, 2),
        "total_last_month": round(total_last_month, 2),
        "total_delta_pct":  total_delta_pct,
        "months_used":      len(all_months),
    }
