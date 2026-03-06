"""
Peer Benchmarks Engine.

Uses static India-specific benchmark data (income-band × category)
derived from RBI/NSSO household expenditure surveys and fintech reports.

Income bands (monthly net income):
  <25k  | 25–50k | 50–100k | 100–200k | 200k+

For each category we store the median % of income that cohort spends,
plus a "healthy max" %.  The user's own % is compared against their band.

No external API needed — fully offline.
"""

from typing import Optional


# ── Benchmark data ────────────────────────────────────────────────────────────
# Format: {income_band: {category: {"median_pct": float, "healthy_max_pct": float}}}
# Figures are approximate India-level medians; rounded for readability.

_BENCHMARKS: dict[str, dict[str, dict]] = {
    "<25k": {
        "Food & Dining":  {"median_pct": 28, "healthy_max_pct": 35},
        "Groceries":      {"median_pct": 18, "healthy_max_pct": 25},
        "Housing":        {"median_pct": 22, "healthy_max_pct": 30},
        "Transportation": {"median_pct":  8, "healthy_max_pct": 12},
        "Utilities":      {"median_pct":  6, "healthy_max_pct":  9},
        "Health":         {"median_pct":  4, "healthy_max_pct":  8},
        "Shopping":       {"median_pct":  4, "healthy_max_pct":  8},
        "Entertainment":  {"median_pct":  2, "healthy_max_pct":  5},
        "Education":      {"median_pct":  5, "healthy_max_pct": 10},
        "Finance":        {"median_pct":  3, "healthy_max_pct": 15},
        "Personal Care":  {"median_pct":  2, "healthy_max_pct":  4},
    },
    "25-50k": {
        "Food & Dining":  {"median_pct": 22, "healthy_max_pct": 30},
        "Groceries":      {"median_pct": 14, "healthy_max_pct": 20},
        "Housing":        {"median_pct": 25, "healthy_max_pct": 33},
        "Transportation": {"median_pct":  7, "healthy_max_pct": 12},
        "Utilities":      {"median_pct":  5, "healthy_max_pct":  8},
        "Health":         {"median_pct":  4, "healthy_max_pct":  7},
        "Shopping":       {"median_pct":  6, "healthy_max_pct": 10},
        "Entertainment":  {"median_pct":  4, "healthy_max_pct":  8},
        "Education":      {"median_pct":  5, "healthy_max_pct": 10},
        "Finance":        {"median_pct":  8, "healthy_max_pct": 25},
        "Personal Care":  {"median_pct":  2, "healthy_max_pct":  5},
        "Travel":         {"median_pct":  2, "healthy_max_pct":  6},
    },
    "50-100k": {
        "Food & Dining":  {"median_pct": 18, "healthy_max_pct": 25},
        "Groceries":      {"median_pct": 10, "healthy_max_pct": 16},
        "Housing":        {"median_pct": 28, "healthy_max_pct": 35},
        "Transportation": {"median_pct":  6, "healthy_max_pct": 10},
        "Utilities":      {"median_pct":  4, "healthy_max_pct":  7},
        "Health":         {"median_pct":  3, "healthy_max_pct":  6},
        "Shopping":       {"median_pct":  8, "healthy_max_pct": 13},
        "Entertainment":  {"median_pct":  5, "healthy_max_pct": 10},
        "Education":      {"median_pct":  5, "healthy_max_pct": 10},
        "Finance":        {"median_pct": 12, "healthy_max_pct": 30},
        "Personal Care":  {"median_pct":  3, "healthy_max_pct":  6},
        "Travel":         {"median_pct":  4, "healthy_max_pct": 10},
    },
    "100-200k": {
        "Food & Dining":  {"median_pct": 14, "healthy_max_pct": 20},
        "Groceries":      {"median_pct":  8, "healthy_max_pct": 13},
        "Housing":        {"median_pct": 25, "healthy_max_pct": 33},
        "Transportation": {"median_pct":  5, "healthy_max_pct":  9},
        "Utilities":      {"median_pct":  3, "healthy_max_pct":  5},
        "Health":         {"median_pct":  3, "healthy_max_pct":  6},
        "Shopping":       {"median_pct": 10, "healthy_max_pct": 16},
        "Entertainment":  {"median_pct":  6, "healthy_max_pct": 12},
        "Education":      {"median_pct":  5, "healthy_max_pct": 10},
        "Finance":        {"median_pct": 15, "healthy_max_pct": 35},
        "Personal Care":  {"median_pct":  4, "healthy_max_pct":  7},
        "Travel":         {"median_pct":  6, "healthy_max_pct": 14},
    },
    "200k+": {
        "Food & Dining":  {"median_pct": 10, "healthy_max_pct": 15},
        "Groceries":      {"median_pct":  6, "healthy_max_pct": 10},
        "Housing":        {"median_pct": 20, "healthy_max_pct": 28},
        "Transportation": {"median_pct":  4, "healthy_max_pct":  8},
        "Utilities":      {"median_pct":  2, "healthy_max_pct":  4},
        "Health":         {"median_pct":  3, "healthy_max_pct":  6},
        "Shopping":       {"median_pct": 12, "healthy_max_pct": 20},
        "Entertainment":  {"median_pct":  7, "healthy_max_pct": 13},
        "Education":      {"median_pct":  5, "healthy_max_pct": 10},
        "Finance":        {"median_pct": 20, "healthy_max_pct": 40},
        "Personal Care":  {"median_pct":  4, "healthy_max_pct":  8},
        "Travel":         {"median_pct":  8, "healthy_max_pct": 18},
    },
}

_BAND_LABELS = {
    "<25k":    "Under ₹25k/mo",
    "25-50k":  "₹25k–50k/mo",
    "50-100k": "₹50k–1L/mo",
    "100-200k":"₹1L–2L/mo",
    "200k+":   "Above ₹2L/mo",
}


def _income_band(monthly_income: float) -> str:
    if monthly_income < 25_000:
        return "<25k"
    if monthly_income < 50_000:
        return "25-50k"
    if monthly_income < 100_000:
        return "50-100k"
    if monthly_income < 200_000:
        return "100-200k"
    return "200k+"


def compute_peer_benchmarks(transactions, monthly_income: float) -> dict:
    """
    Returns
    -------
    dict:
      available     : bool
      band          : str   — e.g. "50-100k"
      band_label    : str   — human label
      categories    : list[dict]
        each: {
          category,
          your_pct,       — your spend as % of income
          median_pct,     — peer median %
          healthy_max_pct,
          your_amount,
          status: "below" | "on_track" | "above"
        }
    """
    if monthly_income <= 0:
        return {"available": False}

    debits = [
        t for t in transactions
        if t.transaction_type == "debit"
        and t.category not in {"Transfer", "Income"}
    ]
    if not debits:
        return {"available": False}

    # Use all-time monthly averages (not just last month) for a stable comparison
    months_count = max(len(set(t.date.strftime("%Y-%m") for t in debits)), 1)
    from collections import defaultdict
    cat_totals: dict[str, float] = defaultdict(float)
    for t in debits:
        cat_totals[t.category or "Other"] += t.amount

    band = _income_band(monthly_income)
    benchmarks = _BENCHMARKS.get(band, _BENCHMARKS["50-100k"])

    rows = []
    for cat, bench in benchmarks.items():
        monthly_avg = cat_totals.get(cat, 0) / months_count
        your_pct = round(monthly_avg / monthly_income * 100, 1)
        median_pct = bench["median_pct"]
        healthy_max = bench["healthy_max_pct"]

        if your_pct > healthy_max:
            status = "above"
        elif your_pct <= median_pct * 0.8:
            status = "below"
        else:
            status = "on_track"

        rows.append({
            "category":         cat,
            "your_pct":         your_pct,
            "median_pct":       median_pct,
            "healthy_max_pct":  healthy_max,
            "your_amount":      round(monthly_avg, 2),
            "status":           status,
        })

    # Sort: above-benchmark first
    order = {"above": 0, "on_track": 1, "below": 2}
    rows.sort(key=lambda r: (order[r["status"]], -r["your_pct"]))

    return {
        "available":   True,
        "band":        band,
        "band_label":  _BAND_LABELS[band],
        "categories":  rows,
        "above_count": sum(1 for r in rows if r["status"] == "above"),
    }
