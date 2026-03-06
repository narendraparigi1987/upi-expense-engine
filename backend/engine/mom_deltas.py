"""
Month-over-Month (MoM) Delta Engine.

Computes per-category spend change between the most recent full month
and the previous month.  Also computes total spend delta.

Returns compact badge-ready data:
  [{"category": "Food & Dining", "this": 4200, "last": 3100, "delta_pct": 35.5, "direction": "up"}, ...]

Only categories that appear in at least one of the two months are included.
Categories with <₹100 spend in both months are filtered (noise).
"""

from collections import defaultdict


_MIN_AMOUNT = 100   # ignore tiny categories


def compute_mom_deltas(transactions) -> dict:
    """
    Returns
    -------
    dict:
      available        : bool
      this_month       : str   "YYYY-MM"
      last_month       : str   "YYYY-MM"
      total_delta_pct  : float
      this_total       : float
      last_total       : float
      categories       : list[dict]
        each: {category, this, last, delta_pct, direction, abs_delta}
    """
    debits = [t for t in transactions if t.transaction_type == "debit"
              and t.category not in {"Transfer", "Income"}]

    if not debits:
        return {"available": False}

    months = sorted(set(t.date.strftime("%Y-%m") for t in debits))
    if len(months) < 2:
        return {"available": False}

    this_month = months[-1]
    last_month = months[-2]

    def cat_totals(month: str) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        for t in debits:
            if t.date.strftime("%Y-%m") == month:
                totals[t.category or "Other"] += t.amount
        return dict(totals)

    this_cats = cat_totals(this_month)
    last_cats = cat_totals(last_month)

    all_cats = set(this_cats) | set(last_cats)

    rows = []
    for cat in all_cats:
        this_amt = this_cats.get(cat, 0.0)
        last_amt = last_cats.get(cat, 0.0)
        if this_amt < _MIN_AMOUNT and last_amt < _MIN_AMOUNT:
            continue

        if last_amt > 0:
            delta_pct = round((this_amt - last_amt) / last_amt * 100, 1)
        elif this_amt > 0:
            delta_pct = 100.0   # new spend this month
        else:
            delta_pct = 0.0

        rows.append({
            "category":  cat,
            "this":      round(this_amt, 2),
            "last":      round(last_amt, 2),
            "delta_pct": delta_pct,
            "abs_delta": round(this_amt - last_amt, 2),
            "direction": "up" if delta_pct > 0 else ("down" if delta_pct < 0 else "flat"),
        })

    # Sort: biggest movers first (by absolute delta)
    rows.sort(key=lambda r: abs(r["abs_delta"]), reverse=True)

    this_total = sum(this_cats.values())
    last_total = sum(last_cats.values())
    total_delta_pct = round(
        (this_total - last_total) / last_total * 100, 1
    ) if last_total > 0 else 0.0

    return {
        "available":       True,
        "this_month":      this_month,
        "last_month":      last_month,
        "this_total":      round(this_total, 2),
        "last_total":      round(last_total, 2),
        "total_delta_pct": total_delta_pct,
        "categories":      rows,
    }
