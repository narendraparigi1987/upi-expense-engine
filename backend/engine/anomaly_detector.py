"""
Impulsive Spending & Anomaly Detector.

Techniques:
  1. Z-score anomaly: transactions > 2.5 std above category mean
  2. Time-of-day pattern: late-night (10pm–4am) discretionary purchases
  3. Frequency burst: >3 transactions to same merchant within 24h
  4. Weekend spike detection: weekend spend significantly above weekday avg
  5. Category-level monthly variance: month-over-month spike detection

Confidence scoring (0–1):
  Each anomaly is assigned a composite confidence score based on:
    - Z-score magnitude (high_amount)
    - Whether it's a first-time merchant (new_merchant)
    - Whether it's BOTH late-night AND high-amount (compound flag)
    - Whether the 12:00 AM timestamp is the ONLY reason (no time in CSV → penalised)
  Anomalies with confidence < 0.35 are marked low-confidence and surfaced separately.
"""

from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Optional
from collections import defaultdict
import statistics


# Categories that are NOT impulsive by nature — exclude from late-night / weekend flags
_NON_IMPULSE_CATEGORIES = {
    "Housing", "Finance", "Transfer", "Income", "Utilities", "Health", "Education"
}

# Minimum amount (₹) to flag as a late-night purchase
_LATE_NIGHT_MIN_AMOUNT = 300


@dataclass
class SpendAnomaly:
    transaction_id: str
    date: datetime
    merchant: str
    category: str
    amount: float
    anomaly_types: list[str]  # ["high_amount", "late_night", "frequency_burst", "weekend_spike"]
    severity: str             # "low" | "medium" | "high"
    context: str
    confidence: float = 1.0   # 0–1; low = likely a CSV artifact (12:00 AM, no time data)
    z_score: float = 0.0      # relative to category mean; used in dashboard context line


@dataclass
class MonthlyPattern:
    month: str
    total_spend: float
    category_breakdown: dict[str, float]
    anomalous_months: list[str]
    spike_categories: list[dict]


def _txn_id(txn) -> str:
    return f"{txn.date.isoformat()}|{txn.merchant or txn.description}"


def _severity(score: float) -> str:
    if score >= 3:
        return "high"
    if score >= 1.5:
        return "medium"
    return "low"


def _is_impulse_eligible(txn) -> bool:
    """Return True if the transaction category can produce impulse flags."""
    return (txn.category or "Other") not in _NON_IMPULSE_CATEGORIES


def _is_midnight_only(anomaly: "SpendAnomaly") -> bool:
    """True if the ONLY anomaly reason is late_night AND the timestamp is 12:00 AM exactly.
    This is the classic CSV-no-time artifact — every transaction defaults to midnight."""
    return (
        anomaly.anomaly_types == ["late_night"]
        and anomaly.date.hour == 0
        and anomaly.date.minute == 0
    )


def _compute_confidence(anomaly: "SpendAnomaly", z_score: float = 0.0) -> float:
    """
    Composite confidence that this is a *real* anomaly (not a CSV artifact).

    Factors:
      +0.4  high_amount flag (z-score driven — objective)
      +0.3  frequency_burst flag (definitive — same merchant 4x/day)
      +0.3  weekend_spike flag (objective day comparison)
      +0.2  late_night AND has real time (not 12:00 AM)
      −0.5  late_night is the ONLY flag AND timestamp is exactly 12:00 AM
      +0.1  compound: high_amount + late_night together
    """
    score = 0.0
    types = anomaly.anomaly_types

    if "high_amount" in types:
        # Scale by how extreme the z-score was
        score += min(0.4, 0.15 + z_score * 0.05)
    if "frequency_burst" in types:
        score += 0.35
    if "weekend_spike" in types:
        score += 0.30

    if "late_night" in types:
        if _is_midnight_only(anomaly):
            score -= 0.45   # strong penalty — almost certainly a CSV artifact
        else:
            score += 0.20

    # Compound bonus
    if "high_amount" in types and "late_night" in types and not _is_midnight_only(anomaly):
        score += 0.10

    return round(max(0.05, min(1.0, score)), 2)


def detect_anomalies(transactions) -> list[SpendAnomaly]:
    debits = [t for t in transactions if t.transaction_type == "debit"]
    if not debits:
        return []

    anomalies: dict[str, SpendAnomaly] = {}
    z_scores: dict[str, float] = {}   # tid → z-score for confidence calc

    _detect_amount_anomalies(debits, anomalies, z_scores)
    _detect_late_night(debits, anomalies)
    _detect_frequency_bursts(debits, anomalies)
    _detect_weekend_spikes(debits, anomalies)

    # Compute confidence for every anomaly
    for tid, a in anomalies.items():
        a.confidence = _compute_confidence(a, z_scores.get(tid, 0.0))

    # Sort: high confidence first, then by amount
    return sorted(
        anomalies.values(),
        key=lambda a: (a.confidence, a.amount),
        reverse=True,
    )


# ── Pass 1: Z-score per category ─────────────────────────────────────────────

def _detect_amount_anomalies(debits: list, anomalies: dict, z_scores: dict):
    category_amounts: dict[str, list] = defaultdict(list)
    for txn in debits:
        cat = txn.category or "Other"
        category_amounts[cat].append(txn.amount)

    category_stats: dict[str, tuple[float, float]] = {}
    for cat, amounts in category_amounts.items():
        if len(amounts) < 3:
            continue
        mean = statistics.mean(amounts)
        std = statistics.stdev(amounts)
        if std > 0:
            category_stats[cat] = (mean, std)

    for txn in debits:
        cat = txn.category or "Other"
        if cat not in category_stats:
            continue
        mean, std = category_stats[cat]
        z = (txn.amount - mean) / std
        if z > 2.5:
            tid = _txn_id(txn)
            a = anomalies.setdefault(tid, SpendAnomaly(
                transaction_id=tid, date=txn.date,
                merchant=txn.merchant or txn.description,
                category=cat, amount=txn.amount,
                anomaly_types=[], severity="low", context="",
            ))
            if "high_amount" not in a.anomaly_types:
                a.anomaly_types.append("high_amount")
                a.context = (
                    f"Unusually high spend of ₹{txn.amount:,.0f} in {cat} "
                    f"(avg ₹{mean:,.0f}, {z:.1f}σ above mean)."
                )
            a.severity = _severity(z - 2.5)
            z_scores[tid] = z


# ── Pass 2: Late-night impulse ────────────────────────────────────────────────

def _detect_late_night(debits: list, anomalies: dict):
    """Flag discretionary purchases made between 10 PM and 4 AM."""
    late_start = time(22, 0)
    late_end   = time(4, 0)

    for txn in debits:
        if not _is_impulse_eligible(txn):
            continue
        if txn.amount < _LATE_NIGHT_MIN_AMOUNT:
            continue
        t = txn.date.time()
        if not (t >= late_start or t <= late_end):
            continue

        tid = _txn_id(txn)
        a = anomalies.setdefault(tid, SpendAnomaly(
            transaction_id=tid, date=txn.date,
            merchant=txn.merchant or txn.description,
            category=txn.category or "Other", amount=txn.amount,
            anomaly_types=[], severity="low", context="",
        ))
        if "late_night" not in a.anomaly_types:
            a.anomaly_types.append("late_night")
            a.context += (
                f" Late-night purchase at {txn.date.strftime('%I:%M %p')} "
                f"— likely impulsive."
            )
        if a.severity == "low":
            a.severity = "medium"


# ── Pass 3: Frequency burst ───────────────────────────────────────────────────

def _detect_frequency_bursts(debits: list, anomalies: dict):
    """Flag >3 transactions to same merchant within any 24-hour window."""
    merchant_times: dict[str, list] = defaultdict(list)
    for txn in debits:
        key = (txn.merchant or txn.description).lower()
        merchant_times[key].append(txn)

    for merchant_key, txns in merchant_times.items():
        sorted_txns = sorted(txns, key=lambda t: t.date)
        for i, txn in enumerate(sorted_txns):
            window = [
                t for t in sorted_txns[i:]
                if (t.date - txn.date).total_seconds() <= 86400
            ]
            if len(window) < 4:
                continue
            total = sum(t.amount for t in window)
            for w_txn in window:
                tid = _txn_id(w_txn)
                a = anomalies.setdefault(tid, SpendAnomaly(
                    transaction_id=tid, date=w_txn.date,
                    merchant=w_txn.merchant or w_txn.description,
                    category=w_txn.category or "Other", amount=w_txn.amount,
                    anomaly_types=[], severity="low", context="",
                ))
                if "frequency_burst" not in a.anomaly_types:
                    a.anomaly_types.append("frequency_burst")
                    a.context += (
                        f" {len(window)} charges to same merchant within 24 h "
                        f"(total ₹{total:,.0f})."
                    )
                a.severity = "high"
            break


# ── Pass 4: Weekend spike ─────────────────────────────────────────────────────

def _detect_weekend_spikes(debits: list, anomalies: dict):
    """
    Flag when a single weekend day's discretionary spend > 3× weekday average.
    Excludes Housing / Utilities / Finance from both numerator and denominator.
    """
    daily_spend: dict[str, float] = defaultdict(float)
    for txn in debits:
        if not _is_impulse_eligible(txn):
            continue
        day_key = txn.date.strftime("%Y-%m-%d")
        daily_spend[day_key] += txn.amount

    weekday_totals = []
    weekend_totals: dict[str, float] = {}
    for day_str, total in daily_spend.items():
        day = datetime.strptime(day_str, "%Y-%m-%d")
        if day.weekday() < 5:
            weekday_totals.append(total)
        else:
            weekend_totals[day_str] = total

    if not weekday_totals or not weekend_totals:
        return
    weekday_avg = statistics.mean(weekday_totals)
    if weekday_avg == 0:
        return

    for day_str, total in weekend_totals.items():
        if total <= weekday_avg * 3:
            continue
        day_date = datetime.strptime(day_str, "%Y-%m-%d").date()
        day_txns = [
            t for t in debits
            if t.date.date() == day_date and _is_impulse_eligible(t)
        ]
        for txn in sorted(day_txns, key=lambda t: t.amount, reverse=True)[:3]:
            tid = _txn_id(txn)
            a = anomalies.setdefault(tid, SpendAnomaly(
                transaction_id=tid, date=txn.date,
                merchant=txn.merchant or txn.description,
                category=txn.category or "Other", amount=txn.amount,
                anomaly_types=[], severity="low", context="",
            ))
            if "weekend_spike" not in a.anomaly_types:
                a.anomaly_types.append("weekend_spike")
                a.context += (
                    f" Weekend spending on {day_str} was ₹{total:,.0f} "
                    f"({total/weekday_avg:.1f}× weekday average)."
                )
            a.severity = _severity(total / weekday_avg - 1)


# ── Monthly patterns ──────────────────────────────────────────────────────────

def monthly_spending_patterns(transactions) -> list[MonthlyPattern]:
    debits = [t for t in transactions if t.transaction_type == "debit"]

    monthly: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for txn in debits:
        month_key = txn.date.strftime("%Y-%m")
        cat = txn.category or "Other"
        monthly[month_key][cat] += txn.amount

    patterns = []
    month_totals = {m: sum(cats.values()) for m, cats in monthly.items()}
    values = list(month_totals.values())
    mean_total = statistics.mean(values) if values else 0
    std_total  = statistics.stdev(values) if len(values) > 1 else 0

    for month_key in sorted(monthly.keys()):
        total     = month_totals[month_key]
        breakdown = dict(monthly[month_key])
        is_anomalous = std_total > 0 and abs(total - mean_total) / std_total > 1.5
        spike_cats = []

        if is_anomalous:
            all_cat_vals: dict[str, list] = defaultdict(list)
            for m, cats in monthly.items():
                for cat, amt in cats.items():
                    all_cat_vals[cat].append(amt)
            for cat, amt in breakdown.items():
                vals = all_cat_vals[cat]
                if len(vals) < 2:
                    continue
                cat_mean = statistics.mean(vals)
                cat_std  = statistics.stdev(vals)
                if cat_std > 0 and (amt - cat_mean) / cat_std > 1.5:
                    spike_cats.append({
                        "category": cat,
                        "amount": round(amt, 2),
                        "vs_avg": round(cat_mean, 2),
                    })

        patterns.append(MonthlyPattern(
            month=month_key,
            total_spend=round(total, 2),
            category_breakdown={k: round(v, 2) for k, v in breakdown.items()},
            anomalous_months=[month_key] if is_anomalous else [],
            spike_categories=spike_cats,
        ))

    return patterns


# ── Impulse summary (used by dashboard) ──────────────────────────────────────

def impulse_summary(transactions, anomalies: list[SpendAnomaly]) -> dict:
    """Compute impulse spend statistics for the dashboard insights panel."""
    all_debits = [t for t in transactions if t.transaction_type == "debit"]
    total_spend = sum(t.amount for t in all_debits)

    debits = [t for t in all_debits if _is_impulse_eligible(t)]

    # Exclude midnight-exactly transactions — these are CSV artifacts with no real time data
    late_txns = [
        t for t in debits
        if _is_late_night(t.date.time())
        and t.amount >= _LATE_NIGHT_MIN_AMOUNT
        and not (t.date.hour == 0 and t.date.minute == 0)   # skip CSV midnight default
    ]
    late_spend = sum(t.amount for t in late_txns)
    late_pct   = round(late_spend / total_spend * 100, 1) if total_spend > 0 else 0

    # Top 3 impulse transactions by amount
    top_impulse = sorted(
        [a for a in anomalies if "late_night" in a.anomaly_types or "weekend_spike" in a.anomaly_types],
        key=lambda a: a.amount,
        reverse=True,
    )[:3]

    return {
        "late_night_spend": round(late_spend, 2),
        "late_night_pct": late_pct,
        "late_night_count": len(late_txns),
        # aliases used by AI coach context
        "total_impulse_amount": round(late_spend, 2),
        "impulse_count": len(late_txns),
        "impulse_pct": late_pct,
        "top_impulse": [
            {
                "merchant":      a.merchant,
                "amount":        a.amount,
                "date":          a.date.strftime("%-d %b"),
                "time":          a.date.strftime("%I:%M %p"),
                "day":           a.date.strftime("%A"),
                "anomaly_types": a.anomaly_types,
            }
            for a in top_impulse
        ],
    }


def _is_late_night(t: time) -> bool:
    return t >= time(22, 0) or t <= time(4, 0)
