"""
ML-powered anomaly detection using Isolation Forest.

Replaces pure per-category z-score with a multi-feature model:
  - amount
  - hour_of_day
  - day_of_week (0=Mon, 6=Sun)
  - days_since_last_same_merchant  (recency signal)
  - amount_z_score_in_category     (relative spend signal)

Falls back to z-score-only if scikit-learn is unavailable.

Returns the same SpendAnomaly dataclass list as the original detector
so routes.py needs no changes.
"""

from __future__ import annotations
from collections import defaultdict
from datetime import datetime
import statistics
from typing import Optional

from engine.anomaly_detector import (
    SpendAnomaly,
    _txn_id,
    _severity,
    _compute_confidence,
    _is_impulse_eligible,
    _detect_late_night,
    _detect_frequency_bursts,
    _detect_weekend_spikes,
    _LATE_NIGHT_MIN_AMOUNT,
)


# ── Isolation Forest pass ─────────────────────────────────────────────────────

def _build_feature_matrix(debits: list):
    """
    Build a (N, 5) feature matrix for Isolation Forest.

    Features per transaction:
      0: log(amount)                       — right-skewed, log normalises it
      1: hour_of_day / 23                  — [0, 1]
      2: day_of_week / 6                   — [0, 1]
      3: days_since_last_merchant / 365    — [0, 1] capped
      4: amount_z_within_category          — relative to category mean/std
    """
    import numpy as np
    import math

    # Pre-compute per-category stats for feature 4
    cat_amounts: dict[str, list[float]] = defaultdict(list)
    for t in debits:
        cat_amounts[t.category or "Other"].append(t.amount)
    cat_stats: dict[str, tuple[float, float]] = {}
    for cat, vals in cat_amounts.items():
        if len(vals) >= 3:
            m = statistics.mean(vals)
            s = statistics.stdev(vals)
            if s > 0:
                cat_stats[cat] = (m, s)

    # Pre-compute last-seen date per merchant
    merchant_last: dict[str, datetime] = {}
    sorted_debits = sorted(debits, key=lambda t: t.date)
    merchant_last_before: list[Optional[datetime]] = []
    for t in sorted_debits:
        key = (t.merchant or t.description or "").lower()
        merchant_last_before.append(merchant_last.get(key))
        merchant_last[key] = t.date

    rows = []
    for i, t in enumerate(sorted_debits):
        cat = t.category or "Other"
        log_amt = math.log1p(t.amount)
        hour_n  = t.date.hour / 23.0
        dow_n   = t.date.weekday() / 6.0
        last_dt = merchant_last_before[i]
        if last_dt:
            days_gap = min((t.date - last_dt).days, 365)
            days_n   = days_gap / 365.0
        else:
            days_n = 1.0   # first ever occurrence — treat as maximally novel

        if cat in cat_stats:
            mean, std = cat_stats[cat]
            z = (t.amount - mean) / std
        else:
            z = 0.0

        rows.append([log_amt, hour_n, dow_n, days_n, z])

    return np.array(rows, dtype=np.float32), sorted_debits, cat_stats


def detect_isolation_forest_anomalies(debits: list, contamination: float = 0.05) -> tuple[dict, dict]:
    """
    Run Isolation Forest on the transaction feature matrix.

    Returns
    -------
    anomalies : dict[tid, SpendAnomaly]   — anomalies with high_amount flag
    z_scores  : dict[tid, float]          — per-transaction z-score for confidence
    """
    anomalies: dict[str, SpendAnomaly] = {}
    z_scores:  dict[str, float] = {}

    if len(debits) < 10:
        return anomalies, z_scores

    try:
        from sklearn.ensemble import IsolationForest
        import numpy as np

        X, sorted_debits, cat_stats = _build_feature_matrix(debits)

        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X)
        preds  = model.predict(X)          # -1 = anomaly, 1 = normal
        scores = model.decision_function(X)  # lower = more anomalous

        for i, txn in enumerate(sorted_debits):
            if preds[i] != -1:
                continue

            cat = txn.category or "Other"
            tid = _txn_id(txn)

            # Derive a pseudo-z from the decision score (negative → anomalous)
            # Map decision_function range to [0, ∞): z_equiv = -score * 5
            z_equiv = max(0.0, -scores[i] * 5.0)
            z_scores[tid] = z_equiv

            # Retrieve real category z if available
            if cat in (lambda: {c: s for c, s in cat_stats.items() if s[1] > 0})():
                mean_cat, std_cat = cat_stats[cat]
                real_z = (txn.amount - mean_cat) / std_cat if std_cat > 0 else 0.0
                z_scores[tid] = max(z_equiv, real_z)

            context = (
                f"ML model flagged this ₹{txn.amount:,.0f} transaction as unusual "
                f"(score {scores[i]:.3f}). "
            )
            cat_stats_local = cat_stats  # closure
            if cat in cat_stats_local:
                mean_cat = cat_stats_local[cat][0]
                context += f"Category avg ₹{mean_cat:,.0f}."

            a = anomalies.setdefault(tid, SpendAnomaly(
                transaction_id=tid,
                date=txn.date,
                merchant=txn.merchant or txn.description,
                category=cat,
                amount=txn.amount,
                anomaly_types=[],
                severity="low",
                context="",
            ))
            if "high_amount" not in a.anomaly_types:
                a.anomaly_types.append("high_amount")
                a.context = context
            a.severity = _severity(z_scores[tid] - 2.5)

    except ImportError:
        # scikit-learn not available — silent fallback (caller will use z-score)
        pass

    return anomalies, z_scores


# ── Unified entry-point (replaces detect_anomalies) ──────────────────────────

def detect_anomalies_ml(transactions) -> list[SpendAnomaly]:
    """
    Full anomaly detection pipeline with ML-powered pass 1.

    Pass 1: Isolation Forest (multi-feature) — replaces z-score
    Pass 2: Late-night impulse (unchanged)
    Pass 3: Frequency burst (unchanged)
    Pass 4: Weekend spike (unchanged)

    Falls back to original z-score pass if sklearn unavailable.
    """
    debits = [t for t in transactions if t.transaction_type == "debit"]
    if not debits:
        return []

    # Attempt ML-based detection
    anomalies, z_scores = detect_isolation_forest_anomalies(debits)

    # If ML returned nothing (import error / too few rows), fall back to z-score
    if not anomalies:
        from engine.anomaly_detector import _detect_amount_anomalies
        z_scores_fallback: dict[str, float] = {}
        _detect_amount_anomalies(debits, anomalies, z_scores_fallback)
        z_scores.update(z_scores_fallback)

    # Passes 2–4 are rule-based — always run
    _detect_late_night(debits, anomalies)
    _detect_frequency_bursts(debits, anomalies)
    _detect_weekend_spikes(debits, anomalies)

    # Compute confidence and attach z_score for dashboard context line
    for tid, a in anomalies.items():
        z = z_scores.get(tid, 0.0)
        a.confidence = _compute_confidence(a, z)
        a.z_score = round(z, 1)

    return sorted(
        anomalies.values(),
        key=lambda a: (a.confidence, a.amount),
        reverse=True,
    )
