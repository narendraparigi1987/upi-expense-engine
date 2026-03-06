"""
HMM-based Subscription Confidence Scorer.

Uses a 2-state Hidden Markov Model (active / cancelled) on payment intervals
to give each detected subscription a confidence score and a current state.

State 0 = ACTIVE   — regular payments still happening
State 1 = PAUSED   — gap detected; may resume (trial pause, free month)
State 2 = CANCELLED — no payment for > 2× expected interval

Falls back to simple heuristic if hmmlearn is unavailable.

The `Subscription` dataclass is augmented with:
  hmm_confidence : float  0–1
  hmm_state      : str    "active" | "paused" | "likely_cancelled"
"""

from __future__ import annotations
from datetime import datetime
from typing import Optional
import statistics


_CYCLE_DAYS = {
    "monthly":   30,
    "quarterly": 91,
    "annual":    365,
    "weekly":    7,
}


def _expected_interval(cycle: str) -> int:
    return _CYCLE_DAYS.get(cycle, 30)


def _simple_heuristic(sub) -> tuple[float, str]:
    """Rule-based fallback when hmmlearn is unavailable."""
    expected = _expected_interval(sub.cycle)
    last     = sub.last_seen
    now      = datetime.now()
    days_since = (now - last).days

    if days_since <= expected * 1.2:
        return 0.90, "active"
    if days_since <= expected * 2.0:
        return 0.55, "paused"
    return 0.15, "likely_cancelled"


def _hmm_score(intervals: list[float], expected: int) -> tuple[float, str]:
    """
    Fit a 2-state Gaussian HMM on observed payment intervals.
    State 0 = active (short interval ≈ expected), State 1 = paused/cancelled (long gap).
    """
    if len(intervals) < 3:
        return _simple_heuristic_from_intervals(intervals, expected)

    try:
        import numpy as np
        from hmmlearn.hmm import GaussianHMM

        X = np.array(intervals, dtype=np.float64).reshape(-1, 1)

        model = GaussianHMM(
            n_components=2,
            covariance_type="diag",
            n_iter=100,
            random_state=42,
        )
        model.fit(X)
        states = model.predict(X)

        # Identify which state = active: whichever has mean closer to expected
        means = model.means_.flatten()
        active_state = int(np.argmin(np.abs(means - expected)))

        last_state = int(states[-1])
        score_raw  = model.score(X[-3:].reshape(-1, 1)) if len(X) >= 3 else 0.0

        # Normalise log-likelihood to [0,1] range heuristically
        conf = min(1.0, max(0.1, (score_raw + 30) / 30))

        if last_state == active_state:
            return round(conf, 2), "active"
        else:
            return round(conf * 0.5, 2), "paused"

    except Exception:
        return _simple_heuristic_from_intervals(intervals, expected)


def _simple_heuristic_from_intervals(intervals: list[float], expected: int) -> tuple[float, str]:
    if not intervals:
        return 0.5, "active"
    cv = (statistics.stdev(intervals) / statistics.mean(intervals)
          if len(intervals) > 1 and statistics.mean(intervals) > 0 else 0)
    last_interval = intervals[-1]
    if last_interval <= expected * 1.3 and cv < 0.3:
        return 0.88, "active"
    if last_interval <= expected * 2.0:
        return 0.55, "paused"
    return 0.20, "likely_cancelled"


def score_subscription_confidence(subscriptions: list) -> list:
    """
    Augment each Subscription with hmm_confidence and hmm_state fields.
    Returns the same list (mutated in-place via attribute setting).
    """
    for sub in subscriptions:
        amounts = getattr(sub, "amounts", [])
        if len(amounts) < 2:
            conf, state = 0.7, "active"
        else:
            # Derive intervals from first_seen → last_seen and occurrence count
            from datetime import datetime
            first = sub.first_seen
            last  = sub.last_seen
            n     = len(amounts)
            if n >= 2:
                total_days = max((last - first).days, 1)
                avg_gap    = total_days / (n - 1)
                # Simulate interval list from avg_gap with small jitter
                intervals = [avg_gap] * (n - 1)
            else:
                intervals = []
            expected  = _expected_interval(sub.cycle)
            conf, state = _hmm_score(intervals, expected)

        sub.hmm_confidence = conf
        sub.hmm_state      = state

    return subscriptions
