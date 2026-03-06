"""
Merchant Name Normalizer using DBSCAN clustering.

Problem: the same merchant appears as many variants in bank statements:
  "SWIGGY*ORDER12345"  "Swiggy*Txn67890"  "swiggy order"

Approach:
  1. Strip noise (transaction IDs, refs, UPI suffixes) from each merchant string.
  2. Build an N×N edit-distance matrix (Levenshtein ratio).
  3. Cluster with DBSCAN (eps=0.35 on distance = 1 - ratio) — no need to
     specify k; noise points remain as-is.
  4. Within each cluster, assign the canonical name = the most-frequent member.
  5. Update txn.merchant in-place.

Falls back to no-op if scikit-learn is unavailable or there are <10 transactions.
"""

from __future__ import annotations
import re
from collections import Counter
from typing import Optional


_NOISE_RE = re.compile(
    r"\s*(txn|ref|order|id|no\.?|#)\s*[a-z0-9]{4,}\b",
    re.IGNORECASE,
)
_NUMERIC_SUFFIX = re.compile(r"\s*\d{4,}$")


def _clean(name: str) -> str:
    """Strip transaction noise from a merchant name for clustering."""
    s = _NOISE_RE.sub("", name)
    s = _NUMERIC_SUFFIX.sub("", s)
    return s.strip().lower()


def _levenshtein_ratio(a: str, b: str) -> float:
    """Return similarity in [0, 1] using SequenceMatcher (stdlib, no deps)."""
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio()


def normalize_merchants(transactions) -> list:
    """
    Cluster merchant name variants and assign canonical names in-place.
    Returns the same transaction list (mutated).
    """
    merchants = [t.merchant or "" for t in transactions]
    cleaned   = [_clean(m) for m in merchants]
    unique_cleaned = list(dict.fromkeys(c for c in cleaned if c))  # preserve order, dedupe

    if len(unique_cleaned) < 5:
        return transactions

    try:
        import numpy as np
        from sklearn.cluster import DBSCAN

        n = len(unique_cleaned)
        # Build distance matrix: 1 - similarity
        dist = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                sim = _levenshtein_ratio(unique_cleaned[i], unique_cleaned[j])
                dist[i, j] = dist[j, i] = 1.0 - sim

        db = DBSCAN(eps=0.35, min_samples=2, metric="precomputed")
        labels = db.fit_predict(dist)

        # For each cluster, pick canonical = most frequent raw merchant name
        cluster_members: dict[int, list[str]] = {}
        for idx, label in enumerate(labels):
            if label == -1:
                continue  # noise — keep original
            cleaned_name = unique_cleaned[idx]
            cluster_members.setdefault(label, []).append(cleaned_name)

        # Map cleaned_name → canonical
        canonical_map: dict[str, str] = {}
        for label, members in cluster_members.items():
            # Pick the shortest (cleanest) as canonical
            canonical = min(members, key=len)
            canonical_display = canonical.title()
            for m in members:
                canonical_map[m] = canonical_display

        # Apply to transactions
        for t in transactions:
            c = _clean(t.merchant or "")
            if c in canonical_map:
                t.merchant = canonical_map[c]

    except ImportError:
        pass  # scikit-learn unavailable — silent no-op

    return transactions
