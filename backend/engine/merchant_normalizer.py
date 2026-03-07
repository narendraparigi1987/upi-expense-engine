"""
Merchant Name Normalizer — two-pass DBSCAN clustering.

Problem: the same merchant appears as many variants in bank statements:
  "SWIGGY*ORDER12345"  "Swiggy*Txn67890"  "swiggy order"

Approach:
  Pass 1 — TF-IDF character n-gram cosine similarity (sklearn).
    Replaces the old O(n²) SequenceMatcher loop.  TF-IDF on char (2,4)-grams
    captures spelling variants and abbreviations much faster: O(n·k) via
    sparse matrix multiply rather than O(n²) pairwise string comparisons.

  Pass 2 — Sentence-transformer semantic embeddings (optional).
    If paraphrase-MiniLM-L6-v2 is already loaded by the categorizer, reuse
    those embeddings to cluster merchants that are lexically different but
    semantically identical (e.g. "Zomato Food" vs "Zom*Del").

Both passes use DBSCAN so no cluster count needs to be specified; noise
points keep their original name.

Falls back to no-op if scikit-learn is unavailable or < 5 unique merchants.
"""

from __future__ import annotations
import re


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


def _tfidf_distance_matrix(names: list[str]):
    """
    Build an (n, n) distance matrix using TF-IDF char (2,4)-gram cosine.

    Returns a dense float32 numpy array where dist[i,j] = 1 - cosine_sim.
    Much faster than pairwise SequenceMatcher for n > 50.
    """
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    X = vec.fit_transform(names)
    sims = cosine_similarity(X, dense_output=True)
    dist = (1.0 - sims).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    return dist


def _embedding_distance_matrix(names: list[str]):
    """
    Build a distance matrix using sentence-transformer embeddings.

    Reuses the global model already loaded by the categorizer module
    (no extra download / memory cost).  Returns None if unavailable.
    """
    try:
        import numpy as np
        from engine.categorizer import _get_embedding_index
        index = _get_embedding_index()
        if index is None:
            return None
        model, _, _ = index
        emb = model.encode(names, convert_to_numpy=True, normalize_embeddings=True)
        sims = (emb @ emb.T).astype(np.float32)
        dist = (1.0 - sims)
        np.fill_diagonal(dist, 0.0)
        return dist
    except Exception:
        return None


def _cluster_and_canonicalize(unique_cleaned: list[str], dist, eps: float) -> dict[str, str]:
    """Run DBSCAN on a precomputed distance matrix; return cleaned→canonical map."""
    from sklearn.cluster import DBSCAN

    db = DBSCAN(eps=eps, min_samples=2, metric="precomputed")
    labels = db.fit_predict(dist)

    cluster_members: dict[int, list[str]] = {}
    for idx, label in enumerate(labels):
        if label == -1:
            continue
        cluster_members.setdefault(label, []).append(unique_cleaned[idx])

    canonical_map: dict[str, str] = {}
    for members in cluster_members.values():
        canonical = min(members, key=len)           # shortest = cleanest
        canonical_display = canonical.title()
        for m in members:
            canonical_map[m] = canonical_display

    return canonical_map


def normalize_merchants(transactions) -> list:
    """
    Cluster merchant name variants and assign canonical names in-place.
    Returns the same transaction list (mutated).

    Two-pass strategy:
      1. TF-IDF char-ngram DBSCAN  (fast, lexical similarity)
      2. Sentence-transformer DBSCAN  (semantic — merges lexically-distinct variants)
    """
    cleaned = [_clean(t.merchant or "") for t in transactions]
    unique_cleaned = list(dict.fromkeys(c for c in cleaned if c))

    if len(unique_cleaned) < 5:
        return transactions

    try:
        # ── Pass 1: TF-IDF char-ngram cosine ─────────────────────────────────
        dist1 = _tfidf_distance_matrix(unique_cleaned)
        canonical_map = _cluster_and_canonicalize(unique_cleaned, dist1, eps=0.40)

        # ── Pass 2: sentence-transformer semantic (optional) ──────────────────
        # Only attempt to merge names that weren't already canonicalized
        remaining = [n for n in unique_cleaned if n not in canonical_map]
        if len(remaining) >= 5:
            dist2 = _embedding_distance_matrix(remaining)
            if dist2 is not None:
                extra = _cluster_and_canonicalize(remaining, dist2, eps=0.30)
                canonical_map.update(extra)

        # ── Apply to transactions ─────────────────────────────────────────────
        for t in transactions:
            c = _clean(t.merchant or "")
            if c in canonical_map:
                t.merchant = canonical_map[c]

    except ImportError:
        pass  # scikit-learn unavailable — no-op

    return transactions
