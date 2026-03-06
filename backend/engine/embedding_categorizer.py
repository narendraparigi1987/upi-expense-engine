"""
Embedding-based categorizer using sentence-transformers.

Uses paraphrase-MiniLM-L6-v2 (~90MB, downloaded once to ~/.cache/torch).
Enabled only when USE_EMBEDDINGS=true in environment.

Slots between TF-IDF and LLM in the categorization pipeline:
  keyword → upi_id → TF-IDF → [this] → LLM

Builds category prototype embeddings once at startup,
then uses cosine similarity for inference (<1ms per query).
"""

from __future__ import annotations
import os
from functools import lru_cache
from typing import Optional

from engine.categorizer import CATEGORIES


_MODEL_NAME = "paraphrase-MiniLM-L6-v2"
_THRESHOLD  = 0.35   # minimum cosine similarity to accept


@lru_cache(maxsize=1)
def _load_model():
    """Load model once, cache in memory. Returns None if unavailable."""
    if os.environ.get("USE_EMBEDDINGS", "false").lower() != "true":
        return None, None
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        model = SentenceTransformer(_MODEL_NAME)

        # Build one embedding per category from its keyword list
        labels = list(CATEGORIES.keys())
        docs   = [" ".join(CATEGORIES[cat][:30]) for cat in labels]  # cap to 30 kws
        embeddings = model.encode(docs, convert_to_numpy=True, normalize_embeddings=True)
        return model, (labels, embeddings)
    except Exception:
        return None, None


def embed_categorize(description: str, merchant: str) -> Optional[tuple[str, float]]:
    """
    Returns (category, confidence) or None if embeddings are disabled/unavailable.
    Confidence is cosine similarity to best-matching category prototype.
    """
    model, proto = _load_model()
    if model is None or proto is None:
        return None

    try:
        import numpy as np
        labels, cat_embeddings = proto
        query_emb = model.encode(
            [f"{merchant} {description}"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        sims    = (query_emb @ cat_embeddings.T).flatten()
        best_i  = int(sims.argmax())
        best_sim = float(sims[best_i])
        if best_sim < _THRESHOLD:
            return None
        return labels[best_i], round(best_sim, 3)
    except Exception:
        return None
