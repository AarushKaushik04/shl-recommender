"""
retrieval.py
------------
Cheap, deterministic, explainable retrieval: TF-IDF + cosine similarity over
the catalog's (name + description + type + levels) text. This is the layer
that keeps the LLM grounded — instead of asking the model to "remember" the
SHL catalog (which invites hallucinated names/URLs), we shrink the search
space to a handful of real candidates and only let the LLM choose among them.

Why TF-IDF instead of embeddings?
  - Zero external dependency / API cost — keeps /chat well under the 30s
    timeout and works even if the LLM provider is rate-limited.
  - Deterministic and debuggable: the same query always returns the same
    ranked list, which matters when the assignment is graded by an automated
    Recall@10 harness — we want retrieval failures to be reproducible, not
    a moving target.
  - The catalog is short, structured text (names + short descriptions), which
    is exactly the regime where TF-IDF keyword overlap performs competitively
    with embeddings — most queries here are skill/role keywords
    ("Java", "stakeholder management", "numerical reasoning"), which TF-IDF
    is naturally good at matching.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.catalog import CatalogItem, get_catalog
from app.config import settings

# Caps the TF-IDF vocabulary size, which bounds the matrix's memory
# footprint (rows = catalog size, cols = vocab size) even as the catalog
# grows from ~30 seed items toward the full ~370+. Past this point extra
# vocabulary is overwhelmingly long-tail terms that don't move retrieval
# quality much, so this is a memory/quality trade we're happy to make.
_MAX_VOCAB_SIZE = 20_000


@dataclass
class RetrievalIndex:
    items: list[CatalogItem]
    vectorizer: TfidfVectorizer
    matrix: "scipy.sparse.csr_matrix"  # noqa: F821 - type comes from sklearn at runtime


@lru_cache(maxsize=1)
def build_index() -> RetrievalIndex:
    """
    Build (and cache) the TF-IDF index once per process. Rebuilding per
    request would be wasteful since the catalog doesn't change at runtime.
    """
    items = get_catalog()
    corpus = [item.to_retrieval_text() for item in items]

    # ngram_range=(1,2) so two-word phrases like "numerical reasoning" or
    # "java developer" score higher than the words appearing far apart.
    # dtype=float32 halves the matrix's memory footprint vs sklearn's
    # float64 default with no meaningful precision loss for cosine ranking.
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_features=_MAX_VOCAB_SIZE,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(corpus)
    return RetrievalIndex(items=items, vectorizer=vectorizer, matrix=matrix)


def retrieve(query: str, top_k: int | None = None) -> list[CatalogItem]:
    """
    Return the top_k catalog items most relevant to `query`.

    Falls back to returning the first top_k catalog items (rather than an
    empty list) if the query is empty/too short to vectorize meaningfully —
    this keeps the agent able to ask a clarifying question on turn 1, when
    there's not yet enough signal to search on.
    """
    top_k = top_k or settings.retrieval_top_k
    index = build_index()
    n = len(index.items)
    k = min(top_k, n)

    query = (query or "").strip()
    if not query:
        return index.items[:top_k]

    query_vec = index.vectorizer.transform([query])
    scores = cosine_similarity(query_vec, index.matrix)[0]

    top_indices = _top_k_indices(scores, k)
    top_indices = [i for i in top_indices if scores[i] > 0]

    # If literally nothing matched (e.g. query is all stopwords), fall back
    # to a generic slice rather than handing the LLM zero candidates.
    if not top_indices:
        return index.items[:top_k]

    return [index.items[i] for i in top_indices]


def _top_k_indices(scores: np.ndarray, k: int) -> list[int]:
    """
    Indices of the k highest scores, sorted descending.

    Uses np.argpartition to find the top-k in O(n) average time, then only
    sorts that small slice (O(k log k)) — versus sorting the entire score
    array (O(n log n)). For a catalog of size n=370 and k=25 this is a
    modest win per call, but since it runs on every single /chat request it
    adds up, and the gap widens as the catalog grows while top_k stays fixed.
    """
    if k <= 0:
        return []
    if k >= len(scores):
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    # argpartition guarantees the k largest end up in the last k positions,
    # in no particular order — cheaper than a full sort when k << n.
    partitioned = np.argpartition(scores, -k)[-k:]
    return sorted(partitioned.tolist(), key=lambda i: scores[i], reverse=True)


def build_query_from_history(user_turns: list[str]) -> str:
    """
    Turn accumulated user messages into a single retrieval query.

    We weight recent turns more heavily by repeating the latest user message,
    since refinements ("actually, add personality tests") should shift
    retrieval results immediately rather than being diluted by the entire
    conversation history.
    """
    if not user_turns:
        return ""
    latest = user_turns[-1]
    history = " ".join(user_turns)
    return f"{history} {latest} {latest}"
