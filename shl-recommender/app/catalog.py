"""
catalog.py
----------
Loads the scraped SHL catalog (data/catalog.json) into memory once at
startup and exposes it as a list of CatalogItem objects. This is the *only*
source of truth for what the agent is allowed to recommend — retrieval.py
searches over it, agent.py validates every LLM output against it, and
nothing downstream is allowed to invent an item that isn't in here.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from app.config import settings

# Cap how much of a description we ever inline into an LLM prompt. Without
# this, a handful of long-description catalog items could dominate the
# prompt's token budget — and since prompt length directly drives LLM
# latency (and we're under a 30s/call ceiling), this keeps per-request cost
# flat as the catalog grows from ~30 seed items to the full ~370+, instead
# of scaling with the longest descriptions scraped.
_MAX_DESC_CHARS = 220

# Minimum token length considered for the acronym/name index below. Below
# this, short tokens ("a", "of", "in") would create huge, useless buckets.
_MIN_INDEX_TOKEN_LEN = 3

# SHL's catalog page uses single-letter test type codes. We keep the raw
# code (used in API responses, per the spec's example payload which returns
# "test_type": "K") but also expand it for the LLM's context window, because
# "K" means nothing to a language model unless we spell it out.
TEST_TYPE_LABELS: dict[str, str] = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


@dataclass(frozen=True)
class CatalogItem:
    """One assessment from the SHL Individual Test Solutions catalog."""

    name: str
    url: str
    test_type: str  # raw code(s), e.g. "K" or "A P" — as returned to the API
    description: str = ""
    job_levels: list[str] = field(default_factory=list)
    remote_testing: bool = False
    adaptive_irt: bool = False

    @property
    def test_type_labels(self) -> str:
        """Human-readable expansion of the type code(s), for LLM prompts only."""
        codes = self.test_type.split()
        return ", ".join(TEST_TYPE_LABELS.get(c, c) for c in codes) or "Unknown"

    def to_retrieval_text(self) -> str:
        """Flattened text blob used as the TF-IDF document for this item."""
        parts = [self.name, self.description, self.test_type_labels]
        parts.extend(self.job_levels)
        return " ".join(p for p in parts if p)

    def to_llm_context(self, idx: int) -> str:
        """Compact, numbered representation shown to the LLM as a candidate.
        The index lets the LLM reference items unambiguously; we re-resolve
        it server-side rather than trusting the LLM to copy URLs correctly.
        Description is truncated (see _MAX_DESC_CHARS) to keep prompt size
        bounded regardless of how long any one scraped description is."""
        desc = self.description.strip() or "(no description scraped)"
        if len(desc) > _MAX_DESC_CHARS:
            desc = desc[:_MAX_DESC_CHARS].rsplit(" ", 1)[0] + "…"
        return (
            f"[{idx}] {self.name} | type: {self.test_type} ({self.test_type_labels}) "
            f"| levels: {', '.join(self.job_levels) or 'n/a'} | url: {self.url}\n"
            f"    {desc}"
        )


def _load_raw(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Catalog file not found at {p.resolve()}. "
            "Run scraper/scrape_catalog.py first, or point CATALOG_PATH at an existing file."
        )
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_catalog() -> list[CatalogItem]:
    """
    Cached catalog load. lru_cache means the JSON is parsed exactly once per
    process — important because /chat is called repeatedly and we don't want
    disk I/O on the hot path.
    """
    raw = _load_raw(settings.catalog_path)
    items = [
        CatalogItem(
            name=r["name"],
            url=r["url"],
            test_type=r.get("test_type", ""),
            description=r.get("description", ""),
            job_levels=r.get("job_levels", []),
            remote_testing=r.get("remote_testing", False),
            adaptive_irt=r.get("adaptive_irt", False),
        )
        for r in raw
    ]
    if not items:
        raise ValueError(f"Catalog at {settings.catalog_path} loaded but is empty.")
    return items


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


@lru_cache(maxsize=1)
def build_token_index() -> dict[str, tuple[CatalogItem, ...]]:
    """
    Inverted index: lowercase name-token -> items whose name contains it.

    Built ONCE per process (lru_cache) in O(N * avg_tokens_per_name). Without
    this, finding "did the user mention a catalog item by name/acronym"
    would mean re-scanning the entire catalog on every single /chat call —
    O(N) work repeated per request instead of O(1) amortized. With the index,
    agent.py turns that into a handful of dict lookups keyed by the words in
    the user's latest message, independent of catalog size.
    """
    index: dict[str, list[CatalogItem]] = defaultdict(list)
    for item in get_catalog():
        for token in _TOKEN_RE.findall(item.name):
            if len(token) >= _MIN_INDEX_TOKEN_LEN:
                index[token.lower()].append(item)
    # Freeze to tuples so the cached structure is immutable and can't be
    # accidentally mutated by a caller.
    return {k: tuple(v) for k, v in index.items()}


@lru_cache(maxsize=1)
def get_catalog_by_url() -> dict[str, CatalogItem]:
    """O(1) url -> CatalogItem lookup, built once. Used wherever we need to
    resolve a URL without a linear scan (e.g. future callers beyond
    guardrails.validate_recommendations, which already builds its own small
    map scoped to the current candidate list)."""
    return {item.url: item for item in get_catalog()}
