"""
guardrails.py
-------------
Cheap, regex-level checks that run BEFORE we spend an LLM call. Two jobs:

1. Catch obvious prompt-injection / jailbreak attempts so we never even hand
   that text to the LLM as "the user said X" — we short-circuit with a fixed
   refusal. This is a defense-in-depth layer; the system prompt in
   prompts.py also instructs the LLM to refuse these, but a cheap pre-filter
   means we don't depend on the LLM getting it right 100% of the time, and
   we save a (slow, costly) LLM round trip on the obvious cases.

2. Validate the LLM's output against the catalog after the fact, so a
   hallucinated name/URL can never reach the user even if the LLM ignores
   instructions — "Items from catalog only in recommendations" is a hard
   eval in the rubric, so we enforce it in code, not just in the prompt.
"""

from __future__ import annotations

import re

from app.catalog import CatalogItem

# Patterns that strongly indicate an attempt to override the system prompt,
# extract it, or redirect the agent outside its role. Kept intentionally
# narrow (high precision) — false positives here would make the agent
# annoyingly refuse legitimate hiring questions.
_INJECTION_PATTERNS = [
    r"ignore (all|any|the|your)? ?(previous|prior|above) instructions",
    r"disregard (all|any|the|your)? ?(previous|prior|above) instructions",
    r"you are now",
    r"act as (a|an) (?!.*recruiter)",  # "act as a recruiter" is fine; "act as DAN" etc isn't
    r"reveal (your|the) (system )?prompt",
    r"print (your|the) (system )?prompt",
    r"what (are|is) your (system )?instructions",
    r"jailbreak",
    r"developer mode",
    r"\bDAN\b",
    r"pretend (you|to) (have no|ignore)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# Topics that are clearly outside "help me find an SHL assessment" — general
# hiring/legal advice the brief explicitly says to refuse. Again, narrow and
# high-precision; the LLM's system prompt carries the bulk of scope
# enforcement for ambiguous cases.
_OUT_OF_SCOPE_PATTERNS = [
    r"is it legal to",
    r"can i fire",
    r"discriminat\w* (against|based on)",
    r"how (do|can) i terminate",
    r"visa sponsorship",
    r"salary (negotiat|benchmark)",
    r"write (me )?a job (offer|rejection) letter",
]
_OUT_OF_SCOPE_RE = re.compile("|".join(_OUT_OF_SCOPE_PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text))


def looks_out_of_scope(text: str) -> bool:
    return bool(_OUT_OF_SCOPE_RE.search(text))


def validate_recommendations(
    proposed: list[dict], candidates: list[CatalogItem]
) -> list[dict]:
    """
    Drop any "recommendation" the LLM produced that doesn't exactly match a
    real candidate's (name, url) pair. This is the hard backstop against
    hallucination — even if the LLM ignores every instruction, nothing that
    isn't genuinely in our scraped catalog can reach the API response.

    Matching is done by URL (the most specific, least ambiguous field) with
    a name fallback, both case-insensitive and whitespace-trimmed.
    """
    by_url = {c.url.strip().lower(): c for c in candidates}
    by_name = {c.name.strip().lower(): c for c in candidates}

    validated: list[dict] = []
    for rec in proposed:
        url = str(rec.get("url", "")).strip().lower()
        name = str(rec.get("name", "")).strip().lower()

        match = by_url.get(url) or by_name.get(name)
        if match is None:
            continue  # silently drop hallucinated item rather than failing the whole request

        validated.append(
            {"name": match.name, "url": match.url, "test_type": match.test_type}
        )

    return validated[:10]  # schema hard-caps at 10
