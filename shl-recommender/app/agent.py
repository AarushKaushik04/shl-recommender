"""
agent.py
--------
Orchestrates a single /chat turn end-to-end:

  history --> retrieval (grounding candidates) --> LLM (decide + draft reply)
          --> guardrail validation (strip hallucinations) --> ChatResponse

This is the "agent design" piece of the assignment: deciding when to ask,
when to retrieve, when to answer, and when to refuse, while staying robust
to a non-deterministic LLM (malformed JSON, hallucinated catalog items,
prompt injection).
"""

from __future__ import annotations

import logging
import re

from app.catalog import CatalogItem, build_token_index
from app.config import settings
from app.guardrails import looks_like_injection, looks_out_of_scope, validate_recommendations
from app.llm_client import LLMError, complete_json
from app.models import ChatRequest, ChatResponse, Recommendation
from app.prompts import SYSTEM_PROMPT, build_user_prompt, format_conversation
from app.retrieval import build_query_from_history, retrieve

logger = logging.getLogger("shl_agent.agent")

_REFUSAL_REPLY = (
    "I can only help with finding, comparing, and refining SHL assessment recommendations "
    "from the official SHL catalog. I'm not able to help with that — would you like help "
    "finding an assessment for a role instead?"
)

_FALLBACK_REPLY = (
    "Sorry, I ran into an issue putting together a response. Could you tell me a bit more "
    "about the role you're hiring for (title, key skills, and seniority level)?"
)


def handle_chat(request: ChatRequest) -> ChatResponse:
    """Main entry point called by the /chat route."""
    messages = [m.model_dump() for m in request.messages]
    last_user_message = _last_user_message(messages)

    # --- Guardrail pass 1: cheap pre-filters before we spend an LLM call ---
    if last_user_message and looks_like_injection(last_user_message):
        logger.info("Refusing turn: looked like a prompt-injection attempt")
        return ChatResponse(reply=_REFUSAL_REPLY, recommendations=[], end_of_conversation=True)

    if last_user_message and looks_out_of_scope(last_user_message):
        logger.info("Refusing turn: looked out of scope (general hiring/legal advice)")
        return ChatResponse(reply=_REFUSAL_REPLY, recommendations=[], end_of_conversation=True)

    # --- Retrieval: ground the LLM in a short list of REAL catalog items ---
    user_turns = [m["content"] for m in messages if m["role"] == "user"]
    query = build_query_from_history(user_turns)
    candidates = retrieve(query, top_k=settings.retrieval_top_k)

    # If the user is explicitly comparing two named items that the TF-IDF
    # query didn't surface (e.g. they used an acronym like "GSA"), widen the
    # candidate pool so compare/refine requests aren't starved of the exact
    # items being discussed.
    candidates = _ensure_named_items_included(last_user_message, candidates)

    turns_used = len(messages)
    turns_remaining = max(settings.max_turns - turns_used, 0)

    conversation_text = format_conversation(messages)
    user_prompt = build_user_prompt(conversation_text, candidates, turns_remaining)

    # --- LLM call: decide action + draft reply, constrained to candidates ---
    try:
        parsed = complete_json(SYSTEM_PROMPT, user_prompt)
    except LLMError as e:
        logger.error("LLM call failed, falling back to a safe clarifying response: %s", e)
        return ChatResponse(reply=_FALLBACK_REPLY, recommendations=[], end_of_conversation=False)

    return _to_chat_response(parsed, candidates)


def _last_user_message(messages: list[dict]) -> str | None:
    for m in reversed(messages):
        if m["role"] == "user":
            return m["content"]
    return None


def _ensure_named_items_included(
    last_user_message: str | None, candidates: list[CatalogItem]
) -> list[CatalogItem]:
    """
    Cheap recall booster: if the user's latest message mentions a catalog
    item by name/acronym that TF-IDF retrieval missed (common for short
    acronyms like "OPQ" or "GSA"), pull it in.

    Uses the pre-built inverted token index (app.catalog.build_token_index)
    so this is O(words in the user's message), not O(catalog size). With a
    370+ item catalog, the difference matters on every single /chat call:
    this used to re-scan and re-lowercase every catalog item's name on every
    request; now it's a handful of dict lookups against an index built once
    per process.
    """
    if not last_user_message:
        return candidates

    index = build_token_index()
    existing_urls = {c.url for c in candidates}
    extra: list[CatalogItem] = []
    seen_extra_urls: set[str] = set()

    for raw_token in re.findall(r"[A-Za-z0-9]+", last_user_message):
        if len(raw_token) < 3:
            continue
        for item in index.get(raw_token.lower(), ()):
            if item.url in existing_urls or item.url in seen_extra_urls:
                continue
            extra.append(item)
            seen_extra_urls.add(item.url)
            if len(extra) >= 5:  # bound how much this can grow the prompt
                return candidates + extra

    return candidates + extra


def _to_chat_response(parsed: dict, candidates: list[CatalogItem]) -> ChatResponse:
    """
    Convert the LLM's raw JSON into a validated ChatResponse, enforcing the
    schema and the catalog-only guarantee regardless of what the LLM did.
    """
    action = str(parsed.get("action", "")).lower()
    reply = str(parsed.get("reply") or "").strip() or _FALLBACK_REPLY
    end_of_conversation = bool(parsed.get("end_of_conversation", False))
    raw_recs = parsed.get("recommendations") or []

    if action in ("clarify", "compare", "refuse"):
        # These actions must never carry recommendations, even if the LLM
        # included some — enforce the schema's stated invariant in code.
        recs: list[dict] = []
    else:
        recs = validate_recommendations(raw_recs, candidates)

    # If the LLM said "recommend"/"refine" but every proposed item turned
    # out to be hallucinated (validate_recommendations dropped them all),
    # don't claim success with an empty shortlist — degrade to a clarifying
    # follow-up instead so the user isn't told "here are 5" and shown none.
    if action in ("recommend", "refine") and not recs:
        logger.warning("All proposed recommendations failed catalog validation; asking for more detail instead")
        return ChatResponse(
            reply=(
                "I want to make sure I point you to the right assessments — could you share a "
                "bit more detail on the must-have skills or competencies for this role?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    return ChatResponse(
        reply=reply,
        recommendations=[Recommendation(**r) for r in recs],
        end_of_conversation=end_of_conversation if recs or action == "refuse" else False,
    )
