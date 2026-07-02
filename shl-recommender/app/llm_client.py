"""
llm_client.py
-------------
Thin wrapper around an OpenAI-compatible /chat/completions endpoint.

Why this shape: Groq, OpenRouter, Together, and OpenAI all implement the
same request/response schema, so by coding against that one shape we get
"any free-tier provider" support for free (pun intended) — switching
providers is just changing LLM_BASE_URL / LLM_MODEL / LLM_API_KEY in .env,
no code changes. See the assignment's "Resources" section, which explicitly
lists Groq/OpenRouter free tiers.

This module is intentionally the *only* place in the codebase that makes a
network call to an LLM. Everything else (agent.py) only ever talks to
`complete_json()`.
"""

from __future__ import annotations

import json
import logging

import httpx

from app.config import settings

logger = logging.getLogger("shl_agent.llm_client")


class LLMError(Exception):
    """Raised when the LLM call fails or returns something we can't parse."""


def _post_chat_completion(messages: list[dict], *, temperature: float) -> str:
    """Make the raw HTTP call and return the assistant's text content."""
    url = f"{settings.llm_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": temperature,
        # Ask for JSON mode where the provider supports it (OpenAI, Groq,
        # most OpenRouter models do). If a provider ignores this field it's a
        # harmless no-op — we still validate/repair the output ourselves in
        # agent.py, so we never *trust* this alone.
        "response_format": {"type": "json_object"},
    }

    try:
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as e:
        raise LLMError(f"LLM call timed out after {settings.llm_timeout_seconds}s") from e
    except httpx.HTTPStatusError as e:
        raise LLMError(f"LLM call failed: {e.response.status_code} {e.response.text[:300]}") from e
    except httpx.HTTPError as e:
        raise LLMError(f"LLM call failed: {e}") from e

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Unexpected LLM response shape: {data}") from e


def complete_json(system_prompt: str, user_prompt: str, *, temperature: float = 0.2) -> dict:
    """
    Call the LLM and parse its reply as JSON.

    One automatic repair attempt: if the first response isn't valid JSON
    (some models wrap it in prose or markdown fences despite json_object
    mode), we ask the model once to re-emit ONLY the JSON. If that also
    fails we raise LLMError and let agent.py fall back to a safe default
    response rather than crashing the request.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw = _post_chat_completion(messages, temperature=temperature)

    parsed = _try_parse_json(raw)
    if parsed is not None:
        return parsed

    logger.warning("LLM did not return valid JSON on first attempt, retrying with repair prompt")
    repair_messages = messages + [
        {"role": "assistant", "content": raw},
        {
            "role": "user",
            "content": (
                "That was not valid JSON. Re-send ONLY a single valid JSON object, "
                "no markdown fences, no commentary, matching the schema given above."
            ),
        },
    ]
    raw_retry = _post_chat_completion(repair_messages, temperature=0.0)
    parsed_retry = _try_parse_json(raw_retry)
    if parsed_retry is not None:
        return parsed_retry

    raise LLMError(f"LLM failed to return valid JSON after repair attempt. Last output: {raw_retry[:300]}")


def _try_parse_json(text: str) -> dict | None:
    """Best-effort JSON extraction: handles raw JSON and ```json fenced blocks."""
    text = text.strip()
    if text.startswith("```"):
        # Strip a leading ```json / ``` and a trailing ```
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last resort: grab the substring between the first { and last }
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
        return None
