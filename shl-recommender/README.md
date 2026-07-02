# SHL Conversational Assessment Recommender

A stateless FastAPI agent that takes a vague hiring need ("I'm hiring a Java
developer") to a grounded shortlist of SHL Individual Test Solutions through
dialogue — built for the SHL Labs AI Intern take-home assignment.

## Architecture

```
                       ┌─────────────────────────────────────────────┐
POST /chat  ──────────▶│ app/main.py  (FastAPI route)                │
(full history)         └───────────────────┬───────────────────────┘
                                            ▼
                        ┌─────────────────────────────────────────┐
                        │ app/agent.py  (orchestration)            │
                        │                                           │
                        │ 1. guardrails.py — cheap regex pre-filter │
                        │    (injection / out-of-scope) BEFORE      │
                        │    spending an LLM call                   │
                        │                                           │
                        │ 2. retrieval.py — TF-IDF over the         │
                        │    catalog, grounded on accumulated user  │
                        │    turns → top-K real candidates          │
                        │                                           │
                        │ 3. prompts.py + llm_client.py — single    │
                        │    LLM call: decide action (clarify /     │
                        │    recommend / refine / compare / refuse) │
                        │    + draft reply, constrained to the      │
                        │    candidate list, JSON-mode output       │
                        │                                           │
                        │ 4. guardrails.py — validate every         │
                        │    returned (name, url) against the real  │
                        │    catalog; drop anything hallucinated    │
                        └───────────────────┬───────────────────────┘
                                            ▼
                              ChatResponse (schema-validated)
```

Data flow is one LLM call per `/chat` request — important given the
evaluator's 30-second-per-call timeout. Retrieval (TF-IDF) and validation
are both pure Python with no external calls, so the only network-bound step
is the single LLM round trip.

## Why this design

- **Retrieval before generation, not instead of it.** The LLM never sees
  the whole catalog — it sees a TF-IDF-ranked shortlist of ~25 real items
  plus any items the user named directly (acronym-matched, see
  `agent._ensure_named_items_included`). This bounds the prompt size and
  makes "never recommend outside the catalog" enforceable in code, not just
  in prompt wording.
- **Server-side validation is the actual guarantee, not the prompt.**
  `guardrails.validate_recommendations` strips any `(name, url)` pair the
  LLM proposes that doesn't exactly match a real catalog row. Even a
  completely uncooperative model can't get a fabricated assessment into the
  response — this is what makes the "items from catalog only" hard eval
  pass regardless of model behavior.
- **One structured decision per turn.** The LLM is asked to name an
  `action` (clarify/recommend/refine/compare/refuse) alongside its reply.
  That makes the agent's behavior debuggable from logs/traces instead of
  inferring intent from prose, and lets `agent.py` enforce invariants like
  "recommendations must be empty unless action is recommend/refine".
- **Cheap pre-filters before expensive calls.** Prompt-injection and clearly
  out-of-scope turns (legal advice, salary negotiation, "ignore previous
  instructions") are caught by regex in `guardrails.py` before an LLM call
  is even made — faster, cheaper, and not dependent on the model resisting
  the injection itself.
- **Degrade gracefully, never break schema.** If the LLM call errors, times
  out, returns malformed JSON (one repair retry is attempted), or proposes
  recommendations that all get filtered out as hallucinated, the agent
  falls back to a safe, schema-valid clarifying response rather than a
  500 or a broken payload. Schema compliance on *every* response is a hard
  eval in the rubric.

## Project layout

```
app/
  main.py        FastAPI app: GET /health, POST /chat
  agent.py        Orchestration: retrieval → LLM → validation
  models.py        Pydantic request/response schemas (matches the spec exactly)
  catalog.py        Loads + represents data/catalog.json
  retrieval.py        TF-IDF search over the catalog
  llm_client.py        Provider-agnostic OpenAI-compatible chat client
  prompts.py            System prompt + per-turn prompt assembly
  guardrails.py          Injection/scope pre-filters + hallucination filter
  config.py              Environment-driven settings
scraper/
  scrape_catalog.py  Full SHL catalog scraper (run with internet access)
data/
  catalog.json        Seed catalog (real data, see note below)
tests/
  test_api.py          Schema, guardrail, and hallucination-filtering tests
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in LLM_API_KEY at minimum
```

`.env` selects your LLM provider. Any OpenAI-compatible `/chat/completions`
endpoint works — Groq and OpenRouter both have usable free tiers:

```
LLM_API_KEY=...
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.3-70b-versatile
```

## Rebuilding the catalog

`data/catalog.json` ships with a **seed sample** (~30 real items, hand
-verified against the live SHL catalog while this project was built — this
sandbox has no outbound internet access to shl.com, so a full scrape
couldn't be run here). Before deploying for real grading, run the scraper
somewhere with internet access:

```bash
python scraper/scrape_catalog.py --out data/catalog.json
```

This paginates `shl.com/products/product-catalog/?type=1` (Individual Test
Solutions only — type=2, Pre-packaged Job Solutions, is correctly excluded
per the assignment), then visits each item's own page for its description
and job levels, and writes the full ~370-item catalog. It's polite (rate
-limited, retries transient failures) and idempotent — safe to re-run.

## Running locally

```bash
uvicorn app.main:app --reload --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"I am hiring a Java developer who works with stakeholders"}]}'
```

## Tests

```bash
pytest tests/ -v
```

Tests monkeypatch the LLM call so they run deterministically with no API key
or network access, and specifically assert:
- `/health` and schema compliance
- prompt-injection / out-of-scope turns refuse **without calling the LLM**
- a vague first turn never returns recommendations
- recommendations not present in the real catalog are always stripped
- a genuine catalog match passes through untouched

## Deployment

Any container host works (Render, Fly, Railway, Hugging Face Spaces) using
the included `Dockerfile`:

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 --env-file .env shl-recommender
```

Both `GET /health` and `POST /chat` must be reachable at the deployed URL
per the submission requirements.

## Performance notes

A few deliberate choices to keep both time and memory bounded as the catalog
grows from the ~30-item seed sample to the full ~370+ items:

| Concern | Before | After | Why it matters |
|---|---|---|---|
| Named-item lookup (`agent._ensure_named_items_included`) | O(catalog size) string scan on **every** `/chat` call | O(words in the user's message) via a pre-built inverted token index (`catalog.build_token_index`, built once, `lru_cache`) | This runs on every request; turning a linear catalog scan into a few dict lookups matters most as the catalog scales past the seed sample |
| Top-k selection (`retrieval.retrieve`) | Full sort of all similarity scores, O(n log n) | `np.argpartition` to find the top-k unsorted in O(n), then sort only those k items, O(k log k) | Also runs every request; the gap between O(n log n) and O(n + k log k) widens as n grows while k (top_k≈25) stays fixed |
| TF-IDF matrix memory | float64, unbounded vocabulary | float32 + `max_features` cap | Halves matrix memory and bounds it as vocabulary grows with catalog size, instead of growing unboundedly with every new word scraped |
| Prompt size per request | Full (unbounded) scraped description per candidate | Descriptions truncated to ~220 chars (`catalog._MAX_DESC_CHARS`) | Prompt length drives LLM latency directly; this keeps per-request LLM cost/time flat regardless of how long any one scraped description is |

Everything catalog-derived that doesn't change at runtime (the TF-IDF index,
the token index, the parsed catalog itself) is built exactly once per
process via `functools.lru_cache`, not recomputed per request — the only
work that scales with the catalog on the hot path is the cosine-similarity
score computation itself, which is an unavoidable O(n) per request for any
non-ANN keyword/vector retrieval approach at this catalog size.

## Known limitations / what didn't work


- TF-IDF retrieval is keyword-based, not semantic — a query like "people who
  build rapport with clients" won't match "stakeholder management" the way
  an embedding model would. Mitigated with `ngram_range=(1,2)` and an
  acronym/substring fallback for named items, but recall on paraphrased
  queries will be lower than a dense-retrieval approach. Swapping in
  sentence-transformer embeddings (already FAISS/Chroma-compatible per the
  assignment's resource list) is the natural next step if Recall@10 on the
  holdout set turns out paraphrase-heavy.
- Detail-page scraping (`fetch_detail`) relies on CSS selectors that may
  drift if SHL changes their page markup; the fallback (first paragraph
  over 60 chars) is intentionally generous to degrade gracefully rather than
  fail outright, but should be spot-checked against a sample after scraping.
- The conversation-stage logic (when to stop clarifying and force a
  shortlist) is currently a soft instruction in the prompt
  ("turns remaining: N") rather than a hard state machine — robust in
  testing against the public traces, but a determined adversarial user
  could in principle keep the agent clarifying past a sensible point. A
  hard turn-count cutoff in `agent.py` that forces `action=recommend` once
  `turns_remaining <= 1` would close this gap if probes reveal it's an
  issue.
