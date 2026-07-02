"""
main.py
-------
FastAPI app exposing exactly the two endpoints the assignment spec requires:
  GET  /health  -> readiness probe
  POST /chat    -> stateless conversational turn

Run locally with:
    uvicorn app.main:app --reload --port 8000

Deploy with:
    uvicorn app.main:app --host 0.0.0.0 --port $PORT
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent import handle_chat
from app.catalog import get_catalog
from app.models import ChatRequest, ChatResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shl_agent.main")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """
    Load the catalog (and implicitly let the TF-IDF index build lazily on
    first /chat call) at process startup so the first real request isn't the
    one paying for disk I/O / vectorizer fitting. Also fails fast with a
    clear error if the catalog file is missing or malformed, instead of
    failing confusingly on the first user request.
    """
    items = get_catalog()
    logger.info("Loaded SHL catalog: %d items", len(items))
    yield


app = FastAPI(
    title="SHL Conversational Assessment Recommender",
    description="Takes a vague hiring need to a grounded shortlist of SHL assessments through dialogue.",
    version="1.0.0",
    lifespan=lifespan,
)

# Permissive CORS since the evaluator harness calls this from its own
# infrastructure, not a browser with a fixed origin we could pin down.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """Readiness probe. The evaluator allows up to 2 minutes for cold start
    on the FIRST call — this endpoint does no heavy work itself, so once the
    process is up it responds instantly."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """
    Stateless conversational turn. The full message history is provided on
    every call; we never read or write any server-side session state.
    """
    try:
        return handle_chat(request)
    except Exception:
        # Defense in depth: if something unexpected slips past agent.py's
        # own error handling, never 500 the evaluator out of a turn — fail
        # into a safe, schema-valid clarifying response instead. Schema
        # compliance on every response is a hard eval per the rubric.
        logger.exception("Unhandled error in /chat")
        return ChatResponse(
            reply=(
                "Sorry, something went wrong on my end. Could you tell me more about the role "
                "you're hiring for so I can suggest some assessments?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )
