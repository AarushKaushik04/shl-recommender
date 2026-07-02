"""
models.py
---------
Pydantic schemas for the public API. These mirror the assignment's spec
*exactly* (field names, types, nesting) because the brief says the schema is
non-negotiable: "Deviating breaks our automated evaluator, and your
submission will not score." Nothing here should be renamed without also
re-checking the spec.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    """One turn in the conversation history sent by the client."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """
    POST /chat body. The API is stateless: every call carries the FULL
    conversation so far. We never persist anything server-side between calls.
    """

    messages: list[Message] = Field(default_factory=list)

    @field_validator("messages")
    @classmethod
    def must_have_at_least_one_message(cls, v: list[Message]) -> list[Message]:
        if not v:
            raise ValueError("messages must contain at least one entry")
        return v


class Recommendation(BaseModel):
    """A single catalog item being recommended. Every field must trace back
    to something we actually scraped — never invented by the LLM."""

    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    """
    POST /chat response.
    - recommendations is [] while the agent is still gathering context or refusing.
    - recommendations has 1-10 items once the agent commits to a shortlist.
    - end_of_conversation is true only when the agent considers the task complete
      (i.e. it just delivered a shortlist or a terminal refusal).
    """

    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list, max_length=10)
    end_of_conversation: bool = False
