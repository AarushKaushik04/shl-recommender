"""
config.py
---------
Single place where every environment-driven setting lives. Everything else in
the app imports `settings` from here instead of calling os.environ directly,
so the whole service has exactly one source of truth for configuration and
it's trivial to see what needs to be set before deploying.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- LLM provider -----------------------------------------------------
    # We deliberately speak the OpenAI-compatible /chat/completions wire
    # format because Groq, OpenRouter, Together and OpenAI all implement it.
    # That means swapping providers is a config change, not a code change.
    llm_api_key: str = "replace-me"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_timeout_seconds: float = 20.0

    # --- Catalog ------------------------------------------------------------
    catalog_path: str = "data/catalog.json"

    # --- Retrieval ------------------------------------------------------------
    retrieval_top_k: int = 25

    # --- Conversation limits ---------------------------------------------------
    # The evaluator caps a conversation at 8 turns (user + assistant combined).
    # We use this to decide when to stop clarifying and force a recommendation,
    # so the agent never "runs out the clock" without giving the user anything.
    max_turns: int = 8

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


# Imported as a singleton everywhere: `from app.config import settings`
settings = Settings()
