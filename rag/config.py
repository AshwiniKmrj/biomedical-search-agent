"""Settings read from the .env file in the project folder."""

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


@dataclass(frozen=True)
class Settings:
    model_path: str
    topics_path: str
    model_code_revision: str
    embed_max_tokens: int  # token window of the embedding model; longer texts are cut
    topic_strong: float
    topic_soft: float


def load_settings() -> Settings:
    """Read the settings, failing with a clear message if a required one is missing."""
    load_dotenv(PROJECT_DIR / ".env")
    missing = [name for name in ("MODEL_PATH", "TOPICS_PATH", "EMBED_MAX_TOKENS")
               if not os.environ.get(name, "").strip()]
    if missing:
        raise RuntimeError(f"set {', '.join(missing)} in {PROJECT_DIR / '.env'} (see .env.example)")
    return Settings(
        model_path=os.environ["MODEL_PATH"].strip(),
        topics_path=os.environ["TOPICS_PATH"].strip(),
        model_code_revision=os.environ.get("MODEL_CODE_REVISION", "").strip(),
        embed_max_tokens=int(os.environ["EMBED_MAX_TOKENS"]),
        topic_strong=float(os.environ.get("TOPIC_STRONG", "0.5")),
        topic_soft=float(os.environ.get("TOPIC_SOFT", "0.24")),
    )


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    model: str
    api_key: str
    timeout: float  # seconds per request
    log_path: str  # empty: no log; else every request and reply is appended to this file as one JSON line
    reasoning_effort: str = ""  # empty: not sent; else sent as reasoning_effort (for models that reason first)


def llm_settings() -> LLMSettings:
    """The chat model for the agent.

    Read from LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, LLM_TIMEOUT, LLM_LOG and LLM_REASONING_EFFORT.
    """
    load_dotenv(PROJECT_DIR / ".env")
    missing = [n for n in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY") if not os.environ.get(n, "").strip()]
    if missing:
        raise RuntimeError(f"set {', '.join(missing)} in {PROJECT_DIR / '.env'} (see .env.example)")
    return LLMSettings(
        base_url=os.environ["LLM_BASE_URL"].strip(),
        model=os.environ["LLM_MODEL"].strip(),
        api_key=os.environ["LLM_API_KEY"].strip(),
        timeout=float(os.environ.get("LLM_TIMEOUT", "60")),
        log_path=os.environ.get("LLM_LOG", "").strip(),
        reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", "").strip(),
    )


def verify_settings() -> LLMSettings:
    """The model for the langgraph agent's verify-and-describe step, at the same API with the same key.

    Read from VERIFY_MODEL and VERIFY_REASONING_EFFORT. An empty VERIFY_MODEL means the agent's model and reasoning
    effort.
    """
    settings = llm_settings()
    model = os.environ.get("VERIFY_MODEL", "").strip()
    if not model:
        return settings
    return replace(settings, model=model, reasoning_effort=os.environ.get("VERIFY_REASONING_EFFORT", "").strip())


AGENTS = ("manual", "langgraph")


def agent_choice() -> str:
    """Which agent runs requests (AGENT): "manual", the hand-written loop (the default), or "langgraph"."""
    load_dotenv(PROJECT_DIR / ".env")
    choice = os.environ.get("AGENT", "").strip().lower() or "manual"
    if choice not in AGENTS:
        raise RuntimeError(f"AGENT must be one of {', '.join(AGENTS)}, not {choice!r} (in {PROJECT_DIR / '.env'})")
    return choice
