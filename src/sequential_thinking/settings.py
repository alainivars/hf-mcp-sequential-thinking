"""Application settings, loaded from environment variables and the .env file.

The .env file at the repository root is loaded into the process environment
before any setting is read, so local runs work without passing ``--env-file``
to uvicorn. Real environment variables always take precedence over .env values.

Every field maps 1:1 to an upper-case environment variable of the same name
(e.g. ``llm_provider`` <- ``LLM_PROVIDER``); pydantic-settings resolves them
case-insensitively and parses booleans (``true``/``True``/``1``/``yes``).
"""

import logging
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env from the repository root (two levels up from this file) before any
# setting is read. Existing environment variables are never overridden.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class Settings(BaseSettings):
    """Runtime configuration for the MCP server and its agent team."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        arbitrary_types_allowed=True,
    )

    # --- Server ---
    port: int = 8090
    debug: bool = False
    log_folder: str = "logs"

    # --- Result files (low-size-context mode) ---
    # Directory (relative to the working directory, or absolute) that holds the
    # Markdown artifacts written when the caller passes ``low_size_context``.
    # The Docker compose files mount a host volume here; every write is
    # confined to this directory (see results.py).
    results_dir: str = "results"

    # --- Session isolation ---
    # Thought history is scoped per session key (explicit ``session_id`` tool
    # parameter, then the ``X-Session-Id`` request header, then a shared
    # default session). Each session keeps at most ``max_thoughts_per_session``
    # thoughts (oldest dropped); at most ``max_sessions`` sessions are retained
    # (least-recently-used evicted). History is in-memory only.
    max_thoughts_per_session: int = 200
    max_sessions: int = 1000

    # --- LLM provider selection ---
    # Supported providers: "strata", "ollama", "deepseek", "groq", "openrouter".
    # "strata" (self-hosted, OpenAI-compatible) is the recommended provider.
    llm_provider: str = "ollama"

    # --- Strata: self-hosted OpenAI-compatible endpoint (primary provider) ---
    strata_base_url: str = "http://127.0.0.1:8080/v1"
    strata_api_key: str = ""  # optional; most LAN deployments need no key
    strata_team_model_id: str = "qwen4-35b-a3b-UD-Q4_K_XL-256K"
    strata_agent_model_id: str = "qwen4-35b-a3b-UD-Q4_K_XL-256K"

    # --- Ollama: local models via its OpenAI-compatible endpoint ---
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_team_model_id: str = "hf-tool-thinking-qween3-14b-32k:latest"
    ollama_agent_model_id: str = "hf-tool-thinking-qween3-14b-32k:latest"

    # --- DeepSeek ---
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_api_key: str = ""
    deepseek_team_model_id: str = "deepseek-chat"
    deepseek_agent_model_id: str = "deepseek-chat"

    # --- Groq ---
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: str = ""
    groq_team_model_id: str = "deepseek-r1-distill-llama-70b"
    groq_agent_model_id: str = "qwen-2.5-32b"

    # --- OpenRouter ---
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str = ""
    openrouter_team_model_id: str = "deepseek/deepseek-chat-v3-0324"
    openrouter_agent_model_id: str = "deepseek/deepseek-r1"

    # --- Startup LLM access check ---
    # When true, skip the live LLM probe at startup (configuration validation
    # still runs). Useful for offline development and unit tests.
    skip_startup_llm_check: bool = False
    llm_probe_timeout_seconds: float = 60.0

    # --- Researcher web search ---
    # One of: "exa", "duckduckgo", "both" (legacy values "ExaTools" and
    # "DuckDuckGoTools" are still accepted).
    web_search_tool: str = "both"
    exa_api_key: str = ""

    # --- Loggers ---
    # Wired to the configured loggers by setup_logging(); never read from the
    # environment. Defaults keep them usable even before logging is configured.
    logger_fastapi: logging.Logger = logging.getLogger("fastapi")
    logger_team: logging.Logger = logging.getLogger("team")


settings = Settings()
