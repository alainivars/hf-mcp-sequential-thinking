"""Web-search tools for the Researcher agent.

Two real search backends are provided:

- :func:`exa_search` — Exa semantic search (requires ``EXA_API_KEY``).
- :func:`duckduckgo_search` — DuckDuckGo search (no API key required).

Which tools the Researcher gets is controlled by the ``WEB_SEARCH_TOOL``
setting: ``"exa"``, ``"duckduckgo"``, or ``"both"`` (default). The legacy
values ``"ExaTools"`` and ``"DuckDuckGoTools"`` are still accepted.

The functions are registered as pydantic-ai tools: their signatures and
docstrings become the tool schema the model sees.
"""

import asyncio

from ddgs import DDGS
from exa_py import AsyncExa

from src.sequential_thinking.settings import settings

logger = settings.logger_team

# Maps the legacy WEB_SEARCH_TOOL values to the canonical ones.
_LEGACY_MODES = {"exatools": "exa", "duckduckgotools": "duckduckgo"}
_VALID_MODES = ("exa", "duckduckgo", "both")

MAX_RESULTS = 10
EXA_TEXT_MAX_CHARS = 2000


class WebSearchConfigurationError(ValueError):
    """Raised when WEB_SEARCH_TOOL is set to an unsupported value."""


def resolve_web_search_mode() -> str:
    """Return the canonical web-search mode from the ``WEB_SEARCH_TOOL`` setting.

    Returns:
        One of ``"exa"``, ``"duckduckgo"``, ``"both"``.

    Raises:
        WebSearchConfigurationError: If the configured value is not supported.
    """
    mode = settings.web_search_tool.strip().lower()
    mode = _LEGACY_MODES.get(mode, mode)
    if mode not in _VALID_MODES:
        raise WebSearchConfigurationError(
            f"Unsupported WEB_SEARCH_TOOL '{settings.web_search_tool}'. "
            f"Valid values: {', '.join(_VALID_MODES)}."
        )
    return mode


def researcher_tools() -> list:
    """Build the list of search tool functions for the Researcher agent."""
    mode = resolve_web_search_mode()
    tools = []
    if mode in ("exa", "both"):
        tools.append(exa_search)
    if mode in ("duckduckgo", "both"):
        tools.append(duckduckgo_search)
    return tools


async def exa_search(query: str, num_results: int = 5) -> str:
    """Search the web with Exa and return titles, URLs and text excerpts.

    Use this for semantic research: finding articles, documentation, papers or
    any page relevant to a question. Prefer this for in-depth research.

    Args:
        query: The search query.
        num_results: Maximum number of results to return (1-10).
    """
    if not settings.exa_api_key.strip():
        return "Exa search is unavailable: EXA_API_KEY is not configured."

    num_results = max(1, min(int(num_results), MAX_RESULTS))
    try:
        exa = AsyncExa(api_key=settings.exa_api_key)
        try:
            response = await exa.search(
                query,
                num_results=num_results,
                contents={"text": {"max_characters": EXA_TEXT_MAX_CHARS}},
            )
        finally:
            await exa.aclose()
    except Exception as e:
        logger.error(f"Exa search failed for query '{query}': {e}")
        return f"Exa search failed: {e}"

    lines: list[str] = []
    for result in response.results:
        title = getattr(result, "title", None) or "(untitled)"
        url = getattr(result, "url", None) or ""
        text = (getattr(result, "text", None) or "")[:EXA_TEXT_MAX_CHARS]
        lines.append(f"- {title}\n  URL: {url}\n  {text}")
    if not lines:
        return "No Exa results found."
    logger.debug(f"Exa search '{query}' returned {len(lines)} result(s).")
    return "\n".join(lines)


async def duckduckgo_search(query: str, max_results: int = 5) -> str:
    """Search the web with DuckDuckGo and return titles, URLs and snippets.

    Use this for quick fact lookup or when Exa is unavailable. No API key is
    required.

    Args:
        query: The search query.
        max_results: Maximum number of results to return (1-10).
    """
    max_results = max(1, min(int(max_results), MAX_RESULTS))

    def _search() -> list[dict]:
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))

    try:
        results = await asyncio.to_thread(_search)
    except Exception as e:
        logger.error(f"DuckDuckGo search failed for query '{query}': {e}")
        return f"DuckDuckGo search failed: {e}"

    lines: list[str] = []
    for result in results:
        title = result.get("title") or "(untitled)"
        url = result.get("href") or result.get("url") or ""
        snippet = result.get("body") or ""
        lines.append(f"- {title}\n  URL: {url}\n  {snippet}")
    if not lines:
        return "No DuckDuckGo results found."
    logger.debug(f"DuckDuckGo search '{query}' returned {len(lines)} result(s).")
    return "\n".join(lines)
