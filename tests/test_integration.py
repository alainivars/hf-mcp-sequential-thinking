"""Integration tests: these call the live LLM and search providers.

Excluded from the default run (see ``addopts`` in pyproject.toml). Run them
explicitly once the configured LLM endpoint is reachable::

    uv run pytest -m integration
"""

import pytest
from fastmcp.client import Client
from mcp.types import TextContent

from src.main import mcp
from src.sequential_thinking import llm, tools
from src.sequential_thinking.settings import settings
from src.sequential_thinking.team import create_sequential_thinking_team

pytestmark = pytest.mark.integration


async def test_live_llm_probe():
    """The configured LLM endpoint must serve every configured model."""
    team = create_sequential_thinking_team()
    llm.validate_agent_llm_access(team.llm_entries)
    probed = await llm.probe_llm_access(team.llm_entries)
    assert probed


async def test_live_team_pipeline():
    """One full coordination pipeline run against the real LLM."""
    team = create_sequential_thinking_team()
    result = await team.arun(
        "Thought 1/5: Plan a comprehensive analysis approach for the question: "
        "'What makes a sequential thinking tool useful?'"
    )
    assert result.synthesis.full.strip()
    assert len(result.synthesis.full) > 50
    assert result.synthesis.short_summary.strip()


async def test_live_tool_call():
    """The MCP tool end-to-end with the real LLM team."""
    async with Client(mcp) as client:
        result = await client.call_tool(
            "sequentialthinking",
            {
                "thought": "Plan the analysis approach.",
                "thought_number": 1,
                "total_thoughts": 5,
                "next_thought_needed": True,
            },
        )
    content = result.content[0]
    assert isinstance(content, TextContent)
    text = content.text
    assert len(text) > 50
    assert "Guidance for next step" in text


async def test_live_duckduckgo_search():
    result = await tools.duckduckgo_search("pydantic ai python", max_results=3)
    assert "URL:" in result


@pytest.mark.skipif(
    not settings.exa_api_key.strip(), reason="EXA_API_KEY is not configured"
)
async def test_live_exa_search():
    result = await tools.exa_search("pydantic ai python", num_results=3)
    assert "URL:" in result
