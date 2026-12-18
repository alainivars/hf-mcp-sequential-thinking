"""Tests for the FastAPI routes and the sequentialthinking MCP tool (offline).

The tool test runs the whole request path with TestModel-backed agents, so no
network or API keys are needed. Live end-to-end tests live in
``tests/test_integration.py`` (run with ``-m integration``).
"""

import pytest
from fastmcp.client import Client
from fastmcp.exceptions import ToolError
from fastapi.testclient import TestClient
from mcp.types import TextContent
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from src import main as main_module
from src.main import app
from src.sequential_thinking import llm
from src.sequential_thinking.models import SynthesisResult
from src.sequential_thinking.settings import settings
from src.sequential_thinking.team import (
    DelegationPlan,
    Team,
    TeamRun,
    create_sequential_thinking_team,
)
from src.sequential_thinking.version import version

tclient = TestClient(app)


def _tool_text(result) -> str:
    """Extract the text of the first content block of a tool result."""
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


def _stub_team_run(full: str = "stub team synthesis") -> TeamRun:
    """A TeamRun matching what the stubbed pipeline below produces."""
    return TeamRun(
        delegation=DelegationPlan(tasks=[], reasoning="no delegation needed"),
        findings=[],
        synthesis=SynthesisResult(full=full, short_summary="stub summary"),
    )


@pytest.fixture
def stub_llm(monkeypatch):
    """Build the team with TestModel-backed agents (no network)."""
    coordinator_model = TestModel(
        custom_output_args={"tasks": [], "reasoning": "no delegation needed"}
    )
    specialist_model = TestModel(custom_output_text="stub team synthesis")

    def fake_build_model(role, spec=None):
        return coordinator_model if role == "team" else specialist_model

    monkeypatch.setattr(llm, "build_model", fake_build_model)
    monkeypatch.setattr(settings, "web_search_tool", "duckduckgo")

    # Build the team eagerly and swap in a structured-output Synthesizer stub:
    # the shared specialist model cannot serve both plain-text and structured
    # agents (see tests/test_team.py::stub_synthesizer for the rationale).
    team = create_sequential_thinking_team()
    team.specialists["Synthesizer"] = Agent(
        TestModel(
            custom_output_args={
                "full": "stub team synthesis",
                "short_summary": "stub summary",
            }
        ),
        name="Synthesizer",
        output_type=SynthesisResult,
    )
    # Ensure no team or session history leaks between tests.
    main_module.app_context = main_module.AppContext(team=team)
    main_module.session_store.clear()
    yield
    main_module.app_context = None
    main_module.session_store.clear()


@pytest.fixture
def team_spy(monkeypatch, stub_llm):
    """Record Team.arun invocations instead of running the agent pipeline."""
    calls: list[str] = []

    async def spy_arun(self, input_text: str) -> TeamRun:
        calls.append(input_text)
        return _stub_team_run()

    monkeypatch.setattr(Team, "arun", spy_arun)
    return calls


class TestFastApiRoutes:
    async def test_fastapi_root(self):
        response = tclient.get("/")
        assert response.status_code == 200
        assert response.json() == {
            "service": "Highfeature Sequential Thinking MCP Service",
            "version": version,
            "status": "running",
        }

    async def test_fastapi_health(self):
        response = tclient.get("/health-check")
        assert response.status_code == 200
        assert response.json() == {"Version": version}

    async def test_fastapi_openapi_json_get(self):
        response = tclient.get("/mcp/openapi.json")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        assert "openapi" in response.json()


class TestSequentialThinkingTool:
    async def test_tool_returns_synthesis_plus_guidance(self, stub_llm):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Analyze the core assumptions of the problem.",
                    "thought_number": 1,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                },
            )

        assert result is not None
        text = _tool_text(result)
        assert "stub team synthesis" in text
        assert "Guidance for next step" in text

    async def test_tool_final_thought_guidance(self, stub_llm):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Conclude the analysis.",
                    "thought_number": 5,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                },
            )

        text = _tool_text(result)
        assert "final thought" in text.lower()

    async def test_tool_rejects_invalid_thought_number(self, stub_llm):
        # Since 1.0.0 validation failures surface as tool errors (isError),
        # which the default client behavior raises as ToolError.
        async with Client(main_module.mcp) as client:
            with pytest.raises(ToolError, match="Input validation failed"):
                await client.call_tool(
                    "sequentialthinking",
                    {
                        "thought": "Invalid.",
                        "thought_number": 0,
                        "total_thoughts": 5,
                        "next_thought_needed": True,
                    },
                )


class TestAnalyzeMode:
    async def test_quick_mode_records_without_team_calls(self, team_spy):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Quick note.",
                    "thought_number": 1,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                    "analyze": False,
                },
            )

        text = _tool_text(result)
        assert team_spy == []
        assert "[Quick mode]" in text
        assert "Progress: thought #1 of ~5" in text

    async def test_quick_mode_final_thought_note(self, team_spy):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Last quick note.",
                    "thought_number": 5,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                    "analyze": False,
                },
            )

        text = _tool_text(result)
        assert team_spy == []
        assert "final thought" in text.lower()

    async def test_quick_mode_revision_reminder(self, team_spy):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Revision note.",
                    "thought_number": 2,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                    "is_revision": True,
                    "revises_thought": 1,
                    "analyze": False,
                },
            )

        text = _tool_text(result)
        assert team_spy == []
        assert "revises thought #1" in text

    async def test_deep_mode_is_default_and_calls_team_once(self, team_spy):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Deep note.",
                    "thought_number": 1,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                },
            )

        text = _tool_text(result)
        assert len(team_spy) == 1
        assert "Deep note." in team_spy[0]
        assert "stub team synthesis" in text


class TestSequentialThinkingPrompt:
    """Regression: the prompt used to return a list of dicts, which FastMCP
    4.x rejects at render time ("messages[0] must be Message or str")."""

    async def test_prompt_renders_user_and_assistant_messages(self):
        async with Client(main_module.mcp) as client:
            result = await client.get_prompt(
                "sequential-thinking", {"problem": "Why is the sky blue?"}
            )

        assert result.messages, "prompt rendered no messages"
        assert [message.role for message in result.messages] == [
            "user",
            "assistant",
        ]
        texts: list[str] = []
        for message in result.messages:
            assert isinstance(message.content, TextContent)
            texts.append(message.content.text)
        assert "Why is the sky blue?" in texts[0]
        # The guidelines must document the tool's parameters; session_id was
        # once missing from the prompt text.
        for param in (
            "total_thoughts",
            "session_id",
            "is_revision",
            "branch_id",
            "analyze",
            "low_size_context",
            "path_result",
            "revision",
        ):
            assert param in texts[1], f"prompt guidelines miss '{param}'"


class TestClampAndMissingTargetNotes:
    """Silent adjustments must be surfaced to the caller."""

    async def test_total_thoughts_clamp_is_surfaced(self, team_spy):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Clamped note.",
                    "thought_number": 1,
                    "total_thoughts": 2,
                    "next_thought_needed": True,
                },
            )

        assert "raised from 2 to 5" in _tool_text(result)

    async def test_quick_mode_clamp_is_surfaced(self, team_spy):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Clamped quick note.",
                    "thought_number": 1,
                    "total_thoughts": 3,
                    "next_thought_needed": True,
                    "analyze": False,
                },
            )

        assert "raised from 3 to 5" in _tool_text(result)

    async def test_revision_without_target_notes_missing_history(self, team_spy):
        # No thought #1 was ever recorded in this (fresh) session.
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Orphan revision.",
                    "thought_number": 2,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                    "is_revision": True,
                    "revises_thought": 1,
                },
            )

        assert "not found in this session" in _tool_text(result)
        # The team still ran, with the degraded context in its prompt.
        assert len(team_spy) == 1
        assert "Unknown Original Thought" in team_spy[0]


class TestToolErrorSemantics:
    """Since 1.0.0, tool failures are flagged as MCP tool errors (isError=True)
    instead of being returned as normal content, so calling LLMs can see and
    self-correct."""

    async def test_validation_failure_is_flagged_is_error(self, stub_llm):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Invalid.",
                    "thought_number": 0,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                },
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "Input validation failed" in _tool_text(result)

    async def test_unexpected_failure_is_flagged_is_error(self, stub_llm, monkeypatch):
        async def boom(*args, **kwargs):
            raise RuntimeError("session store exploded")

        monkeypatch.setattr(main_module.session_store, "add_thought", boom)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Valid thought.",
                    "thought_number": 1,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                },
                raise_on_error=False,
            )

        assert result.is_error is True
        text = _tool_text(result)
        assert "An unexpected error occurred" in text
        # Internal exception text must NOT leak to the caller (it may contain
        # paths or internals); the full details stay in the server log.
        assert "session store exploded" not in text

    async def test_successful_call_is_not_flagged_as_error(self, stub_llm):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                {
                    "thought": "Fine thought.",
                    "thought_number": 1,
                    "total_thoughts": 5,
                    "next_thought_needed": True,
                },
                raise_on_error=False,
            )

        assert not result.is_error
        assert "stub team synthesis" in _tool_text(result)
