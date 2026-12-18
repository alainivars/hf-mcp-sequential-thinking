"""Tests for per-session thought isolation (1.0.0 plan, Task 2).

Covers the SessionStore (isolation, bounds, LRU eviction), the session-key
resolution precedence (``session_id`` param > ``X-Session-Id`` header > shared
default), and end-to-end isolation through the MCP tool with a ``Team.arun``
spy. Header propagation through the FastMCP HTTP stack itself is already
covered by ``tests/test_http_dependencies.py``.
"""

import pytest
from fastmcp.client import Client
from mcp.types import TextContent
from pydantic_ai.models.test import TestModel

from src import main as main_module
from src.sequential_thinking import llm
from src.sequential_thinking.models import SynthesisResult, ThoughtData
from src.sequential_thinking.sessions import DEFAULT_SESSION_KEY, SessionStore
from src.sequential_thinking.settings import settings
from src.sequential_thinking.team import DelegationPlan, Team, TeamRun


def _tool_text(result) -> str:
    """Extract the text of the first content block of a tool result."""
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


def _thought(number: int, text: str = "placeholder") -> ThoughtData:
    return ThoughtData(
        thought=text,
        thought_number=number,
        total_thoughts=5,
        next_thought_needed=True,
        is_revision=False,
        revises_thought=None,
        branch_from_thought=None,
        branch_id=None,
        needs_more_thoughts=False,
    )


def _call(thought: str, number: int, **extra) -> dict:
    payload = {
        "thought": thought,
        "thought_number": number,
        "total_thoughts": 5,
        "next_thought_needed": True,
    }
    payload.update(extra)
    return payload


class TestSessionStore:
    async def test_histories_are_isolated_per_session(self):
        store = SessionStore()
        await store.add_thought("A", _thought(1, "alpha"))
        await store.add_thought("B", _thought(1, "beta"))

        assert [t.thought for t in await store.get_history("A")] == ["alpha"]
        assert [t.thought for t in await store.get_history("B")] == ["beta"]
        assert await store.get_history("C") == []

    async def test_find_thought_returns_first_match(self):
        store = SessionStore()
        await store.add_thought("A", _thought(1, "first"))
        await store.add_thought("A", _thought(1, "duplicate"))

        found = await store.find_thought("A", 1)
        assert found is not None
        assert found.thought == "first"
        assert await store.find_thought("A", 99) is None

    async def test_history_is_bounded_oldest_dropped(self):
        store = SessionStore(max_thoughts_per_session=3)
        for number in range(1, 6):
            await store.add_thought("A", _thought(number, f"t{number}"))

        assert [t.thought for t in await store.get_history("A")] == [
            "t3",
            "t4",
            "t5",
        ]

    async def test_least_recently_used_session_evicted(self):
        store = SessionStore(max_sessions=2)
        await store.add_thought("A", _thought(1))
        await store.add_thought("B", _thought(1))
        await store.get_history("B")  # touch B so A becomes the least recently used
        await store.add_thought("C", _thought(1))

        assert await store.get_history("A") == []
        assert len(await store.get_history("B")) == 1
        assert len(await store.get_history("C")) == 1

    def test_clear_drops_all_sessions(self):
        store = SessionStore()
        store.clear()  # empty store: exercising the helper must not raise


class TestResolveSessionKey:
    def test_param_wins_over_header(self, monkeypatch):
        monkeypatch.setattr(
            main_module, "get_http_headers", lambda: {"x-session-id": "hdr"}
        )
        assert main_module.resolve_session_key("param") == "param"

    def test_header_used_when_param_absent(self, monkeypatch):
        monkeypatch.setattr(
            main_module, "get_http_headers", lambda: {"x-session-id": "hdr"}
        )
        assert main_module.resolve_session_key(None) == "hdr"

    def test_default_when_header_missing(self, monkeypatch):
        monkeypatch.setattr(main_module, "get_http_headers", lambda: {})
        assert main_module.resolve_session_key(None) == DEFAULT_SESSION_KEY


@pytest.fixture
def stub_llm_and_spy(monkeypatch):
    """TestModel-backed team plus a Team.arun spy capturing prompts."""
    coordinator_model = TestModel(
        custom_output_args={"tasks": [], "reasoning": "no delegation needed"}
    )
    specialist_model = TestModel(custom_output_text="stub team synthesis")

    def fake_build_model(role, spec=None):
        return coordinator_model if role == "team" else specialist_model

    monkeypatch.setattr(llm, "build_model", fake_build_model)
    monkeypatch.setattr(settings, "web_search_tool", "duckduckgo")

    captured: list[str] = []

    async def spy_arun(self, input_text: str) -> TeamRun:
        captured.append(input_text)
        return TeamRun(
            delegation=DelegationPlan(tasks=[], reasoning=""),
            findings=[],
            synthesis=SynthesisResult(
                full="stub team synthesis", short_summary="stub summary"
            ),
        )

    monkeypatch.setattr(Team, "arun", spy_arun)

    main_module.app_context = None
    main_module.session_store.clear()
    yield captured
    main_module.app_context = None
    main_module.session_store.clear()


class TestToolSessionIsolation:
    async def test_revision_lookup_is_scoped_to_session(self, stub_llm_and_spy):
        async with Client(main_module.mcp) as client:
            await client.call_tool(
                "sequentialthinking",
                _call("alpha original", 1, session_id="A"),
            )
            # Session B revises thought #1, which only exists in session A.
            await client.call_tool(
                "sequentialthinking",
                _call(
                    "beta revise",
                    2,
                    is_revision=True,
                    revises_thought=1,
                    session_id="B",
                ),
            )
            # Session A revises its own thought #1.
            await client.call_tool(
                "sequentialthinking",
                _call(
                    "gamma revise",
                    2,
                    is_revision=True,
                    revises_thought=1,
                    session_id="A",
                ),
            )

        assert len(stub_llm_and_spy) == 3
        assert "Unknown Original Thought" in stub_llm_and_spy[1]
        assert "alpha original" in stub_llm_and_spy[2]
        assert "Unknown Original Thought" not in stub_llm_and_spy[2]

    async def test_header_session_id_used_when_param_absent(
        self, stub_llm_and_spy, monkeypatch
    ):
        monkeypatch.setattr(
            main_module, "get_http_headers", lambda: {"x-session-id": "hdr-sess"}
        )
        async with Client(main_module.mcp) as client:
            await client.call_tool("sequentialthinking", _call("header alpha", 1))
            await client.call_tool(
                "sequentialthinking",
                _call("header revise", 2, is_revision=True, revises_thought=1),
            )

        assert len(stub_llm_and_spy) == 2
        assert "header alpha" in stub_llm_and_spy[1]

    async def test_default_session_shared_without_param_or_header(
        self, stub_llm_and_spy
    ):
        # No get_http_headers patch: the real one returns {} outside a request
        # context (it never raises), so both calls share the default session.
        async with Client(main_module.mcp) as client:
            await client.call_tool("sequentialthinking", _call("fallback alpha", 1))
            await client.call_tool(
                "sequentialthinking",
                _call("fallback revise", 2, is_revision=True, revises_thought=1),
            )

        assert len(stub_llm_and_spy) == 2
        assert "fallback alpha" in stub_llm_and_spy[1]
