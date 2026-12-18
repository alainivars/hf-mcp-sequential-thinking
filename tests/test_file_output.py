"""Tests for the low-size-context file-output feature.

Two layers:

* Unit tests for ``results.py`` (path confinement, versioned filenames,
  collision suffixes, Markdown rendering) — no LLM, no MCP.
* End-to-end tool tests for ``sequentialthinking`` with
  ``low_size_context=True`` (response shape, artifact content, session
  bookkeeping, quick-mode interaction). The team's LLM calls are stubbed via
  the ``stub_llm`` fixture reused from ``test_main``.
"""

from datetime import datetime

import pytest
from fastmcp.client import Client
from fastmcp.exceptions import ToolError
from mcp.types import TextContent
from pydantic_ai.models.test import TestModel

from src import main as main_module
from src.sequential_thinking import llm, results
from src.sequential_thinking.models import SynthesisResult, ThoughtData
from src.sequential_thinking.results import (
    build_result_markdown,
    resolve_results_dir,
    results_base,
    write_result_file,
)
from src.sequential_thinking.sessions import DEFAULT_SESSION_KEY
from src.sequential_thinking.settings import settings
from src.sequential_thinking.team import (
    DelegationPlan,
    SpecialistFinding,
    SpecialistTask,
    Team,
    TeamRun,
    create_sequential_thinking_team,
)
from src.sequential_thinking.version import version


def _tool_text(result) -> str:
    """Extract the text of the first content block of a tool result."""
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


@pytest.fixture
def results_root(monkeypatch, tmp_path):
    """Point settings.results_dir at a private tmp directory."""
    root = tmp_path / "results"
    monkeypatch.setattr(settings, "results_dir", str(root))
    return root


def make_thought(**overrides) -> ThoughtData:
    defaults = {
        "thought": "the thought text",
        "thought_number": 3,
        "total_thoughts": 5,
        "next_thought_needed": True,
    }
    defaults.update(overrides)
    return ThoughtData(**defaults)


def make_team_run() -> TeamRun:
    return TeamRun(
        delegation=DelegationPlan(
            tasks=[
                SpecialistTask(specialist="Analyzer", subtask="check assumptions"),
                SpecialistTask(specialist="Critic", subtask="find weaknesses"),
            ],
            reasoning="Two perspectives needed.",
        ),
        findings=[
            SpecialistFinding(specialist="Analyzer", output="assumption critique"),
            SpecialistFinding(specialist="Critic", output="weakness critique"),
        ],
        synthesis=SynthesisResult(
            full="full synthesis text", short_summary="short summary text"
        ),
    )


class _FrozenDatetime:
    """Stand-in for ``datetime`` with a pinned ``now()`` (forces filename
    collisions deterministically). ``results.py`` only calls ``now()`` and
    ``strftime`` on the result, so returning a real datetime works."""

    fixed = datetime(2026, 12, 18, 12, 0, 0)

    @staticmethod
    def now() -> datetime:
        return _FrozenDatetime.fixed


class TestResolveResultsDir:
    def test_none_returns_base(self, results_root):
        assert resolve_results_dir(None) == results_base()

    def test_blank_returns_base(self, results_root):
        assert resolve_results_dir("   ") == results_base()

    def test_relative_subdir_joins_base(self, results_root):
        resolved = resolve_results_dir("project-a/sub")
        assert resolved == (results_root / "project-a" / "sub").resolve()

    def test_absolute_inside_base_allowed(self, results_root):
        inside = str(results_root / "nested")
        assert resolve_results_dir(inside) == (results_root / "nested").resolve()

    def test_traversal_rejected(self, results_root):
        with pytest.raises(ToolError, match="outside the results"):
            resolve_results_dir("../../etc")

    def test_absolute_outside_base_rejected(self, results_root):
        with pytest.raises(ToolError, match="outside the results"):
            resolve_results_dir("/etc/sequential-thinking-escape")


class TestWriteResultFile:
    async def test_writes_versioned_markdown(self, results_root, monkeypatch):
        monkeypatch.setattr(results, "datetime", _FrozenDatetime)
        path = await write_result_file(results_root, 2, "artifact content", "proj-42")
        assert path.name == "20261218120000-proj-42-version-2.md"
        assert path.parent == results_root
        assert path.read_text(encoding="utf-8") == "artifact content"

    async def test_same_second_collision_adds_suffix(self, results_root, monkeypatch):
        monkeypatch.setattr(results, "datetime", _FrozenDatetime)
        first = await write_result_file(results_root, 1, "one", "proj-42")
        second = await write_result_file(results_root, 1, "two", "proj-42")
        third = await write_result_file(results_root, 1, "three", "proj-42")
        assert first.name == "20261218120000-proj-42-version-1.md"
        assert second.name == "20261218120000-proj-42-version-1-2.md"
        assert third.name == "20261218120000-proj-42-version-1-3.md"
        assert [p.read_text() for p in (first, second, third)] == [
            "one",
            "two",
            "three",
        ]

    async def test_creates_missing_directories(self, results_root):
        nested = results_root / "a" / "b" / "c"
        await write_result_file(nested, 1, "deep", "s")
        assert list(nested.glob("*.md"))

    async def test_write_failure_raises_tool_error(self, results_root):
        # A regular file cannot serve as the results directory.
        blocker = results_root.parent / "blocker"
        blocker.write_text("not a directory")
        with pytest.raises(ToolError, match="could not be written"):
            await write_result_file(blocker, 1, "content", "s")


class TestSessionSegment:
    """The session key becomes a sanitized segment of the result filename."""

    async def _filename(
        self, results_root, monkeypatch, session_key: str, revision: int = 1
    ) -> str:
        monkeypatch.setattr(results, "datetime", _FrozenDatetime)
        path = await write_result_file(results_root, revision, "x", session_key)
        return path.name

    async def test_plain_key_passes_through(self, results_root, monkeypatch):
        assert (
            await self._filename(results_root, monkeypatch, "proj-42")
            == "20261218120000-proj-42-version-1.md"
        )

    async def test_default_session_key(self, results_root, monkeypatch):
        assert (
            await self._filename(results_root, monkeypatch, DEFAULT_SESSION_KEY)
            == "20261218120000-__default__-version-1.md"
        )

    async def test_unsafe_characters_become_dashes(self, results_root, monkeypatch):
        assert (
            await self._filename(results_root, monkeypatch, "proj/42 x:y")
            == "20261218120000-proj-42-x-y-version-1.md"
        )

    async def test_traversal_attempt_is_neutralized(self, results_root, monkeypatch):
        # No path separator survives, so the segment cannot escape the directory.
        assert (
            await self._filename(results_root, monkeypatch, "../../etc")
            == "20261218120000-etc-version-1.md"
        )

    async def test_unusable_key_falls_back_to_session(self, results_root, monkeypatch):
        # Distinct revisions: same frozen second + same fallback segment would
        # otherwise trigger the collision suffix.
        for index, key in enumerate(("///", "...", "  "), start=1):
            assert (
                await self._filename(results_root, monkeypatch, key, revision=index)
                == f"20261218120000-session-version-{index}.md"
            )

    async def test_leading_dot_and_overlong_keys_stay_safe(
        self, results_root, monkeypatch
    ):
        assert (
            await self._filename(results_root, monkeypatch, ".hidden")
            == "20261218120000-hidden-version-1.md"
        )
        long_name = await self._filename(results_root, monkeypatch, "x" * 100)
        assert long_name == f"20261218120000-{'x' * 40}-version-1.md"

    async def test_non_ascii_is_replaced(self, results_root, monkeypatch):
        assert (
            await self._filename(results_root, monkeypatch, "café-project")
            == "20261218120000-caf-project-version-1.md"
        )

    async def test_version_like_session_key_stays_parseable(
        self, results_root, monkeypatch
    ):
        # A session key containing "-version-<N>" must not break version
        # derivation: the greedy match binds the last such segment.
        monkeypatch.setattr(results, "datetime", _FrozenDatetime)
        path = await write_result_file(results_root, 1, "x", "legacy-version-9")
        assert (
            results.next_version_stem(path.stem, None)
            == "20261218120000-legacy-version-9-version-2"
        )


class TestBuildResultMarkdown:
    def test_header_and_all_sections(self):
        markdown = build_result_markdown(
            thought=make_thought(),
            team_run=make_team_run(),
            session_key="sess-1",
            revision=2,
            path_result="project-a",
        )
        assert "# Sequential thinking result — thought #3 (version 2)" in markdown
        assert f"- **Server version:** {version}" in markdown
        assert "- **Session:** sess-1" in markdown
        assert "- **Thought:** #3 of ~5" in markdown
        assert "- **Type:** standard" in markdown
        assert "- **path_result:** project-a" in markdown
        assert "## Input thought" in markdown
        assert "the thought text" in markdown
        assert "## Coordinator delegation" in markdown
        assert "Two perspectives needed." in markdown
        assert "- **Analyzer**: check assumptions" in markdown
        assert "- **Critic**: find weaknesses" in markdown
        assert "## Specialist findings" in markdown
        assert "assumption critique" in markdown
        assert "weakness critique" in markdown
        assert "## Synthesis" in markdown
        assert "full synthesis text" in markdown
        assert "## Short summary" in markdown
        assert "short summary text" in markdown

    def test_revision_context_and_default_path(self):
        markdown = build_result_markdown(
            thought=make_thought(is_revision=True, revises_thought=1),
            team_run=make_team_run(),
            session_key="s",
            revision=1,
            path_result=None,
        )
        assert "- **Type:** revision of thought #1" in markdown
        assert "- **path_result:** (default results directory)" in markdown

    def test_branch_context(self):
        markdown = build_result_markdown(
            thought=make_thought(branch_from_thought=2, branch_id="alt"),
            team_run=make_team_run(),
            session_key="s",
            revision=1,
            path_result=None,
        )
        assert "- **Type:** branch from thought #2 (branch ID: alt)" in markdown

    def test_no_delegation_renders_explicitly(self):
        team_run = make_team_run()
        team_run.delegation = DelegationPlan(tasks=[], reasoning="")
        team_run.findings = []
        markdown = build_result_markdown(
            thought=make_thought(),
            team_run=team_run,
            session_key="s",
            revision=1,
            path_result=None,
        )
        assert "No specialist sub-tasks were delegated." in markdown
        assert "No specialist findings." in markdown


class TestLowSizeContextTool:
    """End-to-end: tool call -> artifact on disk -> response shape."""

    @pytest.fixture
    def file_output_env(self, monkeypatch, results_root):
        """Hermetic setup: stubbed model building, a spied Team.arun returning
        a rich TeamRun, and a clean session store. Mirrors
        tests/test_main.py::stub_llm; the spy replaces the pipeline, so the
        TestModel wiring only needs to survive team *construction* (one
        TestModel cannot serve both plain-text and structured agents at run
        time — irrelevant here because arun never runs)."""
        monkeypatch.setattr(settings, "web_search_tool", "duckduckgo")

        coordinator_model = TestModel(
            custom_output_args={"tasks": [], "reasoning": "no delegation needed"}
        )
        specialist_model = TestModel(custom_output_text="stub output")

        def fake_build_model(role, spec=None):
            return coordinator_model if role == "team" else specialist_model

        monkeypatch.setattr(llm, "build_model", fake_build_model)

        team = create_sequential_thinking_team()
        main_module.app_context = main_module.AppContext(team=team)
        main_module.session_store.clear()

        calls: list[str] = []

        async def spy_arun(self, input_text: str) -> TeamRun:
            calls.append(input_text)
            return TeamRun(
                delegation=DelegationPlan(
                    tasks=[
                        SpecialistTask(specialist="Analyzer", subtask="check it"),
                    ],
                    reasoning="needs analysis",
                ),
                findings=[
                    SpecialistFinding(specialist="Analyzer", output="analysis output"),
                ],
                synthesis=SynthesisResult(
                    full="full inline synthesis", short_summary="short stub summary"
                ),
            )

        monkeypatch.setattr(Team, "arun", spy_arun)
        yield calls
        main_module.app_context = None
        main_module.session_store.clear()

    @staticmethod
    def _call(thought: str, **extra):
        arguments = {
            "thought": thought,
            "thought_number": 1,
            "total_thoughts": 5,
            "next_thought_needed": True,
        }
        arguments.update(extra)
        return arguments

    async def test_returns_path_and_summary_only(self, file_output_env):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                self._call("First thought.", low_size_context=True, revision=2),
            )

        assert not result.is_error
        text = _tool_text(result)
        assert text.startswith("Path: ")
        assert "Summary: short stub summary" in text
        # The point of the mode: the full synthesis is NOT inline.
        assert "full inline synthesis" not in text
        assert "analysis output" not in text

    async def test_artifact_written_with_version_and_content(
        self, file_output_env, results_root
    ):
        async with Client(main_module.mcp) as client:
            await client.call_tool(
                "sequentialthinking",
                self._call("Versioned thought.", low_size_context=True, revision=3),
            )

        files = list(results_root.glob("*-version-3.md"))
        assert len(files) == 1
        content = files[0].read_text(encoding="utf-8")
        assert "(version 3)" in content
        assert "analysis output" in content
        assert "full inline synthesis" in content
        assert "short stub summary" in content
        assert f"- **Server version:** {version}" in content

    async def test_artifact_filename_carries_session_id(
        self, file_output_env, results_root
    ):
        async with Client(main_module.mcp) as client:
            await client.call_tool(
                "sequentialthinking",
                self._call(
                    "Sessioned thought.",
                    low_size_context=True,
                    session_id="proj-42",
                    revision=1,
                ),
            )

        assert len(list(results_root.glob("*-proj-42-version-1.md"))) == 1

    async def test_session_record_carries_output_path(self, file_output_env):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                self._call("Recorded thought.", low_size_context=True),
            )

        written = _tool_text(result).splitlines()[0].removeprefix("Path: ")
        history = await main_module.session_store.get_history(DEFAULT_SESSION_KEY)
        assert len(history) == 1
        assert history[0].output_path == written

    async def test_path_result_subdirectory(self, file_output_env, results_root):
        async with Client(main_module.mcp) as client:
            await client.call_tool(
                "sequentialthinking",
                self._call(
                    "Subdir thought.", low_size_context=True, path_result="proj-a/sub"
                ),
            )

        files = list((results_root / "proj-a" / "sub").glob("*.md"))
        assert len(files) == 1

    async def test_path_result_escape_is_tool_error(self, file_output_env):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                self._call(
                    "Escape attempt.", low_size_context=True, path_result="../escape"
                ),
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "outside the results" in _tool_text(result)

    async def test_revision_below_one_is_tool_error(self, file_output_env):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                self._call("Bad revision.", low_size_context=True, revision=0),
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "revision must be >= 1" in _tool_text(result)

    async def test_quick_mode_skips_file_with_note(self, file_output_env, results_root):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking",
                self._call("Quick thought.", low_size_context=True, analyze=False),
            )

        assert not result.is_error
        assert "no result file was written" in _tool_text(result)
        # The team never ran, and nothing was written.
        assert file_output_env == []
        assert not results_root.exists() or not any(results_root.rglob("*"))

    async def test_full_mode_writes_nothing(self, file_output_env, results_root):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "sequentialthinking", self._call("Inline thought.")
            )

        text = _tool_text(result)
        assert "full inline synthesis" in text  # inline response, as before
        assert not results_root.exists() or not any(results_root.rglob("*"))
