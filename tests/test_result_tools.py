"""Tests for the result-file versioning tools (list_results, read_result,
save_revision) and their registration.

These tools are pure filesystem operations under settings.results_dir — no
team, no LLM, no session state. Confinement, extension enforcement, and the
write-only (additive) revision semantics are the contract under test.
"""

import os
from pathlib import Path

import pytest
from fastmcp.client import Client
from mcp.types import TextContent

from src import main as main_module
from src.sequential_thinking.results import results_base
from src.sequential_thinking.settings import settings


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


def write_file(path: Path, content: str, mtime: float | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))


class TestListResults:
    async def test_missing_directory_reports_empty(self, results_root):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool("list_results")

        assert not result.is_error
        text = _tool_text(result)
        assert "empty" in text
        assert str(results_base()) in text

    async def test_lists_files_newest_first(self, results_root):
        write_file(results_root / "old.md", "old", mtime=1_000_000)
        write_file(results_root / "new.md", "new", mtime=2_000_000)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool("list_results")

        text = _tool_text(result)
        assert "2 file(s), newest first:" in text
        assert text.index("new.md") < text.index("old.md")
        assert "old.md (3 bytes" in text

    async def test_shows_subdirectory_paths(self, results_root):
        write_file(results_root / "proj-a" / "doc.md", "x", mtime=1_000_000)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool("list_results")

        assert "proj-a/doc.md" in _tool_text(result)


class TestReadResult:
    async def test_reads_markdown(self, results_root):
        write_file(results_root / "doc.md", "# Artifact\n\ncontent", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool("read_result", {"filename": "doc.md"})

        assert not result.is_error
        assert _tool_text(result) == "# Artifact\n\ncontent"

    async def test_reads_diff_files(self, results_root):
        write_file(results_root / "change.diff", "--- a\n+++ b\n", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool("read_result", {"filename": "change.diff"})

        assert not result.is_error
        assert "--- a" in _tool_text(result)

    async def test_missing_file_is_tool_error(self, results_root):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "read_result", {"filename": "nope.md"}, raise_on_error=False
            )

        assert result.is_error is True
        assert "No result file" in _tool_text(result)

    async def test_disallowed_extension_is_tool_error(self, results_root):
        write_file(results_root / "script.txt", "x", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "read_result", {"filename": "script.txt"}, raise_on_error=False
            )

        assert result.is_error is True
        assert "extensions" in _tool_text(result)

    async def test_escape_is_tool_error(self, results_root):
        write_file(results_root.parent / "outside.md", "secret", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "read_result", {"filename": "../outside.md"}, raise_on_error=False
            )

        assert result.is_error is True
        assert "outside the results" in _tool_text(result)

    async def test_empty_filename_is_tool_error(self, results_root):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "read_result", {"filename": "   "}, raise_on_error=False
            )

        assert result.is_error is True
        assert "must not be empty" in _tool_text(result)


class TestSaveRevision:
    async def test_auto_increments_version(self, results_root):
        source = results_root / "20260101120000-version-1.md"
        write_file(source, "original", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "save_revision",
                {"filename": "20260101120000-version-1.md", "content": "revised"},
            )

        assert not result.is_error
        text = _tool_text(result)
        assert "Saved new version:" in text
        new_file = results_root / "20260101120000-version-2.md"
        assert new_file.is_file()
        assert new_file.read_text() == "revised"
        # Write-only: the source is untouched.
        assert source.read_text() == "original"

    async def test_session_segment_is_preserved(self, results_root):
        source = results_root / "20260101120000-proj-42-version-1.md"
        write_file(source, "original", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "save_revision",
                {
                    "filename": "20260101120000-proj-42-version-1.md",
                    "content": "revised",
                },
            )

        assert not result.is_error
        new_file = results_root / "20260101120000-proj-42-version-2.md"
        assert new_file.is_file()
        assert new_file.read_text() == "revised"

    async def test_explicit_revision_number(self, results_root):
        source = results_root / "doc-version-1.md"
        write_file(source, "original", mtime=1)

        async with Client(main_module.mcp) as client:
            await client.call_tool(
                "save_revision",
                {
                    "filename": "doc-version-1.md",
                    "content": "revised",
                    "revision": 7,
                },
            )

        assert (results_root / "doc-version-7.md").read_text() == "revised"

    async def test_diff_generated_when_content_changed(self, results_root):
        source = results_root / "doc-version-1.md"
        write_file(source, "line one\nline two\n", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "save_revision",
                {
                    "filename": "doc-version-1.md",
                    "content": "line one\nline two changed\n",
                },
            )

        text = _tool_text(result)
        assert "Diff:" in text
        diff_file = results_root / "doc-version-2.diff"
        assert diff_file.is_file()
        diff_text = diff_file.read_text()
        assert "-line two" in diff_text
        assert "+line two changed" in diff_text

    async def test_no_diff_when_content_identical(self, results_root):
        source = results_root / "doc-version-1.md"
        write_file(source, "same content\n", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "save_revision",
                {"filename": "doc-version-1.md", "content": "same content\n"},
            )

        assert "identical" in _tool_text(result)
        assert "Diff:" not in _tool_text(result)
        assert not (results_root / "doc-version-2.diff").exists()

    async def test_missing_source_is_tool_error(self, results_root):
        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "save_revision",
                {"filename": "ghost-version-1.md", "content": "x"},
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "No result file" in _tool_text(result)

    async def test_non_versioned_name_is_tool_error(self, results_root):
        write_file(results_root / "plain.md", "x", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "save_revision",
                {"filename": "plain.md", "content": "y"},
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "versioned result filename" in _tool_text(result)

    async def test_explicit_revision_below_one_is_tool_error(self, results_root):
        write_file(results_root / "doc-version-1.md", "x", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "save_revision",
                {"filename": "doc-version-1.md", "content": "y", "revision": 0},
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "revision must be >= 1" in _tool_text(result)

    async def test_escape_is_tool_error(self, results_root):
        write_file(results_root.parent / "outside.md", "x", mtime=1)

        async with Client(main_module.mcp) as client:
            result = await client.call_tool(
                "save_revision",
                {"filename": "../outside-version-1.md", "content": "y"},
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "outside the results" in _tool_text(result)


class TestToolRegistration:
    async def test_result_tools_registered_and_no_mutating_primitives(self):
        async with Client(main_module.mcp) as client:
            tools = await client.list_tools()

        names = {tool.name for tool in tools}
        assert {
            "sequentialthinking",
            "list_results",
            "read_result",
            "save_revision",
        } <= names
        # Decision D3: revision history is additive only — no overwrite,
        # delete, or diff-apply primitive may exist.
        assert not any("apply" in name for name in names)
        assert not any(name in ("delete_result", "remove_result") for name in names)
