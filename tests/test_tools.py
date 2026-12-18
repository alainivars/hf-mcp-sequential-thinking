"""Unit tests for the Researcher web-search tools (offline)."""

import pytest

from src.sequential_thinking import tools
from src.sequential_thinking.settings import settings


@pytest.fixture
def restore_search_settings():
    saved = (settings.web_search_tool, settings.exa_api_key)
    yield
    settings.web_search_tool, settings.exa_api_key = saved


class TestResolveWebSearchMode:
    @pytest.mark.parametrize(
        ("configured", "expected"),
        [
            ("exa", "exa"),
            ("duckduckgo", "duckduckgo"),
            ("both", "both"),
            ("BOTH", "both"),
            # Legacy values from older releases:
            ("ExaTools", "exa"),
            ("DuckDuckGoTools", "duckduckgo"),
        ],
    )
    def test_valid_modes(self, restore_search_settings, configured, expected):
        settings.web_search_tool = configured
        assert tools.resolve_web_search_mode() == expected

    def test_invalid_mode_raises(self, restore_search_settings):
        settings.web_search_tool = "bing"
        with pytest.raises(
            tools.WebSearchConfigurationError, match="Unsupported WEB_SEARCH_TOOL"
        ):
            tools.resolve_web_search_mode()


class TestResearcherTools:
    def test_both_modes_register_both_tools(self, restore_search_settings):
        settings.web_search_tool = "both"
        assert tools.researcher_tools() == [tools.exa_search, tools.duckduckgo_search]

    def test_exa_mode_registers_only_exa(self, restore_search_settings):
        settings.web_search_tool = "exa"
        assert tools.researcher_tools() == [tools.exa_search]

    def test_duckduckgo_mode_registers_only_ddg(self, restore_search_settings):
        settings.web_search_tool = "duckduckgo"
        assert tools.researcher_tools() == [tools.duckduckgo_search]


class TestExaSearchOffline:
    async def test_missing_key_returns_graceful_message(self, restore_search_settings):
        settings.exa_api_key = ""
        result = await tools.exa_search("anything")
        assert "unavailable" in result.lower()
        assert "EXA_API_KEY" in result
