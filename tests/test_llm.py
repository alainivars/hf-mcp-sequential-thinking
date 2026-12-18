"""Unit tests for LLM provider resolution and startup access checks."""

import pytest

from src.sequential_thinking import llm
from src.sequential_thinking.llm import AgentModelEntry
from src.sequential_thinking.settings import settings

_NON_ENV_FIELDS = ("logger_fastapi", "logger_team")


@pytest.fixture
def hermetic_settings():
    """Pin the LLM configuration to known values, restored after the test."""
    saved = {
        key: value
        for key, value in settings.model_dump().items()
        if key not in _NON_ENV_FIELDS
    }
    settings.llm_provider = "strata"
    settings.strata_base_url = "http://strata.test:8080/v1"
    settings.strata_api_key = ""
    settings.strata_team_model_id = "team-model"
    settings.strata_agent_model_id = "agent-model"
    # Dummy keys so providers that require one resolve during the loop test,
    # regardless of what the local .env happens to contain.
    settings.deepseek_api_key = "test-deepseek-key"
    settings.groq_api_key = "test-groq-key"
    settings.openrouter_api_key = "test-openrouter-key"
    yield settings
    for key, value in saved.items():
        setattr(settings, key, value)


def make_entry(
    agent_name: str = "Test",
    role: llm.Role = "agent",
    model_id: str = "agent-model",
    base_url: str = "http://strata.test:8080/v1",
    provider: str = "strata",
) -> AgentModelEntry:
    return AgentModelEntry(
        agent_name=agent_name,
        role=role,
        model_id=model_id,
        base_url=base_url,
        provider=provider,
    )


class TestGetProviderSpec:
    def test_resolves_all_supported_providers(self, hermetic_settings):
        for name in llm.SUPPORTED_PROVIDERS:
            spec = llm.get_provider_spec(name)
            assert spec.name == name
            assert spec.base_url
            assert spec.team_model_id
            assert spec.agent_model_id

    def test_provider_name_is_case_insensitive(self, hermetic_settings):
        assert llm.get_provider_spec("STRATA").name == "strata"
        assert llm.get_provider_spec(" Ollama ").name == "ollama"

    def test_strata_needs_no_api_key(self, hermetic_settings):
        spec = llm.get_provider_spec("strata")
        assert spec.requires_api_key is False

    def test_unknown_provider_raises(self, hermetic_settings):
        with pytest.raises(llm.LLMConfigurationError, match="Unsupported LLM_PROVIDER"):
            llm.get_provider_spec("lmstudio")

    def test_missing_required_api_key_raises(self, hermetic_settings):
        settings.deepseek_api_key = ""
        with pytest.raises(llm.LLMConfigurationError, match="requires an API key"):
            llm.get_provider_spec("deepseek")

    def test_empty_model_id_raises(self, hermetic_settings):
        settings.strata_team_model_id = "   "
        with pytest.raises(llm.LLMConfigurationError, match="no team model"):
            llm.get_provider_spec("strata")

    def test_empty_base_url_raises(self, hermetic_settings):
        settings.strata_base_url = ""
        with pytest.raises(llm.LLMConfigurationError, match="no base URL"):
            llm.get_provider_spec("strata")


class TestBuildModel:
    def test_team_and_agent_models_come_from_config(self, hermetic_settings):
        team_model = llm.build_model("team")
        agent_model = llm.build_model("agent")
        assert team_model.model_name == "team-model"
        assert agent_model.model_name == "agent-model"

    def test_agent_model_id_env_var_is_honored(self, hermetic_settings):
        """Regression: STRATA_AGENT_MODEL_ID used to be misspelled STRATAK_*."""
        settings.strata_agent_model_id = "my-specialist-model"
        assert llm.build_model("agent").model_name == "my-specialist-model"


class TestProbeLlmAccess:
    """Offline tests for the startup probe's credentials.

    Regression: the probe used to build its model WITHOUT the configured API
    key, so keyed providers (deepseek, groq, openrouter) failed with 401 and
    the server refused to start even with a valid key.
    """

    @staticmethod
    def _install_fakes(monkeypatch, captured: dict):
        class FakeProvider:
            def __init__(self, name, base_url=None, api_key=None):
                captured["provider_name"] = name
                captured["base_url"] = base_url
                captured["api_key"] = api_key

        class FakeModel:
            def __init__(self, model_id, provider=None):
                captured["model_id"] = model_id

        class FakeResult:
            output = "ok"

        class FakeAgent:
            def __init__(self, model, output_type=None):
                captured["model"] = model

            async def run(self, prompt):
                return FakeResult()

        monkeypatch.setattr(llm, "OpenAICompatibleProvider", FakeProvider)
        monkeypatch.setattr(llm, "OpenAIChatModel", FakeModel)
        monkeypatch.setattr(llm, "Agent", FakeAgent)

    async def test_probe_passes_configured_api_key(
        self, hermetic_settings, monkeypatch
    ):
        settings.llm_provider = "deepseek"
        captured: dict = {}
        self._install_fakes(monkeypatch, captured)

        entry = make_entry(
            agent_name="Coordinator",
            role="team",
            model_id="deepseek-chat",
            base_url="https://api.deepseek.com",
            provider="deepseek",
        )
        probed = await llm.probe_llm_access([entry])

        assert probed == ["deepseek-chat"]
        assert captured["api_key"] == "test-deepseek-key"
        assert captured["model_id"] == "deepseek-chat"

    async def test_probe_omits_key_for_keyless_provider(
        self, hermetic_settings, monkeypatch
    ):
        # hermetic_settings pins strata with an empty API key.
        captured: dict = {}
        self._install_fakes(monkeypatch, captured)

        probed = await llm.probe_llm_access([make_entry()])

        assert probed == ["agent-model"]
        assert captured["api_key"] is None


class TestValidateAgentLlmAccess:
    def test_consistent_entries_pass(self, hermetic_settings):
        entries = [
            make_entry("Coordinator", "team", "team-model"),
            make_entry("Planner", "agent", "agent-model"),
        ]
        llm.validate_agent_llm_access(entries)  # must not raise

    def test_wrong_model_is_reported(self, hermetic_settings):
        entries = [make_entry("Planner", "agent", "other-model")]
        with pytest.raises(
            llm.LLMConfigurationError, match="does not match configured"
        ):
            llm.validate_agent_llm_access(entries)

    def test_wrong_provider_is_reported(self, hermetic_settings):
        entries = [make_entry("Planner", "agent", "agent-model", provider="ollama")]
        with pytest.raises(llm.LLMConfigurationError, match="built with provider"):
            llm.validate_agent_llm_access(entries)

    def test_wrong_base_url_is_reported(self, hermetic_settings):
        entries = [
            make_entry("Planner", "agent", "agent-model", base_url="http://evil:1/v1")
        ]
        with pytest.raises(
            llm.LLMConfigurationError, match="does not match configured endpoint"
        ):
            llm.validate_agent_llm_access(entries)

    def test_invalid_environment_raises(self, hermetic_settings):
        settings.llm_provider = "bogus"
        with pytest.raises(llm.LLMConfigurationError, match="Unsupported LLM_PROVIDER"):
            llm.validate_agent_llm_access([make_entry()])
