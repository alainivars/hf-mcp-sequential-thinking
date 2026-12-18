"""Unit tests for the agent team construction and pipeline (offline)."""

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from src.sequential_thinking import llm
from src.sequential_thinking.models import SynthesisResult
from src.sequential_thinking.settings import settings
from src.sequential_thinking.team import (
    SPECIALIST_NAMES,
    DelegationPlan,
    create_sequential_thinking_team,
)


@pytest.fixture
def hermetic_team_config(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "strata")
    monkeypatch.setattr(settings, "strata_base_url", "http://strata.test:8080/v1")
    monkeypatch.setattr(settings, "strata_api_key", "")
    monkeypatch.setattr(settings, "strata_team_model_id", "team-model")
    monkeypatch.setattr(settings, "strata_agent_model_id", "agent-model")
    monkeypatch.setattr(settings, "web_search_tool", "both")
    monkeypatch.setattr(settings, "exa_api_key", "test-exa-key")


def stub_build_model(
    monkeypatch,
    coordinator_output: dict | None = None,
    specialist_text: str = "specialist output",
):
    """Replace llm.build_model with TestModel-backed stubs for the coordinator
    and the plain-text specialists."""
    coordinator_model = TestModel(
        custom_output_args=coordinator_output or {"tasks": [], "reasoning": "none"}
    )
    specialist_model = TestModel(custom_output_text=specialist_text)

    def fake_build_model(role, spec=None):
        return coordinator_model if role == "team" else specialist_model

    monkeypatch.setattr(llm, "build_model", fake_build_model)


def stub_synthesizer(
    team,
    full: str = "specialist output",
    short_summary: str = "stub summary",
):
    """Replace the Synthesizer with a structured-output TestModel stub.

    The team shares one model instance across all specialists, but a single
    TestModel cannot serve both plain-text and structured agents (pydantic-ai
    asserts on the mismatch), so the structured Synthesizer gets its own stub
    agent after construction.
    """
    synthesizer_model = TestModel(
        custom_output_args={"full": full, "short_summary": short_summary}
    )
    team.specialists["Synthesizer"] = Agent(
        synthesizer_model,
        name="Synthesizer",
        output_type=SynthesisResult,
    )


class TestCreateTeam:
    def test_team_has_coordinator_and_all_specialists(
        self, hermetic_team_config, monkeypatch
    ):
        stub_build_model(monkeypatch)
        team = create_sequential_thinking_team()
        assert team.name == "SequentialThinkingTeam"
        assert tuple(team.specialists.keys()) == SPECIALIST_NAMES

    def test_every_agent_is_recorded_for_the_access_check(
        self, hermetic_team_config, monkeypatch
    ):
        stub_build_model(monkeypatch)
        team = create_sequential_thinking_team()
        recorded = {entry.agent_name: entry for entry in team.llm_entries}
        assert set(recorded) == {"Coordinator", *SPECIALIST_NAMES}
        assert recorded["Coordinator"].role == "team"
        assert recorded["Coordinator"].model_id == "team-model"
        for name in SPECIALIST_NAMES:
            assert recorded[name].role == "agent"
            assert recorded[name].model_id == "agent-model"

    def test_entries_pass_validation(self, hermetic_team_config, monkeypatch):
        stub_build_model(monkeypatch)
        team = create_sequential_thinking_team()
        llm.validate_agent_llm_access(team.llm_entries)  # must not raise

    def test_invalid_provider_fails_at_construction(
        self, hermetic_team_config, monkeypatch
    ):
        stub_build_model(monkeypatch)
        settings.llm_provider = "bogus"
        with pytest.raises(llm.LLMConfigurationError):
            create_sequential_thinking_team()


class TestTeamRunPipeline:
    async def test_delegated_specialists_run_then_synthesizer_finalizes(
        self, hermetic_team_config, monkeypatch
    ):
        stub_build_model(
            monkeypatch,
            coordinator_output={
                "tasks": [
                    {"specialist": "Analyzer", "subtask": "analyze the claim"},
                    {"specialist": "Critic", "subtask": "critique the analysis"},
                ],
                "reasoning": "two perspectives needed",
            },
        )
        team = create_sequential_thinking_team()
        stub_synthesizer(team)
        result = await team.arun("Thought content")
        assert result.synthesis.full == "specialist output"

    async def test_empty_plan_still_synthesizes(
        self, hermetic_team_config, monkeypatch
    ):
        stub_build_model(monkeypatch, coordinator_output={"tasks": [], "reasoning": ""})
        team = create_sequential_thinking_team()
        stub_synthesizer(team)
        result = await team.arun("Thought content")
        assert result.synthesis.full == "specialist output"

    async def test_unknown_specialist_is_skipped(
        self, hermetic_team_config, monkeypatch
    ):
        # DelegationPlan validation rejects unknown specialists, so simulate a
        # missing specialist by removing one from the team after construction.
        stub_build_model(
            monkeypatch,
            coordinator_output={
                "tasks": [{"specialist": "Analyzer", "subtask": "x"}],
                "reasoning": "",
            },
        )
        team = create_sequential_thinking_team()
        del team.specialists["Analyzer"]
        stub_synthesizer(team)
        result = await team.arun("Thought content")
        assert result.synthesis.full == "specialist output"


class TestDelegationPlanSchema:
    def test_accepts_valid_plan(self):
        plan = DelegationPlan.model_validate(
            {
                "tasks": [{"specialist": "Planner", "subtask": "plan it"}],
                "reasoning": "r",
            }
        )
        assert plan.tasks[0].specialist == "Planner"

    def test_rejects_unknown_specialist(self):
        with pytest.raises(ValueError):
            DelegationPlan.model_validate(
                {"tasks": [{"specialist": "Wizard", "subtask": "x"}]}
            )

    def test_empty_tasks_allowed(self):
        plan = DelegationPlan.model_validate({"tasks": []})
        assert plan.tasks == []
