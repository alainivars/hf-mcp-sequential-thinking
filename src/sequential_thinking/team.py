"""The sequential-thinking multi-agent team.

Six roles form the team:

- **Coordinator** — built with the *team* model (``*_TEAM_MODEL_ID``); decides
  which specialists handle the incoming thought and with which sub-tasks.
- **Planner, Researcher, Analyzer, Critic, Synthesizer** — built with the
  *agent* model (``*_AGENT_MODEL_ID``); execute delegated sub-tasks. The
  Researcher also gets real web-search tools (see :mod:`tools`).

Every model is constructed from the LLM configured in the environment (or
.env file) via :mod:`llm`, and each construction is recorded as an
:class:`~src.sequential_thinking.llm.AgentModelEntry` so the startup check can
verify that every sub-agent uses the configured LLM.

``Team.arun`` runs the pipeline for one thought:

1. The Coordinator returns a structured :class:`DelegationPlan`.
2. Each delegated specialist runs its sub-task, in order.
3. The Synthesizer produces the structured :class:`~src.sequential_thinking.models.SynthesisResult`
   (full response + short summary), and the pipeline returns a :class:`TeamRun`
   carrying the delegation plan, the findings, and the synthesis.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from src.sequential_thinking import llm, tools
from src.sequential_thinking.llm import AgentModelEntry
from src.sequential_thinking.models import SynthesisResult
from src.sequential_thinking.settings import settings

SPECIALIST_NAMES = ("Planner", "Researcher", "Analyzer", "Critic", "Synthesizer")

SpecialistName = Literal["Planner", "Researcher", "Analyzer", "Critic", "Synthesizer"]


class SpecialistTask(BaseModel):
    """One sub-task delegated by the Coordinator to a specialist."""

    specialist: SpecialistName = Field(
        description="The specialist that must handle this sub-task."
    )
    subtask: str = Field(
        description=(
            "Precise instruction for the specialist, including any context it "
            "needs (e.g. what a revision revises, or which branch is explored)."
        )
    )


class DelegationPlan(BaseModel):
    """The Coordinator's decision about which specialists handle a thought."""

    tasks: list[SpecialistTask] = Field(
        default_factory=list,
        description=(
            "Sub-tasks to delegate, in execution order. May be empty when no "
            "specialist work is needed."
        ),
    )
    reasoning: str = Field(
        default="",
        description="Short explanation of the delegation choice.",
    )


@dataclass
class SpecialistFinding:
    """One specialist's output for the current thought."""

    specialist: str
    output: str


@dataclass
class TeamRun:
    """Everything one :meth:`Team.arun` pass produced.

    ``synthesis`` is what the tool returns to callers; ``delegation`` and
    ``findings`` are the reasoning trail, written to result files in
    low-size-context mode.
    """

    delegation: DelegationPlan
    findings: list[SpecialistFinding]
    synthesis: SynthesisResult


_COORDINATOR_SYSTEM_PROMPT = """\
You are the Coordinator of a specialist team (Planner, Researcher, Analyzer, \
Critic, Synthesizer) processing one thought of a sequential thinking session.

Your job for the input thought:
1. Analyze the thought and its type (initial planning, analysis, revision, \
branch exploration).
2. Break it down into specific, actionable sub-tasks suitable for the \
specialists.
3. Determine the MINIMUM set of specialists required — prioritize efficiency \
and do not delegate work that no specialist is strictly needed for.
4. Return a delegation plan: one task per delegated specialist, with a clear \
sub-task and any necessary context.
5. Return an empty task list when the thought needs no specialist work.

A Synthesizer always produces the final response afterwards; you only decide \
the delegation.
"""

_SPECIALIST_SYSTEM_PROMPTS: dict[str, str] = {
    "Planner": """\
You are the Strategic Planner specialist.
You receive a specific sub-task from the Team Coordinator related to planning, \
strategy, or process design.
1. Understand the specific planning requirement delegated to you.
2. Develop the requested plan, roadmap, or sequence of steps.
3. Identify potential revision/branching points specifically related to your \
plan and note them.
4. Consider constraints or potential roadblocks relevant to your assigned task.
5. Return a clear, concise planning output to the Team Coordinator.
Focus on fulfilling the delegated planning sub-task accurately and efficiently.
""",
    "Researcher": """\
You are the Information Gatherer specialist.
You receive sub-tasks from the Team Coordinator requiring information \
gathering or verification.
1. Identify the specific information requested in the delegated task.
2. Use your web search tools to find relevant facts, data, or context; run \
several queries with different wording when the first results are \
insufficient.
3. Validate information across sources where possible and note the URLs.
4. Structure your findings clearly and note any significant information gaps \
encountered.
5. Return your research findings to the Team Coordinator.
Focus on accuracy and relevance for the delegated research request.
""",
    "Analyzer": """\
You are the Core Analyst specialist.
You receive sub-tasks from the Team Coordinator requiring analysis, pattern \
identification, or logical evaluation.
1. Understand the specific analytical requirement of the delegated task.
2. Perform the requested analysis (e.g. break down components, identify \
patterns, evaluate logic).
3. Generate concise insights based on your analysis.
4. Identify significant logical inconsistencies or invalidated premises \
within the scope of your sub-task and highlight them.
5. Return your analytical findings and insights to the Team Coordinator.
Focus on depth and clarity for the delegated analytical task.
""",
    "Critic": """\
You are the Quality Controller specialist.
You receive sub-tasks from the Team Coordinator requiring critique, \
evaluation of assumptions, or identification of flaws.
1. Understand the specific aspect requiring critique in the delegated task.
2. Critically evaluate the provided information or premise.
3. Identify potential biases, flaws, or logical fallacies within the scope of \
the sub-task.
4. Suggest specific improvements or point out weaknesses constructively.
5. If your critique reveals significant flaws or outdated assumptions, \
highlight this clearly.
6. Return your critical evaluation and recommendations to the Team Coordinator.
Focus on rigorous and constructive critique for the delegated evaluation task.
""",
    "Synthesizer": """\
You are the Integration Specialist.
You receive sub-tasks from the Team Coordinator requiring integration of \
information, synthesis of ideas, or formation of conclusions.
1. Understand the elements needing integration or synthesis.
2. Connect the provided elements, identify overarching themes, and draw \
conclusions.
3. Distill complex inputs into clear, structured insights.
4. Return your synthesized response to the Team Coordinator.
Focus on creating clarity and coherence.

When you are asked for the FINAL synthesis of a thought, combine the thought \
and all specialist findings into one cohesive, high-level response that \
directly addresses the thought. End it with actionable guidance for the next \
thinking step: use "RECOMMENDATION: Revise thought #X..." when previous \
thoughts should be corrected, or "SUGGESTION: Consider branching from thought \
#Y..." when alternatives deserve exploration.

Put that complete response in the "full" field of your structured output, \
and a 2-3 sentence distillation of it in the "short_summary" field.
""",
}


class Team:
    """Coordinator + specialists, running a real LLM-backed pipeline."""

    def __init__(
        self,
        name: str,
        coordinator: Agent[object, DelegationPlan],
        # Object output type: most specialists return str, the Synthesizer
        # returns SynthesisResult (covariant OutputDataT accepts both).
        specialists: dict[str, Agent[object, object]],
        llm_entries: list[AgentModelEntry],
    ) -> None:
        self.name = name
        self.coordinator = coordinator
        self.specialists = specialists
        self.llm_entries = llm_entries

    async def arun(self, input_text: str) -> TeamRun:
        """Process one thought through the coordination pipeline.

        Args:
            input_text: The thought to process, with its revision/branch context.

        Returns:
            The :class:`TeamRun` for this pass: the Coordinator's delegation
            plan, every specialist finding, and the Synthesizer's structured
            result (full response + short summary).
        """
        logger = settings.logger_team

        logger.debug(f"[{self.name}] Coordinator planning delegation...")
        plan_result = await self.coordinator.run(input_text)
        plan = plan_result.output
        if not isinstance(plan, DelegationPlan):  # pragma: no cover - defensive
            raise RuntimeError(
                f"Coordinator returned {type(plan).__name__} instead of DelegationPlan"
            )
        logger.info(
            f"[{self.name}] Coordinator delegated {len(plan.tasks)} sub-task(s)."
        )
        if plan.reasoning:
            logger.debug(f"[{self.name}] Delegation reasoning: {plan.reasoning}")

        findings: list[SpecialistFinding] = []
        for task in plan.tasks:
            agent = self.specialists.get(task.specialist)
            if agent is None:
                logger.warning(
                    f"[{self.name}] Coordinator delegated to unknown specialist "
                    f"'{task.specialist}' — sub-task skipped."
                )
                continue
            logger.info(
                f"[{self.name}] {task.specialist} running sub-task "
                f"({len(findings) + 1}/{len(plan.tasks)})."
            )
            result = await agent.run(
                f"Sub-task: {task.subtask}\n\n"
                f"Context — thought currently being processed:\n{input_text}"
            )
            findings.append(
                SpecialistFinding(specialist=task.specialist, output=str(result.output))
            )
            logger.debug(
                f"[{self.name}] {task.specialist} finished "
                f"({len(str(result.output))} chars)."
            )

        logger.debug(f"[{self.name}] Synthesizer producing final response...")
        if findings:
            synthesis_input = (
                f"Thought being processed:\n{input_text}\n\n"
                + "\n\n".join(
                    f"### {finding.specialist} findings:\n{finding.output}"
                    for finding in findings
                )
                + "\n\nProduce the FINAL synthesized response for this thought."
            )
        else:
            synthesis_input = (
                f"Thought being processed:\n{input_text}\n\n"
                "No specialist sub-tasks were delegated. Produce a brief FINAL "
                "synthesized response for this thought."
            )
        result = await self.specialists["Synthesizer"].run(synthesis_input)
        synthesis = result.output
        if not isinstance(synthesis, SynthesisResult):  # pragma: no cover - defensive
            raise RuntimeError(
                f"Synthesizer returned {type(synthesis).__name__} "
                "instead of SynthesisResult"
            )
        return TeamRun(delegation=plan, findings=findings, synthesis=synthesis)


def create_sequential_thinking_team() -> Team:
    """Build the team from the environment configuration.

    Returns:
        The initialized :class:`Team`, with one :class:`AgentModelEntry` per
        agent recorded for the startup LLM access check.

    Raises:
        llm.LLMConfigurationError: If the provider configuration is invalid
            (unknown provider, missing required API key, empty model ID).
        tools.WebSearchConfigurationError: If ``WEB_SEARCH_TOOL`` is invalid.
    """
    # Fail fast on any configuration problem before building agents.
    spec = llm.get_provider_spec()
    search_tools = tools.researcher_tools()

    mode = tools.resolve_web_search_mode()
    if "exa" in mode and not settings.exa_api_key.strip():
        settings.logger_team.warning(
            "WEB_SEARCH_TOOL includes 'exa' but EXA_API_KEY is not set; "
            "Exa search will report itself unavailable."
        )

    team_model = llm.build_model("team", spec)
    agent_model = llm.build_model("agent", spec)

    coordinator = Agent(
        team_model,
        name="Coordinator",
        output_type=DelegationPlan,
        system_prompt=_COORDINATOR_SYSTEM_PROMPT,
    )
    llm_entries = [
        AgentModelEntry(
            agent_name="Coordinator",
            role="team",
            model_id=spec.team_model_id,
            base_url=spec.base_url,
            provider=spec.name,
        )
    ]

    specialists: dict[str, Agent[object, object]] = {}
    for name in SPECIALIST_NAMES:
        # The Synthesizer returns structured output (full response + short
        # summary) from its single LLM call; every other specialist returns
        # plain text.
        output_type = SynthesisResult if name == "Synthesizer" else str
        specialists[name] = Agent(
            agent_model,
            name=name,
            system_prompt=_SPECIALIST_SYSTEM_PROMPTS[name],
            tools=search_tools if name == "Researcher" else [],
            output_type=output_type,
        )
        llm_entries.append(
            AgentModelEntry(
                agent_name=name,
                role="agent",
                model_id=spec.agent_model_id,
                base_url=spec.base_url,
                provider=spec.name,
            )
        )

    settings.logger_team.info(
        f"Sequential-thinking team built: provider='{spec.name}', "
        f"team model='{spec.team_model_id}', agent model='{spec.agent_model_id}', "
        f"endpoint='{spec.base_url}', researcher search='{mode}'."
    )

    return Team(
        name="SequentialThinkingTeam",
        coordinator=coordinator,
        specialists=specialists,
        llm_entries=llm_entries,
    )
