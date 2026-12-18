"""LLM provider resolution, model construction, and startup access checks.

Every agent of the team gets its model through :func:`build_model`, which
resolves the provider configured in the environment (``LLM_PROVIDER``) to an
OpenAI-compatible endpoint. All five supported providers (strata, ollama,
deepseek, groq, openrouter) speak the OpenAI Chat Completions protocol, so a
single ``OpenAIChatModel`` + ``OpenAICompatibleProvider`` construction path
covers all of them.

:func:`validate_agent_llm_access` asserts that every agent was built from the
provider/model configured in the environment, and :func:`probe_llm_access`
performs a minimal live completion per distinct model so the server fails fast
at startup instead of on the first tool call.
"""

import asyncio
from dataclasses import dataclass
from typing import Iterable, Literal

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from src.sequential_thinking.settings import settings

Role = Literal["team", "agent"]

SUPPORTED_PROVIDERS = ("strata", "ollama", "deepseek", "groq", "openrouter")


class LLMConfigurationError(ValueError):
    """Raised when the environment does not provide a usable LLM configuration."""


@dataclass(frozen=True)
class ProviderSpec:
    """How to reach one OpenAI-compatible LLM provider, from the environment."""

    name: str
    base_url: str
    api_key: str
    team_model_id: str
    agent_model_id: str
    requires_api_key: bool


@dataclass(frozen=True)
class AgentModelEntry:
    """Audit record tying one agent to the LLM configuration it was built from.

    Collected while the team is built and checked at startup by
    :func:`validate_agent_llm_access` to guarantee that every sub-agent uses
    the LLM configured in the environment (or .env file).
    """

    agent_name: str
    role: Role
    model_id: str
    base_url: str
    provider: str


def get_provider_spec(provider: str | None = None) -> ProviderSpec:
    """Resolve the :class:`ProviderSpec` for ``provider``.

    Args:
        provider: Provider name; defaults to ``settings.llm_provider``.

    Returns:
        The resolved provider specification.

    Raises:
        LLMConfigurationError: If the provider is unknown, its endpoint or
            required API key is missing, or a model ID is empty.
    """
    name = (provider or settings.llm_provider).strip().lower()

    if name == "strata":
        spec = ProviderSpec(
            name=name,
            base_url=settings.strata_base_url,
            api_key=settings.strata_api_key,
            team_model_id=settings.strata_team_model_id,
            agent_model_id=settings.strata_agent_model_id,
            requires_api_key=False,
        )
    elif name == "ollama":
        spec = ProviderSpec(
            name=name,
            base_url=settings.ollama_base_url,
            api_key="",
            team_model_id=settings.ollama_team_model_id,
            agent_model_id=settings.ollama_agent_model_id,
            requires_api_key=False,
        )
    elif name == "deepseek":
        spec = ProviderSpec(
            name=name,
            base_url=settings.deepseek_base_url,
            api_key=settings.deepseek_api_key,
            team_model_id=settings.deepseek_team_model_id,
            agent_model_id=settings.deepseek_agent_model_id,
            requires_api_key=True,
        )
    elif name == "groq":
        spec = ProviderSpec(
            name=name,
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            team_model_id=settings.groq_team_model_id,
            agent_model_id=settings.groq_agent_model_id,
            requires_api_key=True,
        )
    elif name == "openrouter":
        spec = ProviderSpec(
            name=name,
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            team_model_id=settings.openrouter_team_model_id,
            agent_model_id=settings.openrouter_agent_model_id,
            requires_api_key=True,
        )
    else:
        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider or settings.llm_provider}'. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    _check_spec(spec)
    return spec


def _check_spec(spec: ProviderSpec) -> None:
    """Validate a resolved spec: endpoint, required key, and non-empty models."""
    if not spec.base_url.strip():
        raise LLMConfigurationError(
            f"Provider '{spec.name}' has no base URL configured."
        )
    if spec.requires_api_key and not spec.api_key.strip():
        raise LLMConfigurationError(
            f"Provider '{spec.name}' requires an API key. "
            f"Set {spec.name.upper()}_API_KEY in your environment or .env file."
        )
    for label, model_id in (
        ("team", spec.team_model_id),
        ("agent", spec.agent_model_id),
    ):
        if not model_id.strip():
            raise LLMConfigurationError(
                f"Provider '{spec.name}' has no {label} model configured. "
                f"Set {spec.name.upper()}_{label.upper()}_MODEL_ID."
            )


def build_model(role: Role, spec: ProviderSpec | None = None) -> OpenAIChatModel:
    """Build the pydantic-ai model for a role.

    Args:
        role: ``"team"`` for the Coordinator, ``"agent"`` for specialists.
        spec: Provider specification; resolved from settings when omitted.

    Returns:
        A configured :class:`OpenAIChatModel` pointing at the provider endpoint.

    Raises:
        LLMConfigurationError: If the provider configuration is invalid.
    """
    spec = spec or get_provider_spec()
    model_id = spec.team_model_id if role == "team" else spec.agent_model_id
    # OpenAICompatibleProvider sends a placeholder when api_key is None, which
    # is correct for providers that need no key (strata, ollama).
    api_key = spec.api_key if spec.api_key.strip() else None
    return OpenAIChatModel(
        model_id,
        provider=OpenAICompatibleProvider(
            spec.name, base_url=spec.base_url, api_key=api_key
        ),
    )


def validate_agent_llm_access(entries: Iterable[AgentModelEntry]) -> None:
    """Assert that every agent uses the LLM configured in the environment.

    Each entry records the model ID, endpoint and provider the agent was built
    with. They are compared against a freshly resolved provider spec, so any
    agent wired to a different provider/model/endpoint than the one configured
    in the environment (or .env file) is reported.

    Raises:
        LLMConfigurationError: If any agent deviates from the configured LLM,
            or if the configuration itself is no longer valid.
    """
    spec = get_provider_spec()
    problems: list[str] = []

    for entry in entries:
        expected_model_id = (
            spec.team_model_id if entry.role == "team" else spec.agent_model_id
        )
        if entry.provider != spec.name:
            problems.append(
                f"agent '{entry.agent_name}': built with provider "
                f"'{entry.provider}' but environment configures '{spec.name}'"
            )
        if entry.model_id != expected_model_id:
            problems.append(
                f"agent '{entry.agent_name}': model '{entry.model_id}' does not "
                f"match configured {entry.role} model '{expected_model_id}'"
            )
        if entry.base_url != spec.base_url:
            problems.append(
                f"agent '{entry.agent_name}': endpoint '{entry.base_url}' does not "
                f"match configured endpoint '{spec.base_url}'"
            )

    if problems:
        details = "\n".join(f"  - {p}" for p in problems)
        raise LLMConfigurationError(
            f"Sub-agent LLM access validation failed ({len(problems)} problem(s)):\n{details}"
        )


async def probe_llm_access(entries: Iterable[AgentModelEntry]) -> list[str]:
    """Run one minimal live completion per distinct model, concurrently.

    This is the end-to-end half of the startup check: it proves the configured
    LLM endpoint is actually reachable and can serve the configured models.

    Args:
        entries: The team's :class:`AgentModelEntry` audit records.

    Returns:
        The list of distinct model IDs successfully probed.

    Raises:
        LLMConfigurationError: If any probed model fails or times out.
    """
    spec = get_provider_spec()
    targets: dict[tuple[str, str], Role] = {}
    for entry in entries:
        role: Role = entry.role
        targets[(entry.base_url, entry.model_id)] = role

    async def _probe(model_id: str, base_url: str) -> str:
        # Mirror build_model: providers that need no key (strata, ollama) get
        # None (the provider then sends its placeholder), while keyed providers
        # (deepseek, groq, openrouter) must get the configured key — without
        # it the probe fails with 401 even when the key is correctly configured.
        api_key = spec.api_key if spec.api_key.strip() else None
        model = OpenAIChatModel(
            model_id,
            provider=OpenAICompatibleProvider(
                spec.name, base_url=base_url, api_key=api_key
            ),
        )
        agent = Agent(model, output_type=str)
        result = await agent.run("Reply with exactly one word: ok")
        if not (result.output or "").strip():
            raise LLMConfigurationError(
                f"Probe of model '{model_id}' at {base_url} returned an empty response."
            )
        return model_id

    probe_tasks = {
        asyncio.create_task(_probe(model_id, base_url)): (base_url, model_id)
        for (base_url, model_id) in targets
    }
    try:
        done, pending = await asyncio.wait(
            probe_tasks.keys(), timeout=settings.llm_probe_timeout_seconds
        )
    except Exception:
        for task in probe_tasks:
            task.cancel()
        await asyncio.gather(*probe_tasks, return_exceptions=True)
        raise

    if pending:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        base_url, model_id = probe_tasks[next(iter(pending))]
        raise LLMConfigurationError(
            f"LLM probe timed out after {settings.llm_probe_timeout_seconds}s "
            f"for model '{model_id}' at {base_url}."
        )

    probed: list[str] = []
    for task, (base_url, model_id) in probe_tasks.items():
        error = task.exception()
        if error is not None:
            raise LLMConfigurationError(
                f"LLM probe failed for model '{model_id}' at {base_url}: {error}"
            ) from error
        probed.append(model_id)
    return probed
