import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.prompts import Message
from fastmcp.server.dependencies import get_http_headers
from fastmcp.utilities.lifespan import combine_lifespans
from pydantic import ValidationError
from starlette.concurrency import iterate_in_threadpool

from src.sequential_thinking import llm
from src.sequential_thinking.version import version
from src.sequential_thinking.models import ThoughtData
from src.sequential_thinking.results import (
    READABLE_SUFFIXES,
    build_result_markdown,
    list_result_files,
    read_result_text,
    resolve_result_file,
    resolve_results_dir,
    results_base,
    save_revision_file,
    write_result_file,
)
from src.sequential_thinking.team import create_sequential_thinking_team, Team
from src.sequential_thinking.settings import settings
from src.sequential_thinking.sessions import DEFAULT_SESSION_KEY, SessionStore
from src.sequential_thinking.log import (
    setup_logging,
    format_thought_for_log,
    log_request,
)

# Keep pydantic-ai's startup banner out of the server logs.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

setup_logging()


@dataclass
class AppContext:
    """Holds shared application resources: the agent team.

    Thought history is deliberately NOT here: it is per-session state kept in
    ``session_store`` (see ``src/sequential_thinking/sessions.py``) so that
    different MCP clients sharing the process never see each other's reasoning.
    """

    team: Team


app_context: Optional[AppContext] = None
session_store: SessionStore = SessionStore()


def resolve_session_key(session_id: Optional[str] = None) -> str:
    """Resolve the session key that scopes a thought's history.

    Precedence: explicit ``session_id`` tool parameter, then the
    ``X-Session-Id`` request header, then the shared default session.
    ``get_http_headers`` never raises outside a request context (it returns
    an empty dict), so in-process use and tests fall through to the default,
    preserving the pre-1.0 behavior for clients that send neither.
    """
    if session_id:
        return session_id
    header_value = get_http_headers().get("x-session-id")
    if header_value:
        return header_value
    return DEFAULT_SESSION_KEY


def build_quick_mode_response(
    thought: ThoughtData,
    adjusted_next_thought_needed: bool,
    session_key: str,
) -> str:
    """Cheap response for ``analyze=False``.

    The thought has already been recorded in the session history; this returns
    progress guidance with zero agent-team (LLM) calls, for callers that only
    need to track a sequence of steps or want to control cost.
    """
    lines = [
        "[Quick mode] Thought recorded without team analysis "
        "(no LLM calls were made for this thought).",
        "",
        f"Progress: thought #{thought.thought_number} of ~{thought.total_thoughts} "
        f"(session: {session_key}).",
    ]
    if thought.is_revision and thought.revises_thought is not None:
        lines.append(f"This thought revises thought #{thought.revises_thought}.")
    if thought.branch_from_thought is not None and thought.branch_id is not None:
        lines.append(
            f"This thought branches from thought #{thought.branch_from_thought} "
            f"(branch ID: {thought.branch_id})."
        )
    lines.append("")
    if not adjusted_next_thought_needed:
        lines.append(
            "This is the final thought of the current estimate. Review the "
            "reasoning chain and conclude, or call again with a higher "
            "total_thoughts or needs_more_thoughts=True to continue."
        )
    else:
        lines.append(
            "Guidance for next step: formulate the next thought. Use "
            "is_revision=True/revises_thought=X to correct earlier thoughts or "
            "branch_from_thought=Y/branch_id='...' to explore alternatives."
        )
    lines.append(
        "Set analyze=True on any call to have the full agent team (Coordinator, "
        "specialists, Synthesizer, optional web research) process a thought."
    )
    return "\n".join(lines)


# Initialize FastMCP =========================================
mcp: FastMCP = FastMCP("HighfeatureMcpServerSequentialThinking")
# --- MCP Handlers ---


@mcp.prompt(
    "sequential-thinking",
    description=(
        "Starter prompt for non-linear sequential thinking (coordinate mode), "
        "providing problem and guidelines separately."
    ),
)
def sequential_thinking_prompt(problem: str, context: str = ""):
    """
    Starter prompt for sequential thinking that ENCOURAGES non-linear exploration
    using coordinate mode. Returns separate user and assistant messages.
    """
    # Single source of truth for the minimum initial estimate (models.py).
    min_thoughts = ThoughtData.MIN_TOTAL_THOUGHTS

    user_prompt_text = f"""Initiate a comprehensive sequential thinking process for the following problem:

    Problem: {problem}
    {f"Context: {context}" if context else ""}"""

    assistant_guidelines = f"""Okay, let's start the sequential thinking process. Here are the guidelines and the process we'll follow with the agent team:

    **Sequential Thinking Goals & Guidelines (Coordinate Mode)**:

    1.  **Estimate Steps:** Analyze the problem complexity. Your initial `total_thoughts` estimate should be at least {min_thoughts}.
    2.  **First Thought:** Call the 'sequentialthinking' tool with `thought_number: 1`, your estimated `total_thoughts` (at least {min_thoughts}), and `next_thought_needed: True`. Structure your first thought as: "Plan a comprehensive analysis approach for: {problem}"
    3.  **Encouraged Revision:** Actively look for opportunities to revise previous thoughts if you identify flaws, oversights, or necessary refinements based on later analysis (especially from the Coordinator synthesizing Critic/Analyzer outputs). Use `is_revision: True` and `revises_thought: <thought_number>` when performing a revision. Robust thinking often involves self-correction. Look for 'RECOMMENDATION: Revise thought #X...' in the Coordinator's response.
    4.  **Encouraged Branching:** Explore alternative paths, perspectives, or solutions where appropriate. Use `branch_from_thought: <thought_number>` and `branch_id: <unique_branch_name>` to initiate branches. Exploring alternatives is key to thorough analysis. Consider suggestions for branching proposed by the Coordinator (e.g., 'SUGGESTION: Consider branching...').
    5.  **Extension:** If the analysis requires more steps than initially estimated, use `needs_more_thoughts: True` on the thought *before* you need the extension.
    6.  **Thought Content:** Each thought must:
        *   Be detailed and specific to the current stage (planning, analysis, critique, synthesis, revision, branching).
        *   Clearly explain the *reasoning* behind the thought, especially for revisions and branches.
        *   Conclude by outlining what the *next* thought needs to address to fulfill the overall plan, considering the Coordinator's synthesis and suggestions.
    7.  **Depth Modes:** By default (`analyze=True`) every thought is processed by the full agent team — critique, analysis, and optional web research — at a significant LLM cost. Use `analyze=False` when you only need to record a thought and get cheap progress guidance (zero LLM calls), e.g., for simple linear step tracking. Reserve deep analysis for thoughts where critique, research, or synthesis adds real value.
    8.  **Session Isolation:** Pass a stable `session_id` for the whole thinking process so revision and branch lookups see the right history; concurrent clients never see each other's reasoning. When omitted, the `X-Session-Id` request header is used, then a shared default session.
    9.  **Small Context:** For long processes where your context is tight, use `low_size_context: True` (requires `analyze: True`): the full analysis is written to a versioned Markdown file on the server, and the call returns only the file path plus a short summary. Use `path_result` to pick a subdirectory of the server's results directory, and increase `revision` when re-running the same document version with corrected content.

    **Process:**

    *   The `sequentialthinking` tool will track your progress. Your thought is processed by the agent team: the Coordinator delegates sub-tasks to specialists (like Analyzer, Critic), and the Synthesizer returns their combined output, potentially including recommendations for revision or branching.
    *   Focus on insightful analysis, constructive critique (leading to potential revisions), and creative exploration (leading to potential branching).
    *   Actively reflect on the process. Linear thinking might be insufficient for complex problems.

    Proceed with the first thought based on these guidelines."""

    # FastMCP 4.x requires Message objects (or plain strings) here; the old
    # [{"description": ..., "messages": [...]}] shape raised TypeError at
    # render time. The description now lives on the @mcp.prompt decorator.
    return [
        Message(user_prompt_text, role="user"),
        Message(assistant_guidelines, role="assistant"),
    ]


@mcp.tool()
async def sequentialthinking(
    thought: str,
    thought_number: int,
    total_thoughts: int,
    next_thought_needed: bool,
    is_revision: bool = False,
    revises_thought: Optional[int] = None,
    branch_from_thought: Optional[int] = None,
    branch_id: Optional[str] = None,
    needs_more_thoughts: bool = False,
    session_id: Optional[str] = None,
    analyze: bool = True,
    path_result: Optional[str] = None,
    low_size_context: bool = False,
    revision: int = 1,
) -> str:
    """
    A detailed tool for dynamic and reflective problem-solving through thoughts.

    This tool helps analyze problems through a flexible thinking process that can adapt and evolve.
    Each thought can build on, question, or revise previous insights as understanding deepens.
    It uses a real PydanticAI multi-agent team to process each thought: a Coordinator delegates
    sub-tasks to specialists (Planner, Researcher, Analyzer, Critic, Synthesizer), and the
    Synthesizer produces the final cohesive response. The Researcher can search the web
    (Exa / DuckDuckGo) when its sub-task requires external information.

    When to use this tool:
    - Breaking down complex problems into manageable steps.
    - Planning and design processes requiring iterative refinement and revision.
    - Complex analysis where the approach might need course correction based on findings.
    - Problems where the full scope or optimal path is not clear initially.
    - Situations requiring a multistep solution with context maintained across steps.
    - Tasks where focusing on relevant information and filtering out noise is crucial.
    - Developing and verifying solution hypotheses through a chain of reasoning.

    Key features & usage guidelines:
    - The process is driven by the caller (e.g., an LLM) making sequential calls to this tool.
    - Pass a stable `session_id` for the whole thinking process: revision and branch
      lookups only see thoughts recorded under the same session, so concurrent
      clients never see each other's reasoning. When omitted, the `X-Session-Id`
      request header is used, then a shared default session.
    - Start with an initial estimate for `total_thoughts`, but adjust it dynamically via subsequent calls if needed.
    - Use `is_revision=True` and `revises_thought` to explicitly revisit and correct previous steps.
    - Use `branch_from_thought` and `branch_id` to explore alternative paths or perspectives.
    - If the estimated `total_thoughts` is reached but more steps are needed, set `needs_more_thoughts=True` on the *last* thought within the current estimate to signal the need for extension.
    - Express uncertainty and explore alternatives within the `thought` content.
    - Generate solution hypotheses within the `thought` content when appropriate.
    - Verify hypotheses in subsequent `thought` steps based on the reasoning chain.
    - The caller should repeat the process, calling this tool for each step, until a satisfactory solution is reached.
    - Set `next_thought_needed=False` only when the caller determines the process is complete and a final answer is ready.

    Parameters:
        thought (str): The content of the current thinking step. This can be an analytical step,
                       a plan, a question, a critique, a revision, a hypothesis, or verification.
                       Make it specific enough to imply the desired action.
        thought_number (int): The sequence number of this thought (>=1). Can exceed initial `total_thoughts`
                             if the process is extended.
        total_thoughts (int): The current *estimate* of the total thoughts required for the process.
                             This can be adjusted by the caller in subsequent calls. Values below 5
                             are raised to 5 (the enforced minimum), and the response says so.
        next_thought_needed (bool): Indicates if the caller intends to make another call to this tool
                                  after the current one. Set to False only when the entire process is deemed complete.
        is_revision (bool, optional): True if this thought revises or corrects a previous thought. Defaults to False.
        revises_thought (int, optional): The `thought_number` of the thought being revised, required if `is_revision` is True.
                                        Must be less than the current `thought_number`.
        branch_from_thought (int, optional): The `thought_number` from which this thought branches to explore an alternative path.
                                           Defaults to None.
        branch_id (str, optional): A unique identifier for the branch being explored, required if `branch_from_thought` is set.
                                 Defaults to None.
        needs_more_thoughts (bool, optional): Set to True on a thought if the caller anticipates needing more
                                             steps beyond the current `total_thoughts` estimate *after* this thought.
                                             Defaults to False.
        session_id (str, optional): Identifier isolating this thinking process's thought history from
                                    other clients and sessions. Revisions and branches look up their
                                    target thoughts within the same session only. When omitted, the
                                    server falls back to the `X-Session-Id` request header, then to a
                                    single shared default session. Pass a stable unique value for the
                                    whole thinking process. Defaults to None.
        analyze (bool, optional): When True (default), the thought is processed by the full agent
                                  team (Coordinator, specialists, Synthesizer, optional web research)
                                  at a cost of roughly 2-7+ LLM calls per thought. When False, the
                                  thought is only recorded and cheap progress guidance is returned
                                  with zero LLM calls — use for simple linear tracking or cost
                                  control. Defaults to True.
        path_result (str, optional): Where result files are written: a subdirectory relative to
                                     the server's results directory, or an absolute path inside
                                     it. Only used when `low_size_context=True` and `analyze=True`.
                                     Writes are confined to the server's results directory; paths
                                     escaping it are rejected. Defaults to None (results
                                     directory root).
        low_size_context (bool, optional): When True (with `analyze=True`), the full analysis is
                                           written to a versioned Markdown file under the results
                                           directory and this call returns only the file path plus
                                           the Synthesizer's short summary — keeping the caller's
                                           context small in long processes. The file contains the
                                           input thought, the delegation, every specialist finding,
                                           and the full synthesis. Defaults to False.
        revision (int, optional): Document version of the result file (>= 1); it appears in the
                                  filename (`<timestamp>-<session>-version-<N>.md`, where
                                  `<session>` is the sanitized session key) and in the file
                                  header. Bump it when re-running the same document with
                                  corrected content. Only used with `low_size_context=True`.
                                  Defaults to 1.

    Returns:
        str: The team's synthesized response for the current `thought` (produced by the
             Synthesizer from the specialists' contributions), followed by guidance for the
             caller on potential next steps (e.g., suggestions for revision or branching).
             The caller uses this response to formulate the *next* thought.
             With `analyze=False`, returns cheap progress guidance instead (no team call).
             With `low_size_context=True`, returns `Path: <file>` and
             `Summary: <short summary>` instead of the full response.
             On invalid input or processing failure, the call is reported as a tool
             error (isError=True) rather than returned as normal content.
    """
    global app_context

    # `revision` is not a ThoughtData field, so validate it here. This must
    # happen before the main try block: there, a ToolError would be masked by
    # the generic exception handler below.
    if revision < 1:
        raise ToolError(
            f"revision must be >= 1 (got {revision}); it is the document "
            "version number of the result file."
        )

    # Initialize application context if not already initialized
    if not app_context:
        settings.logger_team.info("Initializing application resources...")
        try:
            team = create_sequential_thinking_team()
            app_context = AppContext(team=team)
            provider = settings.llm_provider
            settings.logger_team.info(
                f"Agent team initialized directly using provider: {provider}."
            )
        except Exception as e:
            settings.logger_team.critical(
                f"Failed to initialize Pydantic team during tool call: {e}",
                exc_info=True,
            )
            raise ToolError(
                "Critical Error: Application context not available and "
                f"re-initialization failed: {e}"
            ) from e

    try:
        # --- Initial Validation and Adjustments ---
        current_input_thought = ThoughtData(
            thought=thought,
            thought_number=thought_number,
            total_thoughts=total_thoughts,  # Pydantic validator handles minimum now
            next_thought_needed=next_thought_needed,
            is_revision=is_revision,
            revises_thought=revises_thought,
            branch_from_thought=branch_from_thought,
            branch_id=branch_id,
            needs_more_thoughts=needs_more_thoughts,
        )

        # Use the validated/adjusted value from the instance
        adjusted_total_thoughts = current_input_thought.total_thoughts

        # The validator silently raises total_thoughts to the enforced minimum;
        # surface the adjustment to the caller instead of letting them discover
        # it downstream.
        clamp_note = ""
        if total_thoughts < adjusted_total_thoughts:
            clamp_note = (
                f"\n\nNote: total_thoughts was raised from {total_thoughts} to "
                f"{adjusted_total_thoughts} (the enforced minimum of "
                f"{ThoughtData.MIN_TOTAL_THOUGHTS})."
            )

        # Adjust next_thought_needed based on validated total_thoughts
        adjusted_next_thought_needed = current_input_thought.next_thought_needed
        if (
            current_input_thought.thought_number >= adjusted_total_thoughts
            and not current_input_thought.needs_more_thoughts
        ):
            adjusted_next_thought_needed = False

        session_key = resolve_session_key(session_id)

        # --- Logging and History Update ---
        log_prefix = "--- Received Thought ---"
        if current_input_thought.is_revision:
            log_prefix = f"--- Received REVISION Thought (revising #{current_input_thought.revises_thought}) ---"
        elif current_input_thought.branch_from_thought is not None:
            log_prefix = f"--- Received BRANCH Thought (from #{current_input_thought.branch_from_thought}, ID: {current_input_thought.branch_id}) ---"

        formatted_log_thought = format_thought_for_log(current_input_thought)
        settings.logger_team.info(
            f"\n{log_prefix} [session: {session_key}]\n{formatted_log_thought}\n"
        )

        # Add the *validated* thought to this session's history
        await session_store.add_thought(session_key, current_input_thought)

        if not analyze:
            # Quick mode: the thought is recorded above; return cheap progress
            # guidance without any agent-team LLM calls.
            settings.logger_team.info(
                f"Quick mode: thought #{current_input_thought.thought_number} "
                f"recorded for session '{session_key}' without team analysis."
            )
            # low_size_context is an analysis-mode feature (decision D2): the
            # file feature is not silently skipped.
            quick_mode_note = (
                "\n\nNote: low_size_context requires analyze=True; "
                "no result file was written."
                if low_size_context
                else ""
            )
            return (
                build_quick_mode_response(
                    current_input_thought, adjusted_next_thought_needed, session_key
                )
                + clamp_note
                + quick_mode_note
            )

        # --- Process Thought with Team (Coordinate Mode) ---
        settings.logger_team.info(
            f"Passing thought #{current_input_thought.thought_number} to the Coordinator..."
        )

        input_prompt = f"Process Thought #{current_input_thought.thought_number}:\n"
        # Set when a revision/branch target is absent from this session's
        # history: the team still runs, but the caller must know the original
        # text was not available.
        missing_target_note = ""
        if (
            current_input_thought.is_revision
            and current_input_thought.revises_thought is not None
        ):
            # Find the original thought text within this session's history.
            # Validation guarantees revises_thought < thought_number, so the
            # current thought (already appended) can never match the target.
            original_thought = await session_store.find_thought(
                session_key, current_input_thought.revises_thought
            )
            original_thought_text = (
                original_thought.thought
                if original_thought is not None
                else "Unknown Original Thought"
            )
            if original_thought is None:
                missing_target_note = (
                    f"\n\nWarning: thought #{current_input_thought.revises_thought} "
                    "was not found in this session's history; the revision was "
                    "processed without the original text."
                )
            input_prompt += f'**This is a REVISION of Thought #{current_input_thought.revises_thought}** (Original: "{original_thought_text}").\n'
        elif (
            current_input_thought.branch_from_thought is not None
            and current_input_thought.branch_id is not None
        ):
            # Find the branching point thought text within this session's
            # history (branch_from_thought < thought_number, same guarantee).
            branch_point_thought = await session_store.find_thought(
                session_key, current_input_thought.branch_from_thought
            )
            branch_point_text = (
                branch_point_thought.thought
                if branch_point_thought is not None
                else "Unknown Branch Point"
            )
            if branch_point_thought is None:
                missing_target_note = (
                    f"\n\nWarning: thought #{current_input_thought.branch_from_thought} "
                    "was not found in this session's history; the branch was "
                    "processed without the original text."
                )
            input_prompt += f'**This is a BRANCH (ID: {current_input_thought.branch_id}) from Thought #{current_input_thought.branch_from_thought}** (Origin: "{branch_point_text}").\n'

        input_prompt += f'\nThought Content: "{current_input_thought.thought}"'

        # Call the team's arun method. The coordinator agent will handle it.
        try:
            team_run = await app_context.team.arun(input_prompt)
        except asyncio.CancelledError:
            settings.logger_team.warning(
                f"Tool call cancelled while processing thought "
                f"#{current_input_thought.thought_number}."
            )
            raise

        team_response = team_run.synthesis.full

        settings.logger_team.info(
            f"Team finished processing thought #{current_input_thought.thought_number}."
        )
        settings.logger_team.debug(f"Team Raw Response:\n{team_response}")

        # --- Guidance for Next Step ---
        if not adjusted_next_thought_needed:
            guidance = (
                "\n\nThis is the final thought. Review the team's final synthesis."
            )
        else:
            guidance = (
                "\n\nGuidance for next step:"
                "\n- **Revision/Branching:** Look for 'RECOMMENDATION: Revise thought #X...' "
                "or 'SUGGESTION: Consider branching...' in the response. Use "
                "`is_revision=True`/`revises_thought=X` for revisions or "
                "`branch_from_thought=Y`/`branch_id='...'` for branching accordingly."
                "\n- **Next Thought:** Based on the team's response, formulate the next "
                "logical thought, addressing any points raised."
            )

        if low_size_context:
            # File-output mode: write the full analysis artifact under the
            # results directory, record its path on the session record, and
            # return only the path plus the Synthesizer's short summary.
            directory = resolve_results_dir(path_result)
            markdown = build_result_markdown(
                thought=current_input_thought,
                team_run=team_run,
                session_key=session_key,
                revision=revision,
                path_result=path_result,
            )
            written_path = await write_result_file(
                directory, revision, markdown, session_key
            )
            await session_store.set_output_path(
                session_key,
                current_input_thought.thought_number,
                str(written_path),
            )
            settings.logger_team.info(
                f"Result file written for thought "
                f"#{current_input_thought.thought_number}: {written_path}"
            )
            return (
                f"Path: {written_path}\n"
                f"Summary: {team_run.synthesis.short_summary}"
                + guidance
                + clamp_note
                + missing_target_note
            )

        return team_response + guidance + clamp_note + missing_target_note

    except ValidationError as e:
        settings.logger_team.error(f"Validation Error processing tool call: {e}")
        # Raise so the result is flagged as a tool error (isError=True) and
        # the calling LLM can see and self-correct, instead of reading the
        # failure as normal tool content. Validation messages describe the
        # *caller's* input, so they are safe (and useful) to surface verbatim.
        raise ToolError(f"Input validation failed: {e}") from e
    except ToolError:
        # Intentional caller-facing failures raised inside the handler (path
        # confinement, result-file write) keep their specific message.
        raise
    except Exception as e:
        settings.logger_team.exception("Error processing tool call")
        # Internal exception text may contain paths, credentials fragments, or
        # stack details: keep it in the server log, give the caller a generic
        # message.
        raise ToolError(
            "An unexpected error occurred while processing the thought. "
            "Full details were logged on the server."
        ) from e


# --- Result-file tools (versioning companion to low_size_context mode) ---


@mcp.tool()
async def list_results() -> str:
    """
    List the result files written by the sequentialthinking tool's
    low_size_context mode.

    Use this to discover which analysis artifacts exist on the server, then
    fetch one with read_result. Paths are relative to the server's results
    directory; files are listed newest first. Only files under the results
    directory are visible — access is confined to it.
    """
    entries = await asyncio.to_thread(list_result_files)
    base = results_base()
    if not entries:
        return f"Results directory '{base}' is empty — no result files yet."
    lines = [f"Results directory: {base}", f"{len(entries)} file(s), newest first:"]
    for relative_path, size, mtime in entries:
        when = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        lines.append(f"{relative_path} ({size} bytes, modified {when})")
    return "\n".join(lines)


@mcp.tool()
async def read_result(filename: str) -> str:
    """
    Read one result file: a Markdown analysis artifact written by
    low_size_context mode, or a .diff file generated by save_revision.

    Parameters:
        filename (str): The file's path, relative to the server's results
                         directory (subdirectories allowed, e.g.
                         'proj-a/20260101120000-proj-42-version-1.md') or
                         absolute inside it. Must have a .md or .diff
                         extension.

    Returns:
        str: The file's full text content. On an unknown file, a path
             escaping the results directory, or a disallowed extension, the
             call is reported as a tool error (isError=True).
    """
    path = resolve_result_file(filename, READABLE_SUFFIXES)
    return await asyncio.to_thread(read_result_text, path)


@mcp.tool()
async def save_revision(
    filename: str, content: str, revision: Optional[int] = None
) -> str:
    """
    Save a new version of an existing result document — the revision-history
    primitive for low_size_context workflows.

    Writes '<name>-version-<N+1>.md' beside the source file (or the explicit
    'revision' given). The source file is NEVER modified or deleted: revision
    history is additive. When the content differs, a unified diff of the
    change is written alongside the new version ('<new-name>.diff') so the
    change can be reviewed without re-reading both documents.

    This is write-only by design: there is no tool to overwrite, delete, or
    apply a diff to an existing file.

    Parameters:
        filename (str): The existing versioned result file to revise; its
                         name must match '<name>-version-<N>.md'.
        content (str): The full new content of the document.
        revision (int, optional): Explicit version number for the new file
                                  (>= 1). Defaults to the source's version
                                  number + 1.

    Returns:
        str: The path of the new version, plus the diff path when one was
             generated (never when the content is identical). On an unknown
             source, an escaping path, or an invalid revision number, the
             call is reported as a tool error (isError=True).
    """
    source = resolve_result_file(filename, frozenset({".md"}))
    new_path, diff_path = await save_revision_file(source, content, revision)
    lines = [f"Saved new version: {new_path}"]
    if diff_path is not None:
        lines.append(f"Diff: {diff_path}")
    else:
        lines.append("Content is identical to the source — no diff generated.")
    return "\n".join(lines)


# Mount the MCP app as a sub-application
mcp_app = mcp.http_app(path="/", stateless_http=True)


# Initialize FastAPI =========================================
@asynccontextmanager
async def app_lifespan(the_app: FastAPI) -> AsyncIterator[None]:
    """Manages the application lifecycle.

    Builds the agent team at startup and verifies that every sub-agent uses
    the LLM configured in the environment (or .env file): first a static
    configuration check, then a minimal live completion per distinct model.
    A failing check prevents the server from serving.
    """
    global app_context
    settings.logger_fastapi.info(f"Application starting on port {settings.port}")
    settings.logger_fastapi.info("Initializing application resources...")
    try:
        team = create_sequential_thinking_team()
        llm.validate_agent_llm_access(team.llm_entries)
        settings.logger_fastapi.info(
            "Sub-agent LLM access validated: every agent uses the configured provider."
        )
        if settings.skip_startup_llm_check:
            settings.logger_fastapi.info(
                "SKIP_STARTUP_LLM_CHECK is set — skipping the live LLM probe."
            )
        else:
            probed = await llm.probe_llm_access(team.llm_entries)
            settings.logger_fastapi.info(
                f"Live LLM probe succeeded for model(s): {', '.join(probed)}."
            )
        app_context = AppContext(team=team)
    except Exception as e:
        settings.logger_fastapi.critical(
            f"Failed to initialize the agent team during lifespan setup: {e}",
            exc_info=True,
        )
        raise

    try:
        yield
    finally:
        settings.logger_fastapi.info("Shutting down application resources...")
        app_context = None


app = FastAPI(
    title="hf-mcp-sequential-thinking",
    version=version,
    description="Leverages an LLM to sequential thinking",
    lifespan=combine_lifespans(app_lifespan, mcp_app.lifespan),
    openapi_url="/mcp/openapi.json",
)

# CORS middleware: MCP clients (including browser-based ones such as OpenWebUI)
# connect from arbitrary local origins, so the policy is permissive. The session
# header must be exposed for MCP streamable-HTTP session handling.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id", "mcp-session-id"],
)


# Mount the FastMCP app to the FastAPI app
app.mount("/mcp-server", mcp_app, "mcp")


# add a log middleware
@app.middleware("http")
async def log_middleware(request: Request, call_next):
    req_id = str(uuid.uuid4())
    request.state.req_id = req_id

    #### request ####
    try:
        raw_body = await request.body()
        try:
            request.state.body = json.loads(raw_body or "{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Logging must never fail the request over an unparseable body:
            # the MCP stack parses bodies itself. Record None here and log a
            # truncated hint instead of erroring out with a 500.
            settings.logger_fastapi.warning(
                f"[{req_id}] Unparseable request body ({len(raw_body)} bytes); "
                f"start: {raw_body[:200]!r}"
            )
            request.state.body = None
        log_request(request)
    except Exception:
        # Request logging is diagnostic only; never break the pipeline over it.
        settings.logger_fastapi.exception(f"[{req_id}] Request logging failed")

    #### response ####
    try:
        response = await call_next(request)
    except HTTPException:
        # Let HTTP errors (404, 405, ...) keep their real status codes.
        raise
    except Exception:
        settings.logger_fastapi.error(
            f"[{req_id}] Unhandled error while processing the request",
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail="ERR_UNEXPECTED")

    if response.headers.get("content-type") == "application/json":
        response_body = [chunk async for chunk in response.body_iterator]
        response.body_iterator = iterate_in_threadpool(iter(response_body))
    return response


# Add response on OPTIONS for openapi_url, workaround for support openwebui
@app.options("/mcp-server/openapi.json")
async def options_openapi(request: Request):
    # Customize the response for the OPTIONS method
    response = {
        "method": "OPTIONS",
        "allowed_methods": ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
        "description": "Custom OPTIONS response for /openapi.json",
    }
    return JSONResponse(content=response)


# Define FastAPI routes
@app.get("/")
async def root() -> dict[str, str]:
    """Root endpoint showing service information."""
    return {
        "service": "Highfeature Sequential Thinking MCP Service",
        "version": version,
        "status": "running",
    }


@app.get("/health-check")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"Version": version}
