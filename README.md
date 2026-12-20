# Sequential Thinking Multi-Agent System (MAS)

VERSION: 1.0.0 (see Release Notes at the end of this document)

[![Python Version](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Framework](https://img.shields.io/badge/framework-pydantic--ai-black?logo=pydantic)](https://ai.pydantic.dev/)
[![MCP](https://img.shields.io/badge/protocol-MCP-green)](https://modelcontextprotocol.io/)

This project implements an advanced sequential thinking process using a **Multi-Agent System (MAS)** built with the **PydanticAI** framework and served via **FastMCP**. It represents a significant evolution from simpler state-tracking approaches by leveraging coordinated, specialized agents for deeper analysis and problem decomposition.

## Overview

This server provides a sophisticated `sequentialthinking` tool designed for complex problem-solving. Unlike [its predecessor](https://github.com/modelcontextprotocol/servers/tree/main/src/sequentialthinking), this version utilizes a true Multi-Agent System (MAS) architecture where:

- **A Coordinating Agent** analyzes each incoming thought and returns a structured **delegation plan**.
- **Specialized Agents** (Planner, Researcher, Analyzer, Critic, Synthesizer) execute the delegated sub-tasks with real LLM calls.
- Incoming thoughts are actively **processed, analyzed, and synthesized** by the agent team, not just logged.
- The system supports complex thought patterns, including **revisions** of previous steps and **branching** to explore alternative paths.
- **Session isolation:** thought history is scoped per session (`session_id` parameter / `X-Session-Id` header), so concurrent clients never see each other's reasoning.
- **Result files:** `low_size_context` mode writes the full analysis to versioned Markdown artifacts and returns only a path plus a short summary; companion tools list, read, and save new revisions.
- The Researcher has **real web-search tools** (Exa and/or DuckDuckGo) for dynamic information gathering.
- A **startup check** guarantees that every sub-agent is actually wired to the LLM configured in the environment (`.env`).
- Robust **Pydantic** validation ensures data integrity for thought steps.
- Detailed **logging** tracks the process, with sensitive-data masking.

The goal is to achieve a higher quality of analysis and a more nuanced thinking process than possible with a single agent or simple state tracking by harnessing the power of specialized roles working collaboratively.

## Key Differences from the Original Version (TypeScript)

This Python/PydanticAI implementation marks a fundamental shift from the original TypeScript version:

| Feature/Aspect           | Python/PydanticAI Version (Current)                             | TypeScript Version (Original)            |
| :----------------------- | :-------------------------------------------------------------- | :--------------------------------------- |
| **Architecture**         | **Multi-Agent System (MAS)**; active processing by a team.      | **Single Class State Tracker**; passive. |
| **Intelligence**         | **Distributed Agent Logic**; embedded in specialized agents.    | **External LLM Only**; no internal role. |
| **Processing**           | **Active Analysis & Synthesis**; agents *act* on the thought.   | **Passive Logging**; merely recorded it. |
| **Frameworks**           | **PydanticAI (MAS) + FastMCP (Server)**.                        | **MCP SDK only**.                        |
| **Coordination**         | **Explicit Delegation Plan** (structured output).               | **None**; no coordination concept.       |
| **Validation**           | **Pydantic Schema Validation**.                                 | **Basic Type Checks**.                   |
| **External Tools**       | **Integrated (Exa + DuckDuckGo via Researcher)**.               | **None**.                                |
| **Logging**              | **Structured Python Logging (files + console), masked**.        | **Console Logging with Chalk**.          |
| **Language & Ecosystem** | **Python**; leverages the Python AI/ML ecosystem.               | **TypeScript/Node.js**.                  |

In essence, the system evolved from a passive thought *recorder* to an active thought *processor* powered by a collaborative team of AI agents.

## How It Works

1. **Initiation:** An external LLM uses the `sequential-thinking` prompt to define the problem and initiate the process.
2. **Tool Call:** The LLM calls the `sequentialthinking` tool with the first (or subsequent) thought, structured according to the `ThoughtData` Pydantic model.
3. **Validation & Logging:** The tool validates the input with Pydantic, logs it, and appends it to the session's bounded history (`SessionStore`, scoped by `session_id`).
4. **Coordinator Delegation:** The thought (plus revision/branch context) is passed to `Team.arun`. The **Coordinator** — built with the *team* model — returns a structured `DelegationPlan`: which specialists handle which sub-task, or an empty plan.
5. **Specialist Execution:** Each delegated specialist runs its sub-task in order, using its role prompt, the *agent* model, and (for the Researcher) real web-search tools.
6. **Synthesis:** The **Synthesizer** combines the thought and all specialist findings into one cohesive response, ending with actionable guidance (`RECOMMENDATION: Revise thought #X...` or `SUGGESTION: Consider branching...`).
7. **Return Value:** The tool returns a **plain-text string**: the team's synthesized response followed by guidance for the caller's next step — or, in `low_size_context` mode, the result-file path plus a short summary.
8. **Iteration:** The calling LLM formulates the next `sequentialthinking` call based on the response, potentially triggering revisions or branches.

## Token Consumption Warning

⚠️ **High Token Usage:** Due to the Multi-Agent System architecture, this tool consumes significantly **more tokens** than single-agent alternatives. Each `sequentialthinking` call triggers at least:

- one Coordinator call (delegation plan),
- one call per delegated specialist (up to five),
- one final Synthesizer call.

That is 2–7+ LLM calls per thought step (potentially 3–6x or more the tokens of a single-agent approach). This tool prioritizes **analysis depth and quality** over token efficiency. Budget accordingly.

## Prerequisites

- Python 3.11+ (3.13 recommended; pinned via `.python-version` and used in Docker)
- `uv` package manager
- Access to at least one compatible LLM endpoint:

| Provider     | Base URL default              | API key                              | Notes                                          |
| :----------- | :---------------------------- | :----------------------------------- | :--------------------------------------------- |
| `strata`     | `http://127.0.0.1:8080/v1`    | Optional (`STRATA_API_KEY`)          | **Primary provider**: self-hosted, OpenAI-compatible |
| `ollama`     | `http://127.0.0.1:11434/v1`   | None                                 | Fully local; code default when unset           |
| `deepseek`   | `https://api.deepseek.com`    | Required (`DEEPSEEK_API_KEY`)        |                                                |
| `groq`       | `https://api.groq.com/openai/v1` | Required (`GROQ_API_KEY`)        |                                                |
| `openrouter` | `https://openrouter.ai/api/v1` | Required (`OPENROUTER_API_KEY`)    |                                                |

- Exa API key — only if `WEB_SEARCH_TOOL` includes `exa` (DuckDuckGo needs no key).

## Configuration

Configuration comes from environment variables and/or the `.env` file at the repository root (loaded automatically at startup; real environment variables take precedence). Copy `.env.example` to `.env` and adapt it.

Every provider exposes the same four variables (example for `strata`):

| Variable                   | Meaning                                             |
| :------------------------- | :-------------------------------------------------- |
| `STRATA_BASE_URL`          | OpenAI-compatible endpoint                          |
| `STRATA_API_KEY`           | API key (optional for strata/ollama)                |
| `STRATA_TEAM_MODEL_ID`     | Model used by the Coordinator                       |
| `STRATA_AGENT_MODEL_ID`    | Model used by the specialists (fixed the legacy `STRATAK_` typo) |

Other variables:

| Variable                  | Default  | Meaning                                                        |
| :------------------------ | :------- | :------------------------------------------------------------- |
| `LLM_PROVIDER`            | `ollama` | `strata`, `ollama`, `deepseek`, `groq` or `openrouter`         |
| `WEB_SEARCH_TOOL`         | `both`   | `exa`, `duckduckgo` or `both` (legacy `ExaTools`/`DuckDuckGoTools` accepted) |
| `EXA_API_KEY`             | —        | Required only when the search mode includes `exa`              |
| `PORT`                    | `8090`   | Server port the Docker image binds; project standard: `19110`  |
| `DEBUG`                   | `False`  | Verbose logging                                                |
| `LOG_FOLDER`              | `logs`   | Log directory                                                  |
| `RESULTS_DIR`             | `results`| Where `low_size_context` result files are written; every write is confined to this directory |
| `MAX_THOUGHTS_PER_SESSION`| `200`   | Per-session thought history bound (oldest thoughts dropped first) |
| `MAX_SESSIONS`            | `1000`  | Sessions retained in memory (least-recently-used evicted first) |
| `SKIP_STARTUP_LLM_CHECK`  | `False`  | `true` skips only the live LLM probe (see below)               |
| `LLM_PROBE_TIMEOUT_SECONDS` | `60`   | Timeout of the startup live probe                              |

**Model selection tips:** the `TEAM_MODEL_ID` (Coordinator) benefits from strong reasoning and delegation ability; the `AGENT_MODEL_ID` (specialists) handles focused sub-tasks and can be faster/cheaper. They may be the same model.

### Startup LLM Access Check

At startup the server verifies that **every sub-agent uses the LLM configured in the environment**:

1. **Static validation** — each agent's model ID, provider and endpoint are compared against the configuration (`llm.validate_agent_llm_access`).
2. **Live probe** — one minimal completion per distinct model (`llm.probe_llm_access`), proving the endpoint is actually reachable.

A failing check prevents the server from serving (fail-fast). Set `SKIP_STARTUP_LLM_CHECK=true` to skip only the live probe (offline development, unit tests).

## MCP Server Configuration (Client-Side)

The server exposes MCP over **streamable-HTTP** at `/mcp-server/`. For HTTP connections, add the URL directly to your MCP client — the server reads its own configuration (no `env` needed client-side):

```json
{
    "mcpServers": {
        "hf-mcp-sequential-thinking": {
            "disabled": false,
            "type": "streamable-http",
            "url": "http://localhost:19110/mcp-server/",
            "alwaysAllow": []
        }
    }
}
```

If your MCP client launches the server process itself (stdio-style configs), put the configuration in the client's `env` section instead (`LLM_PROVIDER`, provider keys/model IDs, `EXA_API_KEY`, ...).

## Installation & Setup

1. **Clone the repository:**

    ```bash
    git clone https://github.com/highfeature/hf-mcp-server-mas-sequential-thinking.git
    cd hf-mcp-server-mas-sequential-thinking
    ```

2. **Configure the environment:**

    ```bash
    cp .env.example .env
    # then edit .env: LLM_PROVIDER, model IDs, API keys, WEB_SEARCH_TOOL...
    ```

3. **Install dependencies** (with [uv](https://docs.astral.sh/uv/)):

    ```bash
    uv sync            # creates .venv from uv.lock
    ```

## Usage

Run the server from the repository root (the `.env` file is loaded automatically):

```bash
uv run uvicorn src.main:app --port 19110           # standard port (PORT in .env)
uv run uvicorn src.main:app --reload --port 19110  # development (auto-reload)
```

Endpoints (port `19110` — the `PORT` standard used everywhere below):

| URL                     | Purpose                                  |
| :---------------------- | :--------------------------------------- |
| `/`                     | Service info (name, version, status)     |
| `/health-check`         | Health check (used by Docker)            |
| `/mcp-server/`          | MCP endpoint (streamable-HTTP)           |
| `/mcp/openapi.json`     | OpenAPI schema                           |
| `/docs`                 | Swagger UI                               |

### `sequentialthinking` Tool Parameters

The tool expects arguments matching the `ThoughtData` Pydantic model:

```python
# Simplified representation from src/sequential_thinking/models.py
class ThoughtData(BaseModel):
    thought: str                            # Content of the current thought/step
    thought_number: int                     # Sequence number (>=1)
    total_thoughts: int                     # Estimated total steps (values <5 are raised to 5)
    next_thought_needed: bool               # Is another step required after this?
    is_revision: bool = False               # Is this revising a previous thought?
    revises_thought: Optional[int] = None   # If is_revision, which thought number?
    branch_from_thought: Optional[int] = None # If branching, from which thought?
    branch_id: Optional[str] = None         # Unique ID for the new branch
    needs_more_thoughts: bool = False       # Signal if the estimate is too low
    output_path: Optional[str] = None       # Server-managed: result file written in low_size_context mode
```

Plus control parameters (not part of `ThoughtData`):

| Parameter           | Default            | Meaning                                                                                                                                                                                                                              |
| :------------------ | :----------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `session_id`        | shared default     | Isolates this thinking process's history from other clients; revision/branch lookups see only the same session. When omitted, the `X-Session-Id` request header is used, then a shared default session. Pass a stable value for the whole process. |
| `analyze`           | `True`             | `False` records the thought and returns cheap progress guidance with **zero LLM calls** (quick mode, for simple linear tracking or cost control).                                                                                    |
| `path_result`       | results dir root   | Where result files are written: relative to `RESULTS_DIR` or absolute inside it. Only used with `low_size_context=True` and `analyze=True`; writes are confined to `RESULTS_DIR`.                                                       |
| `low_size_context`  | `False`            | Writes the full analysis to a versioned Markdown file and returns only the file path plus a short summary (see below). Requires `analyze=True`.                                                                                       |
| `revision`          | `1`                | Document version of the result file (>= 1): `<timestamp>-<session>-version-<N>.md`. The version is the *document's*, not the server's (which appears in the file header). Bump it when re-running the same document with corrected content. |

### Tool Response Format

The tool returns a **plain-text string** (not JSON), consisting of two parts:

1. **The team's synthesized response** for the current thought — the Coordinator's delegation, the specialists' findings, and the Synthesizer's cohesive output. It may contain `RECOMMENDATION: Revise thought #X...` or `SUGGESTION: Consider branching...` markers.
2. **Guidance for the next step**, appended by the tool:

```text
<team synthesis for this thought>

Guidance for next step:
- **Revision/Branching:** Look for 'RECOMMENDATION: Revise thought #X...' or
  'SUGGESTION: Consider branching...' in the response. Use
  `is_revision=True`/`revises_thought=X` for revisions or
  `branch_from_thought=Y`/`branch_id='...'` for branching accordingly.
- **Next Thought:** Based on the team's response, formulate the next
  logical thought, addressing any points raised.
```

When the process is complete (`next_thought_needed=False`), the guidance instead states that this is the final thought.

With `low_size_context=True` (and `analyze=True`), the full response is written to a Markdown file and the tool returns only:

```text
Path: /app/results/20261218145535-proj-42-version-1.md
Summary: <the Synthesizer's 2-3 sentence distillation>

Guidance for next step: ...
```

On invalid input or processing failure, the call is reported as an MCP tool error (`isError=True`) rather than returned as normal content, so the calling LLM can see the failure and correct its input.

### Result Files & Versioning Tools

`low_size_context` mode writes Markdown artifacts under `RESULTS_DIR` (default `results/`; in Docker, a bind-mounted host volume). Each file's header records the server version, timestamp, session, and revision/branch context; the body holds the input thought, the Coordinator's delegation, every specialist finding, the full synthesis, and the short summary. Filenames are `<yyyymmddhhmmss>-<session>-version-<N>.md`: `<session>` is the sanitized session key (artifacts of one thinking process are easy to spot; the exact key is recorded in the file header), and `N` is the caller-supplied document `revision`.

Three companion tools manage the artifacts — all confined to `RESULTS_DIR` (the server has no authentication, so confinement is mandatory; it limits *where* files can be touched, not *who* can call):

| Tool                                     | Purpose                                                                                                                                                                                                                                                          |
| :--------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `list_results()`                         | Lists result files recursively, newest first (relative paths, sizes, modification times).                                                                                                                                                                        |
| `read_result(filename)`                  | Full text of one `.md` artifact or `.diff` file (relative to `RESULTS_DIR`, or absolute inside it).                                                                                                                                                             |
| `save_revision(filename, content, revision=None)` | Writes `<name>-version-<N+1>.md` beside the source (or the explicit `revision`) and generates a unified diff alongside (`<new-name>.diff`) when the content changed. **Write-only by design:** the source is never modified or deleted, and no overwrite, delete, or diff-apply primitive exists — revision history is additive. |

## Logging

- Rotating files under `logs/` (configurable via `LOG_FOLDER`): `sequential_thinking.log`, `sequential_thinking_access.log`, `sequential_thinking_errors.log` (10 MB × 5 backups each).
- Console output for access and team logs.
- Sensitive data (API keys, tokens) is masked by a logging filter.
- `DEBUG=True` raises file log levels to DEBUG and enables agent-level debug output.

## Development

```bash
uv sync                      # installs dependencies incl. the dev group
uv run pytest                # offline test suite (no network, no API keys)
uv run pytest -m integration # opt-in: live LLM + search provider tests
uv run ruff check . --fix    # lint
uv run ruff format .         # format
uv run pyright               # type check
pre-commit run --all-files   # all hooks (ruff, pyright, prettier, pyproject)
```

The offline suite covers settings resolution, the provider registry, the startup LLM access validation, the delegation pipeline (via pydantic-ai's `TestModel`) and the MCP tool end-to-end. The integration suite (`-m integration`) exercises the configured LLM and search providers for real — make sure the endpoint in `.env` is reachable first.

Debug interactively with [MCP Inspector](https://modelcontextprotocol.io/docs/tools/inspector):

```bash
npx @modelcontextprotocol/inspector
```

Open the URL printed by the inspector, select Transport type **Streamable HTTP**, URL `http://127.0.0.1:19110/mcp-server/`, click **Connect**, then use the **Tools** tab to call `sequentialthinking` (e.g. thought "I need to test hf-mcp-sequential-thinking", `thought_number: 1`, `total_thoughts: 5`, `next_thought_needed: true`).

## Docker

### Quick start

The `.env` file is **not** baked into the image — configuration is injected at runtime by docker compose (`env_file`). The compose files run the container in **host networking** mode (see "Why host networking?" below), so the service binds directly on the host at `PORT` (19110) and there is no port mapping.

```bash
# Development (logs and results bind-mounted from ./logs and ./results)
docker compose -f docker-compose-dev.yaml up -d --build

# Production (logs under /home/a/docker-data/MCP/hf-mcp-sequential-thinking/logs,
# results under /home/a/docker-data/hf/mcp-sequential-thinking)
docker compose -f docker-compose-prod.yaml up -d --build
```

Or with plain docker (also host networking, since a bridge-networked container cannot reach a loopback-bound Strata):

```bash
docker build --target runtime -t hf-mcp-sequential-thinking .
docker run -d --rm \
  --name hf-mcp-sequential-thinking \
  --network host \
  --env-file .env \
  -v ./logs:/app/logs \
  -v ./results:/app/results \
  hf-mcp-sequential-thinking
```

Then verify in your browser or shell:

```text
http://127.0.0.1:19110/                # service info
http://127.0.0.1:19110/health-check    # {"Version":"1.0.0"}
http://127.0.0.1:19110/mcp/openapi.json
http://127.0.0.1:19110/docs            # Swagger UI
```

### Rebuild the Docker container from scratch

The runtime image is fully self-contained: dependencies are installed from `uv.lock` at build time (`uv sync --frozen`), and no `.env` or source code from a previous build is reused. To rebuild everything from zero:

```bash
# 1. Stop and remove the container.
docker compose -f docker-compose-prod.yaml down

# 2. ONE-TIME cleanup: remove the legacy named volume used by <=0.7.x compose
#    files. Compose prefixes declared volumes with the project name, so the
#    real volume is "hf-mcp-sequential-thinking_hf-mcp-sequential-thinking".
#    That volume was mounted over /app, and Docker populates a named volume
#    from the image only at FIRST creation — an existing volume silently
#    SHADOWS freshly built code (the "rebuild does nothing" trap). Current
#    compose files no longer create it.
docker volume rm hf-mcp-sequential-thinking_hf-mcp-sequential-thinking 2>/dev/null || true

# 3. Remove the old image (compose names it <project>-<service>) and rebuild
#    without cache.
docker rmi hf-mcp-sequential-thinking-server 2>/dev/null || true
docker compose -f docker-compose-prod.yaml build --no-cache --pull

# 4. Start and verify.
docker compose -f docker-compose-prod.yaml up -d
docker compose -f docker-compose-prod.yaml ps      # wait until "healthy"
curl -f http://127.0.0.1:19110/health-check
docker compose -f docker-compose-prod.yaml logs -f server
```

The startup logs must show the LLM access check passing, e.g.:

```text
Sub-agent LLM access validated: every agent uses the configured provider.
Live LLM probe succeeded for model(s): qwen4-35b-a3b-UD-Q4_K_XL-256K.
```

If the check fails, the container will not serve: fix the configuration (`LLM_PROVIDER`, `*_BASE_URL`, API keys in `.env`) and restart. Set `SKIP_STARTUP_LLM_CHECK=true` in `.env` only if you intentionally want the server up without the live probe.

### Why host networking?

Strata — the primary LLM provider — listens on `127.0.0.1:8080` **on the host**. A bridge-networked container cannot reach a loopback-bound host service: `host.docker.internal` maps to the Docker bridge gateway IP, not to the host's loopback, so connections time out. The startup LLM probe detects this and the server refuses to start (fail-fast, by design).

With `network_mode: host`, the container shares the host network namespace: `STRATA_BASE_URL=http://127.0.0.1:8080/v1` from `.env` works exactly as it does on the host, Strata stays loopback-only (no new LAN exposure), and the service binds directly on the host at `PORT` (19110) — so no `ports:` mapping is used. Host networking is Linux-only; this deployment is Linux.

The same applies to any other loopback-bound host LLM (e.g. Ollama at `http://127.0.0.1:11434/v1`). If your LLM endpoint listens on a non-loopback interface instead, you can switch the compose files back to bridge networking and drop `network_mode: host`.

### Future: running Strata as a container

If Strata is containerized in the future, the cleaner long-term topology is a shared user-defined bridge network (no published ports, no host networking):

1. Run the Strata container on a shared network (e.g. `hf-net`), binding `0.0.0.0:8080` **inside** its container (safe: an unpublished port is unreachable from the LAN).
2. In the compose file you use, replace `network_mode: host` with:

   ```yaml
   networks:
     - hf-net
   ```

   and declare the network at the bottom (mark it `external: true` if Strata's own compose project creates it). A commented template is included in both compose files.
3. Point the server at the Strata container:

   ```yaml
   environment:
     STRATA_BASE_URL: "http://<strata-container-name>:8080/v1"
   ```

4. Re-add a host-side port mapping if needed (e.g. `"127.0.0.1:19110:19110"` with `PORT=19110`, or `"127.0.0.1:19110:8090"` with the image default `PORT`).

Everything else (`.env`, healthcheck, startup probe) stays as-is — `STRATA_BASE_URL` and `PORT` are the only knobs.

## License

MIT, except that we do not authorize the use of this repository to train proprietary/closed-source LLMs; any unauthorized use is tacit agreement to pay $1,000,000 to the creators of this repository. Open-source LLMs may use it without restrictions.

## Release Notes

### 1.0.1

 - add creation of logs folder if it does not exist (for unitests, docker container managed that)

### 1.0.0

First stable release. Complete list of the server's functionality:

**Multi-agent thinking engine**

- The `sequentialthinking` tool processes every thought through a real PydanticAI agent team: a **Coordinator** returns a structured delegation plan, then the specialists (**Planner, Researcher, Analyzer, Critic, Synthesizer**) execute the delegated sub-tasks sequentially with real LLM calls.
- The **Synthesizer** combines the thought and all specialist findings into one cohesive response ending with actionable guidance (`RECOMMENDATION: Revise thought #X...`, `SUGGESTION: Consider branching...`); it returns `{full, short_summary}` from a single LLM call (structured output).
- The **Researcher** has real web-search tools (Exa and/or DuckDuckGo, selected via `WEB_SEARCH_TOOL`).
- Non-linear thinking patterns: **revisions** of previous thoughts (`is_revision`/`revises_thought`), **branches** to explore alternative paths (`branch_from_thought`/`branch_id`), dynamic step estimation (`total_thoughts`, `needs_more_thoughts`).
- **Pydantic validation** of every input (enforced minimum of 5 thoughts, revision/branch consistency rules); failures surface as MCP tool errors (`isError=True`) with caller-safe messages, and silent adjustments (thought-count clamping, missing revision/branch targets) are reported to the caller.

**Depth & context control**

- **Quick mode** (`analyze=False`): records the thought and returns cheap progress guidance with zero LLM calls.
- **Low-size-context mode** (`low_size_context=True`): writes the full analysis to a versioned Markdown artifact and returns only `Path:` plus `Summary:` — keeping the caller's context small in long processes.
- **Versioned result files**: `<timestamp>-<session>-version-<N>.md`, where `<session>` is the sanitized session key and `N` is the caller-supplied document `revision`; the header records the server version, timestamp, session, and revision/branch context, the body the input thought, delegation, every specialist finding, the full synthesis, and the short summary. `path_result` picks a subdirectory; the written path is recorded on the thought (`output_path`).

**Result-file tools** (all confined to `RESULTS_DIR`)

- `list_results()` — recursive listing of result files, newest first (paths, sizes, modification times).
- `read_result(filename)` — full text of a `.md` artifact or `.diff` file.
- `save_revision(filename, content, revision=None)` — additive revision history: writes `<name>-version-<N+1>.md` beside the source (or an explicit version) and generates a unified diff when the content changed. Write-only by design: no overwrite, delete, or diff-apply primitive exists.

**Session isolation**

- Per-session thought history: explicit `session_id` tool parameter, then the `X-Session-Id` request header, then a shared default session.
- Revisions and branches look up their targets within the same session only; concurrent clients never see each other's reasoning.
- Bounded memory: `MAX_THOUGHTS_PER_SESSION` (oldest thoughts dropped) and `MAX_SESSIONS` (least-recently-used sessions evicted).

**LLM providers**

- Five providers — **strata** (self-hosted, recommended), **ollama**, **deepseek**, **groq**, **openrouter** — each with `*_BASE_URL`, `*_API_KEY`, `*_TEAM_MODEL_ID` (Coordinator) and `*_AGENT_MODEL_ID` (specialists); the two models may differ.
- **Startup LLM access check**: static configuration validation plus one minimal live completion per distinct model before the server serves (fail-fast); `SKIP_STARTUP_LLM_CHECK=true` skips only the live probe.

**Server & operations**

- MCP over **streamable-HTTP** at `/mcp-server/` (stateless), plus `/` (service info), `/health-check`, `/mcp/openapi.json`, and `/docs` (Swagger UI); configurable `PORT`; CORS enabled.
- The **`sequential-thinking` starter prompt** for MCP clients (guidelines covering every tool parameter).
- **Rotating file logs** under `LOG_FOLDER` (main/access/errors, 10 MB × 5 backups), console output, sensitive-data masking (fail-closed), `DEBUG` verbose mode.
- **Docker deployment**: multi-stage image with locked dependencies (`uv.lock`); dev/prod compose files in host-networking mode (reaches loopback-bound host LLMs); configuration injected via `env_file` (`.env` never baked into the image); health check with a start period for the startup probe; bind mounts for logs and results.
- Configuration from environment variables and/or `.env` (real environment variables take precedence), documented in `.env.example`.
