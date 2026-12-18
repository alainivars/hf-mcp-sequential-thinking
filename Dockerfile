# syntax=docker/dockerfile:1
# Dockerfile for hf-mcp-sequential-thinking
#
# Build:            docker build --target runtime -t hf-mcp-sequential-thinking .
# (The compose files build the same runtime target.)
#
# Two-stage build:
#   base    — installs the LOCKED dependencies into /app/.venv with uv
#   runtime — ships only the venv + source code; no build tools, no secrets.
#
# The .env file is deliberately NOT copied into the image: runtime
# configuration is injected by docker compose (`env_file` + `environment`).
# See README.md → "Rebuild the Docker container from scratch".

# ---------- Stage 1: dependencies ----------
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=off \
    PIP_DISABLE_PIP_VERSION_CHECK=on

# Build tools: gcc/libffi/libssl compile wheels that have no prebuilt binary.
# No git needed: every dependency in uv.lock resolves from PyPI (fastmcp used
# to be a git dependency; it is PyPI-pinned since 0.8.0).
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install uv (fast, lockfile-driven package manager)
RUN pip install --no-cache-dir uv

# Install ONLY the locked runtime dependencies into /app/.venv.
# --frozen: use uv.lock as-is (no re-resolution, build stays reproducible).
# --no-install-project: the project itself is not installed; the runtime
# stage runs the source directly via PYTHONPATH=/app.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# ---------- Stage 2: runtime ----------
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/app/.venv/bin:$PATH"

# curl is used by the health check.
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Log and results directories (bind-mounted by the compose files; results
# also works without a mount — the server creates it on first write).
RUN mkdir -p /app/logs /app/results

# Prebuilt virtualenv from the base stage (identical base image, so the
# interpreter paths match).
COPY --from=base /app/.venv /app/.venv

# Application source.
COPY src/ ./src/

# Default port; the runtime binds ${PORT:-8090} (PORT is injected at runtime
# via env_file / -e). EXPOSE is metadata for the default case.
EXPOSE 8090

# The startup lifespan verifies the configured LLM is reachable (one minimal
# completion per model) before the server accepts requests, so allow extra
# time before marking the container unhealthy. Shell form so ${PORT} expands
# at runtime from the container environment.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=60s \
    CMD curl -f http://localhost:${PORT:-8090}/health-check || exit 1

# No --reload and no --env-file: configuration comes from the container
# environment (compose `env_file`), and .env is never baked into the image.
# `exec` replaces the shell with uvicorn so PID 1 handles signals directly.
CMD ["sh", "-c", "exec uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8090}"]