import logging
import logging.handlers
import logging.config
from pathlib import Path
from typing import Optional

from pydantic import BaseModel
from starlette.requests import Request

from src.sequential_thinking.log_config import LOGGING_CONFIG
from src.sequential_thinking.models import ThoughtData
from src.sequential_thinking.settings import settings


def log_request(request: Request):
    request_info = RequestInfo(request)
    request_log = RequestLog(
        req_id=request.state.req_id,
        method=request_info.method,
        route=request_info.route,
        ip=request_info.ip,
        url=request_info.url,
        host=request_info.host,
        body=request_info.body,
        headers=request_info.headers,
    )
    settings.logger_fastapi.info(request_log.model_dump())


class RequestInfo:
    def __init__(self, request) -> None:
        self.request = request

    @property
    def method(self) -> str:
        return str(self.request.method)

    @property
    def route(self) -> str:
        return self.request["path"]

    @property
    def ip(self) -> str:
        return str(self.request.client.host)

    @property
    def url(self) -> str:
        return str(self.request.url)

    @property
    def host(self) -> str:
        return str(self.request.url.hostname)

    @property
    def headers(self) -> dict:
        return {key: value for key, value in self.request.headers.items()}

    @property
    def body(self) -> dict:
        return self.request.state.body


class RequestLog(BaseModel):
    req_id: str
    method: str
    route: str
    ip: str
    url: str
    host: str
    body: Optional[dict]  # None when the request body was not parseable JSON
    headers: dict


def setup_logging():
    """
    Set up application logging with both file and console handlers.
    """
    Path(settings.log_folder).mkdir(parents=True, exist_ok=True)
    logging.config.dictConfig(LOGGING_CONFIG)

    settings.logger_fastapi = logging.getLogger("fastapi")
    settings.logger_team = logging.getLogger("team")


# --- Utility for Formatting Thoughts (for Logging) ---
def format_thought_for_log(thought_data: ThoughtData) -> str:
    """Formats a ThoughtData object into a human-readable string for logging.

    Creates a multi-line log entry summarizing the key details of a thought,
    including its type (standard, revision, or branch), sequence number,
    content, and status flags.

    Args:
        thought_data: The ThoughtData object containing the thought details.

    Returns:
        A formatted string suitable for logging.

    Example format:
        Revision 5/10 (revising thought 3)
          Thought: Refined the analysis based on critique.
          Next Needed: True, Needs More: False
        Branch 6/10 (from thought 4, ID: alt-approach)
          Thought: Exploring an alternative approach.
          Branch Details: ID='alt-approach', originates from Thought #4
          Next Needed: True, Needs More: False
        Thought 1/5
          Thought: Initial plan for the analysis.
          Next Needed: True, Needs More: False
          Result file: /app/results/20261218120000-proj-42-version-1.md
    """
    prefix: str
    context: str = ""
    branch_info_log: Optional[str] = None  # Optional line for branch-specific details

    # Determine the type of thought and associated context
    if thought_data.is_revision and thought_data.revises_thought is not None:
        prefix = "Revision"
        context = f" (revising thought {thought_data.revises_thought})"
    elif (
        thought_data.branch_from_thought is not None
        and thought_data.branch_id is not None
    ):
        prefix = "Branch"
        context = f" (from thought {thought_data.branch_from_thought}, ID: {thought_data.branch_id})"
        # Prepare the extra detail line for branches
        branch_info_log = f"  Branch Details: ID='{thought_data.branch_id}', originates from Thought #{thought_data.branch_from_thought}"
    else:
        # Standard thought
        prefix = "Thought"
        # No extra context needed for standard thoughts

    # Construct the header line (e.g., "Thought 1/5", "Revision 3/5 (revising thought 2)")
    header = (
        f"{prefix} {thought_data.thought_number}/{thought_data.total_thoughts}{context}"
    )

    # Assemble the log entry lines
    log_lines = [header, f"  Thought: {thought_data.thought}"]  # Indent thought content
    if branch_info_log:
        log_lines.append(branch_info_log)  # Add branch details if applicable
    if thought_data.output_path:
        log_lines.append(f"  Result file: {thought_data.output_path}")

    # Add status flags line
    log_lines.append(
        f"  Next Needed: {thought_data.next_thought_needed}, Needs More: {thought_data.needs_more_thoughts}"
    )

    return "\n".join(log_lines)
