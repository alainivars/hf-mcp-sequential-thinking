"""Per-session thought history storage.

Thought history is scoped to a session key so that multiple MCP clients
sharing one server process never see each other's reasoning. The key is
resolved in ``src/main.py`` with this precedence: explicit ``session_id``
tool parameter, then the ``X-Session-Id`` request header, then a single
shared default session (backward compatible with clients that send neither).

Histories are in-memory only and bounded: each session keeps at most
``settings.max_thoughts_per_session`` thoughts (oldest dropped first), and at
most ``settings.max_sessions`` sessions are retained (least-recently-used
evicted first).
"""

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from src.sequential_thinking.models import ThoughtData
from src.sequential_thinking.settings import settings

# Key used when a client provides neither a session_id parameter nor an
# X-Session-Id header; preserves the pre-1.0 single-shared-history behavior.
DEFAULT_SESSION_KEY = "__default__"


@dataclass
class _Session:
    """One session's bounded thought history plus its last-access time."""

    thoughts: deque
    last_access: float = field(default_factory=time.monotonic)


class SessionStore:
    """Async-safe store of bounded per-session thought histories."""

    def __init__(
        self,
        max_thoughts_per_session: Optional[int] = None,
        max_sessions: Optional[int] = None,
    ) -> None:
        self._max_thoughts = (
            max_thoughts_per_session
            if max_thoughts_per_session is not None
            else settings.max_thoughts_per_session
        )
        self._max_sessions = (
            max_sessions if max_sessions is not None else settings.max_sessions
        )
        self._sessions: dict[str, _Session] = {}
        # The tool handler awaits the agent team between history mutations, so
        # a lock keeps concurrent calls from interleaving mid-update.
        self._lock = asyncio.Lock()

    async def add_thought(self, session_key: str, thought: ThoughtData) -> None:
        """Append a validated thought to the session's bounded history."""
        async with self._lock:
            self._ensure_capacity(session_key)
            session = self._sessions.get(session_key)
            if session is None:
                session = _Session(thoughts=deque(maxlen=self._max_thoughts))
                self._sessions[session_key] = session
            session.thoughts.append(thought)
            session.last_access = time.monotonic()

    async def set_output_path(
        self, session_key: str, thought_number: int, output_path: str
    ) -> None:
        """Attach the result-file path to an already-recorded thought.

        Used by low-size-context mode after the artifact write: the thought
        was appended before the (long) team analysis, so its record is
        replaced with a copy carrying ``output_path`` (ThoughtData is frozen).
        Unknown sessions and unmatched thought numbers are ignored — the
        write already succeeded and failing the tool call over a bookkeeping
        miss would be worse than a missing link.
        """
        async with self._lock:
            session = self._sessions.get(session_key)
            if session is None:
                return
            for index, thought in enumerate(session.thoughts):
                if thought.thought_number == thought_number:
                    session.thoughts[index] = thought.model_copy(
                        update={"output_path": output_path}
                    )
                    break

    async def get_history(self, session_key: str) -> list[ThoughtData]:
        """Return a snapshot of the session's thoughts (empty list if unknown)."""
        async with self._lock:
            session = self._sessions.get(session_key)
            if session is None:
                return []
            session.last_access = time.monotonic()
            return list(session.thoughts)

    async def find_thought(
        self, session_key: str, thought_number: int
    ) -> Optional[ThoughtData]:
        """Return the first thought with ``thought_number`` in this session.

        Forward iteration preserves the pre-1.0 lookup semantics when a
        session contains duplicate thought numbers (e.g., restarted branch
        numbering): the earliest occurrence wins.
        """
        async with self._lock:
            session = self._sessions.get(session_key)
            if session is None:
                return None
            session.last_access = time.monotonic()
            for thought in session.thoughts:
                if thought.thought_number == thought_number:
                    return thought
            return None

    def clear(self) -> None:
        """Drop all sessions (test helper)."""
        self._sessions.clear()

    def _ensure_capacity(self, session_key: str) -> None:
        """Evict the least-recently-used session until a new key fits."""
        if session_key in self._sessions or len(self._sessions) < self._max_sessions:
            return
        oldest_key = min(
            self._sessions, key=lambda key: self._sessions[key].last_access
        )
        del self._sessions[oldest_key]
