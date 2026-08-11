"""
Lightweight in-memory conversation history, keyed by session id.
Good enough for a single-instance demo app; swap for Redis/a DB if you
ever need this to survive a restart or run across multiple workers.
"""
from collections import defaultdict, deque

MAX_TURNS = 6  # number of (user, assistant) pairs kept per session


class ConversationMemory:
    def __init__(self, max_turns: int = MAX_TURNS):
        self._sessions: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_turns))

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        self._sessions[session_id].append((question, answer))

    def get_history(self, session_id: str) -> list[tuple[str, str]]:
        return list(self._sessions[session_id])

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def as_prompt_block(self, session_id: str) -> str:
        """Render prior turns as plain text to prepend to the LLM prompt."""
        history = self.get_history(session_id)
        if not history:
            return ""
        lines = []
        for q, a in history:
            lines.append(f"User: {q}\nAssistant: {a}")
        return "Previous conversation:\n" + "\n\n".join(lines) + "\n\n"
