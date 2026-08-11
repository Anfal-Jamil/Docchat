"""
Unit tests for app.memory — pure in-memory logic, no dependencies.
"""
from app.memory import ConversationMemory


class TestConversationMemory:
    def test_new_session_has_empty_history(self):
        mem = ConversationMemory()
        assert mem.get_history("session-1") == []

    def test_add_and_retrieve_turn(self):
        mem = ConversationMemory()
        mem.add_turn("session-1", "What is X?", "X is Y.")
        history = mem.get_history("session-1")
        assert history == [("What is X?", "X is Y.")]

    def test_sessions_are_isolated(self):
        mem = ConversationMemory()
        mem.add_turn("session-1", "Q1", "A1")
        mem.add_turn("session-2", "Q2", "A2")
        assert mem.get_history("session-1") == [("Q1", "A1")]
        assert mem.get_history("session-2") == [("Q2", "A2")]

    def test_history_respects_max_turns(self):
        mem = ConversationMemory(max_turns=2)
        mem.add_turn("s", "Q1", "A1")
        mem.add_turn("s", "Q2", "A2")
        mem.add_turn("s", "Q3", "A3")
        history = mem.get_history("s")
        assert len(history) == 2
        assert history == [("Q2", "A2"), ("Q3", "A3")]  # oldest dropped

    def test_clear_removes_session(self):
        mem = ConversationMemory()
        mem.add_turn("s", "Q1", "A1")
        mem.clear("s")
        assert mem.get_history("s") == []

    def test_clear_nonexistent_session_does_not_raise(self):
        mem = ConversationMemory()
        mem.clear("never-existed")  # should not raise

    def test_as_prompt_block_empty_history(self):
        mem = ConversationMemory()
        assert mem.as_prompt_block("s") == ""

    def test_as_prompt_block_includes_turns(self):
        mem = ConversationMemory()
        mem.add_turn("s", "What is X?", "X is Y.")
        block = mem.as_prompt_block("s")
        assert "What is X?" in block
        assert "X is Y." in block
        assert block.startswith("Previous conversation:")
