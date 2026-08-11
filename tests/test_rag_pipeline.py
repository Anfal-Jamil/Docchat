"""
Unit tests for app.rag_pipeline using mocks — verifies prompt construction,
the no-results fallback, and memory integration without calling the real
Anthropic API.
"""
from unittest.mock import MagicMock, patch
from app.rag_pipeline import answer_question, build_context
from app.memory import ConversationMemory


def make_mock_store(matches):
    store = MagicMock()
    store.query.return_value = matches
    return store


def make_mock_anthropic_response(text: str):
    block = MagicMock()
    block.type = "text"
    block.text = text
    response = MagicMock()
    response.content = [block]
    return response


class TestBuildContext:
    def test_empty_matches_returns_empty_string(self):
        assert build_context([]) == ""

    def test_single_match_includes_source_and_page(self):
        matches = [{"text": "some content", "source": "doc.pdf", "page": 3}]
        context = build_context(matches)
        assert "doc.pdf" in context
        assert "page 3" in context
        assert "some content" in context

    def test_multiple_matches_are_separated(self):
        matches = [
            {"text": "first", "source": "a.pdf", "page": 1},
            {"text": "second", "source": "b.pdf", "page": 2},
        ]
        context = build_context(matches)
        assert "first" in context and "second" in context
        assert context.count("---") == 1


class TestAnswerQuestionNoResults:
    def test_no_matches_returns_fallback_without_calling_llm(self):
        store = make_mock_store([])
        with patch("app.rag_pipeline._get_client") as mock_get_client:
            result = answer_question("anything?", store)
            mock_get_client.assert_not_called()
        assert "couldn't find any relevant content" in result["answer"]
        assert result["sources"] == []


class TestAnswerQuestionWithResults:
    def test_returns_answer_and_sources(self):
        store = make_mock_store([{"text": "chunk text", "source": "a.pdf", "page": 1}])
        with patch("app.rag_pipeline._get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = make_mock_anthropic_response(
                "This is the answer."
            )
            mock_get_client.return_value = mock_client

            result = answer_question("what is X?", store)

        assert result["answer"] == "This is the answer."
        assert result["sources"] == [{"source": "a.pdf", "page": 1}]

    def test_respects_top_k_and_sources_params(self):
        store = make_mock_store([{"text": "chunk", "source": "a.pdf", "page": 1}])
        with patch("app.rag_pipeline._get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = make_mock_anthropic_response("ans")
            mock_get_client.return_value = mock_client

            answer_question("q", store, top_k=2, sources=["a.pdf"])

        store.query.assert_called_once_with("q", top_k=2, sources=["a.pdf"])

    def test_saves_turn_to_memory_when_session_provided(self):
        store = make_mock_store([{"text": "chunk", "source": "a.pdf", "page": 1}])
        memory = ConversationMemory()
        with patch("app.rag_pipeline._get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = make_mock_anthropic_response(
                "The answer."
            )
            mock_get_client.return_value = mock_client

            answer_question("q", store, session_id="s1", memory=memory)

        history = memory.get_history("s1")
        assert history == [("q", "The answer.")]

    def test_no_memory_write_without_session_id(self):
        store = make_mock_store([{"text": "chunk", "source": "a.pdf", "page": 1}])
        memory = ConversationMemory()
        with patch("app.rag_pipeline._get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = make_mock_anthropic_response("ans")
            mock_get_client.return_value = mock_client

            answer_question("q", store, session_id=None, memory=memory)

        assert memory.get_history("") == []


class TestGetClientRaisesWithoutApiKey:
    def test_missing_api_key_raises_runtime_error(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        from app.rag_pipeline import _get_client
        import pytest
        with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
            _get_client()
