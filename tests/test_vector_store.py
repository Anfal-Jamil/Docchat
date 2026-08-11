"""
Unit tests for app.vector_store using mocks — verifies our wrapper logic
(guarding empty collections, building where-clauses, shaping results)
without needing a real ChromaDB instance or downloading the embedding model.
"""
from unittest.mock import MagicMock, patch
from app.ingestion import Chunk


def make_store_with_mock_client():
    """Build a VectorStore with a mocked chromadb client/collection."""
    with patch("chromadb.PersistentClient") as mock_client_cls, \
         patch("app.vector_store._make_embedding_fn", return_value=MagicMock()):
        mock_collection = MagicMock()
        mock_client = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client_cls.return_value = mock_client

        from app.vector_store import VectorStore
        store = VectorStore(path="unused")
        return store, mock_collection


class TestVectorStoreAddChunks:
    def test_add_empty_list_returns_zero_without_calling_chroma(self):
        store, mock_collection = make_store_with_mock_client()
        result = store.add_chunks([])
        assert result == 0
        mock_collection.add.assert_not_called()

    def test_add_chunks_calls_collection_with_correct_shape(self):
        store, mock_collection = make_store_with_mock_client()
        chunks = [
            Chunk(text="hello", source="doc.pdf", page=1, chunk_id="doc.pdf_p1_c0"),
            Chunk(text="world", source="doc.pdf", page=1, chunk_id="doc.pdf_p1_c1"),
        ]
        result = store.add_chunks(chunks)

        assert result == 2
        mock_collection.add.assert_called_once_with(
            ids=["doc.pdf_p1_c0", "doc.pdf_p1_c1"],
            documents=["hello", "world"],
            metadatas=[{"source": "doc.pdf", "page": 1}, {"source": "doc.pdf", "page": 1}],
        )


class TestVectorStoreQuery:
    def test_query_on_empty_collection_returns_empty_list_without_calling_chroma(self):
        store, mock_collection = make_store_with_mock_client()
        mock_collection.count.return_value = 0

        result = store.query("what is X?")

        assert result == []
        mock_collection.query.assert_not_called()

    def test_query_shapes_results_correctly(self):
        store, mock_collection = make_store_with_mock_client()
        mock_collection.count.return_value = 2
        mock_collection.query.return_value = {
            "documents": [["chunk one text", "chunk two text"]],
            "metadatas": [[{"source": "a.pdf", "page": 1}, {"source": "a.pdf", "page": 2}]],
        }

        result = store.query("some question", top_k=4)

        assert result == [
            {"text": "chunk one text", "source": "a.pdf", "page": 1},
            {"text": "chunk two text", "source": "a.pdf", "page": 2},
        ]

    def test_query_caps_top_k_at_collection_size(self):
        store, mock_collection = make_store_with_mock_client()
        mock_collection.count.return_value = 2
        mock_collection.query.return_value = {"documents": [[]], "metadatas": [[]]}

        store.query("q", top_k=10)

        _, kwargs = mock_collection.query.call_args
        assert kwargs["n_results"] == 2  # capped, not 10

    def test_query_with_source_filter_builds_where_clause(self):
        store, mock_collection = make_store_with_mock_client()
        mock_collection.count.return_value = 5
        mock_collection.query.return_value = {"documents": [[]], "metadatas": [[]]}

        store.query("q", sources=["a.pdf", "b.pdf"])

        _, kwargs = mock_collection.query.call_args
        assert kwargs["where"] == {"source": {"$in": ["a.pdf", "b.pdf"]}}


class TestVectorStoreSources:
    def test_list_sources_empty_collection(self):
        store, mock_collection = make_store_with_mock_client()
        mock_collection.count.return_value = 0
        assert store.list_sources() == []
        mock_collection.get.assert_not_called()

    def test_list_sources_deduplicates_and_sorts(self):
        store, mock_collection = make_store_with_mock_client()
        mock_collection.count.return_value = 3
        mock_collection.get.return_value = {
            "metadatas": [{"source": "b.pdf"}, {"source": "a.pdf"}, {"source": "a.pdf"}]
        }
        assert store.list_sources() == ["a.pdf", "b.pdf"]

    def test_delete_source_calls_collection_delete(self):
        store, mock_collection = make_store_with_mock_client()
        store.delete_source("old.pdf")
        mock_collection.delete.assert_called_once_with(where={"source": "old.pdf"})
