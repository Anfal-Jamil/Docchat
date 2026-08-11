"""
Thin wrapper around ChromaDB so the rest of the app doesn't need to know
about embedding models or Chroma's API directly.
"""
from app.ingestion import Chunk

DB_PATH = "chroma_db"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _make_embedding_fn():
    # Imported lazily so importing this module (e.g. for unit tests on
    # unrelated code) doesn't require chromadb/sentence-transformers to be
    # installed, and so the model isn't downloaded until actually needed.
    from chromadb.utils import embedding_functions

    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )


class VectorStore:
    def __init__(self, path: str = DB_PATH):
        import chromadb

        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=_make_embedding_fn(),
        )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.page} for c in chunks],
        )
        return len(chunks)

    def query(self, question: str, top_k: int = 4,
              sources: list[str] | None = None) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []

        where = {"source": {"$in": sources}} if sources else None
        results = self.collection.query(
            query_texts=[question],
            n_results=min(top_k, count),
            where=where,
        )
        matches = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        for doc, meta in zip(docs, metas):
            matches.append({"text": doc, "source": meta["source"], "page": meta["page"]})
        return matches

    def list_sources(self) -> list[str]:
        if self.collection.count() == 0:
            return []
        data = self.collection.get()
        sources = {m["source"] for m in data.get("metadatas", [])}
        return sorted(sources)

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})
