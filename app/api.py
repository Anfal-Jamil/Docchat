"""
FastAPI backend for DocChat.
Run with: uvicorn app.api:app --reload
"""
import json
import os
import shutil
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.ingestion import process_file, SUPPORTED_EXTENSIONS, UnsupportedFileType
from app.vector_store import VectorStore
from app.memory import ConversationMemory

load_dotenv()

app = FastAPI(title="DocChat API", version="1.0.0")

UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Lazily created so the app can boot (and the /health endpoint can respond)
# even before the embedding model has been downloaded/cached.
_store: VectorStore | None = None
_memory = ConversationMemory()


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


class ChatRequest(BaseModel):
    question: str
    top_k: int = 4
    sources: list[str] | None = None
    session_id: str | None = None


class NewSessionResponse(BaseModel):
    session_id: str


@app.post("/session", response_model=NewSessionResponse)
async def new_session():
    """Create a fresh conversation session id for the client to reuse."""
    return {"session_id": str(uuid.uuid4())}


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    _memory.clear(session_id)
    return {"message": "Session cleared"}


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        chunks = process_file(save_path, source_name=file.filename)
    except UnsupportedFileType as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Failed to process file: {e}")

    if not chunks:
        raise HTTPException(
            422, "No extractable text found in this file (it may be a scanned "
                 "image PDF with no text layer)."
        )

    added = get_store().add_chunks(chunks)

    return {
        "filename": file.filename,
        "chunks_added": added,
        "message": f"Ingested {added} chunks from {file.filename}",
    }


@app.get("/sources")
async def list_sources():
    return {"sources": get_store().list_sources()}


@app.delete("/sources/{source_name}")
async def delete_source(source_name: str):
    get_store().delete_source(source_name)
    return {"message": f"Deleted all chunks for {source_name}"}


@app.post("/chat")
async def chat(req: ChatRequest):
    """Non-streaming chat endpoint — returns the full answer at once."""
    from app.rag_pipeline import answer_question

    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    result = answer_question(
        req.question,
        get_store(),
        top_k=req.top_k,
        sources=req.sources,
        session_id=req.session_id,
        memory=_memory if req.session_id else None,
    )
    return result


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    Streaming chat endpoint. Emits newline-delimited JSON events:
      {"type": "sources", "sources": [...]}
      {"type": "token", "text": "..."}
      {"type": "done", "full_answer": "..."}
    """
    from app.rag_pipeline import stream_answer

    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    def event_generator():
        for event in stream_answer(
            req.question,
            get_store(),
            top_k=req.top_k,
            sources=req.sources,
            session_id=req.session_id,
            memory=_memory if req.session_id else None,
        ):
            yield json.dumps(event) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.get("/health")
async def health():
    return {"status": "ok"}
