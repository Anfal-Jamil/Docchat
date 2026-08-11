"""
Ties retrieval (VectorStore), conversation memory, and generation
(Claude API) together.
"""
import os
from typing import Iterator, Optional
from anthropic import Anthropic
from app.vector_store import VectorStore
from app.memory import ConversationMemory

MODEL_NAME = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY \
the provided document excerpts. Follow these rules strictly:

1. Base your answer only on the given context and the prior conversation \
turns provided — do not use outside knowledge.
2. If the context doesn't contain enough information to answer, say so \
clearly instead of guessing.
3. After your answer, list which sources (file name + page) you used.
4. Be concise and direct.
"""


def _get_client() -> Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return Anthropic(api_key=api_key)


def build_context(matches: list[dict]) -> str:
    blocks = []
    for m in matches:
        blocks.append(f"[Source: {m['source']}, page {m['page']}]\n{m['text']}")
    return "\n\n---\n\n".join(blocks)


def _build_prompt(question: str, matches: list[dict], history_block: str) -> str:
    context = build_context(matches)
    return f"{history_block}Context:\n{context}\n\nQuestion: {question}"


def answer_question(
    question: str,
    store: VectorStore,
    top_k: int = 4,
    sources: Optional[list[str]] = None,
    session_id: Optional[str] = None,
    memory: Optional[ConversationMemory] = None,
) -> dict:
    """Non-streaming: returns the full answer and source list in one call."""
    matches = store.query(question, top_k=top_k, sources=sources)

    if not matches:
        answer = (
            "I couldn't find any relevant content in the uploaded documents "
            "to answer that."
        )
        return {"answer": answer, "sources": []}

    history_block = memory.as_prompt_block(session_id) if (memory and session_id) else ""
    user_prompt = _build_prompt(question, matches, history_block)

    client = _get_client()
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    answer_text = "".join(
        block.text for block in response.content if block.type == "text"
    )

    if memory and session_id:
        memory.add_turn(session_id, question, answer_text)

    return {
        "answer": answer_text,
        "sources": [{"source": m["source"], "page": m["page"]} for m in matches],
    }


def stream_answer(
    question: str,
    store: VectorStore,
    top_k: int = 4,
    sources: Optional[list[str]] = None,
    session_id: Optional[str] = None,
    memory: Optional[ConversationMemory] = None,
) -> Iterator[dict]:
    """
    Streaming version. Yields dicts of the form:
      {"type": "sources", "sources": [...]}       -- once, first
      {"type": "token", "text": "..."}             -- many times
      {"type": "done", "full_answer": "..."}       -- once, last
    """
    matches = store.query(question, top_k=top_k, sources=sources)

    if not matches:
        answer = (
            "I couldn't find any relevant content in the uploaded documents "
            "to answer that."
        )
        yield {"type": "sources", "sources": []}
        yield {"type": "token", "text": answer}
        yield {"type": "done", "full_answer": answer}
        return

    history_block = memory.as_prompt_block(session_id) if (memory and session_id) else ""
    user_prompt = _build_prompt(question, matches, history_block)
    source_list = [{"source": m["source"], "page": m["page"]} for m in matches]

    yield {"type": "sources", "sources": source_list}

    client = _get_client()
    full_text = ""
    with client.messages.stream(
        model=MODEL_NAME,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    ) as stream:
        for text in stream.text_stream:
            full_text += text
            yield {"type": "token", "text": text}

    if memory and session_id:
        memory.add_turn(session_id, question, full_text)

    yield {"type": "done", "full_answer": full_text}
