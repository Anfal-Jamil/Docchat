"""
Streamlit UI for DocChat. Talks to the FastAPI backend.
Run the API first: uvicorn app.api:app --reload
Then run this:      streamlit run streamlit_app.py
"""
import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocChat", page_icon="📄", layout="wide")
st.title("📄 DocChat — chat with your documents")


def get_session_id() -> str:
    if "session_id" not in st.session_state:
        try:
            resp = requests.post(f"{API_URL}/session", timeout=5)
            st.session_state.session_id = resp.json()["session_id"]
        except requests.exceptions.RequestException:
            st.session_state.session_id = None
    return st.session_state.session_id


if "messages" not in st.session_state:
    st.session_state.messages = []

session_id = get_session_id()

# ---- Sidebar: upload + source management ----
with st.sidebar:
    st.header("Documents")
    uploaded_file = st.file_uploader("Upload a PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])

    if uploaded_file is not None and st.button("Ingest document"):
        with st.spinner("Processing document..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            try:
                resp = requests.post(f"{API_URL}/upload", files=files, timeout=120)
                if resp.ok:
                    st.success(resp.json()["message"])
                else:
                    st.error(f"Upload failed: {resp.json().get('detail', resp.text)}")
            except requests.exceptions.RequestException as e:
                st.error(f"Could not reach backend: {e}")

    st.divider()
    st.subheader("Uploaded sources")
    try:
        sources = requests.get(f"{API_URL}/sources", timeout=10).json()["sources"]
    except requests.exceptions.RequestException:
        sources = []
        st.warning("Backend not reachable. Is the API running on port 8000?")

    selected_sources = st.multiselect(
        "Limit chat to specific files (optional)", options=sources
    )

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        if session_id:
            try:
                requests.delete(f"{API_URL}/session/{session_id}", timeout=5)
            except requests.exceptions.RequestException:
                pass
        st.rerun()

# ---- Main chat area ----
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.caption(f"{s['source']} — page {s['page']}")

question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        sources_seen = []

        payload = {
            "question": question,
            "sources": selected_sources or None,
            "session_id": session_id,
        }

        try:
            with requests.post(
                f"{API_URL}/chat/stream", json=payload, stream=True, timeout=120
            ) as resp:
                if not resp.ok:
                    st.error(f"Error: {resp.text}")
                else:
                    for line in resp.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        event = json.loads(line)
                        if event["type"] == "sources":
                            sources_seen = event["sources"]
                        elif event["type"] == "token":
                            full_answer += event["text"]
                            placeholder.markdown(full_answer + "▌")
                        elif event["type"] == "done":
                            full_answer = event["full_answer"]
                            placeholder.markdown(full_answer)
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach backend: {e}")

        if sources_seen:
            with st.expander("Sources"):
                for s in sources_seen:
                    st.caption(f"{s['source']} — page {s['page']}")

        st.session_state.messages.append(
            {"role": "assistant", "content": full_answer, "sources": sources_seen}
        )
