"""
app.py — Streamlit Chat UI for the Offline Crisis Assistant (OCA).

Run: python -m streamlit run app.py

Prerequisites:
  1. `python ingest.py` must have been run at least once.
  2. Ollama must be running: `ollama serve`
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import streamlit as st

import config
from vector_store.faiss_store import load_faiss_index
from retrieval.keyword_search import BM25Index
from retrieval.hybrid_retriever import hybrid_retrieve
from llm.ollama_client import generate_answer

logging.basicConfig(level=logging.WARNING)  # Keep UI clean

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="OCA — Offline Crisis Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    /* Background */
    .stApp { background-color: #0d1117; color: #e6edf3; }

    /* Header bar */
    .oca-header {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.2rem 1.8rem;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .oca-header h1 { margin: 0; font-size: 1.6rem; color: #f0f6fc; }
    .offline-badge {
        background: #238636;
        color: #ffffff;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }

    /* Chat bubbles */
    .msg-user {
        background: #1c2128;
        border-left: 3px solid #58a6ff;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.6rem 0;
    }
    .msg-assistant {
        background: #161b22;
        border-left: 3px solid #3fb950;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.6rem 0;
    }

    /* Source chips */
    .source-wiki {
        background: #0d419d;
        color: #cae8ff;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.7rem;
        margin-right: 4px;
    }
    .source-map {
        background: #1a4f2e;
        color: #7ee787;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.7rem;
        margin-right: 4px;
    }

    /* Input box */
    .stTextInput > div > div > input {
        background: #1c2128 !important;
        border: 1px solid #30363d !important;
        color: #e6edf3 !important;
        border-radius: 8px !important;
    }
    div[data-testid="stForm"] { border: none !important; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: #161b22; }
    .stSlider > div { color: #e6edf3; }
</style>
""",
    unsafe_allow_html=True,
)


# ── Load indexes (cached across sessions) ────────────────────────────────────
@st.cache_resource(show_spinner="Loading indexes…")
def load_indexes():
    faiss_store = load_faiss_index(config.FAISS_INDEX_DIR)
    bm25_index  = BM25Index.load(config.BM25_INDEX_PATH)
    return faiss_store, bm25_index


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="oca-header">
  <span style="font-size:2rem;">🛡️</span>
  <div>
    <h1>Offline Crisis Assistant</h1>
    <span style="color:#8b949e; font-size:0.85rem;">Powered by Llama 3 8B · Wikipedia + OSM</span>
  </div>
  <span class="offline-badge">● OFFLINE</span>
</div>
""",
    unsafe_allow_html=True,
)


# ── Sidebar — settings ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Retrieval Settings")
    top_k_final = st.slider("Top-K final docs", 1, 10, config.TOP_K_FINAL, 1)
    show_sources = st.checkbox("Show retrieved sources", value=True)
    st.divider()
    st.markdown("### 📑 About")
    st.markdown(
        "**OCA** is a fully offline RAG system.\n\n"
        "- 🔵 Blue = Wikipedia source\n"
        "- 🟢 Green = OSM Map source\n\n"
        f"**Model**: `{config.OLLAMA_MODEL}`\n\n"
        f"**Embedding**: `all-MiniLM-L6-v2`"
    )
    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state["messages"] = []
        st.rerun()


# ── Session state init ────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "indexes_loaded" not in st.session_state:
    st.session_state["indexes_loaded"] = False


# ── Load indexes ──────────────────────────────────────────────────────────────
try:
    faiss_store, bm25_index = load_indexes()
    st.session_state["indexes_loaded"] = True
except FileNotFoundError as exc:
    st.error(
        f"⚠️ {exc}\n\nRun **`python ingest.py`** first to build the indexes.",
        icon="🚨",
    )
    st.stop()


# ── Chat history ──────────────────────────────────────────────────────────────
chat_container = st.container()

with chat_container:
    for msg in st.session_state["messages"]:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="msg-user">🧑 <b>You</b><br>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            answer_html = msg["content"].replace("\n", "<br>")
            # Render source chips
            chips_html = ""
            for src in msg.get("sources", []):
                kind  = src.get("type", "wiki")
                label = src.get("source", "?")[:40]
                cls   = "source-wiki" if kind == "wiki" else "source-map"
                chips_html += f'<span class="{cls}">{label}</span>'
            st.markdown(
                f'<div class="msg-assistant">🛡️ <b>OCA</b><br>{answer_html}'
                + (f"<br><br>{chips_html}" if chips_html else "")
                + "</div>",
                unsafe_allow_html=True,
            )


# ── Chat input ────────────────────────────────────────────────────────────────
with st.form(key="chat_form", clear_on_submit=True):
    cols = st.columns([10, 1])
    query = cols[0].text_input(
        "query",
        placeholder="Ask anything… e.g. 'Where is the nearest shelter?' or 'How to treat a wound?'",
        label_visibility="collapsed",
    )
    submitted = cols[1].form_submit_button("➤", use_container_width=True)

if submitted and query.strip():
    # Add user message
    st.session_state["messages"].append({"role": "user", "content": query})

    with st.spinner("🔍 Retrieving context and generating answer…"):
        t0 = time.time()

        # Hybrid retrieval
        docs = hybrid_retrieve(
            query=query,
            faiss_store=faiss_store,
            bm25_index=bm25_index,
            top_k_final=top_k_final,
        )

        # LLM generation
        answer = generate_answer(query, docs)
        elapsed = time.time() - t0

    # Build source list for rendering
    sources = [doc.metadata for doc in docs]

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "elapsed": round(elapsed, 2),
        }
    )

    # Show retrieved source details in sidebar if enabled
    if show_sources and docs:
        with st.sidebar:
            st.divider()
            st.markdown(f"### 📖 Retrieved Sources ({elapsed:.1f}s)")
            for i, doc in enumerate(docs, 1):
                src_type = doc.metadata.get("type", "wiki")
                icon = "🔵" if src_type == "wiki" else "🟢"
                with st.expander(f"{icon} [{i}] {doc.metadata.get('title', 'Unknown')[:50]}"):
                    st.caption(f"Source: `{doc.metadata.get('source', '?')}`")
                    st.text(doc.page_content[:400] + ("…" if len(doc.page_content) > 400 else ""))

    st.rerun()


# ── Empty state ───────────────────────────────────────────────────────────────
if not st.session_state["messages"]:
    st.markdown(
        """
<div style="text-align:center; color:#8b949e; margin-top:3rem;">
  <div style="font-size:3rem;">🛡️</div>
  <p style="font-size:1.1rem; margin-top:0.5rem;">
    OCA is ready. Ask about nearby shelters, first aid, or any crisis topic<br>
    covered in your local Wikipedia and OSM data.
  </p>
  <div style="display:flex; gap:1rem; justify-content:center; margin-top:1.5rem; flex-wrap:wrap;">
    <span style="background:#1c2128; border:1px solid #30363d; border-radius:8px; padding:8px 16px; font-size:0.85rem;">
      💧 "Where is the nearest water source?"
    </span>
    <span style="background:#1c2128; border:1px solid #30363d; border-radius:8px; padding:8px 16px; font-size:0.85rem;">
      🏥 "How do I treat a bleeding wound?"
    </span>
    <span style="background:#1c2128; border:1px solid #30363d; border-radius:8px; padding:8px 16px; font-size:0.85rem;">
      🏠 "Where is the nearest shelter?"
    </span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
