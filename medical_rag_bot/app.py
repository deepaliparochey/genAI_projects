"""
app.py — Medical RAG Bot (LangChain v1.2 compatible)
Run with: streamlit run app.py

OpenAI API key is read from .env file — not entered in UI.
"""

import os
import tempfile
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import rag_engine as rag

load_dotenv()

# ── Read API key from .env only ───────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedAssist — Medical RAG Bot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background: #f8fafc; }
    .med-header {
        background: linear-gradient(135deg, #0f4c81 0%, #1a6fa8 50%, #0d7377 100%);
        padding: 1.5rem 2rem; border-radius: 12px;
        margin-bottom: 1.5rem; color: white;
    }
    .med-header h1 { margin: 0; font-size: 1.8rem; font-weight: 600; }
    .med-header p  { margin: 0; opacity: 0.85; font-size: 0.9rem; }
    .chat-user {
        background: #e8f4fd; border-left: 4px solid #1a6fa8;
        padding: 0.9rem 1.2rem; border-radius: 0 12px 12px 12px;
        margin: 0.5rem 0; max-width: 85%;
    }
    .chat-assistant {
        background: white; border-left: 4px solid #0d7377;
        padding: 0.9rem 1.2rem; border-radius: 0 12px 12px 12px;
        margin: 0.5rem 0; box-shadow: 0 1px 3px rgba(0,0,0,0.08); max-width: 92%;
    }
    .chat-label { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em;
        text-transform: uppercase; margin-bottom: 0.4rem; opacity: 0.6; }
    .source-card {
        background: #f0f9ff; border: 1px solid #bae6fd;
        border-radius: 8px; padding: 0.6rem 0.9rem; margin: 0.3rem 0; font-size: 0.82rem;
    }
    .source-card strong { color: #0369a1; }
    .indexed-badge {
        background: #dcfce7; color: #166534; border-radius: 20px;
        padding: 2px 10px; font-size: 0.75rem; font-weight: 500; display: inline-block;
    }
    .disclaimer {
        background: #fff7ed; border: 1px solid #fed7aa; border-radius: 8px;
        padding: 0.75rem 1rem; font-size: 0.8rem; color: #9a3412; margin-top: 1rem;
    }
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
defaults = {
    "messages": [],
    "chat_history": [],
    "qa_chain": None,
    "retriever": None,
    "indexed_files": rag.get_indexed_files(),
    "model": "gpt-4o",
    "temperature": 0.1,
    "top_k": 5,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 MedAssist")
    st.markdown("*Medical Document Q&A*")
    st.divider()

    # Model settings only — no API key input
    st.markdown("**⚙️ Model Settings**")
    model_options = ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"]
    st.session_state.model = st.selectbox("Model", model_options, index=model_options.index(st.session_state.model))

    with st.expander("Advanced Settings"):
        st.session_state.temperature = st.slider("Temperature", 0.0, 1.0, st.session_state.temperature, 0.05)
        st.session_state.top_k       = st.slider("Retrieved Chunks (k)", 1, 10, st.session_state.top_k)

    st.divider()

    # PDF Upload
    st.markdown("**📄 Upload Medical PDFs**")
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")

    if uploaded_files:
        if st.button("🔄 Index Documents", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status_text  = st.empty()

            def progress_cb(msg, i, total):
                progress_bar.progress(int((i / max(total, 1)) * 100))
                status_text.markdown(f"*{msg}*")

            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    temp_paths = []
                    for f in uploaded_files:
                        path = os.path.join(tmpdir, f.name)
                        with open(path, "wb") as fp:
                            fp.write(f.read())
                        temp_paths.append(path)

                    rag.build_vectorstore(temp_paths, api_key=OPENAI_API_KEY, progress_callback=progress_cb)

                progress_bar.progress(100)
                status_text.markdown("✅ *Indexing complete!*")
                st.session_state.indexed_files = rag.get_indexed_files()
                st.session_state.qa_chain  = None
                st.session_state.retriever = None
                time.sleep(1)
                st.rerun()

            except Exception as e:
                st.error(f"Indexing failed: {e}")
                progress_bar.empty(); status_text.empty()

    # Indexed files list
    if st.session_state.indexed_files:
        st.divider()
        st.markdown("**📚 Indexed Documents**")
        for fname in st.session_state.indexed_files:
            st.markdown(f'<span class="indexed-badge">📄 {fname}</span>', unsafe_allow_html=True)
            st.write("")

        if st.button("🗑 Clear All Documents", use_container_width=True):
            import shutil
            shutil.rmtree("vectorstore", ignore_errors=True)
            Path("vectorstore").mkdir(exist_ok=True)
            st.session_state.indexed_files = {}
            st.session_state.qa_chain      = None
            st.session_state.retriever     = None
            st.session_state.messages      = []
            st.session_state.chat_history  = []
            st.rerun()

    st.divider()
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages     = []
        st.session_state.chat_history = []
        st.session_state.qa_chain     = None
        st.session_state.retriever    = None
        st.rerun()

    st.markdown('<div class="disclaimer">⚠️ <strong>Disclaimer:</strong> MedAssist is for informational purposes only. Always consult a qualified healthcare professional.</div>', unsafe_allow_html=True)

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="med-header">
    <h1>🏥 MedAssist — Medical RAG Bot</h1>
    <p>Ask questions about your uploaded medical documents. Powered by OpenAI + FAISS + LangChain.</p>
</div>""", unsafe_allow_html=True)

# Stop early if API key missing from .env
if not OPENAI_API_KEY:
    st.error("⚠️ OpenAI API key not found. Please add it to your `.env` file as `OPENAI_API_KEY=sk-...` and restart the app.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("📚 Documents Indexed", len(st.session_state.indexed_files))
col2.metric("🤖 Model", st.session_state.model)
col3.metric("🟢 Status", "Ready" if rag.vectorstore_exists() else "Upload PDFs to begin")
st.divider()

if not rag.vectorstore_exists():
    st.info("👈 Upload medical PDFs in the sidebar and click **Index Documents** to begin.")
    st.stop()

# Load chain
if st.session_state.qa_chain is None:
    with st.spinner("Loading document index…"):
        try:
            chain, retriever = rag.build_qa_chain(
                api_key=OPENAI_API_KEY,
                model=st.session_state.model,
                temperature=st.session_state.temperature,
                k=st.session_state.top_k,
            )
            st.session_state.qa_chain  = chain
            st.session_state.retriever = retriever
        except Exception as e:
            st.error(f"Failed to load chain: {e}")
            st.stop()

# Suggested questions
if not st.session_state.messages:
    st.markdown("#### 💡 Suggested Questions")
    suggestions = [
        "What are the main findings in the uploaded documents?",
        "What treatment options are mentioned?",
        "Are there any drug interactions or contraindications noted?",
        "What are the diagnostic criteria described?",
        "Summarize the key recommendations from all documents.",
    ]
    cols = st.columns(2)
    for i, sug in enumerate(suggestions):
        with cols[i % 2]:
            if st.button(sug, key=f"sug_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": sug})
                st.rerun()

# Chat history display
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-user"><div class="chat-label">🧑 You</div>{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-assistant"><div class="chat-label">🏥 MedAssist</div>{msg["content"]}</div>', unsafe_allow_html=True)
        if msg.get("sources"):
            with st.expander(f"📎 Sources ({len(msg['sources'])} chunks)"):
                seen = set()
                for src in msg["sources"]:
                    key = f"{src['source']}:p{src['page']}"
                    if key not in seen:
                        seen.add(key)
                        st.markdown(f'<div class="source-card"><strong>📄 {src["source"]}</strong> — Page {src["page"]}</div>', unsafe_allow_html=True)

# Input
st.divider()
with st.form(key="chat_form", clear_on_submit=True):
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        user_input = st.text_input("Ask a medical question…", placeholder="e.g. What are the side effects of metformin?", label_visibility="collapsed")
    with col_btn:
        submitted = st.form_submit_button("Send →", type="primary", use_container_width=True)

if submitted and user_input.strip():
    question = user_input.strip()
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("🔍 Searching documents and generating answer…"):
        try:
            answer, source_docs = rag.ask(
                st.session_state.qa_chain,
                st.session_state.retriever,
                question,
                st.session_state.chat_history,
            )
            st.session_state.chat_history.append((question, answer))
            sources = [{"source": d.metadata.get("source", "?"), "page": d.metadata.get("page", "?")} for d in source_docs]
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as e:
            st.session_state.messages.append({"role": "assistant", "content": f"❌ Error: {e}", "sources": []})

    st.rerun()