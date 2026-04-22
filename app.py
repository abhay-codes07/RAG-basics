"""
SmartRAG - Personal Knowledge Assistant
Main Streamlit application.
"""

import streamlit as st
import tempfile
import os
from pathlib import Path

# Must be first Streamlit call
st.set_page_config(
    page_title="SmartRAG - Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core.config import UPLOAD_DIR, SUPPORTED_EXTENSIONS
from core.document_loader import process_document
from core.vector_store import VectorStore
from core.rag_chain import RAGChain
from core.llm_providers import get_available_providers


# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    /* Main app styling */
    .stApp {
        background-color: #0e1117;
    }

    /* Chat message styling */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        color: white;
        max-width: 80%;
        margin-left: auto;
    }

    .assistant-message {
        background: #1e1e2e;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        border: 1px solid #333;
        max-width: 85%;
    }

    /* Source card */
    .source-card {
        background: #1a1a2e;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 10px;
        margin: 4px 0;
        font-size: 0.85em;
    }

    .source-card .score {
        color: #667eea;
        font-weight: bold;
    }

    /* Stats cards */
    .stat-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }

    .stat-card h3 {
        color: #667eea;
        margin: 0;
        font-size: 1.8em;
    }

    .stat-card p {
        color: #888;
        margin: 4px 0 0 0;
        font-size: 0.85em;
    }

    /* Mode selector */
    .mode-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 600;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0a0a14;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #333;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

def init_session():
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = RAGChain(st.session_state.vector_store)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "provider" not in st.session_state:
        providers = get_available_providers()
        st.session_state.provider = list(providers.keys())[0] if providers else "Ollama (Local)"
    if "model" not in st.session_state:
        providers = get_available_providers()
        p = st.session_state.provider
        st.session_state.model = providers.get(p, {}).get("default", "llama3")
    if "mode" not in st.session_state:
        st.session_state.mode = "qa"
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.3
    if "use_web_search" not in st.session_state:
        st.session_state.use_web_search = False

init_session()

vs: VectorStore = st.session_state.vector_store
rag: RAGChain = st.session_state.rag_chain


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## SmartRAG")
    st.caption("Your Personal Knowledge Assistant")

    # --- Stats ---
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <h3>{vs.doc_count()}</h3>
            <p>Chunks</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <h3>{vs.source_count()}</h3>
            <p>Documents</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # --- Document Upload ---
    with st.expander("Upload Documents", expanded=True):
        uploaded_files = st.file_uploader(
            "Drop files here",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            help="Supported: PDF, DOCX, TXT, MD, CSV, JSON",
        )

        url_input = st.text_input(
            "Or paste a URL",
            placeholder="https://example.com/article",
        )

        if st.button("Process & Index", type="primary", use_container_width=True):
            sources_to_process = []

            # Handle uploaded files
            if uploaded_files:
                for uf in uploaded_files:
                    # Save to temp file
                    suffix = Path(uf.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uf.getbuffer())
                        sources_to_process.append(tmp.name)

            # Handle URL
            if url_input and url_input.startswith("http"):
                sources_to_process.append(url_input)

            if sources_to_process:
                total_chunks = 0
                progress = st.progress(0.0)
                status = st.empty()

                for i, source in enumerate(sources_to_process):
                    name = Path(source).name if not source.startswith("http") else source[:50]
                    status.text(f"Processing: {name}...")

                    try:
                        docs = process_document(source)
                        count = vs.add_documents(docs)
                        total_chunks += count
                    except Exception as e:
                        st.error(f"Error processing {name}: {e}")

                    progress.progress((i + 1) / len(sources_to_process))

                    # Cleanup temp files
                    if not source.startswith("http") and os.path.exists(source):
                        os.unlink(source)

                status.empty()
                progress.empty()

                # Rebuild RAG chain's reference to updated store
                st.session_state.rag_chain = RAGChain(vs)
                rag = st.session_state.rag_chain

                st.success(f"Indexed {total_chunks} chunks from {len(sources_to_process)} source(s)")
                st.rerun()
            else:
                st.warning("Upload files or paste a URL first.")

    # --- Knowledge Base Management ---
    with st.expander("Knowledge Base"):
        sources = vs.get_all_sources()
        if sources:
            for source in sources:
                col_name, col_del = st.columns([3, 1])
                with col_name:
                    st.text(f"  {source}")
                with col_del:
                    if st.button("X", key=f"del_{source}", help=f"Remove {source}"):
                        vs.delete_source(source)
                        st.rerun()

            st.divider()
            if st.button("Clear All", type="secondary", use_container_width=True):
                vs.clear_all()
                st.session_state.rag_chain = RAGChain(vs)
                st.rerun()
        else:
            st.info("No documents indexed yet. Upload some above!")

    st.divider()

    # --- LLM Settings ---
    with st.expander("LLM Settings", expanded=True):
        providers = get_available_providers()

        provider = st.selectbox(
            "Provider",
            options=list(providers.keys()),
            index=list(providers.keys()).index(st.session_state.provider)
            if st.session_state.provider in providers else 0,
        )
        st.session_state.provider = provider

        models = providers.get(provider, {}).get("models", ["llama3"])
        default_model = providers.get(provider, {}).get("default", models[0])
        model = st.selectbox(
            "Model",
            options=models,
            index=models.index(default_model) if default_model in models else 0,
        )
        st.session_state.model = model

        st.session_state.temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.temperature,
            step=0.1,
            help="Lower = more precise, Higher = more creative",
        )

    # --- Mode & Options ---
    with st.expander("Assistant Mode", expanded=True):
        modes = {
            "qa": "Q&A - Answer questions from your documents",
            "summarize": "Summarize - Get document summaries",
            "extract_tasks": "Extract Tasks - Find action items & to-dos",
            "compare": "Compare - Compare across documents",
            "explain": "Explain - Break down complex topics",
        }

        mode = st.radio(
            "Mode",
            options=list(modes.keys()),
            format_func=lambda x: modes[x],
            index=list(modes.keys()).index(st.session_state.mode),
        )
        st.session_state.mode = mode

        st.session_state.use_web_search = st.toggle(
            "Web Search Fallback",
            value=st.session_state.use_web_search,
            help="Search the web when local knowledge base lacks relevant info",
        )

    # --- Chat Controls ---
    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        rag.clear_history()
        st.rerun()


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

# Header
mode_labels = {
    "qa": "Q&A Mode",
    "summarize": "Summarize Mode",
    "extract_tasks": "Task Extraction Mode",
    "compare": "Comparison Mode",
    "explain": "Explanation Mode",
}
mode_colors = {
    "qa": "#667eea",
    "summarize": "#f093fb",
    "extract_tasks": "#4facfe",
    "compare": "#43e97b",
    "explain": "#fa709a",
}

current_mode = st.session_state.mode
st.markdown(
    f'<p style="color: {mode_colors[current_mode]}; font-weight: 600;">'
    f'{mode_labels[current_mode]} | {st.session_state.provider} / {st.session_state.model}'
    f'{"  |  Web Search ON" if st.session_state.use_web_search else ""}</p>',
    unsafe_allow_html=True,
)

# Display chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show sources if available
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])} chunks)"):
                for src in msg["sources"]:
                    source_name = src["metadata"].get("source", "unknown")
                    chunk_idx = src["metadata"].get("chunk_index", "?")
                    score = src.get("score", 0)
                    preview = src["content"][:200] + "..." if len(src["content"]) > 200 else src["content"]
                    st.markdown(
                        f"""<div class="source-card">
                        <strong>{source_name}</strong> (Chunk {chunk_idx})
                        <span class="score"> | Score: {score:.3f}</span><br/>
                        <small>{preview}</small>
                        </div>""",
                        unsafe_allow_html=True,
                    )

# Chat input
if prompt := st.chat_input("Ask anything about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get sources for display
    sources = rag.get_sources_for_query(prompt) if vs.doc_count() > 0 else []

    # Generate response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        try:
            for token in rag.query(
                user_query=prompt,
                provider=st.session_state.provider,
                model=st.session_state.model,
                mode=st.session_state.mode,
                temperature=st.session_state.temperature,
                use_web_search=st.session_state.use_web_search,
                stream=True,
            ):
                full_response += token
                response_placeholder.markdown(full_response + "  ")

            response_placeholder.markdown(full_response)
        except Exception as e:
            full_response = f"**Error:** {str(e)}\n\nPlease check your LLM provider settings."
            response_placeholder.markdown(full_response)

        # Show sources
        if sources:
            with st.expander(f"Sources ({len(sources)} chunks)"):
                for src in sources:
                    source_name = src["metadata"].get("source", "unknown")
                    chunk_idx = src["metadata"].get("chunk_index", "?")
                    score = src.get("score", 0)
                    preview = src["content"][:200] + "..." if len(src["content"]) > 200 else src["content"]
                    st.markdown(
                        f"""<div class="source-card">
                        <strong>{source_name}</strong> (Chunk {chunk_idx})
                        <span class="score"> | Score: {score:.3f}</span><br/>
                        <small>{preview}</small>
                        </div>""",
                        unsafe_allow_html=True,
                    )

    # Save to session
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "sources": sources,
    })


# ---------------------------------------------------------------------------
# Empty state
# ---------------------------------------------------------------------------

if not st.session_state.messages and vs.doc_count() == 0:
    st.markdown("---")
    st.markdown("### Welcome to SmartRAG!")
    st.markdown("""
    **Get started in 3 steps:**

    1. **Upload documents** using the sidebar (PDF, DOCX, TXT, MD, CSV, JSON, or URLs)
    2. **Choose your LLM** provider (OpenAI, Anthropic, or free local Ollama)
    3. **Ask questions** about your documents!

    **Powerful features:**
    - **Hybrid search** (vector + keyword) for precise retrieval
    - **5 assistant modes**: Q&A, Summarize, Extract Tasks, Compare, Explain
    - **Web search fallback** when your docs don't have the answer
    - **Source citations** so you always know where info came from
    - **Conversation memory** for follow-up questions

    **Setup (both options are 100% free!):**
    ```
    Option A — Groq (cloud, super fast):
      1. Get free API key at console.groq.com/keys
      2. Add GROQ_API_KEY=gsk_... to your .env file
      3. Select "Groq" in the sidebar

    Option B — Ollama (local, offline):
      1. Install Ollama from ollama.com
      2. Run: ollama pull llama3
      3. Select "Ollama (Local)" in the sidebar
    ```
    """)

elif not st.session_state.messages and vs.doc_count() > 0:
    st.markdown("---")
    st.markdown(
        f"### Knowledge base ready! ({vs.doc_count()} chunks from {vs.source_count()} documents)"
    )
    st.markdown("Ask me anything about your documents below.")
