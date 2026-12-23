import os
import html
import time
import uuid
from urllib.parse import quote

import requests
import streamlit as st

st.set_page_config(
    page_title="Brahmastra AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1080px;
    }
    .hero-card {
        background: linear-gradient(135deg, #141923 0%, #1B1624 100%);
        border: 1px solid #262E3F;
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: #F8FAFC;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.5;
    }
    .stack-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.9rem;
    }
    .stack-pill {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid #2A3346;
        color: #CBD5E1;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 500;
    }
    .source-card {
        background: #101520;
        border: 1px solid #242C3D;
        border-left: 3px solid #E11D48;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .source-header {
        font-size: 0.82rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-bottom: 0.35rem;
    }
    .source-body {
        font-size: 0.86rem;
        color: #CBD5E1;
        line-height: 1.5;
        white-space: pre-wrap;
    }
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
        margin-top: 0.65rem;
        margin-bottom: 0.25rem;
    }
    .meta-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid transparent;
    }
    .chip-rag {
        background: rgba(225, 29, 72, 0.14);
        color: #FDA4AF;
        border-color: rgba(225, 29, 72, 0.35);
    }
    .chip-web {
        background: rgba(16, 185, 129, 0.14);
        color: #6EE7B7;
        border-color: rgba(16, 185, 129, 0.35);
    }
    .chip-general {
        background: rgba(59, 130, 246, 0.14);
        color: #93C5FD;
        border-color: rgba(59, 130, 246, 0.35);
    }
    .chip-neutral {
        background: rgba(148, 163, 184, 0.12);
        color: #CBD5E1;
        border-color: rgba(148, 163, 184, 0.25);
    }
    .status-pill-ok {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .status-pill-err {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(239, 68, 68, 0.16);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def check_health(base_url: str) -> tuple[bool, int | None, str]:
    start = time.perf_counter()
    try:
        resp = requests.get(f"{base_url}/health", timeout=4)
        ms = int((time.perf_counter() - start) * 1000)
        return (True, ms, "Connected") if resp.ok else (False, ms, f"HTTP {resp.status_code}")
    except requests.RequestException:
        return False, None, "Unreachable"


def fetch_documents(base_url: str) -> list[dict]:
    try:
        resp = requests.get(f"{base_url}/api/v1/rag/documents", timeout=5)
        if resp.ok:
            return resp.json().get("documents", [])
    except requests.RequestException:
        pass
    return []


def delete_document_api(base_url: str, filename: str) -> dict:
    resp = requests.delete(f"{base_url}/api/v1/rag/documents/{quote(filename, safe='')}", timeout=60)
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
    return resp.json()


def upload_document_api(base_url: str, uploaded_file) -> dict:
    resp = requests.post(
        f"{base_url}/api/v1/rag/upload",
        files={
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream",
            )
        },
        timeout=120,
    )
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
    return resp.json()


def run_agent(base_url: str, query: str, session_id: str) -> tuple[dict, float]:
    start = time.perf_counter()
    resp = requests.post(
        f"{base_url}/api/v1/agent/run",
        json={"query": query, "session_id": session_id},
        timeout=120,
    )
    elapsed = time.perf_counter() - start
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
    return resp.json(), elapsed


def query_rag_inspector(base_url: str, question: str, top_k: int) -> tuple[dict, float]:
    start = time.perf_counter()
    resp = requests.post(
        f"{base_url}/api/v1/rag/query",
        json={"question": question, "top_k": top_k},
        timeout=60,
    )
    elapsed = time.perf_counter() - start
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
    return resp.json(), elapsed


def render_meta_strip(route: str, latency: float | None, source_count: int) -> None:
    route_clean = (route or "unknown").strip().lower()
    if route_clean == "rag":
        chip_class, route_label = "chip-rag", "RAG Retrieval"
    elif route_clean == "web":
        chip_class, route_label = "chip-web", "Web Search"
    else:
        chip_class, route_label = "chip-general", f"Route: {route_clean.upper()}"

    latency_html = f'<span class="meta-chip chip-neutral">{latency:.2f}s</span>' if latency is not None else ""
    sources_html = (
        f'<span class="meta-chip chip-neutral">{source_count} source{"s" if source_count != 1 else ""}</span>'
        if source_count > 0
        else ""
    )
    st.markdown(
        f"""
        <div class="meta-strip">
            <span class="meta-chip {chip_class}">{html.escape(route_label)}</span>
            {latency_html}
            {sources_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source_cards(sources: list[dict]) -> None:
    for idx, src in enumerate(sources, start=1):
        if isinstance(src, dict):
            filename = str(src.get("source", "Document"))
            page = src.get("page")
            url = src.get("url")
            content = str(src.get("content", "")).strip()
            header = f"[{idx}] {filename}" + (f" · Page {page}" if page is not None else "")
            link_html = (
                f' · <a href="{html.escape(url)}" target="_blank" style="color:#FDA4AF;">Open link</a>'
                if url
                else ""
            )
        else:
            header, link_html, content = f"[{idx}] Reference", "", str(src)

        st.markdown(
            f"""
            <div class="source-card">
                <div class="source-header">{html.escape(header)}{link_html}</div>
                <div class="source-body">{html.escape(content)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def build_markdown_export(session_id: str, messages: list[dict]) -> str:
    lines = [f"# Brahmastra AI Transcript ({session_id})", ""]
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Brahmastra AI"
        lines.append(f"## {role}")
        lines.append(msg["content"])
        if msg.get("route"):
            lines.append(f"\n*Route: `{msg['route']}`*")
        if msg.get("sources"):
            lines.append("\n**Sources:**")
            for src in msg["sources"]:
                if isinstance(src, dict):
                    loc = f"Page {src['page']}" if src.get("page") is not None else (src.get("url") or "web")
                    lines.append(f"- {src.get('source', 'doc')} ({loc}): {src.get('content', '')}")
        lines.append("\n---\n")
    return "\n".join(lines)


# Session State
if "backend_url" not in st.session_state:
    st.session_state.backend_url = (os.getenv("API_BASE_URL") or os.getenv("BACKEND_URL") or "http://127.0.0.1:8000").rstrip("/")
if "sessions" not in st.session_state:
    st.session_state.sessions = {"default_session": []}
if "active_session" not in st.session_state:
    st.session_state.active_session = "default_session"
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "health_cache" not in st.session_state:
    st.session_state.health_cache = check_health(st.session_state.backend_url)
if "kb_docs" not in st.session_state:
    st.session_state.kb_docs = fetch_documents(st.session_state.backend_url)


# Sidebar
with st.sidebar:
    st.markdown("### ⚡ Brahmastra AI")
    st.caption("Multi-Agent Research & RAG Platform")

    online, ping_ms, status_msg = st.session_state.health_cache
    status_col, btn_col = st.columns([3, 1], vertical_alignment="center")
    with status_col:
        if online:
            st.markdown(f'<span class="status-pill-ok">● API Online · {ping_ms}ms</span>', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="status-pill-err">● API {html.escape(status_msg)}</span>', unsafe_allow_html=True)
    with btn_col:
        if st.button("↻", help="Refresh status & documents", use_container_width=True):
            st.session_state.health_cache = check_health(st.session_state.backend_url)
            st.session_state.kb_docs = fetch_documents(st.session_state.backend_url)
            st.rerun()

    st.divider()
    st.markdown("##### Sessions")
    session_names = list(st.session_state.sessions.keys())
    selected_session = st.selectbox(
        "Active session",
        options=session_names,
        index=session_names.index(st.session_state.active_session),
        label_visibility="collapsed",
    )
    st.session_state.active_session = selected_session

    c1, c2 = st.columns(2)
    with c1:
        if st.button("+ New", use_container_width=True):
            new_id = f"session_{uuid.uuid4().hex[:6]}"
            st.session_state.sessions[new_id] = []
            st.session_state.active_session = new_id
            st.rerun()
    with c2:
        if st.button("Clear", use_container_width=True):
            st.session_state.sessions[st.session_state.active_session] = []
            st.rerun()

    current_msgs = st.session_state.sessions[st.session_state.active_session]
    if current_msgs:
        st.download_button(
            label="Export Transcript (.md)",
            data=build_markdown_export(st.session_state.active_session, current_msgs),
            file_name=f"brahmastra_{st.session_state.active_session}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.divider()
    st.markdown("##### Knowledge Base (ChromaDB)")
    uploaded = st.file_uploader(
        "Upload PDF, TXT, or MD",
        type=["pdf", "txt", "md"],
        help="Files are chunked and stored persistently in ChromaDB.",
    )
    if st.button("Ingest Document", type="primary", disabled=uploaded is None, use_container_width=True):
        with st.spinner(f"Indexing {uploaded.name}..."):
            try:
                res = upload_document_api(st.session_state.backend_url, uploaded)
                st.session_state.kb_docs = fetch_documents(st.session_state.backend_url)
                st.toast(f"Indexed {uploaded.name} ({res.get('chunks_ingested', 0)} chunks)", icon="✅")
                st.rerun()
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    if st.session_state.kb_docs:
        st.caption(f"Stored in ChromaDB ({len(st.session_state.kb_docs)} files):")
        for doc in st.session_state.kb_docs:
            dcol1, dcol2 = st.columns([4, 1], vertical_alignment="center")
            with dcol1:
                st.markdown(f"`{doc['filename']}` ({doc['chunks']})")
            with dcol2:
                if st.button("✕", key=f"del_{doc['filename']}", help=f"Delete {doc['filename']}"):
                    try:
                        delete_document_api(st.session_state.backend_url, doc["filename"])
                        st.session_state.kb_docs = fetch_documents(st.session_state.backend_url)
                        st.toast(f"Deleted {doc['filename']}", icon="🗑️")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")
    else:
        st.caption("No documents indexed yet.")

    st.divider()
    with st.expander("Connection Settings", expanded=False):
        new_url = st.text_input("FastAPI Base URL", value=st.session_state.backend_url).rstrip("/")
        if new_url != st.session_state.backend_url:
            st.session_state.backend_url = new_url
            st.session_state.health_cache = check_health(new_url)
            st.session_state.kb_docs = fetch_documents(new_url)
            st.rerun()


# Workspace Switcher (works across all Streamlit versions)
if hasattr(st, "segmented_control"):
    mode = st.segmented_control(
        "Workspace",
        options=["Agent Workspace", "RAG Inspector"],
        default="Agent Workspace",
        label_visibility="collapsed",
    ) or "Agent Workspace"
else:
    mode = st.radio(
        "Workspace",
        options=["Agent Workspace", "RAG Inspector"],
        horizontal=True,
        label_visibility="collapsed",
    )

if mode == "Agent Workspace":
    messages = st.session_state.sessions[st.session_state.active_session]

    if not messages:
        st.markdown(
            """
            <div class="hero-card">
                <div class="hero-title">Brahmastra AI</div>
                <p class="hero-subtitle">
                    Multi-agent orchestration powered by a LangGraph Supervisor (RAG · Web · General),
                    persistent ChromaDB retrieval, and a self-correcting Verifier Agent.
                </p>
                <div class="stack-row">
                    <span class="stack-pill">FastAPI</span>
                    <span class="stack-pill">LangGraph Supervisor</span>
                    <span class="stack-pill">ChromaDB RAG</span>
                    <span class="stack-pill">Web Search</span>
                    <span class="stack-pill">Self-Correcting Verifier</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("Try a quick prompt:")
        col1, col2, col3 = st.columns(3)
        starters = [
            ("Explain LangGraph routing", "Explain how a LangGraph Supervisor routes between RAG, Web, and General agents in 4 concise bullets."),
            ("Query uploaded docs", "Summarize the key facts, codes, or takeaways from my uploaded documents with citations."),
            ("Live web lookup", "Search the web for what FastAPI is used for and list 3 key strengths."),
        ]
        for col, (title, full_prompt) in zip((col1, col2, col3), starters):
            with col:
                if st.button(title, use_container_width=True):
                    st.session_state.pending_prompt = full_prompt
                    st.rerun()

    for msg in messages:
        avatar = "🧑‍💻" if msg["role"] == "user" else "⚡"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                sources = msg.get("sources") or []
                render_meta_strip(msg.get("route", ""), msg.get("latency"), len(sources))
                if sources:
                    with st.expander(f"View Sources ({len(sources)})", expanded=False):
                        render_source_cards(sources)

    typed_prompt = st.chat_input("Ask Brahmastra AI anything, query your docs, or search the web...")
    prompt = typed_prompt or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt:
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="⚡"):
            with st.status("Running Brahmastra multi-agent pipeline...", expanded=True) as status:
                st.write("1. **Supervisor** classifying intent (`rag` · `web` · `general`)...")
                st.write("2. **Worker Agent** retrieving context and generating draft...")
                st.write("3. **Verifier Agent** checking grounding & revising if needed...")
                try:
                    data, latency = run_agent(
                        st.session_state.backend_url,
                        prompt,
                        st.session_state.active_session,
                    )
                    route = data.get("route_taken", "unknown")
                    status.update(
                        label=f"Completed via `{route}` route in {latency:.2f}s",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    status.update(label="Pipeline error", state="error", expanded=True)
                    st.error(f"Request failed: {exc}")
                    st.stop()

            answer = data.get("final_answer", "").strip() or "_No answer returned._"
            sources = data.get("sources") or []

            st.markdown(answer)
            render_meta_strip(route, latency, len(sources))
            if sources:
                with st.expander(f"View Sources ({len(sources)})", expanded=False):
                    render_source_cards(sources)

            messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "route": route,
                    "latency": latency,
                    "sources": sources,
                }
            )

else:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">RAG Vector Inspector</div>
            <p class="hero-subtitle">
                Query ChromaDB directly via <code>POST /api/v1/rag/query</code> to inspect the grounded answer,
                raw retrieved chunks, and page-level metadata.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("rag_inspector_form", clear_on_submit=False):
        q_col, k_col = st.columns([5, 1])
        with q_col:
            rag_query = st.text_input(
                "Vector search question",
                placeholder="e.g., What is the internal test code and lab room number?",
            )
        with k_col:
            top_k = st.number_input("Top K", min_value=1, max_value=10, value=4)
        submitted = st.form_submit_button("Search ChromaDB", type="primary")

    if submitted and rag_query.strip():
        with st.spinner("Searching ChromaDB embeddings..."):
            try:
                res, latency = query_rag_inspector(st.session_state.backend_url, rag_query.strip(), int(top_k))
                chunks = res.get("sources") or []
                m1, m2 = st.columns(2)
                m1.metric("Retrieved Chunks", len(chunks))
                m2.metric("Query Latency", f"{latency * 1000:.0f} ms")
                if res.get("answer"):
                    st.markdown("##### Direct RAG Answer")
                    st.markdown(res["answer"])
                st.divider()
                if chunks:
                    st.markdown("##### Retrieved Chunks")
                    render_source_cards(chunks)
                else:
                    st.info("No matching chunks found. Upload a PDF, TXT, or MD file in the sidebar.")
            except Exception as exc:
                st.error(f"RAG query failed: {exc}")