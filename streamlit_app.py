import sqlite3
import uuid
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
import streamlit as st

from src.graph import build_graph, create_sqlite_checkpointer
from src.ingest import SQLITE_PATH, ingest_uploaded_file, init_sample_tickets_db

st.set_page_config(
    page_title="Support & Operations Assistant",
    page_icon="🛠️",
    layout="wide",
)


@st.cache_resource
def get_compiled_graph():
    init_sample_tickets_db()
    checkpointer = create_sqlite_checkpointer()
    return build_graph(checkpointer=checkpointer)


def _fetch_tickets() -> list[dict]:
    init_sample_tickets_db()
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT ticket_id, customer_name, customer_email, subject, status, priority, updated_at
            FROM tickets
            ORDER BY ticket_id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _fetch_sent_emails() -> list[dict]:
    init_sample_tickets_db()
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT id, to_email, subject, body, delivery_mode, sent_at
            FROM sent_emails
            ORDER BY id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _extract_display_messages(state_values: dict) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for msg in state_values.get("messages", []):
        if isinstance(msg, HumanMessage):
            items.append(("user", str(msg.content)))
        elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            items.append(("assistant", str(msg.content)))
    return items


def _get_active_interrupt(graph, config: dict) -> dict | None:
    snap = graph.get_state(config)
    if not snap or not snap.tasks:
        return None
    for task in snap.tasks:
        if getattr(task, "interrupts", None):
            return task.interrupts[0].value
    return None


graph = get_compiled_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"ops-{uuid.uuid4().hex[:8]}"

config = {"configurable": {"thread_id": st.session_state.thread_id}}

with st.sidebar:
    st.title("⚙️ Session & Controls")
    st.caption(f"Thread ID: `{st.session_state.thread_id}`")
    if st.button("🆕 New Conversation Thread", width="stretch"):
        st.session_state.thread_id = f"ops-{uuid.uuid4().hex[:8]}"
        st.rerun()

    st.divider()
    st.markdown("**Sample Prompts**")
    st.code("Check status of TCK-1001", language="text")
    st.code("List all open tickets", language="text")
    st.code("What is our refund policy?", language="text")
    st.code(
        "Send an email to sara.ahmadi@example.com about TCK-1001 invoice update.",
        language="text",
    )

st.title("🛠️ Support & Operations Assistant")
st.caption("LangGraph • Local ChromaDB RAG • SQLite Ops DB • Human-in-the-Loop Approval")

chat_col, ops_col = st.columns([1.35, 1.0], gap="large")

with chat_col:
    st.subheader("💬 Agent Console")
    snap = graph.get_state(config)
    history = _extract_display_messages(snap.values if snap else {})

    for role, content in history:
        with st.chat_message(role):
            st.markdown(content)

    interrupt_payload = _get_active_interrupt(graph, config)
    if interrupt_payload:
        action_info = interrupt_payload.get("pending_action", {})
        args = action_info.get("args", {})
        st.warning("⏸️ **Human-in-the-Loop Approval Required** — Confirm before sending email:")
        st.markdown(f"- **Tool:** `{action_info.get('tool_name')}`")
        st.markdown(f"- **To:** `{args.get('to_email')}`")
        st.markdown(f"- **Subject:** `{args.get('subject')}`")
        st.text_area("Email Body Preview", value=str(args.get("body", "")), height=120, disabled=True)

        btn_approve, btn_reject = st.columns(2)
        with btn_approve:
            if st.button("✅ Approve & Send", type="primary", width="stretch"):
                graph.invoke(Command(resume={"approved": True}), config=config)
                st.rerun()
        with btn_reject:
            if st.button("❌ Reject Email", width="stretch"):
                graph.invoke(Command(resume={"approved": False}), config=config)
                st.rerun()

    prompt = st.chat_input(
        "Ask about tickets, policies/pricing, or ask to draft/send a customer email...",
        disabled=bool(interrupt_payload),
    )
    if prompt:
        graph.invoke({"messages": [HumanMessage(content=prompt)]}, config=config)
        st.rerun()

with ops_col:
    st.subheader("📊 Operations Workspace")
    tab_tickets, tab_emails, tab_kb = st.tabs(["🎫 Tickets", "✉️ Sent Emails", "📚 Knowledge Base"])

    with tab_tickets:
        tickets = _fetch_tickets()
        if tickets:
            st.dataframe(tickets, width="stretch", hide_index=True)
        else:
            st.info("No tickets found.")

    with tab_emails:
        emails = _fetch_sent_emails()
        if emails:
            st.dataframe(emails, width="stretch", hide_index=True)
        else:
            st.info("No emails approved/sent yet.")

    with tab_kb:
        st.markdown("Upload a `.md`, `.txt`, `.csv`, or `.pdf` file to append to ChromaDB:")
        uploaded = st.file_uploader(
            "Choose knowledge document",
            type=["md", "txt", "csv", "pdf"],
            label_visibility="collapsed",
        )
        if uploaded is not None and st.button("📥 Index into Knowledge Base", width="stretch"):
            with st.spinner("Chunking and embedding document..."):
                chunk_count = ingest_uploaded_file(uploaded.name, uploaded.getvalue())
            st.success(f"Indexed {chunk_count} chunk(s) from `{uploaded.name}` into ChromaDB.")