from datetime import datetime, timezone
import os
from pathlib import Path
import smtplib
from email.message import EmailMessage
import sqlite3
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
SQLITE_PATH = BASE_DIR / "data" / "support.db"
COLLECTION_NAME = "support_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings: HuggingFaceEmbeddings | None = None
_vectorstore: Chroma | None = None


def _get_vectorstore() -> Chroma:
    global _embeddings, _vectorstore
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    if _vectorstore is None:
        _vectorstore = Chroma(
            persist_directory=str(CHROMA_DIR),
            collection_name=COLLECTION_NAME,
            embedding_function=_embeddings,
        )
    return _vectorstore


def _ensure_tables(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id TEXT PRIMARY KEY,
            customer_name TEXT NOT NULL,
            customer_email TEXT NOT NULL,
            subject TEXT NOT NULL,
            status TEXT NOT NULL,
            priority TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS sent_emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            to_email TEXT NOT NULL,
            subject TEXT NOT NULL,
            body TEXT NOT NULL,
            delivery_mode TEXT NOT NULL,
            sent_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def _try_send_smtp(to_email: str, subject: str, body: str) -> str | None:
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587").strip() or "587")

    if not smtp_host or not smtp_user or not smtp_pass:
        return None

    msg = EmailMessage()
    msg["From"] = smtp_user
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)
    return "smtp_sent"


@tool
def search_knowledge_base(query: str, k: int = 3) -> str:
    """Search FAQ documents, uploaded files, and pricing plans in the local knowledge base."""
    if not CHROMA_DIR.exists():
        return "Knowledge base is not initialized yet. Run src/ingest.py first."

    vectorstore = _get_vectorstore()
    docs = vectorstore.similarity_search(query, k=k)
    if not docs:
        return "No matching information found in the knowledge base."

    results: list[str] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        doc_type = doc.metadata.get("doc_type", "unknown")
        results.append(
            f"[{i}] source={source} | type={doc_type}\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(results)


@tool
def get_ticket_status(ticket_id: str) -> str:
    """Look up support ticket status and details from SQLite by ticket ID (e.g., TCK-1001)."""
    clean_id = ticket_id.strip().upper()
    if not SQLITE_PATH.exists():
        return "Tickets database not found. Run src/ingest.py first."

    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_tables(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT ticket_id, customer_name, customer_email, subject, status, priority, updated_at
            FROM tickets
            WHERE UPPER(ticket_id) = ?
            """,
            (clean_id,),
        )
        row = cursor.fetchone()
    finally:
        conn.close()

    if row is None:
        return f"Ticket '{clean_id}' was not found."

    return (
        f"Ticket ID: {row['ticket_id']}\n"
        f"Customer: {row['customer_name']} ({row['customer_email']})\n"
        f"Subject: {row['subject']}\n"
        f"Status: {row['status']}\n"
        f"Priority: {row['priority']}\n"
        f"Last Updated: {row['updated_at']}"
    )


@tool
def list_open_tickets() -> str:
    """List all tickets that are not yet Resolved."""
    if not SQLITE_PATH.exists():
        return "Tickets database not found. Run src/ingest.py first."

    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_tables(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT ticket_id, customer_name, subject, status, priority, updated_at
            FROM tickets
            WHERE LOWER(status) != 'resolved'
            ORDER BY ticket_id ASC
            """
        )
        rows = cursor.fetchall()
    finally:
        conn.close()

    if not rows:
        return "There are currently no unresolved tickets."

    lines = [
        f"- {r['ticket_id']} | {r['customer_name']} | {r['subject']} | Status: {r['status']} | Priority: {r['priority']}"
        for r in rows
    ]
    return "Active / Unresolved Tickets:\n" + "\n".join(lines)


@tool
def update_ticket_status(ticket_id: str, new_status: str) -> str:
    """Update the status of a ticket (e.g., In Progress, Pending Review, Resolved)."""
    clean_id = ticket_id.strip().upper()
    clean_status = new_status.strip()
    if not SQLITE_PATH.exists():
        return "Tickets database not found. Run src/ingest.py first."

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    conn = sqlite3.connect(SQLITE_PATH)
    try:
        _ensure_tables(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE tickets
            SET status = ?, updated_at = ?
            WHERE UPPER(ticket_id) = ?
            """,
            (clean_status, now_str, clean_id),
        )
        conn.commit()
        updated = cursor.rowcount
    finally:
        conn.close()

    if updated == 0:
        return f"Ticket '{clean_id}' was not found; status was not updated."
    return f"Ticket '{clean_id}' updated to status '{clean_status}' at {now_str} UTC."


@tool
def send_customer_email(to_email: str, subject: str, body: str) -> str:
    """Send an email to a customer (logs to SQLite outbox; uses SMTP if configured in .env)."""
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    sent_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    mode = "logged_local"
    smtp_note = "Logged to local SQLite sent_emails outbox (no paid service used)."
    try:
        smtp_result = _try_send_smtp(to_email, subject, body)
        if smtp_result:
            mode = smtp_result
            smtp_note = "Sent via configured SMTP server and recorded in SQLite sent_emails."
    except Exception as exc:
        mode = "smtp_fallback_logged"
        smtp_note = f"SMTP delivery failed ({exc}); recorded in SQLite sent_emails."

    conn = sqlite3.connect(SQLITE_PATH)
    try:
        _ensure_tables(conn)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO sent_emails (to_email, subject, body, delivery_mode, sent_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (to_email.strip(), subject.strip(), body.strip(), mode, sent_at),
        )
        conn.commit()
    finally:
        conn.close()

    return (
        f"[EMAIL PROCESSED - {mode}]\n"
        f"To: {to_email}\n"
        f"Subject: {subject}\n"
        f"Time: {sent_at}\n"
        f"Note: {smtp_note}\n"
        f"Body:\n{body}"
    )