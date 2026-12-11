from pathlib import Path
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


@tool
def search_knowledge_base(query: str, k: int = 3) -> str:
    """Search FAQ documents and pricing plans in the local knowledge base."""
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
def send_customer_email(to_email: str, subject: str, body: str) -> str:
    """Simulated tool to send an email to a customer (safe local mock)."""
    return (
        f"[SIMULATED EMAIL SENT]\n"
        f"To: {to_email}\n"
        f"Subject: {subject}\n"
        f"Body:\n{body}"
    )