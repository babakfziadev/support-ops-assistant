import csv
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "docs"
UPLOADS_DIR = BASE_DIR / "data" / "uploads"
PRICING_CSV = BASE_DIR / "data" / "pricing.csv"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
SQLITE_PATH = BASE_DIR / "data" / "support.db"
COLLECTION_NAME = "support_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    separators=["\n## ", "\n- ", "\n", " ", ""],
)


def _get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def _load_text_documents(file_path: Path, doc_type: str) -> list[Document]:
    content = file_path.read_text(encoding="utf-8")
    if not content.strip():
        return []
    return [
        Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "doc_type": doc_type,
            },
        )
    ]


def _load_csv_documents(file_path: Path, doc_type: str) -> list[Document]:
    docs: list[Document] = []
    with file_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            formatted_row = "\n".join(
                f"{k.strip()}: {str(v).strip()}"
                for k, v in row.items()
                if k is not None and v is not None
            )
            if formatted_row.strip():
                docs.append(
                    Document(
                        page_content=formatted_row,
                        metadata={
                            "source": file_path.name,
                            "doc_type": doc_type,
                            "row_index": idx,
                        },
                    )
                )
    return docs


def _load_pdf_documents(file_path: Path, doc_type: str) -> list[Document]:
    reader = PdfReader(str(file_path))
    docs: list[Document] = []
    for page_num, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path.name,
                        "doc_type": doc_type,
                        "page": page_num + 1,
                    },
                )
            )
    return docs


def load_markdown_docs() -> list[Document]:
    docs: list[Document] = []
    if not DOCS_DIR.exists():
        return docs

    for md_file in sorted(DOCS_DIR.glob("*.md")):
        docs.extend(_load_text_documents(md_file, doc_type="faq_or_doc"))
    return docs


def load_pricing_rows() -> list[Document]:
    if not PRICING_CSV.exists():
        return []
    return _load_csv_documents(PRICING_CSV, doc_type="pricing_plan")


def init_sample_tickets_db() -> None:
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_PATH)
    try:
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
        sample_tickets = [
            (
                "TCK-1001",
                "Sara Ahmadi",
                "sara.ahmadi@example.com",
                "Invoice mismatch on Pro plan",
                "In Progress",
                "High",
                "2026-12-10 14:30",
            ),
            (
                "TCK-1002",
                "Ali Karimi",
                "ali.karimi@example.com",
                "Password reset link expired",
                "Resolved",
                "Low",
                "2026-12-09 10:15",
            ),
            (
                "TCK-1003",
                "Neda Moradi",
                "neda.moradi@example.com",
                "Requesting refund within 7-day window",
                "Pending Review",
                "Medium",
                "2026-12-11 09:00",
            ),
        ]
        cursor.executemany(
            """
            INSERT OR IGNORE INTO tickets (
                ticket_id, customer_name, customer_email, subject, status, priority, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            sample_tickets,
        )
        conn.commit()
    finally:
        conn.close()


def ingest_uploaded_file(file_name: str, file_bytes: bytes) -> int:
    """Save an uploaded .md, .txt, .csv, or .pdf file and append chunks to ChromaDB."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file_name).name
    target_path = UPLOADS_DIR / safe_name
    target_path.write_bytes(file_bytes)

    suffix = target_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        raw_docs = _load_text_documents(target_path, doc_type="uploaded_doc")
        chunks = _SPLITTER.split_documents(raw_docs)
    elif suffix == ".csv":
        chunks = _load_csv_documents(target_path, doc_type="uploaded_csv")
    elif suffix == ".pdf":
        raw_docs = _load_pdf_documents(target_path, doc_type="uploaded_pdf")
        chunks = _SPLITTER.split_documents(raw_docs)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    if not chunks:
        return 0

    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(),
    )
    vectorstore.add_documents(chunks)
    return len(chunks)


def ingest_all() -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    markdown_docs = load_markdown_docs()
    pricing_docs = load_pricing_rows()
    split_markdown_docs = _SPLITTER.split_documents(markdown_docs)

    all_docs = split_markdown_docs + pricing_docs
    if not all_docs:
        raise ValueError("No documents found to ingest in data/docs or data/pricing.csv")

    if CHROMA_DIR.exists():
        for child in CHROMA_DIR.iterdir():
            if child.is_file():
                child.unlink()

    vectorstore = Chroma.from_documents(
        documents=all_docs,
        embedding=_get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )

    init_sample_tickets_db()

    print(f"Ingested {len(split_markdown_docs)} markdown chunks + {len(pricing_docs)} pricing rows.")
    print(f"Total documents in Chroma '{COLLECTION_NAME}': {vectorstore._collection.count()}")
    print(f"SQLite tickets DB initialized at: {SQLITE_PATH}")
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    ingest_all()