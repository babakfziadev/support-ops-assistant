from pathlib import Path
import sqlite3
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, TextLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "docs"
PRICING_CSV = BASE_DIR / "data" / "pricing.csv"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
SQLITE_PATH = BASE_DIR / "data" / "support.db"
COLLECTION_NAME = "support_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_markdown_docs() -> list[Document]:
    docs: list[Document] = []
    if not DOCS_DIR.exists():
        return docs

    for md_file in sorted(DOCS_DIR.glob("*.md")):
        loader = TextLoader(str(md_file), encoding="utf-8")
        loaded = loader.load()
        for doc in loaded:
            doc.metadata["source"] = md_file.name
            doc.metadata["doc_type"] = "faq_or_doc"
        docs.extend(loaded)
    return docs


def load_pricing_rows() -> list[Document]:
    if not PRICING_CSV.exists():
        return []

    loader = CSVLoader(file_path=str(PRICING_CSV), encoding="utf-8")
    rows = loader.load()
    pricing_docs: list[Document] = []

    for idx, row in enumerate(rows):
        # هر ردیف قیمت به صورت مستقل نگه داشته می‌شود تا پلن‌ها با هم ترکیب نشوند
        pricing_docs.append(
            Document(
                page_content=row.page_content,
                metadata={
                    "source": PRICING_CSV.name,
                    "doc_type": "pricing_plan",
                    "row_index": idx,
                },
            )
        )
    return pricing_docs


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


def ingest_all() -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    markdown_docs = load_markdown_docs()
    pricing_docs = load_pricing_rows()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n## ", "\n- ", "\n", " ", ""],
    )
    split_markdown_docs = splitter.split_documents(markdown_docs)

    all_docs = split_markdown_docs + pricing_docs
    if not all_docs:
        raise ValueError("No documents found to ingest in data/docs or data/pricing.csv")

    # پاکسازی ایندکس قبلی برای جلوگیری از تکرار رکوردها در اجرای مجدد
    if CHROMA_DIR.exists():
        for child in CHROMA_DIR.iterdir():
            if child.is_file():
                child.unlink()

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma.from_documents(
        documents=all_docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )

    init_sample_tickets_db()

    print(f"Ingested {len(split_markdown_docs)} markdown chunks + {len(pricing_docs)} pricing rows.")
    print(f"Total documents in Chroma '{COLLECTION_NAME}': {vectorstore._collection.count()}")
    print(f"SQLite tickets DB initialized at: {SQLITE_PATH}")


if __name__ == "__main__":
    ingest_all()