# Support & Operations Assistant

A local-first Support & Operations Assistant built with **Python**, **LangChain**, **LangGraph**, **ChromaDB**, and **SQLite**, using an OpenAI-compatible gateway (`Requesty` with `gemma-4-31b-it`) and local HuggingFace embeddings (`sentence-transformers/all-MiniLM-L6-v2`).

## Key Features
- **Local RAG Knowledge Base:** Indexes FAQ documentation (`data/docs/faq.md`) and plan pricing (`data/pricing.csv`) into persistent local ChromaDB storage.
- **Ticket Lookup Tool:** Queries support ticket status and metadata from a local SQLite database (`data/support.db`).
- **Human-in-the-Loop Approval Gate:** Uses LangGraph `interrupt` and `Command(resume=...)` to pause before simulated customer email dispatch (`send_customer_email`) and require explicit operator approval (`y`/`n`).

## Project Structure
```text
support-ops-assistant/
├── data/
│   ├── docs/
│   │   └── faq.md
│   └── pricing.csv
├── src/
│   ├── __init__.py
│   ├── state.py
│   ├── ingest.py
│   ├── tools.py
│   ├── graph.py
│   └── app.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt