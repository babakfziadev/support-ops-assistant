# 🛠️ Support & Operations Assistant

A local-first, stateful AI Support & Operations Assistant built with **LangGraph**, **ChromaDB**, **SQLite**, and **Streamlit**. Designed with production-grade agentic patterns—including **Human-in-the-Loop (HITL)** approval gates, persistent checkpointing, dynamic RAG ingestion, and automated testing—without relying on paid external infrastructure.

---

## ✨ Key Features

* **Stateful Agent Orchestration (`LangGraph`):** Routes user requests dynamically between read-only/operational tools and sensitive actions, backed by `SqliteSaver` for persistent conversation threads.
* **Human-in-the-Loop Approval Gate (`interrupt` / `resume`):** Pauses execution before sending any customer email, presenting a preview in the UI so a human operator can **Approve** or **Reject** the action.
* **Local Semantic RAG (`ChromaDB` + `HuggingFace`):** Retrieves answers from markdown FAQs, policies, pricing tables, and dynamically uploaded documents (`.md`, `.txt`, `.csv`, `.pdf`) using `sentence-transformers/all-MiniLM-L6-v2`.
* **Live Operations Database (`SQLite`):** Supports real-time ticket lookups (`get_ticket_status`), active queue inspection (`list_open_tickets`), status updates (`update_ticket_status`), and an auditable `sent_emails` outbox (with optional free SMTP delivery).
* **Interactive Web Dashboard (`Streamlit`) & CLI:** Dual interface offering a rich web workspace alongside a lightweight terminal client (`src/app.py`).
* **Automated Verification (`pytest`):** Includes unit and integration tests covering database mutations and HITL graph interruption/resumption flows.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    UI["Streamlit Web Dashboard\n(Chat + HITL + Ops Tabs)"] --> Graph["LangGraph StateGraph\n(SqliteSaver Checkpointer)"]
    Graph --> Assistant["Assistant Node\n(ChatOpenAI / OpenAI-Compatible API)"]
    Assistant -->|Read & Ops Tools| ReadTools["ToolNode\n(RAG, Ticket Lookup & Update)"]
    Assistant -->|send_customer_email| Gate["Approval Gate\n(interrupt / resume)"]
    Gate -->|Approved| ExecEmail["Execute Email Node\n(SQLite Outbox / Optional SMTP)"]
    Gate -->|Rejected| Assistant

    ReadTools --> Chroma["ChromaDB\n(all-MiniLM-L6-v2 Embeddings)"]
    ReadTools --> SQLite["SQLite Ops DB\n(tickets & sent_emails)"]
    ExecEmail --> SQLite
    UI -->|Upload .md/.txt/.csv/.pdf| Ingest["Dynamic Ingestion\n(ingest_uploaded_file)"] --> Chroma
```

---

## 📂 Project Structure

```text
support-ops-assistant/
├── data/
│   ├── docs/                  # Markdown policies & FAQ knowledge documents
│   ├── pricing.csv            # Structured pricing plans
│   ├── uploads/               # Dynamically uploaded documents via UI
│   ├── chroma_db/             # Local Chroma vector store (generated)
│   ├── support.db             # SQLite tickets & sent_emails DB (generated)
│   └── checkpoints.db         # LangGraph persistent state DB (generated)
├── src/
│   ├── app.py                 # CLI interface
│   ├── graph.py               # LangGraph StateGraph, routing & HITL gate
│   ├── ingest.py              # Initial & dynamic document ingestion + DB setup
│   ├── state.py               # TypedDict agent state schema
│   └── tools.py               # RAG, ticket operations, and email outbox tools
├── tests/
│   └── test_ops_workflow.py   # Automated pytest test suite
├── streamlit_app.py           # Streamlit web dashboard
├── requirements.txt           # Python dependencies
└── .env.example               # Environment variable template
```

---

## 🚀 Getting Started

### 1. Clone & Create Virtual Environment

```bash
git clone https://github.com/<your-username>/support-ops-assistant.git
cd support-ops-assistant

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root (you can copy from `.env.example`):

```env
REQUESTY_API_KEY=your_api_key_here
REQUESTY_BASE_URL=https://router.requesty.ai/v1
REQUESTY_MODEL=openai/gpt-4o-mini

# Optional: Configure SMTP if you want approved emails sent over real SMTP
# SMTP_HOST=smtp.gmail.com
# SMTP_PORT=587
# SMTP_USER=your_email@gmail.com
# SMTP_PASS=your_app_password
```

### 4. Initialize Knowledge Base & SQLite Database

```bash
python -m src.ingest
```

### 5. Run the Application

* **Web Dashboard (Recommended):**
  ```bash
  streamlit run streamlit_app.py
  ```
* **Terminal CLI:**
  ```bash
  python -m src.app
  ```

---

## 🧪 Running Tests

Run the automated `pytest` suite to verify database operations and the Human-in-the-Loop approval workflow:

```bash
python -m pytest -v
```

---

## 💡 Example Prompts

* `"Check the status and priority of ticket TCK-1001."`
* `"List all open tickets and update TCK-1003 to In Progress."`
* `"What is our refund policy for annual plans?"`
* `"Draft and send an email to sara.ahmadi@example.com regarding her Pro plan invoice mismatch on TCK-1001."`