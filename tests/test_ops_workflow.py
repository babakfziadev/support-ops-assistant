import sqlite3
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import src.graph as graph_mod
import src.ingest as ingest_mod
import src.tools as tools_mod


class FakeToolCallingLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self._idx = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


def test_ticket_lookup_and_status_update(tmp_path, monkeypatch):
    db_file = tmp_path / "support.db"
    monkeypatch.setattr(ingest_mod, "SQLITE_PATH", db_file)
    monkeypatch.setattr(tools_mod, "SQLITE_PATH", db_file)

    ingest_mod.init_sample_tickets_db()

    info = tools_mod.get_ticket_status.invoke({"ticket_id": "TCK-1001"})
    assert "TCK-1001" in info
    assert "Sara Ahmadi" in info

    updated_msg = tools_mod.update_ticket_status.invoke(
        {"ticket_id": "TCK-1001", "new_status": "Resolved"}
    )
    assert "Resolved" in updated_msg

    info_after = tools_mod.get_ticket_status.invoke({"ticket_id": "TCK-1001"})
    assert "Resolved" in info_after


def test_human_in_the_loop_approval_logs_email(tmp_path, monkeypatch):
    db_file = tmp_path / "support.db"
    monkeypatch.setattr(ingest_mod, "SQLITE_PATH", db_file)
    monkeypatch.setattr(tools_mod, "SQLITE_PATH", db_file)
    ingest_mod.init_sample_tickets_db()

    fake_llm = FakeToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_email_1",
                        "name": "send_customer_email",
                        "args": {
                            "to_email": "sara.ahmadi@example.com",
                            "subject": "Update on TCK-1001",
                            "body": "Your Pro plan invoice issue has been reviewed.",
                        },
                    }
                ],
            ),
            AIMessage(content="Email was sent after your approval."),
        ]
    )
    monkeypatch.setattr(graph_mod, "_build_llm", lambda: fake_llm)

    app = graph_mod.build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-thread-1"}}

    first_res = app.invoke(
        {"messages": [HumanMessage(content="Email Sara about TCK-1001")]},
        config=config,
    )
    assert "__interrupt__" in first_res

    final_res = app.invoke(Command(resume={"approved": True}), config=config)
    assert final_res["messages"][-1].content == "Email was sent after your approval."

    conn = sqlite3.connect(db_file)
    try:
        rows = conn.execute("SELECT to_email, subject FROM sent_emails").fetchall()
    finally:
        conn.close()

    assert len(rows) == 1
    assert rows[0][0] == "sara.ahmadi@example.com"
    assert "TCK-1001" in rows[0][1]