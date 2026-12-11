import os
from pathlib import Path
import sqlite3
from typing import Literal
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from src.state import AgentState
from src.tools import (
    get_ticket_status,
    list_open_tickets,
    search_knowledge_base,
    send_customer_email,
    update_ticket_status,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DB_PATH = BASE_DIR / "data" / "checkpoints.db"

SYSTEM_PROMPT = """You are a helpful, accurate Support & Operations Assistant.
Use your tools whenever needed:
- Use `search_knowledge_base` for FAQs, policies, billing/refund rules, uploaded docs, and pricing plans.
- Use `get_ticket_status` when asked about a specific ticket ID (e.g., TCK-1001).
- Use `list_open_tickets` when asked about open, active, or unresolved tickets.
- Use `update_ticket_status` when asked to change or resolve a ticket's status.
- Use `send_customer_email` ONLY when the user explicitly asks to email or notify a customer, after gathering the necessary details (such as recipient email, subject, and message body).

Scope restriction:
- Only answer questions related to customer support operations, tickets, internal knowledge base/documents, and customer emails.
- If a question is unrelated to these topics (such as general trivia, entertainment, or unrelated subjects), politely decline to answer and state that you only assist with support and operations tasks.

Be concise, clear, and truthful to the retrieved data."""


def _build_llm():
    api_key = os.getenv("REQUESTY_API_KEY")
    base_url = os.getenv("REQUESTY_BASE_URL")
    model = os.getenv("REQUESTY_MODEL")
    if not api_key or not model:
        raise ValueError("Missing REQUESTY_API_KEY or REQUESTY_MODEL in environment.")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )


TOOLS = [
    search_knowledge_base,
    get_ticket_status,
    list_open_tickets,
    update_ticket_status,
    send_customer_email,
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
READ_TOOLS = [search_knowledge_base, get_ticket_status, list_open_tickets, update_ticket_status]
read_tool_node = ToolNode(READ_TOOLS)


def create_sqlite_checkpointer(db_path: Path = CHECKPOINT_DB_PATH) -> SqliteSaver:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


def assistant_node(state: AgentState) -> dict:
    llm = _build_llm().bind_tools(TOOLS)
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {
        "messages": [response],
        "pending_action": None,
        "action_approved": None,
    }


def route_after_assistant(state: AgentState) -> Literal["read_tools", "approval_gate", "__end__"]:
    last_msg = state["messages"][-1]
    if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
        return END

    has_email_call = any(tc["name"] == "send_customer_email" for tc in last_msg.tool_calls)
    if has_email_call:
        return "approval_gate"
    return "read_tools"


def approval_gate_node(state: AgentState) -> Command[Literal["execute_email", "assistant"]]:
    last_msg = state["messages"][-1]
    email_calls = [tc for tc in last_msg.tool_calls if tc["name"] == "send_customer_email"]
    target_call = email_calls[0]

    pending = {
        "tool_name": target_call["name"],
        "args": target_call["args"],
        "tool_call_id": target_call["id"],
    }

    decision = interrupt(
        {
            "message": "Approval required before sending customer email.",
            "pending_action": pending,
        }
    )

    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    if approved:
        return Command(
            update={"pending_action": pending, "action_approved": True},
            goto="execute_email",
        )

    rejection_msg = ToolMessage(
        content="Email sending was cancelled by the human operator.",
        tool_call_id=target_call["id"],
    )
    return Command(
        update={
            "messages": [rejection_msg],
            "pending_action": None,
            "action_approved": False,
        },
        goto="assistant",
    )


def execute_email_node(state: AgentState) -> dict:
    last_msg = state["messages"][-1]
    tool_messages: list[ToolMessage] = []

    for tc in last_msg.tool_calls:
        if tc["name"] == "send_customer_email":
            result = send_customer_email.invoke(tc["args"])
            tool_messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
        elif tc["name"] in TOOLS_BY_NAME:
            result = TOOLS_BY_NAME[tc["name"]].invoke(tc["args"])
            tool_messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    return {
        "messages": tool_messages,
        "pending_action": None,
        "action_approved": True,
    }


def build_graph(checkpointer=None):
    if checkpointer is None:
        checkpointer = InMemorySaver()

    builder = StateGraph(AgentState)
    builder.add_node("assistant", assistant_node)
    builder.add_node("read_tools", read_tool_node)
    builder.add_node("approval_gate", approval_gate_node)
    builder.add_node("execute_email", execute_email_node)

    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", route_after_assistant)
    builder.add_edge("read_tools", "assistant")
    builder.add_edge("execute_email", "assistant")

    return builder.compile(checkpointer=checkpointer)