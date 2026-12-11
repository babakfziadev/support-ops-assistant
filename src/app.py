import uuid
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from src.graph import build_graph


def _print_new_ai_messages(result: dict, start_idx: int) -> int:
    msgs = result.get("messages", [])
    for i in range(start_idx, len(msgs)):
        msg = msgs[i]
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            print(f"\nAssistant: {msg.content}\n")
    return len(msgs)


def run_cli() -> None:
    graph = build_graph()
    thread_id = f"session-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    seen_count = 0

    print("Support & Operations Assistant started. Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        state_input = {"messages": [HumanMessage(content=user_input)]}

        while True:
            result = graph.invoke(state_input, config=config)
            seen_count = _print_new_ai_messages(result, seen_count)

            interrupts = result.get("__interrupt__")
            if interrupts:
                payload = interrupts[0].value
                action_info = payload.get("pending_action", {})
                args = action_info.get("args", {})
                print("\n--- ACTION APPROVAL REQUIRED ---")
                print(f"Tool: {action_info.get('tool_name')}")
                print(f"To: {args.get('to_email')}")
                print(f"Subject: {args.get('subject')}")
                print(f"Body:\n{args.get('body')}")
                print("--------------------------------")

                while True:
                    choice = input("Approve sending this email? (y/n): ").strip().lower()
                    if choice in {"y", "yes"}:
                        state_input = Command(resume={"approved": True})
                        break
                    if choice in {"n", "no"}:
                        state_input = Command(resume={"approved": False})
                        break
                    print("Please enter 'y' or 'n'.")
                continue

            break


if __name__ == "__main__":
    run_cli()