from langgraph.checkpoint.memory import MemorySaver
from agents.streaming import _text
from agents.graph_agent import build_graph

graph = build_graph(MemorySaver())
cfg = {"configurable": {"thread_id": "t1"}, "recursion_limit": 13}


def ask(text):
    r = graph.invoke({"messages": [("user", text)]}, cfg)
    n_tools = sum(len(m.tool_calls) for m in r["messages"] if m.type == "ai")
    print(f"[{len(r['messages'])} messages, {n_tools} appels d'outils au total]")
    print(_text(r["messages"][-1].content), "\n")


ask("Trouve 2 articles récents sur MCP")
ask("Résume le premier")