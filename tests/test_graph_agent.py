from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from agents.graph_agent import build_graph


@tool
def search_arxiv_tool(query: str) -> str:
    """Recherche factice."""
    return "2612.00001v1: Article factice"


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def test_graph_calls_tool_then_answers():
    call = AIMessage(content="", tool_calls=[{"name": "search_arxiv_tool", "args": {"query": "mcp"}, "id": "c1"}])
    llm = FakeLLM([call, AIMessage(content="Voici 2612.00001v1")])
    graph = build_graph(llm=llm, tools=[search_arxiv_tool])
    result = graph.invoke({"messages": [("user", "q")]})
    assert [m.type for m in result["messages"]] == ["human", "ai", "tool", "ai"]
    assert result["messages"][-1].content == "Voici 2612.00001v1"


def test_thread_memory_is_kept_per_thread_id():
    llm = FakeLLM([AIMessage(content="a1"), AIMessage(content="a2"), AIMessage(content="a3")])
    graph = build_graph(MemorySaver(), llm=llm, tools=[search_arxiv_tool])
    t1 = {"configurable": {"thread_id": "t1"}}
    graph.invoke({"messages": [("user", "premier")]}, t1)
    graph.invoke({"messages": [("user", "second")]}, t1)
    graph.invoke({"messages": [("user", "autre")]}, {"configurable": {"thread_id": "t2"}})
    assert len(llm.seen[1]) == 4  # système + humain, IA, humain
    assert len(llm.seen[2]) == 2  # nouveau fil : système + humain