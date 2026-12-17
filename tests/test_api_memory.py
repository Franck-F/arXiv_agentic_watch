import asyncio
import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from pwdlib import PasswordHash

from agents.graph_agent import build_graph, repair_thread
from api import ratelimit
from api.main import app, get_agent


@tool
def noop(q: str) -> str:
    """Outil factice."""
    return "ok"


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def _done(resp):
    events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
    return events[-1]["data"]


def test_conversation_id_keeps_memory_and_isolates_threads(monkeypatch, tmp_path):
    monkeypatch.setenv("JWT_SECRET", "x" * 40)
    monkeypatch.setenv("API_USER", "franck")
    monkeypatch.setenv("API_PASSWORD_HASH", PasswordHash.recommended().hash("pw"))
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    ratelimit.chat_limiter.calls.clear()
    llm = FakeLLM([AIMessage(content=f"r{i}") for i in range(3)])
    holder = {}
    app.dependency_overrides[get_agent] = lambda: holder["g"]
    try:
        with TestClient(app) as client:
            holder["g"] = build_graph(app.state.checkpointer, llm=llm, tools=[noop])
            tok = client.post("/token", data={"username": "franck", "password": "pw"}).json()["access_token"]
            h = {"Authorization": f"Bearer {tok}"}
            cid = _done(client.post("/chat", json={"message": "un"}, headers=h))["conversation_id"]
            d2 = _done(client.post("/chat", json={"message": "deux", "conversation_id": cid}, headers=h))
            assert d2["conversation_id"] == cid
            assert len(llm.seen[1]) == 4
            client.post("/chat", json={"message": "trois"}, headers=h)
            assert len(llm.seen[2]) == 2
    finally:
        app.dependency_overrides.clear()


def test_repair_thread_answers_dangling_tool_call():
    graph = build_graph(MemorySaver(), llm=FakeLLM([]), tools=[noop])
    cfg = {"configurable": {"thread_id": "t"}}
    dangling = AIMessage(content="", tool_calls=[{"name": "noop", "args": {"q": "x"}, "id": "c1"}])

    async def main():
        await graph.aupdate_state(cfg, {"messages": [HumanMessage("q"), dangling]}, as_node="model")
        fixed = await repair_thread(graph, cfg)
        snap = await graph.aget_state(cfg)
        return fixed, snap.values["messages"][-1]

    fixed, last = asyncio.run(main())
    assert fixed == 1 and last.type == "tool" and last.tool_call_id == "c1"