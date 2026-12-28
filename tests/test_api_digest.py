import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agents.digest_graph import build_digest_graph
from api.digest import get_digest_graph
from api.main import app
from api.ratelimit import limit_chat


class EchoLLM:
    def invoke(self, messages):
        return AIMessage(content="ok")


PAPERS = [{"arxiv_id": f"2612.0000{i}v1", "title": f"T{i}", "summary": ""} for i in range(3)]


@pytest.fixture
def setup():
    reads = []

    def read_fn(arxiv_id, pages):
        reads.append(arxiv_id)
        return "texte"

    graph = build_digest_graph(lambda t, n: PAPERS, read_fn, EchoLLM(),
                               human_review=True, checkpointer=InMemorySaver())
    app.dependency_overrides[get_digest_graph] = lambda: graph
    app.dependency_overrides[limit_chat] = lambda: "alice"
    yield TestClient(app), reads
    app.dependency_overrides.pop(get_digest_graph, None)
    app.dependency_overrides.pop(limit_chat, None)


def _start(client):
    r = client.post("/digest", json={"topic": "mcp security"})
    assert r.status_code == 200
    return r.json()


def test_start_waits_for_review(setup):
    client, reads = setup
    body = _start(client)
    assert body["status"] == "awaiting_review" and len(body["candidates"]) == 3 and reads == []


def test_resume_reads_only_kept(setup):
    client, reads = setup
    d = _start(client)["digest_id"]
    r = client.post(f"/digest/{d}/resume", json={"keep": ["2612.00001v1"]})
    assert r.status_code == 200 and r.json()["digest"] == "ok" and reads == ["2612.00001v1"]


def test_resume_rejects_unknown_article(setup):
    client, _ = setup
    d = _start(client)["digest_id"]
    assert client.post(f"/digest/{d}/resume", json={"keep": ["2612.99999v1"]}).status_code == 422


def test_other_user_cannot_resume(setup):
    client, _ = setup
    d = _start(client)["digest_id"]
    app.dependency_overrides[limit_chat] = lambda: "bob"
    assert client.post(f"/digest/{d}/resume", json={"keep": ["2612.00001v1"]}).status_code == 404


def test_resume_twice_is_refused(setup):
    client, _ = setup
    d = _start(client)["digest_id"]
    client.post(f"/digest/{d}/resume", json={"keep": ["2612.00001v1"]})
    assert client.post(f"/digest/{d}/resume", json={"keep": ["2612.00001v1"]}).status_code == 404


def test_malformed_digest_id_is_rejected(setup):
    client, _ = setup
    assert client.post("/digest/not-an-id/resume", json={"keep": ["2612.00001v1"]}).status_code == 422