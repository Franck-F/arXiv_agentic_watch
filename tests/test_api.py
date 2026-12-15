import json
import pytest
from fastapi.testclient import TestClient
from pwdlib import PasswordHash

from api.main import app, get_agent


class FakeMsg:
    def __init__(self, type, content="", tool_calls=None, name=None):
        self.type, self.content, self.tool_calls, self.name = type, content, tool_calls, name


class FakeAgent:
    async def astream(self, inputs, config=None, stream_mode=None):
        yield {"model": {"messages": [FakeMsg("ai", tool_calls=[{"name": "search_arxiv_tool", "args": {"query": "mcp"}}])]}}
        yield {"tools": {"messages": [FakeMsg("tool", "résultat", name="search_arxiv_tool")]}}
        yield {"model": {"messages": [FakeMsg("ai", "Réponse finale")]}}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "x" * 40)
    monkeypatch.setenv("API_USER", "franck")
    monkeypatch.setenv("API_PASSWORD_HASH", PasswordHash.recommended().hash("pw"))
    app.dependency_overrides[get_agent] = lambda: FakeAgent()
    yield TestClient(app)
    app.dependency_overrides.clear()


def _login(client):
    r = client.post("/token", data={"username": "franck", "password": "pw"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}

def _events(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_bad_password(client):
    assert client.post("/token", data={"username": "franck", "password": "no"}).status_code == 401


def test_chat_requires_token(client):
    assert client.post("/chat", json={"message": "x"}).status_code == 401


def test_chat_streams_events(client):
    with client.stream("POST", "/chat", json={"message": "x"}, headers=_login(client)) as r:
        body = "".join(r.iter_text())
    assert r.status_code == 200
    events = _events(body)
    assert [e["type"] for e in events] == ["tool_call", "tool_result", "answer", "done"]
    assert events[0]["data"]["name"] == "search_arxiv_tool"
    assert events[2]["data"] == "Réponse finale"


def test_chat_rejects_empty_message(client):
    assert client.post("/chat", json={"message": ""}, headers=_login(client)).status_code == 422