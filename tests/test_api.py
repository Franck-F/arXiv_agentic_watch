import json
import pytest
from fastapi.testclient import TestClient
from pwdlib import PasswordHash
import logging
from api.logging_setup import JsonFormatter, request_id_var
from api.main import app, get_agent
from api import ratelimit
ratelimit.chat_limiter.calls.clear()
from api.ratelimit import RateLimiter
class FakeMsg:
    def __init__(self, type, content="", tool_calls=None, name=None):
        self.type, self.content, self.tool_calls, self.name = type, content, tool_calls, name


class FakeAgent:
    def __init__(self):
        self.config = None

    async def astream(self, inputs, config=None, stream_mode=None):
        self.config = config
        yield {"model": {"messages": [FakeMsg("ai", tool_calls=[{"name": "search_arxiv_tool", "args": {"query": "mcp"}}])]}}
        yield {"tools": {"messages": [FakeMsg("tool", "résultat", name="search_arxiv_tool")]}}
        yield {"model": {"messages": [FakeMsg("ai", "Réponse finale")]}}


FAKE = FakeAgent()

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "x" * 40)
    monkeypatch.setenv("API_USER", "franck")
    monkeypatch.setenv("API_PASSWORD_HASH", PasswordHash.recommended().hash("pw"))
    app.dependency_overrides[get_agent] = lambda: FAKE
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


def test_correlation_ids(client):
    headers = {**_login(client), "X-Request-ID": "test-request-0001"}
    with client.stream("POST", "/chat", json={"message": "x"}, headers=headers) as r:
        body = "".join(r.iter_text())
    assert r.headers["x-request-id"] == "test-request-0001"
    done = _events(body)[-1]["data"]
    assert done["tool_calls"] == 1
    meta = FAKE.config["metadata"]
    assert meta["user"] == "franck" and meta["request_id"] == "test-request-0001"
    assert meta["conversation_id"] == done["conversation_id"]
    assert str(FAKE.config["run_id"]) == done["run_id"]

def test_invalid_request_id_is_replaced(client):
    r = client.get("/health", headers={"X-Request-ID": "x y z!"})
    assert r.headers["x-request-id"] != "x y z!"
    assert len(r.headers["x-request-id"]) == 32


def test_json_formatter_includes_request_id_and_fields():
    token = request_id_var.set("abc12345")
    try:
        rec = logging.LogRecord("arxiv_watch.t", logging.INFO, __file__, 1, "hello", None, None)
        rec.fields = {"tool_calls": 2}
        out = json.loads(JsonFormatter().format(rec))
    finally:
        request_id_var.reset(token)
    assert out["request_id"] == "abc12345" and out["tool_calls"] == 2 and out["msg"] == "hello"

def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(ratelimit, "chat_limiter", RateLimiter(1, 60))
    h = _login(client)
    assert client.post("/chat", json={"message": "x"}, headers=h).status_code == 200
    r = client.post("/chat", json={"message": "x"}, headers=h)
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0

