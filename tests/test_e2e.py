import asyncio
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from pwdlib import PasswordHash

from api import ratelimit
from api.main import app, get_agent


class Msg:
    def __init__(self, type, content="", tool_calls=None, name=None):
        self.type, self.content, self.tool_calls, self.name = type, content, tool_calls, name


class SlowAgent:
    async def astream(self, inputs, config=None, stream_mode=None):
        yield {"model": {"messages": [Msg("ai", tool_calls=[{"name": "search_arxiv_tool", "args": {}}])]}}
        await asyncio.sleep(0.6)
        yield {"model": {"messages": [Msg("ai", "fin")]}}


@pytest.fixture
def base_url(monkeypatch, tmp_path):
    monkeypatch.setenv("JWT_SECRET", "x" * 40)
    monkeypatch.setenv("API_USER", "franck")
    monkeypatch.setenv("API_PASSWORD_HASH", PasswordHash.recommended().hash("pw"))
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    ratelimit.chat_limiter.calls.clear()
    app.dependency_overrides[get_agent] = lambda: SlowAgent()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    else:
        pytest.fail("serveur non démarré")
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)
    app.dependency_overrides.clear()


def test_events_arrive_incrementally(base_url):
    token = httpx.post(f"{base_url}/token", data={"username": "franck", "password": "pw"}).json()["access_token"]
    seen = []
    with httpx.stream("POST", f"{base_url}/chat", json={"message": "x"},
                      headers={"Authorization": f"Bearer {token}"}, timeout=10) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("data: "):
                seen.append((time.monotonic(), json.loads(line[6:])["type"]))
    assert [t for _, t in seen] == ["tool_call", "answer", "done"]
    assert seen[1][0] - seen[0][0] >= 0.4


def test_chat_without_token_is_401(base_url):
    assert httpx.post(f"{base_url}/chat", json={"message": "x"}).status_code == 401