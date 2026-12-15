from types import SimpleNamespace as NS

from google.genai import types

from agents import manual_agent


class FakeModels:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        return next(self.responses)


def _client(responses):
    return NS(models=FakeModels(responses))


def _call_resp():
    call = NS(name="search_arxiv", args={"query": "mcp", "max_results": 1})
    content = types.Content(role="model", parts=[types.Part.from_text(text="appel")])
    return NS(function_calls=[call], candidates=[NS(content=content)], text=None)


def test_tool_then_answer(monkeypatch):
    monkeypatch.setattr(manual_agent, "execute_tool", lambda n, a: {"result": []})
    client = _client([_call_resp(), NS(function_calls=None, text="Réponse finale")])
    out = manual_agent.run_agent("q", client=client, model="fake")
    assert out == "Réponse finale"
    assert client.models.calls == 2


def test_max_iterations(monkeypatch):
    monkeypatch.setattr(manual_agent, "execute_tool", lambda n, a: {"result": []})
    client = _client([_call_resp() for _ in range(manual_agent.MAX_ITERS)])
    out = manual_agent.run_agent("q", client=client, model="fake")
    assert "Limite" in out


def test_unknown_tool_returns_error():
    assert "error" in manual_agent.execute_tool("nope", {})


def test_read_pdf_declared_to_model():
    names = [d.name for d in [manual_agent.SEARCH_DECL, manual_agent.READ_DECL]]
    assert "read_pdf" in names and "read_pdf" in manual_agent.TOOLS