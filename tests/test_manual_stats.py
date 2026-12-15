from types import SimpleNamespace as NS

from agents import manual_agent


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)

    def generate_content(self, **kwargs):
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def _resp(calls=None, text=None, prompt=10, total=30):
    return NS(function_calls=calls, text=text, candidates=[NS(content=NS())],
              usage_metadata=NS(prompt_token_count=prompt, total_token_count=total))


def test_stats_counts_calls_and_tokens(monkeypatch):
    monkeypatch.setattr(manual_agent, "execute_tool", lambda n, a: {"result": []})
    r1 = _resp(calls=[NS(name="search_arxiv", args={"query": "x"})])
    r2 = _resp(text="fin")
    s = manual_agent.run_agent_with_stats("q", client=FakeClient([r1, r2]), model="m")
    assert (s.text, s.model_calls, s.tool_calls, s.input_tokens, s.total_tokens, s.status) == ("fin", 2, 1, 20, 60, "ok")


def test_max_iters_status(monkeypatch):
    monkeypatch.setattr(manual_agent, "execute_tool", lambda n, a: {"result": []})
    resps = [_resp(calls=[NS(name="search_arxiv", args={})]) for _ in range(manual_agent.MAX_ITERS)]
    s = manual_agent.run_agent_with_stats("q", client=FakeClient(resps), model="m")
    assert s.status == "max_iters" and s.model_calls == manual_agent.MAX_ITERS