from agents import lc_agent


def test_search_tool_returns_dicts(monkeypatch):
    class P:
        def model_dump(self, mode="json"):
            return {"arxiv_id": "1"}

    monkeypatch.setattr(lc_agent, "search_arxiv", lambda q, n: [P()])
    out = lc_agent.search_arxiv_tool.invoke({"query": "mcp", "max_results": 1})
    assert out == [{"arxiv_id": "1"}]


def test_read_pdf_tool_returns_error_string(monkeypatch):
    def boom(*a, **k):
        raise ValueError("invalide")

    monkeypatch.setattr(lc_agent, "read_pdf", boom)
    out = lc_agent.read_pdf_tool.invoke({"arxiv_id": "bad"})
    assert out.startswith("error: ValueError")