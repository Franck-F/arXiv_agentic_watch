import httpx
from ingestion import arxiv_polite as polite


def _err(code):
    req = httpx.Request("GET", "https://export.arxiv.org/api/query")
    return httpx.HTTPStatusError("x", request=req, response=httpx.Response(code, request=req))


def test_retries_on_429(monkeypatch):
    monkeypatch.setattr(polite.time, "sleep", lambda s: None)
    calls = []

    @polite.arxiv_polite(retries=2)
    def f(q):
        calls.append(q)
        if len(calls) < 3:
            raise _err(429)
        return ["ok"]

    assert f("x") == ["ok"] and len(calls) == 3


def test_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(polite.time, "sleep", lambda s: None)

    @polite.arxiv_polite(retries=1)
    def f(q):
        raise _err(429)

    try:
        f("x")
    except httpx.HTTPStatusError:
        pass
    else:
        raise AssertionError("exception attendue")


def test_cache_avoids_second_call():
    calls = []

    @polite.ttl_cache(60)
    def f(q):
        calls.append(q)
        return [q]

    f("a"); f("a")
    assert len(calls) == 1