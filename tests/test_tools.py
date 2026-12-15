import pytest
from agents.tools import ArxivPaper, search_arxiv
import feedparser
from agents.tools import build_query

ATOM = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2501.00001v1</id>
    <title>Test   Paper</title>
    <summary>Un résumé
      sur deux lignes.</summary>
    <published>2025-01-01T00:00:00Z</published>
    <author><name>Ada Lovelace</name></author>
    <link href="http://arxiv.org/pdf/2501.00001v1" type="application/pdf"/>
  </entry>
</feed>"""

def test_build_query_adds_all_prefix():
    assert build_query("mcp security") == "all:mcp security"

def test_build_query_keeps_arxiv_fields():
    assert build_query('ti:"X" AND au:Y') == 'ti:"X" AND au:Y'


def test_parse_offline(monkeypatch):
    class R:
        text = ATOM
        def raise_for_status(self): pass

    monkeypatch.setattr("agents.tools.httpx.get", lambda *a, **k: R())
    papers = search_arxiv("test", max_results=1)
    assert len(papers) == 1
    p = papers[0]
    assert isinstance(p, ArxivPaper)
    assert p.title == "Test Paper"
    assert p.authors == ["Ada Lovelace"]
    assert p.pdf_url.endswith("2501.00001v1")


def test_max_results_validation():
    with pytest.raises(ValueError):
        search_arxiv("x", max_results=0)

def test_invalid_sort_by():
    with pytest.raises(ValueError):
        search_arxiv("x", sort_by="nope")

@pytest.mark.network
def test_live_search():
    papers = search_arxiv('"model context protocol"', max_results=3)
    assert 0 < len(papers) <= 3
    assert all(p.title and p.arxiv_id for p in papers)