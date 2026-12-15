from types import SimpleNamespace as NS

import pytest

from agents import tools


class FakeReader:
    def __init__(self, _):
        self.pages = [NS(extract_text=lambda i=i: f"page {i} " + "x" * 50) for i in range(4)]


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(tools, "_download_pdf", lambda _id: b"")
    monkeypatch.setattr(tools, "PdfReader", FakeReader)


def test_reads_only_first_pages(patched):
    out = tools.read_pdf("2612.22756v1", max_pages=2)
    assert out.pages_read == 2 and out.total_pages == 4
    assert "page 0" in out.text and "page 3" not in out.text
    assert out.truncated


def test_truncates_characters(patched):
    out = tools.read_pdf("2612.22756", max_pages=2, max_chars=20)
    assert len(out.text) == 20 and out.truncated


@pytest.mark.parametrize("bad", ["https://evil.com/a.pdf", "../etc/passwd", "", "2612"])
def test_rejects_invalid_ids(bad):
    with pytest.raises(ValueError):
        tools.read_pdf(bad)


#def test_read_pdf_declared_to_model():
#    names = [d.name for d in [manual_agent.SEARCH_DECL, manual_agent.READ_DECL]]
#    assert "read_pdf" in names and "read_pdf" in manual_agent.TOOLS'''