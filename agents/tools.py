from datetime import datetime

import feedparser
import httpx
from pydantic import BaseModel
import io
import re
from ingestion.arxiv_polite import arxiv_polite, ttl_cache
from pypdf import PdfReader

ARXIV_ID_RE = re.compile(r"^(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7})(v\d+)?$")
MAX_PDF_BYTES = 30 * 1024 * 1024
FIELD_RE = re.compile(r"\b(all|ti|au|abs|co|jr|cat|rn|id):")
VALID_SORTS = {"relevance", "lastUpdatedDate", "submittedDate"}

ARXIV_URL = "https://export.arxiv.org/api/query"


class ArxivPaper(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    summary: str
    published: datetime
    pdf_url: str | None = None

class PdfContent(BaseModel):
    arxiv_id: str
    pages_read: int
    total_pages: int
    text: str
    truncated: bool

def build_query(query: str) -> str:
    """Ajoute 'all:' sauf si la requête utilise déjà un champ arXiv."""
    return query if FIELD_RE.search(query) else f"all:{query}"


def _parse_entry(entry) -> ArxivPaper:
    pdf = next(
        (l.href for l in entry.get("links", []) if l.get("type") == "application/pdf"),
        None,
    )
    return ArxivPaper(
        arxiv_id=entry.id.rsplit("/abs/", 1)[-1],
        title=" ".join(entry.title.split()),
        authors=[a.name for a in entry.get("authors", [])],
        summary=" ".join(entry.summary.split()),
        published=datetime.fromisoformat(entry.published.replace("Z", "+00:00")),
        pdf_url=pdf,
    )

@ttl_cache(3600)
@arxiv_polite(retries=2)
def search_arxiv(
    query: str,
    max_results: int = 5,
    sort_by: str = "submittedDate",
    sort_order: str = "descending",
) -> list[ArxivPaper]:
    """Recherche des articles arXiv et renvoie des objets typés."""
    if sort_by not in VALID_SORTS:
        raise ValueError(f"sort_by doit être l'un de {sorted(VALID_SORTS)}")
    if not 1 <= max_results <= 50:
        raise ValueError("max_results doit être compris entre 1 et 50")
    params = {
        "search_query": build_query(query),
        "start": 0,
        "max_results": max_results,
        "sortBy": sort_by,
        "sortOrder": sort_order,
    }
    resp = httpx.get(ARXIV_URL, params=params, timeout=20.0, follow_redirects=True)
    resp.raise_for_status()
    feed = feedparser.parse(resp.text)
    return [_parse_entry(e) for e in feed.entries]

def _download_pdf(arxiv_id: str) -> bytes:
    resp = httpx.get(
        f"https://arxiv.org/pdf/{arxiv_id}", timeout=30.0, follow_redirects=True
    )
    resp.raise_for_status()
    if len(resp.content) > MAX_PDF_BYTES:
        raise ValueError("PDF trop volumineux")
    return resp.content


def read_pdf(arxiv_id: str, max_pages: int = 5, max_chars: int = 8000) -> PdfContent:
    """Extrait le texte des premières pages du PDF d'un article arXiv."""
    if not ARXIV_ID_RE.match(arxiv_id):
        raise ValueError(f"identifiant arXiv invalide: {arxiv_id!r}")
    if not 1 <= max_pages <= 5:
        raise ValueError("max_pages doit être compris entre 1 et 5")
    reader = PdfReader(io.BytesIO(_download_pdf(arxiv_id)))
    total = len(reader.pages)
    n = min(max_pages, total)
    text = "\n\n".join((reader.pages[i].extract_text() or "") for i in range(n))
    text = re.sub(r"[ \t]+", " ", text).strip()
    return PdfContent(
        arxiv_id=arxiv_id,
        pages_read=n,
        total_pages=total,
        text=text[:max_chars],
        truncated=len(text) > max_chars or n < total,
    )