from datetime import datetime

import feedparser
import httpx
from pydantic import BaseModel

ARXIV_URL = "https://export.arxiv.org/api/query"


class ArxivPaper(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    summary: str
    published: datetime
    pdf_url: str | None = None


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


def search_arxiv(
    query: str,
    max_results: int = 5,
    sort_by: str = "submittedDate",
    sort_order: str = "descending",
) -> list[ArxivPaper]:
    """Recherche des articles arXiv (tous champs) et renvoie des objets typés."""
    if not 1 <= max_results <= 50:
        raise ValueError("max_results doit être compris entre 1 et 50")
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": sort_by,
        "sortOrder": sort_order,
    }
    resp = httpx.get(ARXIV_URL, params=params, timeout=20.0, follow_redirects=True)
    resp.raise_for_status()
    feed = feedparser.parse(resp.text)
    return [_parse_entry(e) for e in feed.entries]