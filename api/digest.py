import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from langgraph.types import Command
from pydantic import BaseModel, Field

from api.ratelimit import limit_chat

router = APIRouter(prefix="/digest", tags=["digest"])

DIGEST_ID = r"^[a-f0-9]{32}$"
ARXIV_ID = r"^[A-Za-z0-9./_-]{5,40}$"


class DigestRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=200)


class ResumeRequest(BaseModel):
    keep: list[Annotated[str, Field(pattern=ARXIV_ID)]] = Field(min_length=1, max_length=10)


class Candidate(BaseModel):
    arxiv_id: str
    title: str


class DigestResponse(BaseModel):
    digest_id: str
    status: Literal["awaiting_review", "done"]
    candidates: list[Candidate] = []
    digest: str | None = None


def get_digest_graph(request: Request):
    state = request.app.state
    if getattr(state, "digest_graph", None) is None:
        from agents.digest_graph import build_default_digest_graph

        state.digest_graph = build_default_digest_graph(human_review=True, checkpointer=state.checkpointer)
    return state.digest_graph


def _config(request: Request, user: str, digest_id: str) -> dict:
    return {
        "tags": ["api", "digest"],
        "metadata": {"user": user, "request_id": request.state.request_id, "digest_id": digest_id},
        "configurable": {"thread_id": f"digest/{user}/{digest_id}"},
        "max_concurrency": 3,
        "recursion_limit": 15,
    }


@router.post("", response_model=DigestResponse)
async def start_digest(request: Request, req: DigestRequest,
                       user: str = Depends(limit_chat), graph=Depends(get_digest_graph)):
    digest_id = uuid.uuid4().hex
    result = await graph.ainvoke({"topic": req.topic}, _config(request, user, digest_id))
    interrupts = result.get("__interrupt__")
    if interrupts:
        return DigestResponse(digest_id=digest_id, status="awaiting_review",
                              candidates=interrupts[0].value["candidates"])
    return DigestResponse(digest_id=digest_id, status="done", digest=result["digest"])


@router.post("/{digest_id}/resume", response_model=DigestResponse)
async def resume_digest(request: Request, req: ResumeRequest,
                        digest_id: str = Path(pattern=DIGEST_ID),
                        user: str = Depends(limit_chat), graph=Depends(get_digest_graph)):
    config = _config(request, user, digest_id)
    snapshot = await graph.aget_state(config)
    if snapshot.next != ("review",):
        raise HTTPException(404, "Aucune validation en attente pour ce digest")
    allowed = {p["arxiv_id"] for p in snapshot.values.get("selected", [])}
    unknown = sorted(set(req.keep) - allowed)
    if unknown:
        raise HTTPException(422, f"Articles hors sélection : {unknown}")
    result = await graph.ainvoke(Command(resume=req.keep), config)
    return DigestResponse(digest_id=digest_id, status="done", digest=result["digest"])