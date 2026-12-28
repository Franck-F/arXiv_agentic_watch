import functools
import logging
import re
import time
import uuid

import os
from contextlib import asynccontextmanager

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agents.graph_agent import build_graph, repair_thread
from api.ratelimit import limit_chat
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.sse import EventSourceResponse
from pydantic import BaseModel, Field

from api.logging_setup import configure_logging, request_id_var

from agents.lc_agent import build_agent
from agents.streaming import StreamEvent, stream_agent
from api.security import authenticate, create_token, current_user
from api.digest import router as digest_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.environ.get("CHECKPOINT_DB", "data/checkpoints.sqlite")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        app.state.checkpointer = saver
        app.state.digest_graph = None
        app.state.graph = None
        yield

app = FastAPI(title="arxiv-agentic-watch", lifespan=lifespan)
app.include_router(digest_router)
configure_logging()
access_log = logging.getLogger("arxiv_watch.access")
_RID = re.compile(r"[A-Za-z0-9._-]{8,64}")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{8,64}$")


def get_agent(request: Request):
    state = request.app.state
    if getattr(state, "graph", None) is None:
        state.graph = build_graph(state.checkpointer)
    return state.graph


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/token")
def token(form: OAuth2PasswordRequestForm = Depends()):
    if not authenticate(form.username, form.password):
        raise HTTPException(401, "Identifiants invalides")
    return {"access_token": create_token(form.username), "token_type": "bearer"}


@app.post("/chat", response_class=EventSourceResponse)
async def chat(request: Request, req: ChatRequest, user: str = Depends(limit_chat), agent=Depends(get_agent)):
    conversation_id = req.conversation_id or uuid.uuid4().hex
    config = {
        "run_id": uuid.uuid4(),
        "tags": ["api"],
        "metadata": {"user": user, "request_id": request.state.request_id,
                     "conversation_id": conversation_id},
        "configurable": {"thread_id": f"{user}/{conversation_id}"},
    }
    if hasattr(agent, "aget_state"):
        await repair_thread(agent, config)
    async for event in stream_agent(agent, req.message, config=config,
                                    extra_done={"conversation_id": conversation_id}):
        yield event



@app.middleware("http")
async def request_context(request: Request, call_next):
    incoming = request.headers.get("x-request-id", "")
    rid = incoming if _RID.fullmatch(incoming) else uuid.uuid4().hex
    request.state.request_id = rid
    token = request_id_var.set(rid)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        access_log.exception("request_failed", extra={"fields": {"method": request.method, "path": request.url.path}})
        raise
    else:
        response.headers["X-Request-ID"] = rid
        access_log.info("request", extra={"fields": {
            "method": request.method, "path": request.url.path,
            "status": response.status_code,
            "ttfb_ms": round((time.perf_counter() - start) * 1000),
        }})
        return response
    finally:
        request_id_var.reset(token)