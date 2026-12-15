import functools
import logging
import re
import time
import uuid

from api.ratelimit import limit_chat
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.sse import EventSourceResponse
from pydantic import BaseModel, Field

from api.logging_setup import configure_logging, request_id_var

from agents.lc_agent import build_agent
from agents.streaming import StreamEvent, stream_agent
from api.security import authenticate, create_token, current_user

app = FastAPI(title="arxiv-agentic-watch")
configure_logging()
access_log = logging.getLogger("arxiv_watch.access")
_RID = re.compile(r"[A-Za-z0-9._-]{8,64}")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@functools.lru_cache
def get_agent():
    return build_agent()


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
    config = {
        "run_id": uuid.uuid4(),
        "tags": ["api"],
        "metadata": {"user": user, "request_id": request.state.request_id},
    }
    async for event in stream_agent(agent, req.message, config=config):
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