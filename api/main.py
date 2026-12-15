import functools

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.sse import EventSourceResponse
from pydantic import BaseModel, Field

from agents.lc_agent import build_agent
from agents.streaming import StreamEvent, stream_agent
from api.security import authenticate, create_token, current_user

app = FastAPI(title="arxiv-agentic-watch")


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
async def chat(req: ChatRequest, user: str = Depends(current_user), agent=Depends(get_agent)):
    async for event in stream_agent(agent, req.message, metadata={"user": user}):
        yield event