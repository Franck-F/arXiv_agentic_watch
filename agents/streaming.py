from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel
import logging
import time

logger = logging.getLogger("arxiv_watch.chat")

class StreamEvent(BaseModel):
    type: str  # tool_call | tool_result | answer | done | error
    data: Any = None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


async def stream_agent(agent, question: str, config: dict | None = None) -> AsyncIterator[StreamEvent]:
    config = config or {}
    inputs = {"messages": [{"role": "user", "content": question}]}
    start = time.perf_counter()
    tool_calls = 0
    status = "ok"
    try:
        async for chunk in agent.astream(inputs, config=config, stream_mode="updates"):
            for _node, update in chunk.items():
                for m in (update or {}).get("messages", []):
                    if m.type == "ai" and getattr(m, "tool_calls", None):
                        for tc in m.tool_calls:
                            tool_calls += 1
                            yield StreamEvent(type="tool_call", data={"name": tc["name"], "args": tc["args"]})
                    elif m.type == "tool":
                        yield StreamEvent(type="tool_result", data={"name": m.name, "preview": str(m.content)[:200]})
                    elif m.type == "ai":
                        yield StreamEvent(type="answer", data=_text(m.content))
    except Exception as exc:
        status = "error"
        logger.exception("agent_failed", extra={"fields": {"error_type": type(exc).__name__}})
        yield StreamEvent(type="error", data=type(exc).__name__)
    duration = round(time.perf_counter() - start, 2)
    run_id = str(config.get("run_id", ""))
    logger.info("chat_completed", extra={"fields": {
        "run_id": run_id, "status": status, "tool_calls": tool_calls,
        "duration_s": duration, "question_chars": len(question),
    }})
    yield StreamEvent(type="done", data={"run_id": run_id, "tool_calls": tool_calls, "duration_s": duration})
