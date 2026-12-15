from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel


class StreamEvent(BaseModel):
    type: str  # tool_call | tool_result | answer | done | error
    data: Any = None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


async def stream_agent(agent, question: str, metadata: dict | None = None) -> AsyncIterator[StreamEvent]:
    inputs = {"messages": [{"role": "user", "content": question}]}
    config = {"metadata": metadata or {}}
    try:
        async for chunk in agent.astream(inputs, config=config, stream_mode="updates"):
            for _node, update in chunk.items():
                for m in (update or {}).get("messages", []):
                    if m.type == "ai" and getattr(m, "tool_calls", None):
                        for tc in m.tool_calls:
                            yield StreamEvent(type="tool_call", data={"name": tc["name"], "args": tc["args"]})
                    elif m.type == "tool":
                        yield StreamEvent(type="tool_result", data={"name": m.name, "preview": str(m.content)[:200]})
                    elif m.type == "ai":
                        yield StreamEvent(type="answer", data=_text(m.content))
    except Exception as exc:
        yield StreamEvent(type="error", data=f"{type(exc).__name__}")
    yield StreamEvent(type="done")