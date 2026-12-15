import asyncio
import logging

import pytest
from langgraph.errors import GraphRecursionError

from agents.streaming import MAX_STEPS, stream_agent


class SlowAgent:
    async def astream(self, inputs, config=None, stream_mode=None):
        await asyncio.sleep(5)
        yield {}


class LoopAgent:
    def __init__(self):
        self.config = None

    async def astream(self, inputs, config=None, stream_mode=None):
        self.config = config
        raise GraphRecursionError("limit")
        yield


async def _collect(agent, **kw):
    return [e async for e in stream_agent(agent, "x", **kw)]


def test_timeout_emits_error_then_done():
    events = asyncio.run(_collect(SlowAgent(), timeout_s=0.05))
    assert [e.type for e in events] == ["error", "done"]
    assert events[0].data == "timeout" and events[1].data["status"] == "timeout"


def test_step_limit_and_default_recursion_limit():
    agent = LoopAgent()
    events = asyncio.run(_collect(agent))
    assert events[0].data == "step_limit"
    assert agent.config["recursion_limit"] == MAX_STEPS


def test_cancel_is_logged(caplog):
    caplog.set_level(logging.INFO, logger="arxiv_watch.chat")

    async def main():
        async def consume():
            async for _ in stream_agent(SlowAgent(), "x", timeout_s=5):
                pass
        task = asyncio.create_task(consume())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert any(getattr(r, "fields", {}).get("status") == "cancelled" for r in caplog.records)