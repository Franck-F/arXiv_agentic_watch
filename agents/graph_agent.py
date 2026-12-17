import os
from typing import Annotated

from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict
from langchain_core.messages import ToolMessage
from agents.lc_agent import read_pdf_tool, search_arxiv_tool
from agents.manual_agent import SYSTEM

TOOLS = [search_arxiv_tool, read_pdf_tool]


class State(TypedDict):
    messages: Annotated[list, add_messages]


def build_graph(checkpointer=None, llm=None, tools=None):
    tools = tools or TOOLS
    llm = llm or ChatGoogleGenerativeAI(
        model=os.environ["GEMINI_MODEL"], timeout=45, max_retries=3
    ).bind_tools(tools)

    def call_model(state: State):
        return {"messages": [llm.invoke([SystemMessage(SYSTEM)] + state["messages"])]}

    g = StateGraph(State)
    g.add_node("model", call_model)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "model")
    g.add_conditional_edges("model", tools_condition)
    g.add_edge("tools", "model")
    return g.compile(checkpointer=checkpointer)

async def repair_thread(graph, config) -> int:
    snap = await graph.aget_state(config)
    msgs = (snap.values or {}).get("messages", [])
    answered = {m.tool_call_id for m in msgs if m.type == "tool"}
    fixes = [
        ToolMessage(content="Appel interrompu (timeout ou annulation).",
                    tool_call_id=tc["id"], name=tc["name"])
        for m in msgs if m.type == "ai"
        for tc in (getattr(m, "tool_calls", None) or [])
        if tc["id"] not in answered
    ]
    if fixes:
        await graph.aupdate_state(config, {"messages": fixes}, as_node="tools")
    return len(fixes)