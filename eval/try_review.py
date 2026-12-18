import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agents.digest_graph import build_default_digest_graph

g = build_default_digest_graph(human_review=True, checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 3, "recursion_limit": 15}
r = g.invoke({"topic": 'all:"Model Context Protocol" AND all:security'}, cfg)
if "__interrupt__" in r:
    cands = r["__interrupt__"][0].value["candidates"]
    for i, c in enumerate(cands, 1):
        print(i, c["arxiv_id"], "-", c["title"])
    raw = input("Numéros à lire (ex : 1,3) : ")
    keep = [cands[int(n) - 1]["arxiv_id"] for n in raw.replace(" ", "").split(",") if n]
    r = g.invoke(Command(resume=keep), cfg)
print(r["digest"])