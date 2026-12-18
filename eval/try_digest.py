import time

from agents.digest_graph import build_default_digest_graph
import logging

logging.basicConfig(level=logging.WARNING)
logging.getLogger("digest").setLevel(logging.INFO)

g = build_default_digest_graph()
start = time.perf_counter()
digest = ""
for chunk in g.stream({"topic": 'all:"Model Context Protocol" AND all:security'},
                      {"max_concurrency": 3, "recursion_limit": 13}, stream_mode="updates"):
    for node, update in chunk.items():
        print(f"{time.perf_counter() - start:6.1f} s  {node}")
        if node == "synthesize":
            digest = update["digest"]
print()
print(digest)