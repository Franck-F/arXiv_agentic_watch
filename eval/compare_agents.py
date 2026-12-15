import argparse
import csv
import statistics
import time
from datetime import datetime
from pathlib import Path

from agents.lc_agent import build_agent
from agents.manual_agent import run_agent_with_stats
from agents.streaming import _text

QUESTION = (
    "Trouve l'article 'Characterizing Malicious MCP Server Packages' sur arXiv, "
    "lis ses 2 premières pages et dis-moi quelle est sa méthodologie."
)
RESULTS = Path(__file__).parent / "results.csv"


def run_manual() -> dict:
    s = run_agent_with_stats(QUESTION)
    return {"agent": "manual", "duration_s": s.duration_s, "model_calls": s.model_calls,
            "tool_calls": s.tool_calls, "total_tokens": s.total_tokens,
            "status": s.status, "answer_chars": len(s.text or "")}


def run_langchain(agent) -> dict:
    start = time.perf_counter()
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": QUESTION}]},
                              config={"recursion_limit": 13, "tags": ["compare"]})
        ai = [m for m in result["messages"] if m.type == "ai"]
        return {"agent": "langchain", "duration_s": round(time.perf_counter() - start, 2),
                "model_calls": len(ai), "tool_calls": sum(len(m.tool_calls) for m in ai),
                "total_tokens": sum((m.usage_metadata or {}).get("total_tokens", 0) for m in ai),
                "status": "ok", "answer_chars": len(_text(ai[-1].content))}
    except Exception as exc:
        return {"agent": "langchain", "duration_s": round(time.perf_counter() - start, 2),
                "model_calls": 0, "tool_calls": 0, "total_tokens": 0,
                "status": type(exc).__name__, "answer_chars": 0}


def main(runs: int) -> None:
    agent = build_agent()
    rows = []
    for i in range(runs):
        for fn in (run_manual, lambda: run_langchain(agent)):
            row = fn() | {"run": i + 1, "ts": datetime.now().isoformat(timespec="seconds")}
            rows.append(row)
            print(row)
    new = not RESULTS.exists()
    with RESULTS.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)

    print("\n| Agent | Durée médiane (s) | Appels modèle | Appels outils | Tokens (médiane) | Statuts |")
    print("|---|---|---|---|---|---|")
    for name in ("manual", "langchain"):
        r = [x for x in rows if x["agent"] == name]
        med = lambda k: statistics.median(x[k] for x in r)
        print(f"| {name} | {med('duration_s'):.1f} | {med('model_calls'):.0f} | {med('tool_calls'):.0f} "
              f"| {med('total_tokens'):.0f} | {sorted({x['status'] for x in r})} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=3)
    main(p.parse_args().runs)