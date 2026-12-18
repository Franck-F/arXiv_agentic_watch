from langchain_core.messages import AIMessage

from agents.digest_graph import build_digest_graph, topic_to_query
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

class EchoLLM:
    def __init__(self):
        self.seen = []

    def invoke(self, messages):
        self.seen.append(messages)
        return AIMessage(content="ok")


def _papers(n):
    return [{"arxiv_id": f"2612.0000{i}v1", "title": f"T{i}", "summary": ""} for i in range(n)]


def _make(papers, read_fn=None, max_reads=3):
    reads, llm = [], EchoLLM()

    def default_read(arxiv_id, pages):
        reads.append(arxiv_id)
        return "texte"

    g = build_digest_graph(lambda topic, n: papers, read_fn or default_read, llm, max_reads=max_reads)
    return g, reads, llm


def test_reads_are_capped_and_digest_is_built():
    g, reads, llm = _make(_papers(5))
    r = g.invoke({"topic": "mcp"}, {"max_concurrency": 2})
    assert len(reads) == 3 and len(r["notes"]) == 3
    assert len(llm.seen) == 4 and r["digest"] == "ok"


def test_versions_of_same_paper_are_deduplicated():
    papers = _papers(1) + [{"arxiv_id": "2612.00000v2", "title": "T0 v2", "summary": ""}]
    g, reads, _ = _make(papers)
    g.invoke({"topic": "mcp"})
    assert reads == ["2612.00000v1"]


def test_read_failure_does_not_break_the_digest():
    def boom(arxiv_id, pages):
        raise TimeoutError("x")

    g, _, llm = _make(_papers(2), read_fn=boom)
    r = g.invoke({"topic": "mcp"})
    assert "Non lus (erreur)" in r["digest"] and not llm.seen


def test_partial_failure_is_reported_in_digest():
    def flaky(arxiv_id, pages):
        if arxiv_id == "2612.00000v1":
            raise TimeoutError("x")
        return "texte"

    g, _, llm = _make(_papers(3), read_fn=flaky)
    r = g.invoke({"topic": "mcp"})
    assert r["digest"].startswith("ok") and r["digest"].endswith("Non lus (erreur) : 2612.00000v1")
    assert len(llm.seen) == 3

def test_no_results_gives_explicit_message():
    g, reads, llm = _make([])
    r = g.invoke({"topic": "mcp"})
    assert r["digest"] == "Aucun article trouvé pour ce sujet." and not reads and not llm.seen


def test_topic_to_query_requires_every_word():
    assert topic_to_query("Model Context Protocol security") == "all:Model AND all:Context AND all:Protocol AND all:security"


def test_topic_to_query_keeps_structured_queries():
    q = 'all:"Model Context Protocol" AND all:security'
    assert topic_to_query(q) == q

def _make_review(papers):
    reads, llm = [], EchoLLM()

    def read_fn(arxiv_id, pages):
        reads.append(arxiv_id)
        return "texte"

    g = build_digest_graph(lambda t, n: papers, read_fn, llm, human_review=True, checkpointer=InMemorySaver())
    return g, reads


def test_review_pauses_before_reading():
    g, reads = _make_review(_papers(3))
    cfg = {"configurable": {"thread_id": "t1"}}
    r = g.invoke({"topic": "mcp"}, cfg)
    assert r["__interrupt__"][0].value["candidates"][0]["arxiv_id"] == "2612.00000v1"
    assert reads == []


def test_review_resume_reads_only_approved():
    g, reads = _make_review(_papers(3))
    cfg = {"configurable": {"thread_id": "t2"}}
    g.invoke({"topic": "mcp"}, cfg)
    r = g.invoke(Command(resume=["2612.00001v1"]), cfg)
    assert reads == ["2612.00001v1"] and r["digest"] == "ok"