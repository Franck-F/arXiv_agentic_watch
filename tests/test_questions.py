import json
from pathlib import Path

PATH = Path(__file__).parent.parent / "eval" / "questions.jsonl"
REQUIRED = {"id", "question", "type", "expected_facts", "must_not", "source_ids", "status"}


def _load():
    return [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_ten_questions_with_schema():
    qs = _load()
    assert len(qs) == 10
    assert len({q["id"] for q in qs}) == 10
    for q in qs:
        assert REQUIRED <= q.keys(), q["id"]
        assert q["status"] in {"ready", "todo"}


def test_ready_questions_are_checkable():
    for q in _load():
        if q["status"] == "ready":
            assert q["expected_facts"] or q.get("checks") or q.get("expected_behavior"), q["id"]