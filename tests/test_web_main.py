"""web_main: the routes, with a fake agent — no Ollama, no document, no model.

    pytest tests/test_web_main.py -v
"""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline_lg import SUMMARY_MESSAGE_TEMPLATE  # noqa: E402
from web_main import create_app, turn_messages  # noqa: E402

META = {"total_duration": 2_000_000_000, "load_duration": 100_000_000,
        "prompt_eval_count": 100, "eval_count": 10}


class FakeAgent:
    """invoke() appends one tool turn to an in-memory history, like AgentGraph does."""

    def __init__(self, fail=False):
        self.history = {}
        self.fail = fail
        self.calls = []

    def invoke(self, query, config=None):
        if self.fail:
            raise ConnectionError("ollama is down")
        thread = config["configurable"]["thread_id"]
        self.calls.append((query, thread))
        h = self.history.setdefault(thread, [SystemMessage(content="sys")])
        h += [
            HumanMessage(content=query),
            AIMessage(content="", response_metadata=META, tool_calls=[
                {"name": "calculator", "args": {"expression": "6*7"}, "id": "c1"}]),
            ToolMessage(content="42", tool_call_id="c1", name="calculator"),
            AIMessage(content="It is 42.", response_metadata=META),
        ]
        return "It is 42."

    def get_history(self, thread_id="default"):
        return self.history.get(thread_id, [])


def client(agent=None, runs_path=None):
    return TestClient(create_app(agent=agent or FakeAgent(),
                                 runs_path=runs_path or Path("does-not-exist.jsonl")))


def test_chat_returns_answer_tools_and_timing():
    agent = FakeAgent()
    with client(agent) as c:
        c.post("/chat", json={"message": "earlier", "thread_id": "t"})
        r = c.post("/chat", json={"message": "what is 6*7?", "thread_id": "t"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "It is 42."
    # only THIS turn's call, though the thread already held one from the first turn
    assert body["tools"] == [{"id": "c1", "name": "calculator", "args": {"expression": "6*7"},
                              "result": "42", "status": "success"}]
    assert body["timing"] == {"model_seconds": 4.0, "load_seconds": 0.2,
                              "prompt_tokens": 200, "output_tokens": 20}
    assert agent.calls[-1] == ("what is 6*7?", "t")


def test_turn_slice_skips_the_summary_block_on_a_trimmed_thread():
    summary = HumanMessage(content=SUMMARY_MESSAGE_TEMPLATE.format(summary="older turns"))
    current = HumanMessage(content="now")
    answer = AIMessage(content="ok")
    history = [SystemMessage(content="sys"), summary, current, answer]
    assert turn_messages(history) == [answer]


def test_empty_message_is_rejected():
    with client() as c:
        assert c.post("/chat", json={"message": "   ", "thread_id": "t"}).status_code == 400


def test_agent_failure_is_a_502_with_the_reason():
    with client(FakeAgent(fail=True)) as c:
        r = c.post("/chat", json={"message": "hi", "thread_id": "t"})
    assert r.status_code == 502
    assert "ollama is down" in r.json()["detail"]


def test_evals_newest_first_and_untransformed(tmp_path):
    log = tmp_path / "runs.jsonl"
    old = {"timestamp": "2026-11-01T00:00:00+00:00", "checks": [], "extra": {"a": 1}}
    new = {"timestamp": "2026-12-01T00:00:00+00:00", "checks": []}
    log.write_text(json.dumps(old) + "\n" + "not json\n" + json.dumps(new) + "\n",
                   encoding="utf-8")
    with client(runs_path=log) as c:
        assert c.get("/evals").json() == [new, old]


def test_evals_with_no_log_is_an_empty_list():
    with client() as c:
        assert c.get("/evals").json() == []


def test_index_is_served():
    with client() as c:
        r = c.get("/")
    assert r.status_code == 200
    assert "<title>Marshall</title>" in r.text
