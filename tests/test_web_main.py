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


# --------------------------------------------------------------------------
# /ingest and /docs — the real ingestion and agent build replaced by FakePipeline
# --------------------------------------------------------------------------

PDF = b"%PDF-1.4\n%fake but magic-correct\n"
DEFAULT = "test_pdf's/default.pdf"


class FakePipeline:
    """Same three calls as web_main.DocPipeline; records what it was asked to do."""

    def __init__(self, chunks=7, ingest_error=None):
        self.chunks = chunks
        self.ingest_error = ingest_error
        self.ingested = []
        self.built = []
        self.counts = {DEFAULT: 12}

    def ingest(self, path):
        if self.ingest_error:
            raise self.ingest_error
        assert Path(path).read_bytes().startswith(b"%PDF-"), "ingest must get the saved file"
        self.ingested.append(path)
        self.counts[path] = self.chunks
        return "collection"

    def chunk_count(self, path):
        return self.counts.get(path, 0)

    def build_agent(self, path):
        self.built.append(path)
        return FakeAgent()


def doc_client(tmp_path, pipeline, **kw):
    app = create_app(agent=FakeAgent(), runs_path=tmp_path / "none.jsonl", pipeline=pipeline,
                     upload_dir=tmp_path / "uploads", default_doc=DEFAULT, **kw)
    return TestClient(app)


def upload(c, name="report.pdf", data=PDF):
    return c.post("/ingest", files={"file": (name, data, "application/pdf")})


def test_ingest_saves_ingests_and_switches_marshall_to_the_new_doc(tmp_path):
    pipe = FakePipeline(chunks=7)
    with doc_client(tmp_path, pipe) as c:
        r = upload(c)
        docs = c.get("/docs").json()
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] and body["filename"] == "report.pdf" and body["chunks"] == 7
    assert "conversation was reset" in body["note"]
    saved = tmp_path / "uploads" / "report.pdf"
    assert saved.read_bytes() == PDF
    # the path handed to ingestion is the path the new agent is built over — the
    # collection name is derived from it, so the two must be the same string
    assert pipe.ingested == [saved.as_posix()] and pipe.built == [saved.as_posix()]
    assert docs["active"] == saved.as_posix()
    assert [(d["name"], d["chunks"], d["active"]) for d in docs["docs"]] == [
        ("default.pdf", 12, False), ("report.pdf", 7, True)]


def test_ingest_rejects_non_pdfs_and_oversize_files(tmp_path):
    pipe = FakePipeline()
    with doc_client(tmp_path, pipe, max_upload_bytes=100) as c:
        assert upload(c, name="notes.txt").status_code == 400
        assert upload(c, name="evil.pdf", data=b"MZ\x90\x00 not a pdf").status_code == 400
        assert upload(c, data=PDF + b"x" * 200).status_code == 413
    assert pipe.ingested == [] and pipe.built == []
    assert not list((tmp_path / "uploads").glob("*"))  # nothing rejected was saved


def test_upload_name_cannot_escape_the_upload_folder(tmp_path):
    with doc_client(tmp_path, FakePipeline()) as c:
        r = upload(c, name="..\\..\\../etc/passwd.pdf")
    assert r.status_code == 200
    assert r.json()["filename"] == "passwd.pdf"
    assert (tmp_path / "uploads" / "passwd.pdf").exists()


def test_failed_ingest_leaves_no_file_and_keeps_the_current_doc(tmp_path):
    pipe = FakePipeline(ingest_error=RuntimeError("bad xref table"))
    with doc_client(tmp_path, pipe) as c:
        r = upload(c)
        docs = c.get("/docs").json()
    assert r.status_code == 422 and "bad xref table" in r.json()["detail"]
    assert not (tmp_path / "uploads" / "report.pdf").exists()
    assert pipe.built == [] and docs["active"] == DEFAULT


def test_a_pdf_with_no_text_is_a_failure_not_a_silent_empty_doc(tmp_path):
    pipe = FakePipeline(chunks=0)
    with doc_client(tmp_path, pipe) as c:
        r = upload(c)
    assert r.status_code == 422 and "scanned" in r.json()["detail"]
    assert pipe.built == []


def test_a_different_file_with_the_same_name_does_not_overwrite(tmp_path):
    with doc_client(tmp_path, FakePipeline()) as c:
        upload(c)
        r = upload(c, data=PDF + b"version 2")
    assert r.json()["filename"] == "report-2.pdf"
    assert (tmp_path / "uploads" / "report.pdf").read_bytes() == PDF


def test_activate_switches_only_to_a_listed_doc(tmp_path):
    pipe = FakePipeline()
    with doc_client(tmp_path, pipe) as c:
        upload(c)
        assert c.post("/docs/activate", json={"path": "C:/Windows/win.ini"}).status_code == 404
        r = c.post("/docs/activate", json={"path": DEFAULT})
        docs = c.get("/docs").json()
    assert r.status_code == 200 and r.json()["active"]
    assert pipe.built[-1] == DEFAULT and docs["active"] == DEFAULT


# --------------------------------------------------------------------------
# /health — eval_metrics' readers patched, so no network, no nvidia-smi
# --------------------------------------------------------------------------

def health_client(tmp_path, monkeypatch, *, ollama, used=6100, total=12282):
    import web_main
    from types import SimpleNamespace
    calls = {"total": 0}

    def fake_total(timeout):
        calls["total"] += 1
        return total

    monkeypatch.setattr(web_main.eval_metrics, "ollama_models", lambda timeout: ollama)
    monkeypatch.setattr(web_main.eval_metrics, "gpu_used_mib", lambda timeout: used)
    monkeypatch.setattr(web_main.eval_metrics, "gpu_total_mib", fake_total)
    agent = FakeAgent()
    # AgentGraph.llm is ChatOllama.bind_tools(...): the name lives on `.bound.model`
    agent.llm = SimpleNamespace(bound=SimpleNamespace(model="llama3.1"))
    app = create_app(agent=agent, runs_path=tmp_path / "none.jsonl", pipeline=FakePipeline(),
                     upload_dir=tmp_path / "uploads", default_doc=DEFAULT)
    return TestClient(app), calls


def test_health_when_everything_is_up(tmp_path, monkeypatch):
    loaded = {"llama3.1:latest": {"size": 5211, "vram": 5211, "ctx": 4096}}
    c, calls = health_client(tmp_path, monkeypatch, ollama=loaded)
    with c:
        body = c.get("/health").json()
        c.get("/health")
    assert body == {
        "ollama": True,
        "ollama_loaded": ["llama3.1:latest"],
        "agent_loaded": True,
        "active_doc": {"path": DEFAULT, "name": "default.pdf",
                       "collection": "VDB_for_test_pdf_s_default.pdf"},
        "model": "llama3.1",
        "vram": {"used_mib": 6100, "total_mib": 12282, "models": {"llama3.1:latest": 5211}},
        "vram_note": None,
    }
    assert calls["total"] == 1  # total memory is read once, not on every poll


def test_health_is_200_with_ollama_false_when_ollama_is_down(tmp_path, monkeypatch):
    c, _ = health_client(tmp_path, monkeypatch, ollama=None, used=None, total=None)
    with c:
        r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ollama"] is False and body["ollama_loaded"] is None
    # the agent object is still built — it is Ollama, not Marshall, that is down
    assert body["agent_loaded"] is True and body["model"] == "llama3.1"
    assert body["vram"] is None and "nvidia-smi" in body["vram_note"]


def test_index_is_served():
    with client() as c:
        r = c.get("/")
    assert r.status_code == 200
    assert "<title>Marshall</title>" in r.text
