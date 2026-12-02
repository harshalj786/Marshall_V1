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

from pipeline_lg import (SUMMARY_MESSAGE_TEMPLATE, AgentGraph,  # noqa: E402
                         document_switch_message, is_document_switch_message)
from web_main import create_app, turn_messages  # noqa: E402

META = {"total_duration": 2_000_000_000, "load_duration": 100_000_000,
        "prompt_eval_count": 100, "eval_count": 10}


class FakeAgent:
    """invoke() appends one tool turn to an in-memory history, like AgentGraph does."""

    def __init__(self, fail=False):
        self.history = {}
        self.fail = fail
        self.calls = []
        self.switched = []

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

    def switch_document(self, path):
        """Like AgentGraph.switch_document: same object, every live thread gets the marker."""
        self.switched.append(path)
        marked = []
        for thread_id, history in sorted(self.history.items()):
            history.append(document_switch_message(path))
            marked.append(thread_id)
        return marked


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


def doc_client(tmp_path, pipeline, agent=None, **kw):
    app = create_app(agent=agent or FakeAgent(), runs_path=tmp_path / "none.jsonl",
                     pipeline=pipeline, upload_dir=tmp_path / "uploads", default_doc=DEFAULT,
                     **kw)
    return TestClient(app)


def upload(c, name="report.pdf", data=PDF):
    return c.post("/ingest", files={"file": (name, data, "application/pdf")})


def test_ingest_saves_ingests_and_switches_marshall_to_the_new_doc(tmp_path):
    pipe, agent = FakePipeline(chunks=7), FakeAgent()
    with doc_client(tmp_path, pipe, agent) as c:
        r = upload(c)
        docs = c.get("/docs").json()
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] and body["filename"] == "report.pdf" and body["chunks"] == 7
    assert "now reading report.pdf" in body["note"]
    saved = tmp_path / "uploads" / "report.pdf"
    assert saved.read_bytes() == PDF
    # the path handed to ingestion is the path the agent is switched to (the collection
    # name is derived from it, so they must be the same string), and nothing is rebuilt
    assert pipe.ingested == [saved.as_posix()] and agent.switched == [saved.as_posix()]
    assert pipe.built == []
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
    pipe, agent = FakePipeline(ingest_error=RuntimeError("bad xref table")), FakeAgent()
    with doc_client(tmp_path, pipe, agent) as c:
        r = upload(c)
        docs = c.get("/docs").json()
    assert r.status_code == 422 and "bad xref table" in r.json()["detail"]
    assert not (tmp_path / "uploads" / "report.pdf").exists()
    assert agent.switched == [] and docs["active"] == DEFAULT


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
    pipe, agent = FakePipeline(), FakeAgent()
    with doc_client(tmp_path, pipe, agent) as c:
        upload(c)
        assert c.post("/docs/activate", json={"path": "C:/Windows/win.ini"}).status_code == 404
        r = c.post("/docs/activate", json={"path": DEFAULT})
        docs = c.get("/docs").json()
    assert r.status_code == 200 and r.json()["active"]
    assert agent.switched[-1] == DEFAULT and docs["active"] == DEFAULT
    assert pipe.built == []  # switched live, never rebuilt


# --------------------------------------------------------------------------
# live document switching
# --------------------------------------------------------------------------

def test_switching_documents_keeps_the_same_thread_and_conversation(tmp_path):
    """(a) the web flow: same agent object, same thread, earlier turns intact + marker."""
    pipe, agent = FakePipeline(), FakeAgent()
    with doc_client(tmp_path, pipe, agent) as c:
        c.post("/chat", json={"message": "about the pipes doc", "thread_id": "t"})
        before = list(agent.get_history("t"))
        r = upload(c)
        c.post("/chat", json={"message": "about the new doc", "thread_id": "t"})
    assert r.json()["threads_marked"] == ["t"]
    assert "conversation continues" in r.json()["note"]
    after = agent.get_history("t")
    assert after[:len(before)] == before                # nothing from before was lost
    marker = after[len(before)]
    assert is_document_switch_message(marker) and "report.pdf" in marker.content
    assert [q for q, _ in agent.calls] == ["about the pipes doc", "about the new doc"]
    assert pipe.built == []                              # the agent was never rebuilt


class _ScriptedChat:
    """Tool-bound LLM stand-in: answers plainly, and records what it was shown."""

    def __init__(self):
        self.seen = []

    def invoke(self, messages, **kwargs):
        from langchain_core.messages import AIMessage
        self.seen.append(list(messages))
        return AIMessage(content="ok")


@pytest.fixture(scope="module")
def real_agent(tmp_path_factory):
    """A real AgentGraph (graph, ToolNode, checkpointer, Chroma) with a fake model."""
    root = tmp_path_factory.mktemp("switch")
    (root / "pipes.txt").write_text("Galvanised steel pipes carry the water main.\n",
                                    encoding="utf-8")
    (root / "bread.txt").write_text("Sourdough bread rises overnight with wild yeast.\n",
                                    encoding="utf-8")
    agent = AgentGraph(file_path=str(root / "pipes.txt"), mode_docs="txt",
                       persist_directory_path=str(root / "vdb"),
                       memory_every_n_turns=0, enable_recall_tool=False)
    agent.llm = _ScriptedChat()
    return agent, root


def search_tool(agent):
    return next(t for t in agent.tools if t.name == "search_current_doc")


def test_switch_document_repoints_the_retriever_without_replacing_anything(real_agent):
    """(b) same graph, tools, retriever object and model handle; new collection searched."""
    agent, root = real_agent
    graph, tools, retrival, llm, saver = (agent.graph, list(agent.tools), agent.retrival,
                                          agent.summary_llm, agent.checkpointer)
    old_collection = agent.retrival.collection_name
    assert "steel pipes" in search_tool(agent).invoke({"query": "what carries water?"})

    agent.switch_document(str(root / "bread.txt"))

    assert agent.graph is graph and agent.tools == tools and agent.checkpointer is saver
    assert agent.retrival is retrival and agent.summary_llm is llm  # no new model handle
    assert agent.retrival.collection_name != old_collection
    # the SAME tool object, bound when the agent was built, now searches the new document
    assert "Sourdough" in search_tool(agent).invoke({"query": "how does bread rise?"})
    agent.switch_document(str(root / "pipes.txt"))  # leave the module fixture as found


def test_switch_marker_lands_in_the_live_thread_and_the_next_turn_runs(real_agent):
    """(c) the marker is appended to the thread; the conversation continues after it."""
    agent, root = real_agent
    cfg = {"configurable": {"thread_id": "mid-thread"}}
    agent.invoke("tell me about the pipes", config=cfg)
    before = list(agent.get_history("mid-thread"))
    turns = agent.get_turn_count("mid-thread")

    marked = agent.switch_document(str(root / "bread.txt"))

    history = agent.get_history("mid-thread")
    assert "mid-thread" in marked
    assert [m.content for m in history[:-1]] == [m.content for m in before]
    assert is_document_switch_message(history[-1])
    assert "bread.txt" in history[-1].content and "pipes.txt" in history[-1].content
    assert agent.graph.get_state(cfg).next == ()  # nothing left queued by the update

    agent.invoke("and now?", config=cfg)
    assert agent.get_turn_count("mid-thread") == turns + 1  # exactly one more turn
    shown = agent.llm.seen[-1]
    # the model sees the marker, and the only SystemMessage is still the first one
    assert any(is_document_switch_message(m) for m in shown)
    assert [type(m).__name__ for m in shown].count("SystemMessage") == 1
    assert type(shown[0]).__name__ == "SystemMessage"
    agent.switch_document(str(root / "pipes.txt"))


def test_a_document_that_fails_to_open_leaves_the_old_one_in_place(real_agent):
    agent, root = real_agent
    collection, path = agent.retrival.collection_name, agent.document_path
    with pytest.raises(Exception):
        agent.switch_document(str(root / "does-not-exist.txt"))
    assert agent.retrival.collection_name == collection and agent.document_path == path


# --------------------------------------------------------------------------
# /decisions — docs/decisions.md parsed leniently
# --------------------------------------------------------------------------

DECISIONS_MD = """# Decisions

Format example, indented so it is NOT an entry:

    ## <short title>
    - decision: what we decided

---

## Older decision
- date: 2026-11-30
- status: accepted
- decision: Keep one collection
  per document.
- why: Documents never mix.
- tradeoff: No cross-document questions.

---

##   Newer decision
*   Date:   2026-12-02
- decision: Swap the store live.

- tradeoff: Mutates a live object.
"""


def decisions_client(tmp_path, text=None):
    path = tmp_path / "decisions.md"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    app = create_app(agent=FakeAgent(), runs_path=tmp_path / "none.jsonl",
                     pipeline=FakePipeline(), upload_dir=tmp_path / "uploads",
                     default_doc=DEFAULT, decisions_path=path)
    return TestClient(app)


def test_decisions_parses_entries_newest_first(tmp_path):
    with decisions_client(tmp_path, DECISIONS_MD) as c:
        r = c.get("/decisions")
    assert r.status_code == 200
    assert r.json() == [
        # messy spacing, `*` bullet, capitalised key, blank line inside, no status/why
        {"title": "Newer decision", "date": "2026-12-02", "status": None,
         "decision": "Swap the store live.", "why": None,
         "tradeoff": "Mutates a live object."},
        # a value wrapped onto a second line is joined
        {"title": "Older decision", "date": "2026-11-30", "status": "accepted",
         "decision": "Keep one collection per document.", "why": "Documents never mix.",
         "tradeoff": "No cross-document questions."},
    ]


def test_decisions_missing_file_is_an_empty_list(tmp_path):
    with decisions_client(tmp_path) as c:
        r = c.get("/decisions")
    assert r.status_code == 200 and r.json() == []


def test_decisions_skips_a_malformed_entry(tmp_path):
    text = DECISIONS_MD + """
---

## Entry with no decision line
- date: 2026-12-05
- why: forgot the decision field

##
- decision: a heading with no title
"""
    with decisions_client(tmp_path, text) as c:
        titles = [e["title"] for e in c.get("/decisions").json()]
    assert titles == ["Newer decision", "Older decision"]


def test_the_real_decisions_log_parses_completely():
    """docs/decisions.md is hand-edited: every entry in it must stay readable."""
    import web_main
    text = web_main.DECISIONS_LOG.read_text(encoding="utf-8")
    headings = [l for l in text.splitlines() if l.startswith("## ")]
    entries = web_main.parse_decisions(text)
    assert len(entries) == len(headings) > 0
    assert all(e["date"] and e["status"] and e["why"] and e["tradeoff"] for e in entries)


# --------------------------------------------------------------------------
# /evals/history — the same log, shaped into parallel series
# --------------------------------------------------------------------------

def case(id_, verdict="PASS", wall=1.0, gpu=None):
    return {"id": id_, "verdict": verdict, "wall_seconds": wall, "vram_gpu_mib": gpu}


def check(name, cases, status="PASS"):
    return {"check": name, "status": status,
            "record": {"schema_version": 5, "check": name, "model": "llama3.1",
                       "num_ctx": 4096, "error": None, "cases": cases}}


def write_log(path, *lines):
    path.write_text("".join(
        (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines),
        encoding="utf-8")
    return path


#: an old-format run: no settings, no run-level vram block, memory not built yet
RUN_OLD = {"timestamp": "2026-11-12T13:13:00+00:00", "commit": "aaa", "dirty": False,
           "checks": [check("routing", [case("math", wall=2.0, gpu=9000),
                                        case("wiki", wall=3.0, gpu=9500)]),
                      {"check": "memory", "status": "NOT-BUILT", "record": None}]}
#: a current-format run where memory regressed
RUN_FAIL = {"timestamp": "2026-11-23T11:34:00+00:00", "commit": "bbb", "dirty": True,
            "settings": {"model": None, "num_ctx": None},
            "vram": {"peak_gpu_mib": 11641},
            "checks": [check("routing", [case("math", wall=1.5)]),
                       check("memory", [case("pet", "KNOWN-BOUNDARY", 4.0),
                                        case("diet", "FAIL", 6.0)], status="REGRESSION")]}
#: a check that was asked for but could not run: no record, and that is a fail
RUN_DOWN = {"timestamp": "2026-12-01T08:50:00+00:00", "commit": "ccc", "dirty": False,
            "settings": {"model": "qwen3.5:9b", "num_ctx": 8192},
            "checks": [{"check": "persona", "status": "COULD-NOT-RUN", "record": None,
                        "reason": "ollama down"}]}


def test_history_shapes_runs_into_aligned_series(tmp_path):
    log = write_log(tmp_path / "runs.jsonl", RUN_OLD, '{"timestamp": "2026-11-2', RUN_FAIL,
                    "[1, 2]", RUN_DOWN)
    with client(runs_path=log) as c:
        h = c.get("/evals/history").json()

    assert h["count"] == 3 and h["skipped_lines"] == 2  # truncated line + non-object line
    assert [r["commit"] for r in h["runs"]] == ["aaa", "bbb", "ccc"]  # oldest first
    # settings.model is null or missing on two runs: the checks' own model fills in
    assert [r["model"] for r in h["runs"]] == ["llama3.1", "llama3.1", "qwen3.5:9b"]
    assert [r["num_ctx"] for r in h["runs"]] == [4096, 4096, 8192]  # ints, not "4096"

    routing, memory, persona = (h["checks"][n] for n in ("routing", "memory", "persona"))
    assert routing["passed"] == [True, True, None]
    assert routing["wall_seconds"] == [5.0, 1.5, None]
    # NOT-BUILT is "not in this run"; a FAIL case fails the check
    assert memory["passed"] == [None, False, None]
    assert memory["cases"] == [None, 2, None]
    # asked for but could not run: False, never a gap that reads as fine
    assert persona["passed"] == [None, None, False]

    assert [r["passed"] for r in h["runs"]] == [True, False, False]
    assert h["wall_seconds"] == [5.0, 11.5, None]
    # the old run has no run-level peak, so it is derived from its cases, and says so
    assert h["vram_peak_mib"] == [9500, 11641, None]
    assert h["vram_peak_source"] == ["cases", "run", None]
    # every series is aligned to runs
    for series in [h["vram_peak_mib"], h["wall_seconds"],
                   *(s for ch in h["checks"].values() for s in ch.values())]:
        assert len(series) == h["count"]


#: a baseline in the shape load_baseline() returns, for the routing and memory checks
FAKE_BASELINE = {
    "date": "2026-11-23", "source": "test",
    "checks": {
        "routing": {"date": None, "must_pass": ["math", "wiki"], "boundary": [],
                    "cases": []},
        "memory": {"date": "2026-11-23", "must_pass": ["diet"], "boundary": ["pet"],
                   "cases": []},
        "persona": None,  # unreadable for this check: compared as "no baseline"
    },
}


def baseline_client(tmp_path, log, loader):
    app = create_app(agent=FakeAgent(), runs_path=log, pipeline=FakePipeline(),
                     upload_dir=tmp_path / "uploads", default_doc=DEFAULT,
                     baseline_loader=loader)
    return TestClient(app)


def test_real_baseline_is_read_from_the_checks_and_shaped():
    """The baseline comes from the checks' own case lists — not a copy in web_main."""
    import scripts.check_memory as cm
    import scripts.check_persona as cp
    import scripts.check_routing as cr
    from web_main import load_baseline

    b = load_baseline()
    assert b["date"] == cm.BASELINE_DATE
    memory, persona, routing = (b["checks"][n] for n in ("memory", "persona", "routing"))
    assert memory["date"] == cm.BASELINE_DATE and persona["date"] == cp.BASELINE_DATE
    assert routing["date"] is None  # routing has no baseline date; none is invented
    # exactly the cases each check marks must_pass=False — the KNOWN-BOUNDARY source
    assert memory["boundary"] == [c.id for c in cm.CASES if not c.must_pass]
    assert memory["must_pass"] == [c.id for c in cm.CASES if c.must_pass]
    assert persona["boundary"] == [c.id for c in cp.CASES if not c.must_pass]
    assert routing["boundary"] == [r.name for r in cr.ROUTES if not r.must_pass]
    pet = next(c for c in memory["cases"] if c["id"] == "pet")
    assert pet["known_gap"] == next(c.known_gap for c in cm.CASES if c.id == "pet")
    paraphrase = next(c for c in memory["cases"] if c["id"] == "paraphrase")
    assert paraphrase["k_of_n"] == list(next(c.runs for c in cm.CASES if c.id == "paraphrase"))


def test_runs_are_compared_against_the_baseline(tmp_path):
    cleared = {"timestamp": "2026-11-25T00:00:00+00:00", "commit": "ddd",
               "checks": [check("memory", [case("pet", "PASS"), case("diet", "PASS")])]}
    log = write_log(tmp_path / "runs.jsonl", RUN_OLD, RUN_FAIL, RUN_DOWN, cleared)
    with baseline_client(tmp_path, log, lambda: FAKE_BASELINE) as c:
        h = c.get("/evals/history").json()

    assert h["baseline"] == FAKE_BASELINE
    memory, routing, persona = (h["checks"][n] for n in ("memory", "routing", "persona"))
    # RUN_FAIL: must-pass `diet` FAILed -> worse; `pet` was a KNOWN-BOUNDARY -> not cleared
    # cleared run: boundary `pet` PASSed and nothing missed -> better
    assert memory["vs_baseline"] == [None, "worse", None, "better"]
    assert memory["must_pass_missed"] == [None, ["diet"], None, []]
    assert memory["boundaries_cleared"] == [None, [], None, ["pet"]]
    assert routing["vs_baseline"] == ["same", "same", None, None]
    # persona has no readable baseline, so its run is not compared at all
    assert persona["vs_baseline"] == [None, None, None, None]
    assert [r["vs_baseline"] for r in h["runs"]] == ["same", "worse", None, "better"]
    # RUN_OLD (12 Nov) predates the 23 Nov baseline it is compared against
    assert [r["before_baseline"] for r in h["runs"]] == [True, False, False, False]
    # comparing never re-scores: `passed` is still record_passed
    assert memory["passed"] == [None, False, None, True]


def test_history_degrades_when_the_baseline_is_missing_or_broken(tmp_path):
    log = write_log(tmp_path / "runs.jsonl", RUN_OLD, RUN_FAIL)

    def broken():
        raise ImportError("check module moved")

    for loader in (lambda: None, broken):
        with baseline_client(tmp_path, log, loader) as c:
            r = c.get("/evals/history")
        assert r.status_code == 200
        h = r.json()
        assert h["baseline"] is None
        assert h["checks"]["routing"]["vs_baseline"] == [None, None]
        assert h["checks"]["routing"]["passed"] == [True, True]  # history itself intact
        assert [run["before_baseline"] for run in h["runs"]] == [None, None]


def test_check_baseline_is_none_for_an_unreadable_module():
    from web_main import check_baseline
    assert check_baseline("scripts.no_such_check") is None


def test_history_last_n_keeps_the_newest_runs_oldest_first(tmp_path):
    log = write_log(tmp_path / "runs.jsonl", RUN_OLD, RUN_FAIL, RUN_DOWN)
    with client(runs_path=log) as c:
        h = c.get("/evals/history?last=2").json()
        assert c.get("/evals/history?last=0").status_code == 422
    assert [r["commit"] for r in h["runs"]] == ["bbb", "ccc"]


def test_history_with_no_log_is_empty_series(tmp_path):
    with client(runs_path=tmp_path / "missing.jsonl") as c:
        h = c.get("/evals/history").json()
    assert h["count"] == 0 and h["runs"] == [] and h["checks"]["routing"]["passed"] == []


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
