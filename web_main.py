"""Talk to Marshall in a browser, and read the eval runs.

    uvicorn web_main:app --port 8000          # then open http://127.0.0.1:8000

Local only: no auth, so bind to 127.0.0.1 (uvicorn's default) and nothing else.

**Always a guest session.** `run_code` confirms every run with a blocking terminal
`[y/N]` (admin_session.terminal_confirm), which would hang an HTTP request forever, so
the browser never gets an admin agent. A guest also keeps no memory: no recall tool, no
memory gate, no persisted summary. Conversations live in the agent's in-process
checkpointer and are gone when the server stops.

Routes:
    GET  /               static/index.html
    POST /chat           {message, thread_id} -> {answer, tools, timing}
    GET  /evals          eval_logs/runs.jsonl, newest first, records exactly as written
    GET  /evals/history  the same runs, oldest first, shaped into plottable series
    GET  /health         live state for polling: Ollama up?, agent, document, model, VRAM
    GET  /decisions      docs/decisions.md parsed into entries, newest first
    POST /ingest         multipart PDF upload -> ingest -> Marshall now reads it
    GET  /docs           the documents Marshall can read, with chunk counts and which is active
    POST /docs/activate  {path} -> Marshall reads that (already ingested) document instead

**One document at a time, switched live.** Each document is its own Chroma collection
(`ingestion.ingest.collection_name_for`), and `search_current_doc` searches the one the
agent currently has open. Uploading or activating a document calls
`AgentGraph.switch_document`, which repoints that search at the new collection on the
SAME agent: the graph, the model handle and every conversation survive, and Ollama is
never asked to reload. Each live conversation gets a marker message saying the earlier
document results no longer apply, so the model does not answer from the old document.

Run from the repo root, as with chat_main.py: document paths are relative, and the
collection name is derived from the path string, so the same string must be used to
ingest a document and to open it.
"""
import importlib
import json
import re
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from scripts import eval_metrics  # noqa: E402
from scripts.eval_contract import ERROR, FAIL, PASS, CheckRecord, record_passed  # noqa: E402
from scripts.eval_metrics import turn_timing  # noqa: E402

STATIC_DIR = REPO / "static"
RUNS_LOG = REPO / "eval_logs" / "runs.jsonl"
DECISIONS_LOG = REPO / "docs" / "decisions.md"

#: uploads are untrusted: they get a folder of their own, are only ever read as PDFs by
#: the existing loader, and nothing in them is executed
UPLOAD_DIR = Path("uploads")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
#: every real PDF starts with this; a renamed .exe or .html does not
PDF_MAGIC = b"%PDF-"

#: /health is polled every few seconds, so every reading it takes is bounded. Ollama's
#: /api/ps answers in milliseconds when up and refuses instantly when down; the timeout
#: only matters for a server that accepts the connection and then hangs.
HEALTH_OLLAMA_TIMEOUT_S = 1.0
HEALTH_GPU_TIMEOUT_S = 2.0


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "web"


class ActivateRequest(BaseModel):
    path: str


class DocPipeline:
    """The existing ingestion and agent construction, behind three calls tests can fake.

    Nothing here ingests, chunks or retrieves on its own: `ingest` is
    `ingestion.ingest.ingest`, `build_agent` is `chat_main.build_agent`, and `chunk_count`
    only reads a row count, the same way `ingestion.vector_db.collection_exists` does.
    """

    def __init__(self):
        self._session = None

    def _guest(self):
        # recorded once per server, not once per document switch: a switch is the same
        # browser session reading a different document, not a new guest
        if self._session is None:
            from admin_session import Session, record_guest_session
            self._session = Session("guest", record_guest_session())
        return self._session

    def ingest(self, path: str) -> str:
        from chat_main import VECTOR_DB_PATH
        from ingestion.ingest import ingest
        return ingest(file_path=path, mode_docs="pdf", persist_directory_path=VECTOR_DB_PATH)

    def chunk_count(self, path: str) -> Optional[int]:
        """Rows in `path`'s collection; 0 if never ingested, None if unreadable."""
        from chat_main import VECTOR_DB_PATH
        from ingestion.ingest import collection_name_for
        if not Path(VECTOR_DB_PATH).exists():
            return 0  # PersistentClient would create it; a read must not have side effects
        try:
            import chromadb
            client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
            try:
                collection = client.get_collection(collection_name_for(path))
            except Exception:
                return 0
            return collection.count()
        except Exception:
            return None

    def build_agent(self, path: str):
        """Startup only. Switching documents later goes through agent.switch_document."""
        from chat_main import build_agent
        return build_agent(path, self._guest())


def agent_model(agent) -> Optional[str]:
    """The model name the agent generates with, read off its bound ChatOllama.

    AgentGraph keeps no `model` attribute; `agent.llm` is `ChatOllama.bind_tools(...)`,
    a binding whose `.bound` is the ChatOllama itself. Read defensively: a fake or a
    differently-built agent gives None rather than an error in a health check.
    """
    llm = getattr(agent, "llm", None)
    return getattr(getattr(llm, "bound", llm), "model", None)


def safe_pdf_name(filename: str) -> str:
    """A bare, filesystem- and Chroma-safe file name. Directory parts are discarded."""
    base = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem = base[:-4] if base.lower().endswith(".pdf") else base
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._-")[:80]
    return (stem or "document") + ".pdf"


def unused_path(folder: Path, name: str, data: bytes) -> Path:
    """`folder/name`, or `name-2`, `name-3`... if a DIFFERENT file already has the name.

    The same bytes under the same name reuse the file: ingestion is idempotent (chunk ids
    are content hashes), so a re-upload upserts the same rows. Different bytes must not
    overwrite it — the old file's chunks would stay in the collection beside the new ones.
    """
    candidate = folder / name
    n = 1
    while candidate.exists() and candidate.read_bytes() != data:
        n += 1
        candidate = folder / f"{name[:-4]}-{n}.pdf"
    return candidate


def turn_messages(history: list) -> list:
    """The messages of the turn that just ran: everything after its HumanMessage.

    Found by position from the END rather than by the list's length before the turn: a
    trim turn replaces the whole list, so a length diff would point at the wrong place.
    The current HumanMessage always survives a trim (it is in the kept tail), and the
    summary block is a HumanMessage too, so that one is skipped.
    """
    from langchain_core.messages import HumanMessage
    from pipeline_lg import is_summary_message

    for i in range(len(history) - 1, -1, -1):
        m = history[i]
        if isinstance(m, HumanMessage) and not is_summary_message(m):
            return history[i + 1:]
    return list(history)


def tools_fired(messages: list) -> list:
    """Each tool call in the turn with its result, paired by tool_call_id, in call order."""
    from langchain_core.messages import ToolMessage

    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    fired = []
    for m in messages:
        for call in getattr(m, "tool_calls", None) or []:
            reply = results.get(call.get("id"))
            fired.append({
                "id": call.get("id"),
                "name": call.get("name"),
                "args": call.get("args", {}),
                "result": None if reply is None else str(reply.content),
                "status": None if reply is None else getattr(reply, "status", None),
            })
    return fired


def load_runs(path: Path = RUNS_LOG) -> tuple:
    """(runs oldest first, lines skipped). The ONE place runs.jsonl is read.

    The log is appended one run at a time, so a crash mid-write can leave a truncated
    last line. That line, or any line that is not a JSON object, is skipped and counted:
    one bad line must not take every other run down with it.
    """
    if not path.exists():
        return [], 0
    runs, skipped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            run = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(run, dict):
            runs.append(run)
        else:
            skipped += 1
    return runs, skipped


def read_runs(path: Path = RUNS_LOG) -> list:
    """Every run line, newest first, exactly as written. Bad lines are skipped."""
    runs, _ = load_runs(path)
    return runs[::-1]  # appended in time order, so the last line is the newest run


#: the checks Feature 2's Done-when names, always present in /evals/history (in this
#: order) so the dashboard can draw them before a run of each exists. Any other check
#: found in the log is appended after them.
HISTORY_CHECKS = ("routing", "memory", "persona")
#: scripts/run_evals.py ST_NOT_BUILT: the check had no script yet. Not a failure, since
#: there was nothing to run, so it reads as "not in this run", like one left out by --only
NOT_BUILT = "NOT-BUILT"


def _check_point(entry: Optional[dict]) -> tuple:
    """(passed, wall_seconds, case count) for one check in one run.

    passed: True/False by eval_contract.record_passed (it ran, it ran something, nothing
    FAIL/ERROR); None when the check was not part of the run. A check that was asked
    for but could not run has no record, and that is False, never a silent gap.
    """
    if entry is None or entry.get("status") == NOT_BUILT:
        return None, None, None
    raw = entry.get("record")
    if not isinstance(raw, dict):
        return False, None, 0
    try:
        record = CheckRecord.from_dict(raw)
    except Exception:
        return False, None, None  # an unreadable record did not demonstrably pass
    cases = record.cases
    wall = sum(c.wall_seconds for c in cases) if cases else None
    return record_passed(record), wall, len(cases)


def _distinct(values):
    """The one value the checks agree on, kept as its own type (4096 stays an int).

    Checks in one run disagreeing is possible in principle; then the values are joined
    into one string, so the disagreement is visible instead of one value winning.
    """
    seen = []
    for v in values:
        if v is not None and v not in seen:
            seen.append(v)
    if not seen:
        return None
    return seen[0] if len(seen) == 1 else ", ".join(map(str, seen))


#: where each check's baseline is defined. Read from there, never copied: a check's case
#: list IS the baseline (`must_pass=False` = a known boundary, `known_gap` = why), and
#: KNOWN-BOUNDARY in a record is that same flag applied by check_memory.aggregate.
BASELINE_SOURCES = {
    "routing": "scripts.check_routing",
    "memory": "scripts.check_memory",
    "persona": "scripts.check_persona",
}


def check_baseline(module_name: str) -> Optional[dict]:
    """One check's baseline, read off its case definitions. None if it cannot be read.

    Importing the checks is cheap (~0.1 s, once per process): voice_main defers its
    voice stack, so nothing heavy loads. Any failure, or a case without an id or a
    boolean must_pass, gives None for that check rather than a guessed baseline.
    """
    try:
        module = importlib.import_module(module_name)
        items = getattr(module, "CASES", None) or getattr(module, "ROUTES", None)
        if not items:
            return None
        cases = []
        for item in items:
            case_id = getattr(item, "id", None) or getattr(item, "name", None)
            must_pass = getattr(item, "must_pass", None)
            if not case_id or not isinstance(must_pass, bool):
                return None
            runs = getattr(item, "runs", None)  # memory/persona: (k, n); routing: none
            cases.append({"id": case_id, "must_pass": must_pass,
                          "known_gap": getattr(item, "known_gap", "") or None,
                          "k_of_n": list(runs) if runs else None})
        date = getattr(module, "BASELINE_DATE", None)
        return {
            "date": date if isinstance(date, str) else None,
            "must_pass": [c["id"] for c in cases if c["must_pass"]],
            "boundary": [c["id"] for c in cases if not c["must_pass"]],
            "cases": cases,
        }
    except Exception:
        return None


def load_baseline() -> Optional[dict]:
    """Every check's baseline; None when none of them can be read."""
    checks = {name: check_baseline(module) for name, module in BASELINE_SOURCES.items()}
    if not any(checks.values()):
        return None
    dates = {c["date"] for c in checks.values() if c and c["date"]}
    return {
        #: the one date the dated checks share; null if they ever disagree (then read
        #: each check's own). Routing has no baseline date at all.
        "date": dates.pop() if len(dates) == 1 else None,
        "source": "case definitions (must_pass / known_gap) in "
                  + ", ".join(f"{m.replace('.', '/')}.py" for m in BASELINE_SOURCES.values()),
        "checks": checks,
    }


def _vs_baseline(entry: Optional[dict], base: Optional[dict]) -> tuple:
    """(label, boundaries_cleared, must_pass_missed) for one check in one run.

    Compares what the run's cases did against TODAY's baseline. It reads verdicts
    only and never re-scores: `passed` (record_passed) is untouched and can disagree
    — a pre-baseline run that FAILed a case which is now a known boundary was a
    failure then, and is "same" against the baseline now.

      worse   a must-pass case FAILed, any case ERRORed, or the check could not run
      better  nothing worse, and at least one known boundary PASSed (cleared)
      same    otherwise
    Cases the baseline does not know (renamed or retired since) are not judged.
    """
    if base is None or entry is None or entry.get("status") == NOT_BUILT:
        return None, None, None
    raw = entry.get("record")
    cases = raw.get("cases") if isinstance(raw, dict) else None
    if not isinstance(raw, dict) or raw.get("error") or not cases:
        return "worse", [], []
    must = set(base["must_pass"])
    boundary = set(base["boundary"])
    verdicts = {c.get("id"): c.get("verdict") for c in cases if isinstance(c, dict)}
    cleared = [i for i in base["boundary"] if verdicts.get(i) == PASS]
    missed = [i for i in base["must_pass"] if verdicts.get(i) in (FAIL, ERROR)]
    errored = any(v == ERROR for i, v in verdicts.items() if i in boundary)
    label = "worse" if missed or errored else "better" if cleared else "same"
    return label, cleared, missed


def shape_history(runs: list, skipped: int = 0, baseline: Optional[dict] = None) -> dict:
    """Runs (oldest first) as parallel arrays: index i of every series is runs[i].

    Pure. Every series has exactly len(runs) entries, with None where a run has no
    value, so a chart can zip any series against `runs` without re-aligning anything.
    """
    names = list(HISTORY_CHECKS)
    for run in runs:
        for entry in run.get("checks") or []:
            if isinstance(entry, dict) and entry.get("check") not in names:
                names.append(entry.get("check"))

    out_runs, vram, vram_source, wall_total = [], [], [], []
    checks = {n: {"passed": [], "wall_seconds": [], "cases": [], "vs_baseline": [],
                  "boundaries_cleared": [], "must_pass_missed": []} for n in names}
    base_checks = (baseline or {}).get("checks") or {}
    base_date = (baseline or {}).get("date")
    for i, run in enumerate(runs):
        entries = {e.get("check"): e for e in run.get("checks") or [] if isinstance(e, dict)}
        records = [e.get("record") for e in entries.values()
                   if isinstance(e.get("record"), dict)]
        settings = run.get("settings") or {}

        verdicts, walls, labels = [], [], []
        for name in names:
            passed, wall, count = _check_point(entries.get(name))
            label, cleared, missed = _vs_baseline(entries.get(name), base_checks.get(name))
            checks[name]["passed"].append(passed)
            checks[name]["wall_seconds"].append(wall)
            checks[name]["cases"].append(count)
            checks[name]["vs_baseline"].append(label)
            checks[name]["boundaries_cleared"].append(cleared)
            checks[name]["must_pass_missed"].append(missed)
            if passed is not None:
                verdicts.append(passed)
            if wall is not None:
                walls.append(wall)
            if label is not None:
                labels.append(label)

        out_runs.append({
            "index": i,
            "timestamp": run.get("timestamp"),
            "commit": run.get("commit"),
            "dirty": run.get("dirty"),
            # settings.model is null when --model was not passed; the checks report the
            # model they actually ran, which is the truer answer either way
            "model": settings.get("model") or _distinct(r.get("model") for r in records),
            "num_ctx": settings.get("num_ctx") or _distinct(r.get("num_ctx") for r in records),
            "exit_code": run.get("exit_code"),
            "passed": all(verdicts) if verdicts else None,
            #: worst label across the run's checks: one worse check makes the run worse
            "vs_baseline": ("worse" if "worse" in labels else "better" if "better" in labels
                            else "same" if labels else None),
            #: the run predates the baseline it is being compared against
            "before_baseline": (None if not base_date or not run.get("timestamp")
                                else str(run["timestamp"])[:10] < base_date),
        })
        wall_total.append(sum(walls) if walls else None)

        # runs written before the run-level vram block still carry every case's
        # whole-GPU reading; the max of those is the case part of the runner's own rule
        # (run_evals.run_peak_gpu), and vram_peak_source says which value is which
        peak = (run.get("vram") or {}).get("peak_gpu_mib")
        source = "run" if peak is not None else None
        if peak is None:
            readings = [c.get("vram_gpu_mib") for r in records for c in r.get("cases") or []
                        if isinstance(c, dict) and c.get("vram_gpu_mib") is not None]
            if readings:
                peak, source = max(readings), "cases"
        vram.append(peak)
        vram_source.append(source)

    return {
        "count": len(runs),
        "skipped_lines": skipped,
        "runs": out_runs,
        "checks": checks,
        "vram_peak_mib": vram,
        "vram_peak_source": vram_source,
        "wall_seconds": wall_total,
        "baseline": baseline,
    }


#: the fields of one decision entry, in the order the endpoint returns them
DECISION_FIELDS = ("title", "date", "status", "decision", "why", "tradeoff")
_DECISION_FIELD_LINE = re.compile(r"^\s*[-*]\s*([A-Za-z_]+)\s*:\s*(.*)$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DECISION_HEADING = re.compile(r"^##(?!#)(\s|$)")


def parse_decisions(text: str) -> list:
    """Every readable entry in a decisions log, newest first. Pure; never raises.

    The file is edited by hand, so this reads it leniently:
      * an entry starts at a `## ` heading (or a bare `##`) at the start of a line; text before the first
        one (the file's own header, including its indented format example) is ignored,
        and `---` separators are optional;
      * `- key: value` lines may be indented, use `*`, and have any spacing or case;
        a field may wrap onto following lines, until a blank line or the next field;
      * unknown keys are ignored, and a missing optional field is null.
    An entry without a title or a `decision` is skipped, never fatal.

    Order: by date, newest first. Entries are appended at the bottom of the file, so
    for the same date (or no readable date) the one lower in the file counts as newer;
    an entry with no readable date sorts after every dated one.
    """
    entries, current, field = [], None, None
    for line in text.splitlines():
        # `##` alone counts too: an editor trimming trailing spaces turns "## " into
        # "##", and that must still end the entry above (`###` is not a heading here)
        if _DECISION_HEADING.match(line):
            if current is not None:
                entries.append(current)
            current, field = {"title": line[2:].strip()}, None
            continue
        if current is None:
            continue  # the header before the first entry
        stripped = line.strip()
        if not stripped or stripped == "---":
            field = None  # a blank line or separator ends any wrapped value
            continue
        match = _DECISION_FIELD_LINE.match(line)
        if match:
            key = match.group(1).lower()
            field = key if key in DECISION_FIELDS and key != "title" else None
            if field:
                current[field] = match.group(2).strip()
        elif field:
            current[field] = f"{current[field]} {stripped}".strip()
    if current is not None:
        entries.append(current)

    readable = [{k: (e.get(k) or None) for k in DECISION_FIELDS}
                for e in entries if e.get("title") and e.get("decision")]
    readable.reverse()  # lower in the file = newer, before the (stable) date sort
    readable.sort(key=lambda e: e["date"] if e["date"] and _ISO_DATE.match(e["date"])
                  else "", reverse=True)
    return readable


def read_decisions(path: Path = DECISIONS_LOG) -> list:
    """The decisions log as entries; [] when the file is missing or unreadable."""
    try:
        return parse_decisions(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return []


def create_app(agent=None, runs_path: Path = RUNS_LOG, pipeline: Optional[DocPipeline] = None,
               upload_dir: Path = UPLOAD_DIR, default_doc: Optional[str] = None,
               max_upload_bytes: int = MAX_UPLOAD_BYTES,
               decisions_path: Path = DECISIONS_LOG,
               baseline_loader=load_baseline) -> FastAPI:
    if default_doc is None:
        from chat_main import DEFAULT_DOCUMENT
        default_doc = DEFAULT_DOCUMENT
    pipeline = pipeline or DocPipeline()
    state = {"agent": agent, "active": default_doc}
    #: a card's total memory never changes, so nvidia-smi is asked once, not every poll
    gpu_total = {"mib": None}
    #: one turn at a time: one GPU, one model, and a thread's checkpoint must not be
    #: written by two turns at once. Swapping the agent takes it too, so a switch never
    #: lands in the middle of a turn.
    turn_lock = threading.Lock()
    #: one ingest at a time: two embeddings at once only fight over the same GPU
    ingest_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app):
        if state["agent"] is None:
            state["agent"] = pipeline.build_agent(default_doc)
        yield

    def known_docs() -> list:
        """The documents Marshall can be pointed at: the default one, plus every upload."""
        paths = [default_doc]
        if upload_dir.exists():
            paths += sorted(p.as_posix() for p in upload_dir.glob("*.pdf"))
        return paths

    def doc_entry(path: str) -> dict:
        return {"path": path, "name": Path(path).name, "chunks": pipeline.chunk_count(path),
                "active": path == state["active"], "uploaded": path != default_doc}

    def switch_to(path: str) -> list:
        """Repoint the running agent at `path`. Returns the threads that got the marker.

        Under turn_lock for the whole call, including the collection open: no turn may
        run while the retriever's store is being replaced or the markers are written.
        A chat request arriving meanwhile simply waits for the switch to finish.
        """
        with turn_lock:
            marked = state["agent"].switch_document(path)
            state["active"] = path
        return marked

    def switch_note(path: str, marked: list) -> str:
        note = f"Marshall is now reading {Path(path).name}."
        if marked:
            note += " The conversation continues; earlier document results are marked as stale."
        return note

    # FastAPI's own Swagger page lives at /docs by default; this app's /docs is the
    # document list, so the built-in pages are switched off rather than shadowed
    app = FastAPI(title="Marshall", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.post("/chat")
    def chat(req: ChatRequest):  # plain def: FastAPI runs it on a worker thread
        message = req.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="empty message")
        config = {"configurable": {"thread_id": req.thread_id}}
        with turn_lock:
            agent = state["agent"]  # read under the lock, so a document switch can't split a turn
            document = state["active"]
            try:
                answer = agent.invoke(message, config=config)
            except Exception as exc:
                raise HTTPException(status_code=502,
                                    detail=f"{type(exc).__name__}: {exc}") from exc
            turn = turn_messages(agent.get_history(req.thread_id))
        return {
            "answer": answer,
            "document": document,
            "tools": tools_fired(turn),
            #: Ollama's own timings, summed over this turn's agent replies (not the
            #: memory gate or summariser — see scripts/eval_metrics.py)
            "timing": asdict(turn_timing(turn)),
        }

    @app.get("/evals")
    def evals():
        return read_runs(runs_path)

    @app.get("/decisions")
    def decisions():
        return read_decisions(decisions_path)

    @app.get("/evals/history")
    def evals_history(last: Optional[int] = Query(None, ge=1)):
        """Oldest first; `?last=N` keeps the newest N runs (still oldest first)."""
        runs, skipped = load_runs(runs_path)
        if last is not None:
            runs = runs[-last:]
        try:
            baseline = baseline_loader()
        except Exception:
            baseline = None  # an unreadable baseline is null, never a failed history
        return shape_history(runs, skipped, baseline)

    @app.get("/health")
    def health():
        """Live state, cheap enough to poll. No model call, no graph, no lock, no writes.

        Never takes turn_lock: a health check that waited behind a 10-second turn would
        report a busy server as a hung one. Every reading degrades to None/False on its
        own, so a down Ollama or a missing GPU is reported, never raised.
        """
        # /api/ps lists loaded models without generating anything: None = unreachable,
        # {} = up with nothing loaded (Ollama unloads idle models after a few minutes)
        loaded = eval_metrics.ollama_models(timeout=HEALTH_OLLAMA_TIMEOUT_S)
        used = eval_metrics.gpu_used_mib(timeout=HEALTH_GPU_TIMEOUT_S)
        if gpu_total["mib"] is None:
            gpu_total["mib"] = eval_metrics.gpu_total_mib(timeout=HEALTH_GPU_TIMEOUT_S)
        agent = state["agent"]
        active = state["active"]
        if agent is not None and active:
            from ingestion.ingest import collection_name_for
            active_doc = {"path": active, "name": Path(active).name,
                          "collection": collection_name_for(active)}
        else:
            active_doc = None
        vram = None
        if used is not None:
            vram = {"used_mib": used, "total_mib": gpu_total["mib"],
                    #: per-model share as Ollama reports it; None when Ollama is down
                    "models": None if loaded is None
                    else {name: m["vram"] for name, m in loaded.items()}}
        return {
            "ollama": loaded is not None,
            "ollama_loaded": None if loaded is None else sorted(loaded),
            "agent_loaded": agent is not None,
            "active_doc": active_doc,
            "model": agent_model(agent) if agent is not None else None,
            "vram": vram,
            "vram_note": None if vram is not None
            else "nvidia-smi unavailable or timed out; VRAM not read",
        }

    @app.get("/docs")
    def docs():
        return {"active": state["active"], "docs": [doc_entry(p) for p in known_docs()]}

    @app.post("/docs/activate")
    def activate(req: ActivateRequest):
        # only a listed document: this endpoint must never become "open any path"
        if req.path not in known_docs():
            raise HTTPException(status_code=404, detail=f"unknown document: {req.path}")
        marked = []
        if req.path != state["active"]:
            try:
                marked = switch_to(req.path)
            except Exception as exc:
                raise HTTPException(status_code=500,
                                    detail=f"could not open {req.path}: "
                                           f"{type(exc).__name__}: {exc}") from exc
        return {**doc_entry(req.path), "threads_marked": marked,
                "note": switch_note(req.path, marked)}

    @app.post("/ingest")
    def ingest(file: UploadFile = File(...)):
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="only .pdf files are accepted")
        data = file.file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise HTTPException(status_code=413, detail=(
                f"file is larger than {max_upload_bytes // (1024 * 1024)} MB"))
        if not data.startswith(PDF_MAGIC):
            raise HTTPException(status_code=400, detail="this file is not a PDF")

        with ingest_lock:
            upload_dir.mkdir(parents=True, exist_ok=True)
            target = unused_path(upload_dir, safe_pdf_name(file.filename), data)
            existed = target.exists()
            path = target.as_posix()
            if not existed:
                target.write_bytes(data)
            try:
                pipeline.ingest(path)
                chunks = pipeline.chunk_count(path)
                if not chunks:
                    # an image-only (scanned) PDF has no text layer: nothing to search
                    raise ValueError("no text could be extracted (is it a scanned PDF?)")
            except Exception as exc:
                if not existed:
                    # never leave a document listed that Marshall cannot actually read
                    target.unlink(missing_ok=True)
                raise HTTPException(status_code=422, detail=(
                    f"ingestion failed for {target.name}: {type(exc).__name__}: {exc}"
                )) from exc

        try:
            marked = switch_to(path) if path != state["active"] else []
        except Exception as exc:
            raise HTTPException(status_code=500, detail=(
                f"{target.name} was ingested ({chunks} chunks) but Marshall could not "
                f"open it: {type(exc).__name__}: {exc}")) from exc
        return {
            "ok": True,
            "filename": target.name,
            "path": path,
            "chunks": chunks,
            "active": True,
            "threads_marked": marked,
            "note": f"Ingested {target.name} ({chunks} chunks). " + switch_note(path, marked),
        }

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
