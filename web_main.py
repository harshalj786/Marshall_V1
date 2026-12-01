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
    GET  /health         live state for polling: Ollama up?, agent, document, model, VRAM
    POST /ingest         multipart PDF upload -> ingest -> Marshall now reads it
    GET  /docs           the documents Marshall can read, with chunk counts and which is active
    POST /docs/activate  {path} -> Marshall reads that (already ingested) document instead

**One document at a time — that is the agent, not this page.** Each document is its own
Chroma collection (`ingestion.ingest.collection_name_for`), and `AgentGraph` opens ONE of
them at construction and binds `search_current_doc` to it. A newly ingested PDF is
therefore invisible to the running agent; making it searchable means building a new
agent over it. The rebuild is cheap (ingest already ran, so `open_retrieval` just opens
the collection) but the new agent starts with an empty conversation, and every response
that switches documents says so.

Run from the repo root, as with chat_main.py: document paths are relative, and the
collection name is derived from the path string, so the same string must be used to
ingest a document and to open it.
"""
import json
import re
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from scripts import eval_metrics  # noqa: E402
from scripts.eval_metrics import turn_timing  # noqa: E402

STATIC_DIR = REPO / "static"
RUNS_LOG = REPO / "eval_logs" / "runs.jsonl"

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


def read_runs(path: Path = RUNS_LOG) -> list:
    """Every run line, newest first. A line that will not parse is skipped, not fatal."""
    if not path.exists():
        return []
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    runs.reverse()  # appended in time order, so the last line is the newest run
    return runs


def create_app(agent=None, runs_path: Path = RUNS_LOG, pipeline: Optional[DocPipeline] = None,
               upload_dir: Path = UPLOAD_DIR, default_doc: Optional[str] = None,
               max_upload_bytes: int = MAX_UPLOAD_BYTES) -> FastAPI:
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

    def switch_to(path: str) -> None:
        agent = pipeline.build_agent(path)  # built outside the lock: a turn may be running
        with turn_lock:
            state["agent"] = agent
            state["active"] = path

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
        if req.path != state["active"]:
            try:
                switch_to(req.path)
            except Exception as exc:
                raise HTTPException(status_code=500,
                                    detail=f"could not open {req.path}: "
                                           f"{type(exc).__name__}: {exc}") from exc
        return {**doc_entry(req.path),
                "note": f"Marshall is now reading {Path(req.path).name}. "
                        f"The conversation was reset."}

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
            switch_to(path)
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
            "note": f"Ingested {target.name} ({chunks} chunks). Marshall is now reading it. "
                    f"The conversation was reset.",
        }

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
