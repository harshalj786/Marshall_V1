"""Talk to Marshall in a browser, and read the eval runs.

    uvicorn web_main:app --port 8000          # then open http://127.0.0.1:8000

Local only: no auth, so bind to 127.0.0.1 (uvicorn's default) and nothing else.

**Always a guest session.** `run_code` confirms every run with a blocking terminal
`[y/N]` (admin_session.terminal_confirm), which would hang an HTTP request forever, so
the browser never gets an admin agent. A guest also keeps no memory: no recall tool, no
memory gate, no persisted summary. Conversations live in the agent's in-process
checkpointer and are gone when the server stops.

Routes:
    GET  /         static/index.html
    POST /chat     {message, thread_id} -> {answer, tools, timing}
    GET  /evals    eval_logs/runs.jsonl, newest first, records exactly as written
"""
import json
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from scripts.eval_metrics import turn_timing  # noqa: E402

STATIC_DIR = REPO / "static"
RUNS_LOG = REPO / "eval_logs" / "runs.jsonl"


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "web"


def build_guest_agent():
    """The chat_main agent, as a guest. Records the guest start like the terminal does."""
    from admin_session import Session, record_guest_session
    from chat_main import DEFAULT_DOCUMENT, build_agent

    return build_agent(DEFAULT_DOCUMENT, Session("guest", record_guest_session()))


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


def create_app(agent=None, runs_path: Path = RUNS_LOG) -> FastAPI:
    state = {"agent": agent}
    #: one turn at a time: one GPU, one model, and a thread's checkpoint must not be
    #: written by two turns at once
    turn_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app):
        if state["agent"] is None:
            state["agent"] = build_guest_agent()
        yield

    app = FastAPI(title="Marshall", lifespan=lifespan)

    @app.post("/chat")
    def chat(req: ChatRequest):  # plain def: FastAPI runs it on a worker thread
        message = req.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="empty message")
        agent = state["agent"]
        config = {"configurable": {"thread_id": req.thread_id}}
        with turn_lock:
            try:
                answer = agent.invoke(message, config=config)
            except Exception as exc:
                raise HTTPException(status_code=502,
                                    detail=f"{type(exc).__name__}: {exc}") from exc
            turn = turn_messages(agent.get_history(req.thread_id))
        return {
            "answer": answer,
            "tools": tools_fired(turn),
            #: Ollama's own timings, summed over this turn's agent replies (not the
            #: memory gate or summariser — see scripts/eval_metrics.py)
            "timing": asdict(turn_timing(turn)),
        }

    @app.get("/evals")
    def evals():
        return read_runs(runs_path)

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
