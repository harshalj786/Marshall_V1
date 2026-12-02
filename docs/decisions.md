# Marshall — decisions log

One entry per decision. This file is the source of truth; `GET /decisions` in
`web_main.py` only reads it. Add new entries at the **bottom**, in this shape:

    ## <short title>
    - date: YYYY-MM-DD
    - status: accepted | superseded | proposed
    - decision: what we decided, one or two sentences
    - why: the rationale / what it buys us
    - tradeoff: what we gave up, or the risk we accepted

`title` and `decision` are required; the other fields may be left out. A field may
wrap onto following lines. Entries are separated by `---`, but a new `## ` heading
starts a new entry either way. The endpoint returns newest first by date (for the
same date, the entry lower in this file counts as newer) and skips any entry it
cannot read instead of failing.

---

## One document at a time
- date: 2026-12-01
- status: accepted
- decision: Marshall reads one document at a time. Each PDF is its own Chroma
  collection (`collection_name_for(path)`), and `search_current_doc` searches only the
  collection the agent currently has open.
- why: It is how `AgentGraph` and `open_retrieval` already work, so the web UI needed
  no change to ingestion or retrieval. One collection per document keeps documents
  from mixing and makes re-ingesting the same file idempotent.
- tradeoff: No question can span two documents; uploading moves Marshall off the
  previous one. All browser tabs share the one agent, so a switch in one tab changes
  the document for every open conversation.

---

## Run code only from the terminal, never from the web
- date: 2026-12-01
- status: accepted
- decision: The web agent never binds `run_code`. `check_code` stays bound in its
  guest form: it checks pasted code only and refuses file paths.
- why: `run_code` confirms every run with `admin_session.terminal_confirm`, a
  blocking `[y/N]` on the server's terminal; over HTTP that request would hang
  forever. `check_code` executes nothing and needs no confirmation.
- tradeoff: No code can be run from the browser until a browser-side confirm round
  trip exists. Note the correction: this was first described as "both code tools
  off" — in fact the guest `check_code` is bound on the web path.

---

## Guest session only for the web UI
- date: 2026-12-01
- status: accepted
- decision: `web_main` builds one guest `Session` at startup (recorded once per
  server, not once per document switch). There is no admin path in the browser.
- why: A guest has no recall tool, no memory gate, no user-history store and no
  persisted summary, so a browser with no password can neither read the admin's past
  conversations nor leave anything behind. It also keeps `run_code` unbound.
- tradeoff: Nothing is remembered across sessions: conversations live in the
  in-process `MemorySaver` and vanish when the server stops. There is no auth at
  all, so the server must stay bound to 127.0.0.1.

---

## /health reads only and never fails on a down Ollama
- date: 2026-12-01
- status: accepted
- decision: `GET /health` only reads: Ollama's `/api/ps` through
  `eval_metrics.ollama_models` (1 s timeout), nvidia-smi through `gpu_used_mib`
  (2 s; total memory read once and cached), and in-process state. It never takes
  `turn_lock`. A down Ollama is a 200 with `"ollama": false`.
- why: The dashboard polls it every few seconds, and reporting the down state is the
  point. Skipping the turn lock means a long chat turn is not mistaken for a hang.
  Reusing the eval harness readers means one GPU-reading path, not two.
- tradeoff: Each poll spawns an nvidia-smi process (~70 ms per poll). With Ollama
  down a poll takes ~1.1 s on Windows, where a refused localhost connection is retried
  until the timeout. `"ollama": true` means the server answers, not that llama3.1 is
  loaded or can generate; `agent_loaded` is in practice always true.

---

## /evals/history as aligned series, with derived VRAM peaks tagged
- date: 2026-12-01
- status: accepted
- decision: `GET /evals/history` returns runs oldest first as parallel arrays
  aligned to `runs[]`, trimmed by `?last=N`. A run without the run-level `vram`
  block takes the highest case `vram_gpu_mib` as its peak, and `vram_peak_source`
  marks every value `"run"` (stored) or `"cases"` (derived).
- why: One index per run makes a trend line a zip, with no re-parsing. 17 of the 20
  logged runs predate the run-level `vram` block, so without the fallback the VRAM
  trend would have 3 points.
- tradeoff: A derived peak is only the case part of the runner's
  `run_evals.run_peak_gpu` (no ballast or final readings), so one line mixes two
  definitions; the source tag is the only thing telling them apart. A check left out
  of a run is `null` while a check that could not run is `false`, a distinction the
  dashboard has to draw honestly.

---

## One shared reader for the eval endpoints
- date: 2026-12-01
- status: accepted
- decision: `load_runs()` is the only code that reads `eval_logs/runs.jsonl`; both
  `/evals` and `/evals/history` use it. A truncated or non-object line is skipped and
  counted.
- why: One place for the parse and skip rules, so the two endpoints cannot disagree
  about which runs exist.
- tradeoff: Every request re-reads the whole file — fine at 20 lines, linear as the
  log grows. Only `/evals/history` reports the skip count (`skipped_lines`); raw
  `/evals` drops a bad line silently.

---

## Switch documents live instead of rebuilding the agent
- date: 2026-12-02
- status: accepted
- decision: Upload and **Use** call `AgentGraph.switch_document(path)`, which opens
  the new collection and assigns its `vector_store` and `collection_name` onto the
  existing `self.retrival`. The graph, tools, ToolNode, checkpointer and model handle
  are not rebuilt. This replaces rebuild-on-switch (bc54c95), which reset every
  conversation.
- why: `search_current_doc` closed over the `Retrival` object and reads
  `vector_store` on every call, so swapping the attribute repoints the tool. The
  conversation survives and Ollama does not reload (measured: model-load count
  unchanged, next turn's load time 0.14 s warm).
- tradeoff: It works by mutating a live object. It is only safe while the caller
  holds `turn_lock` (`switch_document` is not thread-safe on its own), and it depends
  on `Retrival.invoke` reading `self.vector_store` per call — a refactor that cached
  the retriever would silently break switching (a test pins this).

---

## Mark stale document results on every switch
- date: 2026-12-02
- status: accepted
- decision: On a switch, every live thread gets one HumanMessage named
  `document_switch` through `graph.update_state` (with no `as_node`), saying earlier
  `search_current_doc` results came from the previous document and no longer apply.
- why: The old document's search results stay in the thread as ToolMessages, and
  without a marker the model answers from them as if they came from the new document.
  A HumanMessage because `_with_profile` assumes the only SystemMessage is first;
  no `as_node` so a finished turn stays finished in both plain and hooked graphs.
- tradeoff: It is an instruction to the model, not a guarantee — llama3.1 can still
  use the old chunks. `_build_user_memory` indexes every HumanMessage, so in an admin
  session with memory on the marker would be stored as something the user said; the
  web is guest-only so it cannot happen today, and `is_document_switch_message` exists
  so the memory path can filter it if switching ever reaches admin sessions.
