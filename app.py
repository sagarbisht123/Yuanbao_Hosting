"""
app.py - the web layer. Thin on purpose: validate, hand to the scheduler, wait, answer.

Endpoints
    POST /v1/rerank   {"query": str, "documents": [str, ...], "top_n": int?, "prompt_name": str?,
                       "return_documents": bool?}
    GET  /health      is the process alive (and not in a fatal state)
    GET  /ready       is the model loaded + warmed up + not overloaded-by-errors  (503 until yes)
    GET  /status      queue state, counters, config summary, run folder

Start it with:   python app.py
"""
import asyncio
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

import config
from common import AdmissionError, JobError, fmt_mb
from metrics import Metrics
from run_logging import activity, exit_process, init_run
from scheduler import RerankJob, Scheduler
from state import ServerState

log = logging.getLogger("app")

# Everything the endpoints share lives on this one object.
srv = SimpleNamespace(state=ServerState(), run=None, metrics=None, runner=None, scheduler=None,
                      gpu_exec=None, tok_exec=None, startup_task=None, snapshot_task=None)


# ============================================================================
# Request schema (pydantic validates it; failures become HTTP 422)
# ============================================================================
class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1, max_length=config.MAX_DOCS_PER_REQUEST)
    top_n: Optional[int] = Field(default=None, ge=1)
    prompt_name: Optional[str] = None
    return_documents: bool = False

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be empty")
        return v

    @field_validator("documents")
    @classmethod
    def _docs_not_blank(cls, docs: list[str]) -> list[str]:
        for i, d in enumerate(docs):
            if not d.strip():
                raise ValueError(f"documents[{i}] must not be empty")
        return docs


# ============================================================================
# Helpers
# ============================================================================
def _new_id() -> str:
    return "r-" + uuid.uuid4().hex[:6]


def _q():
    s = srv.scheduler
    return (len(s.active), len(s.pending)) if s else (0, 0)


def _err(status: int, req_id: Optional[str], reason: str, detail: str, retry_after: Optional[int] = None):
    headers = {}
    if req_id:
        headers["X-Request-Id"] = req_id
    if retry_after:
        headers["Retry-After"] = str(retry_after)
    return JSONResponse(status_code=status, headers=headers,
                        content={"request_id": req_id, "error": reason, "detail": detail})


def _reject(req_id: str, status: int, reason: str, detail: str, retry_after: Optional[int] = None):
    """Refuse a request before any GPU work: count it, log it, answer."""
    srv.metrics.inc("requests_rejected")
    srv.metrics.inc(f"rejected_{reason}")
    activity("REJECTED", f"{reason} ({status}) {detail}", req_id, queue=_q(), level=logging.WARNING)
    srv.metrics.write("request", id=req_id, status=reason, http=status)
    return _err(status, req_id, reason, detail, retry_after)


def _log_truncations(req_id: str, prepared) -> None:
    """Say exactly how far over the limit each truncated item was."""
    docs = [t for t in prepared.truncations if t.where == "doc"]
    query = [t for t in prepared.truncations if t.where == "query"]
    lines = []
    for t in query:
        lines.append(f"query {t.original_tokens} tokens > limit {t.limit}: over by {t.over_by} "
                     f"-> truncated to {t.limit}")
    for t in docs:
        lines.append(f"doc[{t.index}] {t.original_tokens} tokens > limit {t.limit}: over by {t.over_by} "
                     f"-> truncated to {t.limit}")
    activity("TRUNCATED", f"{len(docs)} of {len(prepared.documents)} docs"
                          f"{' + the query' if query else ''} over the token limit "
                          f"(doc limit {config.MAX_DOC_TOKENS}, query limit {config.MAX_QUERY_TOKENS})",
             req_id, level=logging.WARNING)
    for line in lines[:config.MAX_TRUNCATION_LINES_IN_ACTIVITY]:
        activity("TRUNCATED", line, req_id, level=logging.WARNING)
    if len(lines) > config.MAX_TRUNCATION_LINES_IN_ACTIVITY:
        activity("TRUNCATED", f"... and {len(lines) - config.MAX_TRUNCATION_LINES_IN_ACTIVITY} more "
                              f"(full list in server.log)", req_id, level=logging.WARNING)
    for line in lines:
        log.info("%s truncation: %s", req_id, line)


def _make_runner():
    # Imported lazily so the fake-model test mode never imports torch.
    if config.USE_FAKE_MODEL:
        from fake_runner import FakeRunner
        return FakeRunner()
    from model_runner import RerankModel
    return RerankModel()


# ============================================================================
# Startup / shutdown
# ============================================================================
async def _startup() -> None:
    """Load + warm up in the background, so /health and /ready answer while it happens."""
    loop = asyncio.get_running_loop()
    run = srv.run
    try:
        activity("SERVER_START", f"run_dir={run.run_dir} fake_model={config.USE_FAKE_MODEL}")
        activity("CONFIG", f"batch_size={config.BATCH_SIZE} max_active_requests={config.MAX_ACTIVE_REQUESTS} "
                           f"max_batch_tokens={config.MAX_BATCH_TOKENS} queue={config.MAX_QUEUE_SIZE} reqs/"
                           f"{config.MAX_PENDING_PAIRS} docs timeouts(queue/request/step)="
                           f"{config.QUEUE_WAIT_TIMEOUT_S}/{config.REQUEST_TIMEOUT_S}/{config.STEP_WATCHDOG_S}s")
        activity("MODEL_LOADING", f"{config.MODEL_NAME} 4bit={config.QUANTIZE_4BIT_ON_LOAD}")
        t0 = time.monotonic()
        await asyncio.wait_for(loop.run_in_executor(srv.gpu_exec, srv.runner.load), config.STARTUP_TIMEOUT_S)
        srv.state.loaded = True
        activity("MODEL_LOADED", f"load_time={time.monotonic() - t0:.1f}s "
                                 f"gpu_mem={fmt_mb(srv.runner.gpu_memory_mb())} prompts={srv.runner.prompt_names}")
        activity("WARMUP", "running one worst-case step")
        info = await asyncio.wait_for(loop.run_in_executor(srv.gpu_exec, srv.runner.warmup),
                                      config.STARTUP_TIMEOUT_S)
        srv.state.warmed_up = True
        srv.scheduler = Scheduler(srv.runner, srv.state, srv.metrics, srv.gpu_exec, run.results_dir)
        srv.scheduler.start()
        srv.snapshot_task = asyncio.create_task(srv.metrics.snapshot_loop(srv.scheduler.snapshot))
        activity("MODEL_READY", f"warmup={info} gpu_mem={fmt_mb(srv.runner.gpu_memory_mb())} | accepting requests")
    except Exception as exc:                         # noqa: BLE001
        srv.state.fatal = f"startup failed: {type(exc).__name__}: {exc}"
        activity("FATAL", srv.state.fatal + " | exiting", level=logging.CRITICAL)
        log.critical("startup failed", exc_info=exc)
        loop.call_later(1.0, exit_process, 1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    srv.run = init_run()
    srv.metrics = Metrics(srv.run.metrics_file)
    srv.gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")   # ONE thread talks to the GPU
    srv.tok_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tok")   # tokenising, off the event loop
    srv.runner = _make_runner()
    srv.startup_task = asyncio.create_task(_startup())
    yield
    # ---- shutdown ----
    srv.state.shutting_down = True
    activity("SERVER_STOP", "shutting down")
    if srv.scheduler:
        await srv.scheduler.shutdown()
    if srv.snapshot_task:
        srv.snapshot_task.cancel()
    srv.metrics.close()
    activity("SERVER_STOP", "stopped")


app = FastAPI(title="Yuanbao reranker", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    req_id = _new_id()
    srv.metrics.inc("requests_rejected")
    srv.metrics.inc("rejected_invalid_request")
    activity("REJECTED", f"invalid_request (422) {errors[:2]}", req_id, queue=_q(), level=logging.WARNING)
    srv.metrics.write("request", id=req_id, status="invalid_request", http=422)
    return JSONResponse(status_code=422, headers={"X-Request-Id": req_id},
                        content={"request_id": req_id, "error": "invalid_request", "detail": errors})


# ============================================================================
# Endpoints
# ============================================================================
@app.post("/v1/rerank")
async def rerank(body: RerankRequest, request: Request):
    t_receive = time.monotonic()
    req_id = _new_id()
    loop = asyncio.get_running_loop()
    srv.metrics.inc("requests_received")
    activity("RECEIVED", f"docs={len(body.documents)} top_n={body.top_n} prompt={body.prompt_name or 'default'}",
             req_id, queue=_q())

    # 1) cheap admission check first: if we are going to refuse, do it before spending CPU
    try:
        if srv.scheduler is None:
            raise AdmissionError(503, "not_ready", srv.state.not_ready_reason() or "starting",
                                 retry_after=config.RETRY_AFTER_S)
        srv.scheduler.check_admission(len(body.documents))
    except AdmissionError as e:
        return _reject(req_id, e.status, e.reason, e.detail, e.retry_after)

    # 2) size and prompt checks
    if len(body.query) > config.MAX_QUERY_CHARS:
        return _reject(req_id, 413, "query_too_large",
                       f"query has {len(body.query)} chars (limit {config.MAX_QUERY_CHARS})")
    for i, d in enumerate(body.documents):
        if len(d) > config.MAX_DOC_CHARS:
            return _reject(req_id, 413, "document_too_large",
                           f"documents[{i}] has {len(d)} chars (limit {config.MAX_DOC_CHARS})")
    if body.prompt_name is not None and body.prompt_name not in srv.runner.prompt_names:
        return _reject(req_id, 422, "unknown_prompt_name",
                       f"'{body.prompt_name}' not in {srv.runner.prompt_names}")

    # 3) tokenise + truncate on a worker thread (keeps the event loop responsive)
    t_prep = time.monotonic()
    try:
        prepared = await loop.run_in_executor(srv.tok_exec, srv.runner.prepare, body.query, body.documents)
    except Exception as exc:                         # noqa: BLE001
        log.exception("prepare failed for %s", req_id)
        return _reject(req_id, 500, "prepare_failed", f"{type(exc).__name__}: {exc}")
    prepare_s = time.monotonic() - t_prep
    if prepared.truncations:
        _log_truncations(req_id, prepared)

    # 4) hand to the scheduler
    job = RerankJob(req_id, prepared, body.query, body.documents, body.prompt_name, body.top_n,
                    body.return_documents, t_receive, prepare_s, loop)
    try:
        srv.scheduler.submit(job)
    except AdmissionError as e:
        return _reject(req_id, e.status, e.reason, e.detail, e.retry_after)

    # 5) wait for the answer; poll for a disconnected client so we stop wasting GPU time
    try:
        while True:
            done, _ = await asyncio.wait({job.future}, timeout=0.5)
            if done:
                break
            if await request.is_disconnected():
                srv.scheduler.cancel(job)
                return Response(status_code=499)
        result = job.future.result()
    except JobError as e:                            # the scheduler already logged + counted it
        return _err(e.status, req_id, e.reason, e.detail, e.retry_after)
    except asyncio.CancelledError:
        srv.scheduler.cancel(job)
        raise
    return JSONResponse(result, headers={"X-Request-Id": req_id})


@app.get("/health")
async def health():
    if srv.state.fatal:
        return JSONResponse(status_code=503, content={"status": "fatal", "detail": srv.state.fatal})
    return {"status": "alive", "uptime_s": round(time.time() - srv.state.started_at, 1)}


@app.get("/ready")
async def ready():
    reason = srv.state.not_ready_reason()
    if reason:
        return JSONResponse(status_code=503, content={"ready": False, "reason": reason})
    return {"ready": True}


@app.get("/status")
async def status():
    return {
        "ready": srv.state.ready,
        "not_ready_reason": srv.state.not_ready_reason(),
        "run_dir": srv.run.run_dir if srv.run else None,
        "queue": srv.scheduler.snapshot() if srv.scheduler else None,
        "counters": dict(srv.metrics.counters) if srv.metrics else {},
        "prompt_names": srv.runner.prompt_names if srv.runner else [],
        "config": {
            "batch_size": config.BATCH_SIZE,
            "max_active_requests": config.MAX_ACTIVE_REQUESTS,
            "max_batch_tokens": config.MAX_BATCH_TOKENS,
            "max_doc_tokens": config.MAX_DOC_TOKENS,
            "max_query_tokens": config.MAX_QUERY_TOKENS,
            "max_docs_per_request": config.MAX_DOCS_PER_REQUEST,
            "request_timeout_s": config.REQUEST_TIMEOUT_S,
        },
    }


def main() -> None:
    import uvicorn
    init_run()                                       # so uvicorn's own startup lines also land in server.log
    # workers=1 on purpose: one process = one model in GPU memory.
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_config=None)


if __name__ == "__main__":
    main()
