"""
scheduler.py - the queue, the GPU slots, the batching rule, timeouts, failure handling.

Everything here runs on the asyncio event loop (so no locks are needed). The only thing
that runs on another thread is the model call itself, via a single-thread executor.

The C x b rule, in one picture
    pending queue  ->  [up to C active requests]  ->  each GPU step takes up to b
    documents from EACH active request, scores all C*b together in one forward pass,
    then hands every score back to the request it belongs to.

Life of a request inside this file
    submit() -> pending -> (_activate) active -> many steps -> _complete()   (success)
                         \\-> _fail()      timeout, OOM-on-one-document, internal error
                         \\-> cancel()     the client went away
"""
import asyncio
import collections
import json
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import config
from common import AdmissionError, FatalCudaError, JobError, Prepared, fmt_mb
from run_logging import activity, exit_process

log = logging.getLogger("scheduler")

FATAL_EXIT_CODE = 70


class RerankJob:
    """All the state of one request while it is inside the scheduler."""

    def __init__(self, req_id: str, prepared: Prepared, orig_query: str, orig_docs: List[str],
                 prompt_name: Optional[str], top_n: Optional[int], return_documents: bool,
                 arrival: float, prepare_s: float, loop: asyncio.AbstractEventLoop):
        self.id = req_id
        self.prepared = prepared                 # truncated texts + token counts (what the model sees)
        self.orig_query = orig_query             # untouched originals (what we echo back / save)
        self.orig_docs = orig_docs
        self.prompt_name = prompt_name
        self.top_n = top_n
        self.return_documents = return_documents
        self.n = len(prepared.documents)

        self.scores: List[Optional[float]] = [None] * self.n
        self.next_idx = 0                        # next document that has not been put into a step yet
        self.scored = 0                          # documents with a score

        self.arrival = arrival                   # monotonic time the HTTP request arrived
        self.prepare_s = prepare_s
        self.submitted_at = 0.0
        self.activated_at = 0.0
        self.steps = 0
        self.gpu_time = 0.0                      # sum of the wall time of the steps this job took part in

        self.done = False                        # finished in any way (success, failure, cancel)
        self.queue_timer = None
        self.deadline_timer = None
        self.future: asyncio.Future = loop.create_future()   # app.py awaits this


class Scheduler:
    def __init__(self, runner, state, metrics, gpu_executor, results_dir: str):
        self.runner = runner
        self.state = state
        self.metrics = metrics
        self.gpu_executor = gpu_executor
        self.results_dir = results_dir

        self._loop = asyncio.get_running_loop()
        self.pending: collections.deque = collections.deque()
        self.active: List[RerankJob] = []
        self.pending_pairs = 0
        self._wake = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self._step_no = 0
        self._dead = False
        self._oom_times: collections.deque = collections.deque()

    # ==================================================================
    # Public API (called by app.py)
    # ==================================================================
    def start(self) -> None:
        self._task = asyncio.create_task(self._run_forever())

    def snapshot(self) -> Dict:
        """Numbers for the periodic metrics snapshot and /status."""
        return {
            "active": len(self.active),
            "pending": len(self.pending),
            "pending_pairs": self.pending_pairs,
            "gpu_mem_mb": self.runner.gpu_memory_mb(),
            "not_ready_reason": self.state.not_ready_reason(),
        }

    def check_admission(self, n_docs: int) -> None:
        """
        Raise AdmissionError if a request with n_docs documents must be refused right now.
        Cheap: called before tokenising, and again inside submit() in case things changed.
        """
        reason = self.state.not_ready_reason()
        if reason:
            code = "not_ready" if reason in ("model_loading", "warming_up") else "unavailable"
            raise AdmissionError(503, code, reason, retry_after=config.RETRY_AFTER_S)
        if len(self.active) >= config.MAX_ACTIVE_REQUESTS:        # it would have to wait
            if len(self.pending) >= config.MAX_QUEUE_SIZE:
                raise AdmissionError(
                    429, "queue_full",
                    f"{len(self.pending)} requests already waiting (limit {config.MAX_QUEUE_SIZE})",
                    retry_after=config.RETRY_AFTER_S)
            if self.pending_pairs + n_docs > config.MAX_PENDING_PAIRS:
                raise AdmissionError(
                    429, "queue_full_docs",
                    f"{self.pending_pairs} documents waiting + {n_docs} new > limit {config.MAX_PENDING_PAIRS}",
                    retry_after=config.RETRY_AFTER_S)

    def submit(self, job: RerankJob) -> None:
        """Put a prepared job in the queue. Raises AdmissionError if it must be refused."""
        self.check_admission(job.n)
        now = time.monotonic()
        job.submitted_at = now
        self.pending.append(job)
        self.pending_pairs += job.n
        job.queue_timer = self._loop.call_later(config.QUEUE_WAIT_TIMEOUT_S, self._on_queue_timeout, job)
        remaining = max(0.0, job.arrival + config.REQUEST_TIMEOUT_S - now)
        job.deadline_timer = self._loop.call_later(remaining, self._on_deadline, job)
        self._activate()
        if job in self.pending:
            activity("QUEUED", f"position={len(self.pending)} docs_waiting={self.pending_pairs}",
                     job.id, queue=self._q())
        self._wake.set()

    def cancel(self, job: RerankJob) -> None:
        """The client went away: stop spending GPU time on this request."""
        if job.done:
            return
        job.done = True
        self._cancel_timers(job)
        self._remove(job)
        self.metrics.inc("requests_cancelled")
        activity("CANCELLED", f"client disconnected scored={job.scored}/{job.n}", job.id,
                 queue=self._q(), level=logging.WARNING)
        self.metrics.write("request", id=job.id, status="cancelled", http=499, n_docs=job.n)
        if not job.future.done():
            job.future.cancel()
        self._activate()
        self._wake.set()

    async def shutdown(self) -> None:
        """Stop admitting, fail the waiting requests, give active ones a moment, then stop."""
        for job in list(self.pending):
            self._fail(job, 503, "shutting_down", "server is shutting down")
        deadline = time.monotonic() + config.SHUTDOWN_DRAIN_S
        while self.active and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        for job in list(self.active):
            self._fail(job, 503, "shutting_down", "server shut down before the request finished")
        self._dead = True
        self._wake.set()
        if self._task:
            self._task.cancel()

    # ==================================================================
    # Queue bookkeeping
    # ==================================================================
    def _q(self) -> Tuple[int, int]:
        return len(self.active), len(self.pending)

    def _remove(self, job: RerankJob) -> None:
        if job in self.pending:
            self.pending.remove(job)
            self.pending_pairs -= job.n
        if job in self.active:
            self.active.remove(job)

    def _cancel_timers(self, job: RerankJob) -> None:
        for timer in (job.queue_timer, job.deadline_timer):
            if timer is not None:
                timer.cancel()

    def _activate(self) -> None:
        """Move waiting jobs into free GPU slots."""
        if self._dead:
            return
        while self.pending and len(self.active) < config.MAX_ACTIVE_REQUESTS:
            job = self.pending.popleft()
            self.pending_pairs -= job.n
            job.activated_at = time.monotonic()
            if job.queue_timer is not None:
                job.queue_timer.cancel()          # queue-wait timeout no longer applies
            self.active.append(job)
            activity("ACTIVATED", f"docs={job.n} waited={job.activated_at - job.submitted_at:.2f}s",
                     job.id, queue=self._q())

    # ==================================================================
    # Timeouts and failure
    # ==================================================================
    def _on_queue_timeout(self, job: RerankJob) -> None:
        if job.done or job not in self.pending:
            return
        self.metrics.inc("timeouts_queue_wait")
        self._fail(job, 503, "queue_wait_timeout",
                   f"waited {time.monotonic() - job.submitted_at:.1f}s for a free slot "
                   f"(limit {config.QUEUE_WAIT_TIMEOUT_S}s)", retry_after=config.RETRY_AFTER_S)
        self._wake.set()

    def _on_deadline(self, job: RerankJob) -> None:
        if job.done:
            return
        phase = "queued" if job in self.pending else "active"
        self.metrics.inc("timeouts_request_deadline")
        self._fail(job, 504, "request_timeout",
                   f"exceeded {config.REQUEST_TIMEOUT_S}s while {phase} (scored {job.scored}/{job.n})")
        self._wake.set()

    def _fail(self, job: RerankJob, status: int, reason: str, detail: str,
              retry_after: Optional[int] = None) -> None:
        """End a request with an error. Safe to call twice. Frees its GPU slot immediately."""
        if job.done:
            return
        job.done = True
        self._cancel_timers(job)
        self._remove(job)
        self.metrics.inc("requests_failed")
        self.metrics.inc(f"failed_{reason}")
        activity("FAILED", f"{reason} ({status}) {detail}", job.id, queue=self._q(), level=logging.WARNING)
        self.metrics.write("request", id=job.id, status=reason, http=status, n_docs=job.n,
                           scored=job.scored, steps=job.steps,
                           total_s=round(time.monotonic() - job.arrival, 4))
        if not job.future.done():
            job.future.set_exception(JobError(status, reason, detail, retry_after))
        self._activate()

    # ==================================================================
    # The main loop
    # ==================================================================
    async def _run_forever(self) -> None:
        while not self._dead:
            self._activate()
            if not self.active:
                self._wake.clear()                 # nothing to do: sleep until submit() wakes us
                await self._wake.wait()
                continue
            try:
                await self._run_step()
            except asyncio.CancelledError:
                raise
            except Exception as exc:               # noqa: BLE001 - the loop must never die
                log.exception("unexpected scheduler error")
                for job in list(self.active):
                    self._fail(job, 500, "internal_error", f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    @staticmethod
    def _pair_tokens(pair: Tuple[RerankJob, int]) -> int:
        """Estimated tokens of one (query, document) pair, including template overhead."""
        job, i = pair
        return job.prepared.query_tokens + job.prepared.doc_tokens[i] + config.PROMPT_OVERHEAD_TOKENS

    @classmethod
    def _split_by_budget(cls, items: list) -> List[list]:
        """
        `items` is sorted by ascending token count, so the newest item is always the longest.
        Padded cost of a forward pass = number of pairs x longest pair. Start a new pass
        whenever adding one more pair would exceed MAX_BATCH_TOKENS.
        """
        chunks, current = [], []
        for pair in items:
            if current and (len(current) + 1) * cls._pair_tokens(pair) > config.MAX_BATCH_TOKENS:
                chunks.append(current)
                current = []
            current.append(pair)
        if current:
            chunks.append(current)
        return chunks

    async def _run_step(self) -> None:
        """One GPU step: up to b documents from each active request, scored together."""
        self._step_no += 1
        step_no = self._step_no

        # 1) pick up to b not-yet-scored documents from every active request
        picks: List[Tuple[RerankJob, int]] = []
        for job in self.active:
            take = min(config.BATCH_SIZE, job.n - job.next_idx)
            picks.extend((job, i) for i in range(job.next_idx, job.next_idx + take))
            job.next_idx += take
        participants = list(dict.fromkeys(job for job, _ in picks))      # unique, in order

        # 2) predict() takes ONE prompt_name per call, so group by prompt; inside a group sort by
        #    length (less padding) and split so no forward pass exceeds MAX_BATCH_TOKENS
        groups: Dict[Optional[str], list] = collections.OrderedDict()
        for pick in picks:
            groups.setdefault(pick[0].prompt_name, []).append(pick)
        sub_batches = []
        for prompt, items in groups.items():
            items.sort(key=self._pair_tokens)
            sub_batches.extend((prompt, chunk) for chunk in self._split_by_budget(items))

        # 3) run each forward pass, hand scores back to the owning requests
        t0 = time.monotonic()
        est_padded = 0
        for prompt, chunk in sub_batches:
            live = [p for p in chunk if not p[0].done]     # skip jobs that timed out/failed meanwhile
            if not live:
                continue
            est_padded += len(live) * max(self._pair_tokens(p) for p in live)
            await self._score_chunk(prompt, live, step_no)
            if self._dead:
                return
        secs = time.monotonic() - t0

        for job in participants:
            job.steps += 1
            job.gpu_time += secs
        self.metrics.inc("steps")
        ids = ",".join(j.id for j in participants)
        activity("STEP", f"#{step_no} reqs=[{ids}] pairs={len(picks)} passes={len(sub_batches)} "
                         f"padded_tokens~{est_padded} time={secs:.2f}s", queue=self._q())
        self.metrics.write("step", step=step_no, n_requests=len(participants), pairs=len(picks),
                           passes=len(sub_batches), est_padded_tokens=est_padded,
                           seconds=round(secs, 4), active=len(self.active), pending=len(self.pending))

        # 4) finish requests whose documents are all scored
        for job in list(self.active):
            if not job.done and job.scored == job.n:
                self._complete(job)

    # ------------------------------------------------------------------
    async def _call_runner(self, pairs: list, prompt: Optional[str]):
        """
        Run runner.score on the GPU thread without blocking the event loop.
        A running forward pass cannot be cancelled, so the watchdog can only WARN and
        mark the server not-ready; it keeps waiting for the call to return.
        """
        future = self._loop.run_in_executor(self.gpu_executor, self.runner.score, pairs, prompt)
        t0 = time.monotonic()
        try:
            while True:
                done, _ = await asyncio.wait({future}, timeout=config.STEP_WATCHDOG_S)
                if done:
                    break
                self.state.step_stuck = True
                self.metrics.inc("step_watchdog_trips")
                activity("WATCHDOG", f"GPU step running for {time.monotonic() - t0:.0f}s "
                                     f"(limit {config.STEP_WATCHDOG_S}s): server not ready until it finishes",
                         queue=self._q(), level=logging.WARNING)
        finally:
            self.state.step_stuck = False
        return future.result()                    # re-raises anything the runner raised

    async def _score_chunk(self, prompt, live: list, step_no: int) -> None:
        pairs = [(j.prepared.query, j.prepared.documents[i]) for j, i in live]
        try:
            scores, events = await self._call_runner(pairs, prompt)
        except FatalCudaError as exc:
            await self._fatal(exc)
            return
        except Exception:                          # noqa: BLE001
            # Something unexpected. We cannot tell which request caused it, so retry each
            # request on its own; only the one that fails alone is failed.
            log.exception("step failed; retrying each request separately")
            await self._score_isolated(prompt, live, step_no)
            return
        self._handle_oom_events(events, step_no)
        self._scatter(live, scores)

    async def _score_isolated(self, prompt, live: list, step_no: int) -> None:
        by_job: Dict[int, Tuple[RerankJob, list]] = collections.OrderedDict()
        for job, i in live:
            by_job.setdefault(id(job), (job, []))[1].append((job, i))
        for job, items in by_job.values():
            if job.done:
                continue
            pairs = [(j.prepared.query, j.prepared.documents[i]) for j, i in items]
            try:
                scores, events = await self._call_runner(pairs, prompt)
            except FatalCudaError as exc:
                await self._fatal(exc)
                return
            except Exception as exc:               # noqa: BLE001
                self._fail(job, 500, "internal_error", f"{type(exc).__name__}: {exc}")
                continue
            self._handle_oom_events(events, step_no)
            self._scatter(items, scores)

    def _scatter(self, live: list, scores: list) -> None:
        """Write each score into the request that owns it, at the document's original index."""
        for (job, i), score in zip(live, scores):
            if job.done:
                continue
            if score is None:
                self._fail(job, 413, "document_too_large_for_gpu",
                           f"doc[{i}] ran out of GPU memory even when scored alone")
                continue
            job.scores[i] = score
            job.scored += 1
            self.metrics.inc("docs_scored")

    # ------------------------------------------------------------------
    def _handle_oom_events(self, events: list, step_no: int) -> None:
        """Log/count every OOM the runner recovered from; escalate if they keep happening."""
        if not events:
            return
        # One forward pass that needed recovery is ONE incident, even though halving the batch
        # repeatedly produces several failed attempts. Escalation counts incidents, otherwise a
        # single oversized document (about 5 failed attempts) would trip the threshold alone.
        now = time.monotonic()
        attempts = len(events)
        single_failures = sum(1 for ev in events if ev["single"])
        first = events[0]
        self.metrics.inc("oom_events")
        self.metrics.inc("oom_split_retries", attempts - single_failures)
        self.metrics.inc("oom_single_pair_failures", single_failures)
        action = ("single pair, cannot split further" if first["single"]
                  else "splitting in half and retrying")
        tail = f", {single_failures} document(s) could not be scored even alone" if single_failures else ""
        activity("OOM", f"step #{step_no} out of GPU memory at pairs={first['pairs']}: {action} "
                        f"({attempts} failed attempts{tail}) gpu_mem={fmt_mb(first['gpu_mem_mb'])}",
                 queue=self._q(), level=logging.WARNING)
        for ev in events:
            log.info("step #%s OOM attempt: pairs=%s single=%s gpu_mem=%s",
                     step_no, ev["pairs"], ev["single"], fmt_mb(ev["gpu_mem_mb"]))
        self.metrics.write("oom", step=step_no, first_failed_pairs=first["pairs"], failed_attempts=attempts,
                           single_pair_failures=single_failures, gpu_mem_mb=first["gpu_mem_mb"])
        self._oom_times.append(now)
        while self._oom_times and now - self._oom_times[0] > config.OOM_ESCALATION_WINDOW_S:
            self._oom_times.popleft()
        if (len(self._oom_times) >= config.OOM_ESCALATION_THRESHOLD
                and now >= self.state.oom_escalated_until):
            self.state.oom_escalated_until = now + config.OOM_ESCALATION_WINDOW_S
            self.metrics.inc("oom_escalations")
            activity("OOM_ESCALATE", f"{len(self._oom_times)} OOM incidents in {config.OOM_ESCALATION_WINDOW_S}s: "
                                     f"server marked not ready for {config.OOM_ESCALATION_WINDOW_S}s "
                                     f"(config probably too large for this GPU)", level=logging.CRITICAL)

    async def _fatal(self, exc: Exception) -> None:
        """Unrecoverable CUDA error: fail everything, log it, and exit the process shortly after."""
        self._dead = True
        self.state.fatal = str(exc)
        self.metrics.inc("fatal_errors")
        activity("FATAL", f"unrecoverable CUDA error: {exc} | failing all requests and exiting",
                 level=logging.CRITICAL)
        log.critical("fatal CUDA error", exc_info=exc)
        for job in list(self.active) + list(self.pending):
            self._fail(job, 503, "gpu_fatal_error", "server hit an unrecoverable CUDA error and is exiting")
        self._loop.call_later(1.0, exit_process, FATAL_EXIT_CODE)   # 1 s so the error responses get sent

    # ==================================================================
    # Finishing a request
    # ==================================================================
    def _complete(self, job: RerankJob) -> None:
        t_post = time.monotonic()
        order = sorted(range(job.n), key=lambda i: job.scores[i], reverse=True)   # stable: ties keep input order
        if job.top_n:
            order = order[:job.top_n]
        results = []
        for i in order:
            item = {"index": i, "relevance_score": job.scores[i]}
            if job.return_documents:
                item["document"] = job.orig_docs[i]
            results.append(item)
        truncated = [t.to_dict() for t in job.prepared.truncations]

        saved_to = None
        try:
            saved_to = self._write_result_file(job, order, truncated)
        except Exception:                          # noqa: BLE001 - a disk problem must not fail the request
            log.exception("could not write result file for %s", job.id)
            self.metrics.inc("result_file_errors")

        now = time.monotonic()
        postprocess_s = now - t_post
        total_s = now - job.arrival
        queue_wait_s = job.activated_at - job.submitted_at
        timing = {
            "total_s": round(total_s, 4),
            "prepare_s": round(job.prepare_s, 4),
            "queue_wait_s": round(queue_wait_s, 4),
            "gpu_s": round(job.gpu_time, 4),
            "postprocess_s": round(postprocess_s, 4),
            "other_s": round(max(0.0, total_s - job.prepare_s - queue_wait_s - job.gpu_time - postprocess_s), 4),
        }
        response = {
            "id": job.id,
            "results": results,
            "truncated": truncated,
            "timing": timing,
            "usage": {"documents": job.n, "steps": job.steps},
        }

        job.done = True
        self._cancel_timers(job)
        self._remove(job)
        self.metrics.inc("requests_ok")
        self.metrics.inc("truncated_docs", sum(1 for t in job.prepared.truncations if t.where == "doc"))
        self.metrics.write("request", id=job.id, status="ok", http=200, n_docs=job.n, returned=len(results),
                           prompt_name=job.prompt_name, steps=job.steps, truncated=len(truncated), **timing)
        activity("DONE", f"docs={job.n} steps={job.steps} latency={total_s:.2f}s "
                         f"(wait={queue_wait_s:.2f}s gpu={job.gpu_time:.2f}s)", job.id, queue=self._q())
        if not job.future.done():
            job.future.set_result(response)
        self._activate()

    def _write_result_file(self, job: RerankJob, order: List[int], truncated: list) -> str:
        """Save the ranked output to results/. Written to a temp name first, then renamed."""
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{job.id}.json"
        path = os.path.join(self.results_dir, name)
        payload = {
            "request_id": job.id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "query": job.orig_query,
            "prompt_name": job.prompt_name,
            "n_documents": job.n,
            "top_n": job.top_n,
            "truncated": truncated,
            "ranking": [
                {"rank": r + 1, "index": i, "relevance_score": job.scores[i], "document": job.orig_docs[i]}
                for r, i in enumerate(order)
            ],
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return path
