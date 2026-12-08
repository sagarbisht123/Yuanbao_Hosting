"""
smoke_test.py - checks that the server behaves as specified.

    python smoke_test.py --fake
        Starts the server itself with the CPU stand-in model (RERANKER_FAKE=1) on port 8765 and
        runs EVERYTHING, including overload, timeouts, OOM, watchdog, disconnects and the fatal
        exit. Needs no GPU. The fake-mode limits are tiny (see config.py) so it takes ~1 minute.

    python smoke_test.py --url http://localhost:8000
        Runs the subset that is safe against a real, already-running server with the real model:
        ranking correctness, validation, ordering at 500 docs, batch independence, truncation,
        and (if the run folder is readable from here) the output files.

Exit code 0 = everything passed.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE_PORT = 8765

passed, failed = 0, 0
pool = cf.ThreadPoolExecutor(max_workers=24)


# ----------------------------------------------------------------------------
# tiny test framework
# ----------------------------------------------------------------------------
def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}   {detail}")
    return condition


def section(title):
    print(f"\n== {title}")


def post(base, query, docs, timeout=60, **extra):
    body = {"query": query, "documents": docs}
    body.update(extra)
    return requests.post(f"{base}/v1/rerank", json=body, timeout=timeout)


def fire(fn, *args, **kwargs):
    """Run a request in a background thread; returns a Future."""
    return pool.submit(fn, *args, **kwargs)


def fake_score(query, doc, factor=1.0):
    q, d = set(query.lower().split()), set(doc.lower().split())
    return factor * len(q & d) / max(1, len(q))


def by_index(resp_json):
    return {r["index"]: r["relevance_score"] for r in resp_json["results"]}


def read_log(run_dir, name="activity.log"):
    path = os.path.join(run_dir, "logs", name)
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


def status(base):
    return requests.get(f"{base}/status", timeout=10).json()


# ----------------------------------------------------------------------------
# tests that run in both modes
# ----------------------------------------------------------------------------
def test_ready(base):
    section("startup")
    deadline = time.time() + (1800 if "--url" in sys.argv else 90)
    r = None
    while time.time() < deadline:
        try:
            r = requests.get(f"{base}/ready", timeout=5)
            if r.status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(1)
    check("/ready becomes 200", r is not None and r.status_code == 200, r.text if r is not None else "no reply")
    h = requests.get(f"{base}/health", timeout=5)
    check("/health is 200 and says alive", h.status_code == 200 and h.json().get("status") == "alive")


def test_basic(base, fake):
    section("basic ranking")
    docs = ["beijing is the capital of china", "shanghai is a major financial center", "the capital city is large"]
    r = post(base, "what is the capital of china", docs)
    check("200 OK", r.status_code == 200, r.text)
    if r.status_code != 200:
        return
    j = r.json()
    ranked = [x["index"] for x in j["results"]]
    scores = [x["relevance_score"] for x in j["results"]]
    check("relevant document ranked first", ranked[0] == 0, f"order={ranked} scores={scores}")
    check("scores sorted high to low", scores == sorted(scores, reverse=True))
    check("every index appears once", sorted(ranked) == [0, 1, 2])
    check("X-Request-Id header present", "X-Request-Id" in r.headers)
    check("response has timing + usage", "timing" in j and j["usage"]["documents"] == 3)
    if not fake:
        s = by_index(j)
        check("real model: relevant > 0.9, unrelated < 0.1", s[0] > 0.9 and s[1] < 0.1, str(s))

    r = post(base, "what is the capital of china", docs, top_n=2, return_documents=True)
    j = r.json()
    check("top_n=2 returns 2 results", len(j["results"]) == 2, str(j)[:200])
    check("return_documents echoes the original text",
          all(x["document"] == docs[x["index"]] for x in j["results"]))


def test_validation(base, fake):
    section("input validation")
    q = "capital of china"
    cases = [
        ("empty document list -> 422", dict(json={"query": q, "documents": []}), 422),
        ("501 documents -> 422", dict(json={"query": q, "documents": ["a b"] * 501}), 422),
        ("blank document -> 422", dict(json={"query": q, "documents": ["ok", "  "]}), 422),
        ("blank query -> 422", dict(json={"query": "   ", "documents": ["ok"]}), 422),
        ("top_n=0 -> 422", dict(json={"query": q, "documents": ["ok"], "top_n": 0}), 422),
        ("missing fields -> 422", dict(json={"documents": ["ok"]}), 422),
        ("documents as a string -> 422", dict(json={"query": q, "documents": "not a list"}), 422),
        ("unknown prompt_name -> 422", dict(json={"query": q, "documents": ["ok"], "prompt_name": "nope"}), 422),
        ("60k-char document -> 413", dict(json={"query": q, "documents": ["x" * 60_000]}), 413),
        ("3k-char query -> 413", dict(json={"query": "x" * 3_000, "documents": ["ok"]}), 413),
    ]
    for name, kwargs, expected in cases:
        r = requests.post(f"{base}/v1/rerank", timeout=30, **kwargs)
        check(name, r.status_code == expected, f"got {r.status_code}: {r.text[:150]}")
    ok = post(base, q, ["x" + " y" * 10] * 500)
    check("exactly 500 documents is accepted", ok.status_code == 200, ok.text[:150])


def test_ordering_500(base, fake):
    section("correct mapping at 500 documents")
    planted = {3, 250, 499}
    docs = [("beijing is the capital of china" if i in planted else f"random unrelated text about cooking pasta number {i}")
            for i in range(500)]
    r = post(base, "what is the capital of china", docs, top_n=3)
    check("200 OK", r.status_code == 200, r.text[:200])
    if r.status_code == 200:
        got = {x["index"] for x in r.json()["results"]}
        check("the 3 planted documents come back as the top 3 (right indices)", got == planted, f"got {got}")
    full = post(base, "what is the capital of china", docs).json()
    check("500 results, indices 0..499 each exactly once",
          sorted(x["index"] for x in full["results"]) == list(range(500)))


def test_batch_independence(base, fake, run_dir):
    section("batching never changes a request's scores")
    tol = 1e-9 if fake else 5e-3
    prompts = status(base)["prompt_names"]
    b_prompt = "code_search" if "code_search" in prompts else None

    def docs_a(n):
        return [("beijing is the capital of china" if i % 7 == 0 else f"filler text {i} about topic {i % 5}")
                for i in range(n)]

    def docs_b(n):
        return [("pasta cooking needs boiling water" if i % 5 == 0 else f"unrelated words {i}") for i in range(n)]

    qa, qb, qc = "what is the capital of china", "how to cook pasta", "boiling water for pasta"
    kw_b = {"prompt_name": b_prompt} if b_prompt else {}
    alone_a = by_index(post(base, qa, docs_a(100)).json())
    alone_b = by_index(post(base, qb, docs_b(100), **kw_b).json())

    futs = [fire(post, base, qa, docs_a(100)), fire(post, base, qb, docs_b(100), **kw_b),
            fire(post, base, qc, docs_b(100)), fire(post, base, qa, docs_a(100))]
    rs = [f.result() for f in futs]
    check("all 4 concurrent requests succeed", all(r.status_code == 200 for r in rs), [r.status_code for r in rs])
    if all(r.status_code == 200 for r in rs):
        mixed_a, mixed_b, mixed_a2 = by_index(rs[0].json()), by_index(rs[1].json()), by_index(rs[3].json())
        diff_a = max(abs(mixed_a[i] - alone_a[i]) for i in alone_a)
        diff_a2 = max(abs(mixed_a2[i] - alone_a[i]) for i in alone_a)
        diff_b = max(abs(mixed_b[i] - alone_b[i]) for i in alone_b)
        check(f"request A: mixed scores == alone scores (max diff {diff_a:.2e})", diff_a <= tol)
        check(f"same request sent twice concurrently: identical (max diff {diff_a2:.2e})", diff_a2 <= tol)
        check(f"request B with its own prompt_name: mixed == alone (max diff {diff_b:.2e})", diff_b <= tol)
        if fake:
            exp = {i: fake_score(qa, d) for i, d in enumerate(docs_a(100))}
            check("fake scores equal the expected values (right score -> right document)",
                  max(abs(mixed_a[i] - exp[i]) for i in exp) < 1e-9)
    if run_dir:
        log = read_log(run_dir) or ""
        multi = [ln for ln in log.splitlines() if " STEP " in ln and "reqs=[" in ln
                 and "," in ln.split("reqs=[")[1].split("]")[0]]
        check("activity.log shows steps that mixed several requests (the C x b rule)", len(multi) > 0,
              "no multi-request STEP line found")


def test_truncation(base, fake, run_dir):
    section("truncation is reported")
    cfg = status(base)["config"]
    doc_limit, q_limit = cfg["max_doc_tokens"], cfg["max_query_tokens"]
    long_doc = "word " * 1000
    long_query = "capital " * 200
    r = post(base, long_query, ["short doc", long_doc, "beijing is the capital of china"])
    check("200 OK", r.status_code == 200, r.text[:200])
    if r.status_code != 200:
        return
    t = r.json()["truncated"]
    docs_t = [x for x in t if x["where"] == "doc"]
    query_t = [x for x in t if x["where"] == "query"]
    check("response lists the truncated document with its index", len(docs_t) == 1 and docs_t[0]["index"] == 1, str(t))
    if docs_t:
        d = docs_t[0]
        check("over_by == original_tokens - limit", d["limit"] == doc_limit and d["over_by"] == d["original_tokens"] - doc_limit,
              str(d))
    check("response lists the truncated query", len(query_t) == 1 and query_t[0]["limit"] == q_limit, str(t))
    if run_dir and docs_t:
        log = read_log(run_dir)
        if log is not None:
            d = docs_t[0]
            check("activity.log says how far over the limit the document was",
                  f"doc[1] {d['original_tokens']} tokens > limit {doc_limit}: over by {d['over_by']}" in log)
            check("activity.log says the query was truncated", "query " in log and "-> truncated to" in log)


def test_outputs(base, run_dir):
    section("output files")
    if not run_dir or not os.path.isdir(run_dir):
        print("  (run folder not readable from here - skipped)")
        return
    results = glob.glob(os.path.join(run_dir, "results", "*.json"))
    check("results/ has one JSON file per answered request", len(results) > 0, f"{len(results)} files")
    if results:
        with open(sorted(results)[-1], encoding="utf-8") as fh:
            payload = json.load(fh)
        ranks = payload["ranking"]
        check("result file is sorted, ranks start at 1, documents included",
              [x["rank"] for x in ranks] == list(range(1, len(ranks) + 1))
              and [x["relevance_score"] for x in ranks] == sorted((x["relevance_score"] for x in ranks), reverse=True)
              and all("document" in x for x in ranks))
    deadline = time.time() + 12
    types = set()
    mpath = os.path.join(run_dir, "metrics", "metrics.jsonl")
    while time.time() < deadline:
        types = set()
        try:
            with open(mpath, encoding="utf-8") as fh:
                for line in fh:
                    types.add(json.loads(line)["type"])
        except OSError:
            pass
        if {"request", "step", "snapshot"} <= types:
            break
        time.sleep(1)
    check("metrics.jsonl has request, step and snapshot records", {"request", "step", "snapshot"} <= types, str(types))
    log = read_log(run_dir) or ""
    for kind in ("SERVER_START", "MODEL_LOADING", "MODEL_READY", "RECEIVED", "ACTIVATED", "STEP", "DONE"):
        check(f"activity.log contains {kind} lines", f" {kind} " in log or f"  {kind}" in log)
    check("activity.log lines carry the queue state", "| queue: active=" in log)
    check("server.log exists and is non-empty", bool(read_log(run_dir, "server.log")))


# ----------------------------------------------------------------------------
# fake-mode-only tests (failure paths)
# ----------------------------------------------------------------------------
def slow_docs(n):
    return [f"TRIGGER_SLOW doc {i}" for i in range(n)]


def test_request_deadline(base):
    section("request deadline (504)")
    t0 = time.time()
    r = post(base, "capital of china", slow_docs(60), timeout=30)       # needs ~8 steps x 1 s, limit is 5 s
    took = time.time() - t0
    check("504 request_timeout", r.status_code == 504 and r.json().get("error") == "request_timeout",
          f"{r.status_code} {r.text[:150]}")
    check(f"answered at about the deadline, not after the work (took {took:.1f}s)", 4.5 <= took <= 7.5)
    time.sleep(1.5)                                                    # let the in-flight 1 s step finish
    ok = post(base, "capital of china", ["capital of china"])
    check("server still serves normally afterwards", ok.status_code == 200)


def test_overload(base):
    section("overload: 429 queue full, 429 too many waiting documents, 503 queue-wait timeout")
    active = [fire(post, base, "capital of china", slow_docs(60), timeout=30) for _ in range(3)]   # fill the 3 GPU slots
    time.sleep(0.6)
    r = post(base, "capital of china", ["a b c"] * 301)
    check("301 waiting documents (> limit 300) -> 429 queue_full_docs",
          r.status_code == 429 and r.json().get("error") == "queue_full_docs", f"{r.status_code} {r.text[:150]}")
    waiting = [fire(post, base, "capital of china", ["capital of china"], timeout=30) for _ in range(3)]
    time.sleep(0.6)
    st = status(base)["queue"]
    check("3 active + 3 pending shown in /status", st["active"] == 3 and st["pending"] == 3, str(st))
    r = post(base, "capital of china", ["capital of china"])
    check("7th request -> 429 queue_full with Retry-After header",
          r.status_code == 429 and r.json().get("error") == "queue_full" and "Retry-After" in r.headers,
          f"{r.status_code} {r.text[:150]}")
    rw = [f.result() for f in waiting]
    check("the 3 waiting requests -> 503 queue_wait_timeout",
          all(x.status_code == 503 and x.json().get("error") == "queue_wait_timeout" for x in rw),
          [(x.status_code, x.text[:80]) for x in rw])
    ra = [f.result() for f in active]
    check("the 3 slow requests -> 504 request_timeout", all(x.status_code == 504 for x in ra), [x.status_code for x in ra])
    time.sleep(1.5)
    st = status(base)["queue"]
    check("queue drains back to active=0 pending=0", st["active"] == 0 and st["pending"] == 0, str(st))


def test_oom(base, run_dir):
    section("OOM: split-and-retry, single-document failure, isolation")
    q = "capital of china"
    docs = [("beijing is the capital of china" if i % 3 == 0 else f"filler {i}") for i in range(16)]
    docs[5] = "TRIGGER_OOM filler five"
    r = post(base, q, docs)
    check("step that OOMs is split and retried -> 200", r.status_code == 200, r.text[:200])
    if r.status_code == 200:
        got = by_index(r.json())
        check("all 16 scores correct after recovery", all(abs(got[i] - fake_score(q, docs[i])) < 1e-9 for i in range(16)))
    check("oom_split_retries counted", status(base)["counters"].get("oom_split_retries", 0) > 0)

    bad = [f"filler {i}" for i in range(7)] + ["TRIGGER_OOM_SINGLE filler"]
    good_docs = [("beijing is the capital of china" if i % 2 == 0 else f"filler {i}") for i in range(100)]
    fy = fire(post, base, q, good_docs)
    time.sleep(0.02)
    fx = fire(post, base, q, bad)
    rx, ry = fx.result(), fy.result()
    check("request with the un-scorable document -> 413 document_too_large_for_gpu",
          rx.status_code == 413 and rx.json().get("error") == "document_too_large_for_gpu",
          f"{rx.status_code} {rx.text[:150]}")
    check("the other request sharing the GPU is unaffected -> 200", ry.status_code == 200, ry.text[:150])
    if ry.status_code == 200:
        got = by_index(ry.json())
        check("and its scores are correct", all(abs(got[i] - fake_score(q, good_docs[i])) < 1e-9 for i in range(100)))
    check("oom_single_pair_failures counted", status(base)["counters"].get("oom_single_pair_failures", 0) > 0)
    check("one oversized document (several failed attempts) did NOT trigger escalation",
          requests.get(f"{base}/ready", timeout=5).status_code == 200)
    if run_dir:
        log = read_log(run_dir) or ""
        check("activity.log has OOM lines", " OOM " in log and "splitting in half" in log)


def test_oom_escalation(base):
    section("OOM escalation (3 incidents in 4 s -> not ready, then recovers)")
    for _ in range(3):
        r = post(base, "capital of china", ["TRIGGER_OOM first", "second doc"])
        check("each recovered OOM still answers 200", r.status_code == 200, r.text[:120])
    rd = requests.get(f"{base}/ready", timeout=5)
    check("/ready -> 503 oom_escalation", rd.status_code == 503 and rd.json().get("reason") == "oom_escalation",
          f"{rd.status_code} {rd.text[:100]}")
    r = post(base, "capital of china", ["capital of china"])
    check("new requests refused with 503 while escalated", r.status_code == 503, f"{r.status_code} {r.text[:100]}")
    time.sleep(5)
    check("ready again after the window passes", requests.get(f"{base}/ready", timeout=5).status_code == 200)


def test_watchdog(base):
    section("step watchdog")
    f = fire(post, base, "capital of china", ["TRIGGER_VERYSLOW doc"], timeout=30)    # one 3 s step, watchdog 1.5 s
    saw_stuck = False
    t_end = time.time() + 6
    while time.time() < t_end and not f.done():
        r = requests.get(f"{base}/ready", timeout=5)
        if r.status_code == 503 and r.json().get("reason") == "gpu_step_stuck":
            saw_stuck = True
        time.sleep(0.2)
    check("/ready reported 503 gpu_step_stuck during the slow step", saw_stuck)
    check("the slow request itself still completes -> 200", f.result().status_code == 200)
    time.sleep(0.5)
    check("/ready is 200 again afterwards", requests.get(f"{base}/ready", timeout=5).status_code == 200)
    check("step_watchdog_trips counted", status(base)["counters"].get("step_watchdog_trips", 0) > 0)


def test_disconnect(base):
    section("client disconnect")
    try:
        post(base, "capital of china", slow_docs(60), timeout=1.0)
    except requests.RequestException:
        pass
    time.sleep(3.0)
    c = status(base)["counters"]
    check("request cancelled when the client went away", c.get("requests_cancelled", 0) >= 1, str(c))
    st = status(base)["queue"]
    check("its GPU slot was freed", st["active"] == 0, str(st))


def test_fatal(base, proc, run_dir):
    section("unrecoverable CUDA error -> exit")
    r = post(base, "capital of china", ["TRIGGER_FATAL doc"], timeout=30)
    check("request gets 503 gpu_fatal_error", r.status_code == 503 and r.json().get("error") == "gpu_fatal_error",
          f"{r.status_code} {r.text[:150]}")
    try:
        code = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        code = None
    check("server process exited with code 70", code == 70, f"exit code {code}")
    if run_dir:
        log = read_log(run_dir) or ""
        check("activity.log records the FATAL event", "FATAL" in log and "unrecoverable CUDA error" in log)
        check("server.log has the traceback context", "fatal CUDA error" in (read_log(run_dir, "server.log") or ""))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="start the server with the CPU stand-in model and test everything")
    ap.add_argument("--url", help="base URL of an already-running server (real model)")
    args = ap.parse_args()
    if not args.fake and not args.url:
        ap.error("give --fake or --url")

    proc, tmp = None, None
    if args.fake:
        tmp = tempfile.mkdtemp(prefix="reranker_test_")
        env = dict(os.environ, RERANKER_FAKE="1", RERANKER_PORT=str(FAKE_PORT), RERANKER_RUNS_DIR=tmp,
                   PYTHONUNBUFFERED="1")
        proc = subprocess.Popen([sys.executable, "app.py"], cwd=HERE, env=env,
                                stdout=open(os.path.join(tmp, "stdout.txt"), "w"), stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{FAKE_PORT}"
    else:
        base = args.url.rstrip("/")

    try:
        test_ready(base)
        run_dir = None
        try:
            rd = status(base)["run_dir"]
            run_dir = rd if rd and os.path.isdir(rd) else None
        except Exception:
            pass
        fake = args.fake
        test_basic(base, fake)
        test_validation(base, fake)
        test_ordering_500(base, fake)
        test_batch_independence(base, fake, run_dir)
        test_truncation(base, fake, run_dir)
        if fake:
            test_request_deadline(base)
            test_overload(base)
            test_oom(base, run_dir)
            test_watchdog(base)
            test_disconnect(base)
            test_oom_escalation(base)
        test_outputs(base, run_dir)
        if fake:
            test_fatal(base, proc, run_dir)       # last: it kills the server
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if tmp:
            print(f"\n(test run folder kept at {tmp})")

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
