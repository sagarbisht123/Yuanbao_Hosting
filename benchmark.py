"""
benchmark.py - automated benchmark for the reranker server (checklist 1.4).

Run it on the same machine as the server (Colab or an Azure GPU VM) after the
server shows MODEL_READY. It needs only:  requests pandas matplotlib  (psutil optional).

For every (documents-per-request, concurrency) combination it keeps `concurrency`
workers sending requests back-to-back for `--duration` seconds, while a background
sampler records GPU / RAM / server queue once per second.

Examples
  python benchmark.py                                        # defaults: 100/250/500 docs, concurrency 1 2 5 10, 60 s each
  python benchmark.py --docs 100 --concurrency 1 2 5 --duration 30
  python benchmark.py --docs 100 250 500 --concurrency 1 5 10 25 50 100 --duration 60
  python benchmark.py --url http://10.0.0.5:8000             # server elsewhere: GPU/RAM columns will be empty

Output folder benchmark_results/<timestamp>/
  config.json        what was run + the server's own settings (batch size, limits, ...)
  raw_requests.csv   one row per request (latency, status, docs, server timing)
  resources.csv      one row per second (GPU memory/utilisation, RAM, queue depth)
  summary.csv        one row per combination (p50/p95/p99, throughput, error rates, peaks)
  *.png              graphs
"""
import argparse
import csv
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time

import requests

FILLER = ("system data model process result value report stage method level record signal source "
          "factor range input output change market energy design field group order").split()
TOPICS = ["capital city", "python sorting", "photosynthesis", "flu symptoms", "roman history",
          "sourdough bread", "car engines", "tax deadline"]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def make_docs(n_docs, words, seed):
    rnd = random.Random(seed)
    docs = []
    for j in range(n_docs):
        base = TOPICS[(seed + j) % len(TOPICS)].split()
        w = base + [rnd.choice(FILLER) for _ in range(max(words, 1))]
        docs.append(" ".join(w[:max(words, 1)]))
    return docs


def gpu_reading():
    """(name, mem_used_mb, mem_total_mb, util_pct) from nvidia-smi, or None if unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        name, used, total, util = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return name, float(used), float(total), float(util)
    except Exception:                                   # noqa: BLE001
        return None


def ram_reading():
    """(used_mb, total_mb) of system RAM, or None."""
    try:
        import psutil
        m = psutil.virtual_memory()
        return (m.total - m.available) / 2**20, m.total / 2**20
    except Exception:                                   # noqa: BLE001
        pass
    try:                                                # Linux fallback without psutil
        info = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return (info["MemTotal"] - info["MemAvailable"]) / 1024, info["MemTotal"] / 1024
    except Exception:                                   # noqa: BLE001
        return None


def server_status(url):
    try:
        return requests.get(f"{url}/status", timeout=5).json()
    except Exception:                                   # noqa: BLE001
        return {}


class Sampler(threading.Thread):
    """Records GPU, RAM and the server's queue depth every `interval` seconds."""

    def __init__(self, url, interval, t0):
        super().__init__(daemon=True)
        self.url, self.interval, self.t0 = url, interval, t0
        self.rows, self.label, self._halt = [], "", threading.Event()

    def run(self):
        while not self._halt.is_set():
            row = {"t_s": round(time.time() - self.t0, 2), "combo": self.label}
            g = gpu_reading()
            if g:
                row.update(gpu_mem_used_mb=g[1], gpu_mem_total_mb=g[2], gpu_util_pct=g[3])
            r = ram_reading()
            if r:
                row.update(ram_used_mb=round(r[0]), ram_total_mb=round(r[1]))
            q = (server_status(self.url).get("queue") or {})
            row.update(active=q.get("active"), pending=q.get("pending"), pending_pairs=q.get("pending_pairs"),
                       torch_alloc_mb=q.get("gpu_mem_mb"))
            self.rows.append(row)
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()


def wait_ready(url, timeout):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if requests.get(f"{url}/ready", timeout=5).status_code == 200:
                return True
        except Exception:                               # noqa: BLE001
            pass
        time.sleep(2)
    return False


def wait_idle(url, timeout=120):
    """Let the server finish queued work from the previous combination."""
    end = time.time() + timeout
    while time.time() < end:
        q = server_status(url).get("queue") or {}
        if not q.get("active") and not q.get("pending"):
            return
        time.sleep(1)


# ----------------------------------------------------------------------------
# one combination
# ----------------------------------------------------------------------------
def run_combo(args, n_docs, conc, t0, rows, label):
    end_at = time.time() + args.duration
    lock = threading.Lock()

    def worker(wid):
        docs = make_docs(n_docs, args.words, seed=wid * 1000 + n_docs)
        i = 0
        while time.time() < end_at:
            i += 1
            body = {"query": f"{TOPICS[(wid + i) % len(TOPICS)]} question {wid}-{i}", "documents": docs}
            start = time.time()
            status, err, timing, nresults = None, "", {}, 0
            try:
                r = requests.post(f"{args.url}/v1/rerank", json=body, timeout=args.timeout)
                status = r.status_code
                if status == 200:
                    j = r.json()
                    timing, nresults = j.get("timing", {}), len(j.get("results", []))
                else:
                    err = (r.json().get("error") if r.headers.get("content-type", "").startswith("application/json")
                           else r.text[:80])
            except requests.exceptions.Timeout:
                status, err = "TIMEOUT", "client timeout"
            except Exception as e:                      # noqa: BLE001
                status, err = "ERROR", type(e).__name__
            lat = time.time() - start
            row = {"combo": label, "docs": n_docs, "concurrency": conc, "worker": wid,
                   "start_s": round(start - t0, 3), "latency_s": round(lat, 4), "status": status,
                   "error": err, "correct_count": nresults == n_docs if status == 200 else "",
                   "server_total_s": timing.get("total_s"), "queue_wait_s": timing.get("queue_wait_s"),
                   "gpu_s": timing.get("gpu_s"), "prepare_s": timing.get("prepare_s")}
            with lock:
                rows.append(row)
            if status == 429:                           # honour overload: do not hammer
                time.sleep(0.5)

    started = time.time()
    threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.time() - started


# ----------------------------------------------------------------------------
# summary + graphs
# ----------------------------------------------------------------------------
def summarise(raw, res, elapsed):
    import pandas as pd
    out = []
    for (docs, conc), g in raw.groupby(["docs", "concurrency"]):
        ok = g[g.status == 200]
        el = elapsed[(docs, conc)]
        label = g.combo.iloc[0]
        r = res[res.combo == label] if len(res) else res
        lat = ok.latency_s

        def pc(p):
            return round(lat.quantile(p), 3) if len(ok) else None

        def peak(col):
            return round(r[col].max(), 1) if col in r and r[col].notna().any() else None

        out.append({
            "docs": docs, "concurrency": conc, "duration_s": round(el, 1), "requests": len(g),
            "ok": len(ok), "rejected_429": int((g.status == 429).sum()),
            "timeouts": int(g.status.isin(["TIMEOUT", 503, 504]).sum()),
            "errors_other": int((~g.status.isin([200, 429, "TIMEOUT", 503, 504])).sum()),
            "error_rate_pct": round(100 * (len(g) - len(ok)) / len(g), 1),
            "req_per_s": round(len(ok) / el, 3), "docs_per_s": round(len(ok) * docs / el, 1),
            "lat_mean_s": round(lat.mean(), 3) if len(ok) else None, "lat_p50_s": pc(.5),
            "lat_p95_s": pc(.95), "lat_p99_s": pc(.99), "lat_max_s": round(lat.max(), 3) if len(ok) else None,
            "queue_wait_p50_s": round(ok.queue_wait_s.dropna().quantile(.5), 3) if len(ok) else None,
            "gpu_s_mean": round(ok.gpu_s.dropna().mean(), 3) if len(ok) else None,
            "wrong_result_count": int((ok.correct_count == False).sum()),   # noqa: E712
            "peak_gpu_mem_mb": peak("gpu_mem_used_mb"), "peak_gpu_util_pct": peak("gpu_util_pct"),
            "peak_ram_mb": peak("ram_used_mb"), "peak_pending": peak("pending"),
        })
    return pd.DataFrame(out)


def make_graphs(summary, res, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def lines(ycols, title, ylabel, fname, logx=True):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for docs, g in summary.groupby("docs"):
            g = g.sort_values("concurrency")
            for col, style in ycols:
                ax.plot(g.concurrency, g[col], style, marker="o", label=f"{docs} docs ({col})" if len(ycols) > 1 else f"{docs} docs")
        ax.set_xlabel("concurrency (simultaneous users)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=130)
        plt.close(fig)

    lines([("lat_p50_s", "-"), ("lat_p95_s", "--")], "Latency vs concurrency", "seconds", "latency_vs_concurrency.png")
    lines([("docs_per_s", "-")], "Throughput vs concurrency", "documents / second", "throughput_vs_concurrency.png")
    lines([("error_rate_pct", "-")], "Failed requests vs concurrency (429, timeouts, errors)", "% of requests",
          "error_rate_vs_concurrency.png")
    if len(res) and "gpu_mem_used_mb" in res and res.gpu_mem_used_mb.notna().any():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(res.t_s, res.gpu_mem_used_mb, label="GPU memory (MB)")
        if "ram_used_mb" in res:
            ax.plot(res.t_s, res.ram_used_mb, label="system RAM (MB)")
        ax.set_xlabel("seconds since start")
        ax.set_ylabel("MB")
        ax.set_title("Memory during the benchmark")
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "memory_over_time.png"), dpi=130)
        plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--docs", type=int, nargs="+", default=[100, 250, 500], help="documents per request")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 5, 10], help="simultaneous users (1-100)")
    ap.add_argument("--duration", type=float, default=60, help="seconds per combination")
    ap.add_argument("--words", type=int, default=200, help="words per document")
    ap.add_argument("--timeout", type=float, default=300, help="client timeout per request")
    ap.add_argument("--sample-interval", type=float, default=1.0)
    ap.add_argument("--out", default=None, help="output folder (default benchmark_results/<timestamp>)")
    args = ap.parse_args()

    if any(c < 1 or c > 100 for c in args.concurrency):
        sys.exit("concurrency must be between 1 and 100")
    try:
        import matplotlib  # noqa: F401
        import pandas as pd
    except ImportError:
        sys.exit("please run:  pip install pandas matplotlib requests")

    print(f"waiting for {args.url}/ready ...")
    if not wait_ready(args.url, 120):
        sys.exit("server is not ready (start app.py and wait for MODEL_READY)")

    out_dir = args.out or os.path.join("benchmark_results", time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(out_dir, exist_ok=True)
    g0 = gpu_reading()
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump({"benchmark_args": vars(args), "server_status_before": server_status(args.url),
                   "python": sys.version, "platform": platform.platform(),
                   "gpu": g0[0] if g0 else None, "gpu_total_mb": g0[2] if g0 else None,
                   "local_resource_sampling": bool(g0 or ram_reading())}, fh, indent=2)
    if not g0:
        print("note: nvidia-smi not available here, GPU columns will be empty")

    t0 = time.time()
    sampler = Sampler(args.url, args.sample_interval, t0)
    sampler.start()
    rows, elapsed = [], {}
    combos = [(d, c) for d in args.docs for c in args.concurrency]
    est = len(combos) * args.duration / 60
    print(f"{len(combos)} combinations x {args.duration:.0f}s  (about {est:.0f} min plus cool-downs)\n")
    try:
        for n, (docs, conc) in enumerate(combos, 1):
            label = f"{docs}d_x{conc}"
            sampler.label = label
            print(f"[{n}/{len(combos)}] {docs} docs x {conc} users ...", end=" ", flush=True)
            before = len(rows)
            elapsed[(docs, conc)] = run_combo(args, docs, conc, t0, rows, label)
            new = rows[before:]
            ok = [r for r in new if r["status"] == 200]
            print(f"{len(new)} requests, {len(ok)} ok, "
                  f"{sum(1 for r in new if r['status'] == 429)} rejected(429)")
            sampler.label = "cooldown"
            wait_idle(args.url)
    except KeyboardInterrupt:
        print("\ninterrupted, saving what was collected ...")
    finally:
        sampler.stop()

    if not rows:
        sys.exit("no requests were completed")
    raw = pd.DataFrame(rows)
    res = pd.DataFrame(sampler.rows)
    raw.to_csv(os.path.join(out_dir, "raw_requests.csv"), index=False)
    res.to_csv(os.path.join(out_dir, "resources.csv"), index=False)
    summary = summarise(raw, res, {k: v for k, v in elapsed.items() if k in set(zip(raw.docs, raw.concurrency))})
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    make_graphs(summary, res, out_dir)

    show = ["docs", "concurrency", "requests", "ok", "rejected_429", "timeouts", "req_per_s",
            "docs_per_s", "lat_p50_s", "lat_p95_s", "peak_gpu_mem_mb"]
    print("\n" + summary[show].to_string(index=False))
    bad = int(summary.wrong_result_count.sum())
    print(f"\nresponses with the wrong number of results: {bad}")
    print(f"saved to {out_dir}/")


if __name__ == "__main__":
    main()