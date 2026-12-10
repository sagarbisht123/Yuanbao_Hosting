"""
Yuanbao Hosting: concurrent reranker benchmark
================================================

What this script does
---------------------
1. Downloads the five subject-level pool.csv files from SciRerankBench into ./dataset/.
2. Groups passages by subject and question_id.
3. Builds 100 / 250 / 500-document requests from each 100-document pool:
      100 = original 100
      250 = original 100 + original 100 + first 50
      500 = original 100 repeated five times
4. Tests concurrency levels 1, 2 and 5.
5. Sends no warm-up requests: every rerank request is measured.
6. Maintains a fixed number of concurrent workers. Each worker immediately
   submits another request after its previous request completes.
7. Stops submitting new requests after the measurement window, but allows
   every in-flight request to finish without a client-side timeout.
8. Collects:
      - client end-to-end latency and HTTP status
      - server timing returned in the rerank response
      - /status queue/counter snapshots
      - server metrics.jsonl records (when the server run directory is
        accessible from this machine)
      - GPU, CPU, RAM, disk-I/O and network-I/O measurements
9. Writes raw CSVs, a configuration summary, a capacity assessment and graphs.

Run this on the SAME machine/filesystem as the server if you want it to read
the server's runs/<timestamp>/metrics/metrics.jsonl file.

Install:
    pip install httpx psutil matplotlib huggingface_hub

The script uses only the standard library plus the packages above.
"""

from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil


# =============================================================================
# 1. CONFIGURATION — edit these values before running
# =============================================================================

BASE_URL = "http://localhost:8000"
RERANK_URL = f"{BASE_URL}/v1/rerank"
STATUS_URL = f"{BASE_URL}/status"
READY_URL = f"{BASE_URL}/ready"

# Dataset is downloaded automatically beside this script:
#   dataset/biology/pool.csv
#   dataset/chemistry/pool.csv
#   dataset/geology/pool.csv
#   dataset/math/pool.csv
#   dataset/physics/pool.csv
DATASET_REPO_ID = "S-4-G-4-R/SciRerankBench"
DATASET_DIR = Path(__file__).resolve().parent / "dataset"
DATASET_SUBJECTS = ["biology", "chemistry", "geology", "math", "physics"]
EXPECTED_QUERIES_PER_SUBJECT = 200
EXPECTED_DOCUMENTS_PER_QUERY = 100

# Hardcoded workload sizes requested for the experiment.
DOCUMENT_WORKLOADS = [100, 250, 500]

# All concurrency levels from the testing specification.
CONCURRENCY_LEVELS = [1, 2, 5]

# Timing controls. The measurement duration controls only how long the
# benchmark submits new requests. In-flight requests are drained afterward.
MEASUREMENT_DURATION_S = 60
MONITOR_INTERVAL_S = 1.0
STATUS_POLL_INTERVAL_S = 1.0
COOLDOWN_BETWEEN_CONFIGS_S = 5

# No HTTPX timeout is configured. A request can wait indefinitely for a
# response. Server-side, proxy, or infrastructure timeouts may still apply.

# A configuration is considered stable only when all measured requests
# succeed and the server reports no OOM event. These are reporting criteria;
# they do not stop request submission or skip later concurrency levels.
# Optimal concurrency is the LOWEST stable concurrency reaching at least
# 95% of the maximum QPS observed among stable tested configurations.
OPTIMAL_QPS_FRACTION = 0.95

# The CSV must have question_id, question and passage columns.
# If your dataset uses different names, change these three values.
QUESTION_ID_COLUMN = "question_id"
QUESTION_COLUMN = "question"
DOCUMENT_COLUMN = "passage"
POSITION_COLUMN = "position"  # optional; used to restore original order

# Request options. top_n=None asks the API to return the full ranking.
TOP_N = None
RETURN_DOCUMENTS = False

OUTPUT_ROOT = Path("benchmark_results")
RUN_NAME = datetime.now().strftime("yuanbao_benchmark_%Y%m%d_%H%M%S")
OUTPUT_DIR = OUTPUT_ROOT / RUN_NAME

# The server metrics path is discovered from /status -> run_dir.
# Set this to an explicit path if automatic discovery is not possible.
SERVER_METRICS_FILE_OVERRIDE: str | None = None

# =============================================================================
# 2. SMALL UTILITIES
# =============================================================================


def utc_now_iso() -> str:
    """Return a timezone-aware timestamp suitable for CSV records."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def percentile(values: list[float], p: float) -> float | None:
    """Calculate a linearly interpolated percentile without NumPy."""
    if not values:
        return None

    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])

    position = (len(ordered) - 1) * (p / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return float(ordered[lower])

    fraction = position - lower
    return float(
        ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    )


def safe_float(value: Any) -> float | None:
    """Convert a value to float; return None for missing/invalid values."""
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def mean_or_none(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dictionaries to CSV, using the union of their keys as columns."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    seen: set[str] = set()

    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# 3. DATASET LOADING AND DOCUMENT CONSTRUCTION
# =============================================================================


def download_dataset() -> list[Path]:
    """Download the five subject-level pool.csv files from Hugging Face.

    Files are stored relative to this script in dataset/<subject>/pool.csv.
    huggingface_hub preserves the repository's subdirectory structure.
    Existing local files are reused unless they are missing.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: huggingface_hub. Install it with "
            "`pip install huggingface_hub`."
        ) from exc

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_files: list[Path] = []

    print(f"Downloading/checking dataset in: {DATASET_DIR}")
    for subject in DATASET_SUBJECTS:
        relative_path = f"{subject}/pool.csv"
        local_path = DATASET_DIR / relative_path

        if local_path.is_file() and local_path.stat().st_size > 0:
            print(f"  Found locally: {relative_path}")
            downloaded_files.append(local_path)
            continue

        print(f"  Downloading: {relative_path}")
        downloaded_path = hf_hub_download(
            repo_id=DATASET_REPO_ID,
            repo_type="dataset",
            filename=relative_path,
            local_dir=str(DATASET_DIR),
        )
        downloaded_files.append(Path(downloaded_path))

    missing = [str(path) for path in downloaded_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Dataset download did not produce expected files: " + ", ".join(missing)
        )

    return downloaded_files


def load_question_pools(csv_paths: list[Path]) -> list[dict[str, Any]]:
    """Load all subject pools and group passages by subject + question_id.

    SciRerankBench has five subject directories, each containing pool.csv.
    The loader keeps subject identity because question IDs may repeat between
    subjects. Each subject is validated to contain 200 queries with 100
    non-empty candidate passages per query.
    """
    all_pools: list[dict[str, Any]] = []

    for csv_path in csv_paths:
        subject = csv_path.parent.name
        grouped: OrderedDict[str, dict[str, Any]] = OrderedDict()

        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {QUESTION_ID_COLUMN, QUESTION_COLUMN, DOCUMENT_COLUMN}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"{csv_path} is missing columns: {sorted(missing)}. "
                    f"Found columns: {reader.fieldnames}"
                )

            has_position = POSITION_COLUMN in (reader.fieldnames or [])
            for row in reader:
                qid = str(row.get(QUESTION_ID_COLUMN, "")).strip()
                query = str(row.get(QUESTION_COLUMN, "")).strip()
                passage = str(row.get(DOCUMENT_COLUMN, "")).strip()
                if not qid or not query or not passage:
                    continue

                if qid not in grouped:
                    grouped[qid] = {
                        "question_id": qid,
                        "query": query,
                        "documents": [],
                        "_positions": [],
                    }
                elif grouped[qid]["query"] != query:
                    raise ValueError(
                        f"Inconsistent query text for question_id={qid} in {csv_path}"
                    )

                position = (
                    safe_float(row.get(POSITION_COLUMN)) if has_position else None
                )
                grouped[qid]["documents"].append(passage)
                grouped[qid]["_positions"].append(position)

        subject_pools: list[dict[str, Any]] = []
        for item in grouped.values():
            documents = item["documents"]
            positions = item["_positions"]
            if positions and all(value is not None for value in positions):
                paired = sorted(zip(positions, documents), key=lambda pair: pair[0])
                documents = [document for _, document in paired]

            if len(documents) != EXPECTED_DOCUMENTS_PER_QUERY:
                raise ValueError(
                    f"{subject}: question_id={item['question_id']} has "
                    f"{len(documents)} passages; expected "
                    f"{EXPECTED_DOCUMENTS_PER_QUERY}."
                )

            subject_pools.append({
                "subject": subject,
                "question_id": item["question_id"],
                "query": item["query"],
                "documents": documents,
            })

        if len(subject_pools) != EXPECTED_QUERIES_PER_SUBJECT:
            raise ValueError(
                f"{subject}: found {len(subject_pools)} queries; expected "
                f"{EXPECTED_QUERIES_PER_SUBJECT}. Check the dataset revision/files."
            )

        print(
            f"  Loaded {subject}: {len(subject_pools)} queries x "
            f"{EXPECTED_DOCUMENTS_PER_QUERY} passages"
        )
        all_pools.extend(subject_pools)

    expected_total = len(DATASET_SUBJECTS) * EXPECTED_QUERIES_PER_SUBJECT
    if len(all_pools) != expected_total:
        raise AssertionError(
            f"Loaded {len(all_pools)} queries; expected {expected_total}."
        )

    print(f"Total loaded: {len(all_pools)} queries across {len(csv_paths)} subjects.")
    return all_pools


def build_documents(base_documents: list[str], requested_count: int) -> list[str]:
    """
    Expand a 100-document base pool to 100, 250 or 500 documents.

    250 -> 100 + 100 + first 50
    500 -> 100 repeated five times
    """
    if len(base_documents) < 100:
        raise ValueError("A base question must contain at least 100 documents.")

    base = base_documents[:100]

    if requested_count == 100:
        return list(base)

    repetitions, remainder = divmod(requested_count, len(base))
    expanded = base * repetitions

    if remainder:
        expanded.extend(base[:remainder])

    if len(expanded) != requested_count:
        raise AssertionError("Document expansion produced the wrong count.")

    return expanded


# =============================================================================
# 4. SERVER STATUS AND SERVER METRICS.JSONL ACCESS
# =============================================================================


async def get_json(
    client: httpx.AsyncClient,
    url: str,
) -> tuple[int | None, dict[str, Any] | None, str | None]:
    """GET a JSON endpoint and return status, parsed body and error text."""
    try:
        response = await client.get(url)
        try:
            body = response.json()
        except ValueError:
            body = None

        return response.status_code, body if isinstance(body, dict) else None, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


async def wait_until_ready(client: httpx.AsyncClient) -> None:
    """Wait for the model to be ready before starting any benchmark request."""
    print("Checking server readiness...")

    while True:
        status_code, body, error = await get_json(client, READY_URL)

        if status_code == 200 and body and body.get("ready") is True:
            print("Server is ready.")
            return

        if error:
            print(f"  Server not reachable yet: {error}")
        else:
            print(f"  Server not ready: HTTP {status_code}, body={body}")

        await asyncio.sleep(3)


def discover_server_metrics_file(status_body: dict[str, Any] | None) -> Path | None:
    """
    Discover runs/<timestamp>/metrics/metrics.jsonl using /status.run_dir.

    This works only when the benchmark process can access the server's local
    filesystem. The API itself does not return the metrics file contents.
    """
    if SERVER_METRICS_FILE_OVERRIDE:
        path = Path(SERVER_METRICS_FILE_OVERRIDE)
        return path if path.exists() else None

    if not status_body:
        return None

    run_dir = status_body.get("run_dir")
    if not run_dir:
        return None

    candidate = Path(str(run_dir)) / "metrics" / "metrics.jsonl"
    return candidate if candidate.exists() else None


def read_jsonl_records_after_offset(
    path: Path | None,
    starting_offset: int | None,
) -> list[dict[str, Any]]:
    """Read only the new server metrics records appended after a byte offset."""
    if path is None or starting_offset is None or not path.exists():
        return []

    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        file.seek(starting_offset)

        for line in file:
            line = line.strip()
            if not line:
                continue

            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
            except json.JSONDecodeError:
                # A line may be in the middle of being written. Ignore it.
                continue

    return records


# =============================================================================
# 5. HARDWARE MONITORING
# =============================================================================


def read_gpu_stats() -> dict[str, float | None]:
    """
    Read NVIDIA GPU utilization and memory using nvidia-smi.

    Values are percentages and MiB. If nvidia-smi is unavailable, fields are
    left blank rather than fabricated.
    """
    command = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )

        # This benchmark assumes one serving GPU. If multiple GPUs are visible,
        # the first GPU is recorded; adjust this function for a multi-GPU server.
        first_line = result.stdout.strip().splitlines()[0]
        values = [part.strip() for part in first_line.split(",")]

        return {
            "gpu_utilization_pct": safe_float(values[0]),
            "vram_used_mb": safe_float(values[1]),
            "vram_total_mb": safe_float(values[2]),
        }
    except Exception:
        return {
            "gpu_utilization_pct": None,
            "vram_used_mb": None,
            "vram_total_mb": None,
        }


async def collect_system_metrics(
    workload_docs: int,
    concurrency: int,
    stop_event: asyncio.Event,
    output_rows: list[dict[str, Any]],
) -> None:
    """Sample CPU, RAM, GPU, disk I/O and network I/O once per interval."""
    # Prime psutil's non-blocking CPU percentage calculation.
    psutil.cpu_percent(interval=None)

    previous_time = time.monotonic()
    previous_disk = psutil.disk_io_counters()
    previous_network = psutil.net_io_counters()

    while not stop_event.is_set():
        await asyncio.sleep(MONITOR_INTERVAL_S)

        now = time.monotonic()
        elapsed = max(now - previous_time, 1e-6)

        cpu_pct = psutil.cpu_percent(interval=None)
        memory = psutil.virtual_memory()
        disk = psutil.disk_io_counters()
        network = psutil.net_io_counters()

        disk_read_mbps = None
        disk_write_mbps = None
        network_rx_mbps = None
        network_tx_mbps = None

        if disk and previous_disk:
            disk_read_mbps = (
                (disk.read_bytes - previous_disk.read_bytes) / elapsed / (1024 ** 2)
            )
            disk_write_mbps = (
                (disk.write_bytes - previous_disk.write_bytes) / elapsed / (1024 ** 2)
            )

        if network and previous_network:
            network_rx_mbps = (
                (network.bytes_recv - previous_network.bytes_recv) / elapsed / (1024 ** 2)
            )
            network_tx_mbps = (
                (network.bytes_sent - previous_network.bytes_sent) / elapsed / (1024 ** 2)
            )

        gpu = await asyncio.to_thread(read_gpu_stats)

        output_rows.append(
            {
                "timestamp": utc_now_iso(),
                "workload_docs": workload_docs,
                "concurrency": concurrency,
                "cpu_utilization_pct": cpu_pct,
                "ram_used_mb": memory.used / (1024 ** 2),
                "ram_total_mb": memory.total / (1024 ** 2),
                "ram_utilization_pct": memory.percent,
                "disk_read_mb_s": disk_read_mbps,
                "disk_write_mb_s": disk_write_mbps,
                "network_rx_mb_s": network_rx_mbps,
                "network_tx_mb_s": network_tx_mbps,
                **gpu,
            }
        )

        previous_time = now
        previous_disk = disk
        previous_network = network


async def collect_status_samples(
    client: httpx.AsyncClient,
    workload_docs: int,
    concurrency: int,
    stop_event: asyncio.Event,
    output_rows: list[dict[str, Any]],
) -> None:
    """Periodically sample /status for queue depth and server counters."""
    while not stop_event.is_set():
        status_code, body, error = await get_json(client, STATUS_URL)

        if body is not None:
            queue = body.get("queue") or {}
            counters = body.get("counters") or {}

            output_rows.append(
                {
                    "timestamp": utc_now_iso(),
                    "workload_docs": workload_docs,
                    "concurrency": concurrency,
                    "status_http": status_code,
                    "ready": body.get("ready"),
                    "not_ready_reason": body.get("not_ready_reason"),
                    "active": queue.get("active"),
                    "pending": queue.get("pending"),
                    "pending_pairs": queue.get("pending_pairs"),
                    "queue_json": json.dumps(queue, ensure_ascii=False),
                    "counters_json": json.dumps(counters, ensure_ascii=False),
                    "error": error,
                }
            )
        else:
            output_rows.append(
                {
                    "timestamp": utc_now_iso(),
                    "workload_docs": workload_docs,
                    "concurrency": concurrency,
                    "status_http": status_code,
                    "ready": None,
                    "not_ready_reason": None,
                    "active": None,
                    "pending": None,
                    "pending_pairs": None,
                    "queue_json": None,
                    "counters_json": None,
                    "error": error,
                }
            )

        await asyncio.sleep(STATUS_POLL_INTERVAL_S)


# =============================================================================
# 6. REQUEST EXECUTION
# =============================================================================


async def send_one_request(
    client: httpx.AsyncClient,
    query_item: dict[str, Any],
    workload_docs: int,
    concurrency: int,
    phase: str,
    request_rows: list[dict[str, Any]],
    error_state: dict[str, Any],
) -> None:
    """Send one rerank request and append a complete client-side record."""
    documents = build_documents(query_item["documents"], workload_docs)

    started_mono = time.monotonic()
    started_at = utc_now_iso()

    payload = {
        "query": query_item["query"],
        "documents": documents,
        "top_n": TOP_N,
        "return_documents": RETURN_DOCUMENTS,
    }

    http_status: int | None = None
    response_body: dict[str, Any] | None = None
    response_text = ""
    request_id = None
    error_message = None
    server_timing: dict[str, Any] = {}

    try:
        response = await client.post(RERANK_URL, json=payload)
        http_status = response.status_code
        request_id = response.headers.get("X-Request-Id")

        response_text = response.text[:2000]

        try:
            parsed = response.json()
            if isinstance(parsed, dict):
                response_body = parsed
        except ValueError:
            response_body = None

        # The scheduler returns these timings in the successful response.
        # We deliberately do NOT collect prepare_s/tokenization separately.
        if response_body:
            timing = response_body.get("timing") or {}
            if isinstance(timing, dict):
                server_timing = {
                    "server_total_s": timing.get("total_s"),
                    "server_queue_wait_s": timing.get("queue_wait_s"),
                    "server_gpu_s": timing.get("gpu_s"),
                    "server_postprocess_s": timing.get("postprocess_s"),
                    "server_other_s": timing.get("other_s"),
                }

            request_id = request_id or response_body.get("id")

        if http_status != 200:
            error_message = (
                response_body.get("detail")
                if response_body and response_body.get("detail")
                else response_text
            )

    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"

    completed_mono = time.monotonic()
    latency_s = completed_mono - started_mono

    success = http_status == 200

    # Any non-200 response or transport exception is counted as a failure.
    if success:
        error_state["consecutive_errors"] = 0
    else:
        error_state["consecutive_errors"] += 1
        error_state["total_errors"] += 1

    combined_error_text = str(error_message or response_text).lower()
    is_oom = (
        "out of memory" in combined_error_text
        or "cuda oom" in combined_error_text
        or "cuda error: out of memory" in combined_error_text
        or "oom" in combined_error_text
    )

    row = {
        "timestamp_started": started_at,
        "timestamp_completed": utc_now_iso(),
        "phase": phase,
        "workload_docs": workload_docs,
        "concurrency": concurrency,
        "subject": query_item.get("subject"),
        "question_id": query_item["question_id"],
        "request_id": request_id,
        "requested_documents": workload_docs,
        "http_status": http_status,
        "success": success,
        "latency_s": latency_s,
        "is_oom": is_oom,
        "error": str(error_message)[:1000] if error_message else None,
        **server_timing,
    }

    request_rows.append(row)

    # Failures and OOMs are recorded, but never stop this request, the other
    # in-flight requests, or subsequent request submission.



async def run_worker(
    worker_id: int,
    client: httpx.AsyncClient,
    pools: list[dict[str, Any]],
    workload_docs: int,
    concurrency: int,
    request_rows: list[dict[str, Any]],
    error_state: dict[str, Any],
    query_counter: dict[str, int],
    stop_submitting_event: asyncio.Event,
) -> None:
    """
    Maintain one in-flight request for this worker.

    A worker submits the next request immediately after the previous one
    completes. This keeps target in-flight concurrency approximately constant.
    """
    while not stop_submitting_event.is_set():
        index = query_counter["value"]
        query_counter["value"] += 1

        query_item = pools[(index + worker_id) % len(pools)]

        await send_one_request(
            client=client,
            query_item=query_item,
            workload_docs=workload_docs,
            concurrency=concurrency,
            phase="measure",
            request_rows=request_rows,
            error_state=error_state,
        )


# =============================================================================
# 7. ONE WORKLOAD / CONCURRENCY EXPERIMENT
# =============================================================================


async def run_configuration(
    client: httpx.AsyncClient,
    pools: list[dict[str, Any]],
    workload_docs: int,
    concurrency: int,
    all_request_rows: list[dict[str, Any]],
    all_system_rows: list[dict[str, Any]],
    all_status_rows: list[dict[str, Any]],
    all_server_metric_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run a measured request window, then drain all in-flight requests."""
    print("\n" + "=" * 78)
    print(f"WORKLOAD = {workload_docs} docs/query | CONCURRENCY = {concurrency}")
    print("=" * 78)

    ready_code, ready_body, ready_error = await get_json(client, READY_URL)
    if ready_code != 200 or not ready_body or ready_body.get("ready") is not True:
        raise RuntimeError(
            f"Server is not ready before this configuration: "
            f"{ready_code}, {ready_body}, {ready_error}"
        )

    _, initial_status, _ = await get_json(client, STATUS_URL)
    server_metrics_path = discover_server_metrics_file(initial_status)
    metrics_offset = None
    if server_metrics_path and server_metrics_path.exists():
        metrics_offset = server_metrics_path.stat().st_size
        print(f"  Reading server metrics from: {server_metrics_path}")
    else:
        print(
            "  Server metrics.jsonl is not accessible from this process. "
            "Client timings and /status samples will still be collected."
        )

    measurement_rows: list[dict[str, Any]] = []
    system_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []

    # Separate events: stop submitting new rerank requests at the deadline,
    # but keep monitoring alive until every in-flight request has completed.
    stop_submitting_event = asyncio.Event()
    stop_monitoring_event = asyncio.Event()
    error_state = {"consecutive_errors": 0, "total_errors": 0}
    query_counter = {"value": 0}

    system_task = asyncio.create_task(
        collect_system_metrics(
            workload_docs, concurrency, stop_monitoring_event, system_rows
        )
    )
    status_task = asyncio.create_task(
        collect_status_samples(
            client, workload_docs, concurrency, stop_monitoring_event, status_rows
        )
    )

    measurement_start = time.monotonic()
    measurement_start_wall = datetime.now(timezone.utc)

    worker_tasks = [
        asyncio.create_task(
            run_worker(
                worker_id=worker_id,
                client=client,
                pools=pools,
                workload_docs=workload_docs,
                concurrency=concurrency,
                request_rows=measurement_rows,
                error_state=error_state,
                query_counter=query_counter,
                stop_submitting_event=stop_submitting_event,
            )
        )
        for worker_id in range(concurrency)
    ]

    # This is a request-submission window, not a per-request timeout.
    await asyncio.sleep(MEASUREMENT_DURATION_S)
    stop_submitting_event.set()

    # Do not cancel or time out in-flight rerank requests. Wait for all workers
    # to receive their responses (or a transport/server error).
    await asyncio.gather(*worker_tasks, return_exceptions=True)

    experiment_end = time.monotonic()
    experiment_end_wall = datetime.now(timezone.utc)
    experiment_duration = max(experiment_end - measurement_start, 1e-9)

    # Monitoring includes the complete drain period. Stop it only after the
    # final rerank request has returned.
    stop_monitoring_event.set()
    await asyncio.gather(system_task, status_task, return_exceptions=True)

    all_request_rows.extend(measurement_rows)
    all_system_rows.extend(system_rows)
    all_status_rows.extend(status_rows)

    server_records = read_jsonl_records_after_offset(
        server_metrics_path, metrics_offset
    )
    for record in server_records:
        record["workload_docs"] = workload_docs
        record["concurrency"] = concurrency
        all_server_metric_rows.append(record)

    result = summarize_configuration(
        workload_docs=workload_docs,
        concurrency=concurrency,
        request_rows=measurement_rows,
        system_rows=system_rows,
        status_rows=status_rows,
        server_records=server_records,
        experiment_duration_s=experiment_duration,
        measurement_start_wall=measurement_start_wall,
        experiment_end_wall=experiment_end_wall,
        stop_reason=None,
    )

    print(
        f"  Requests started: {result['total_requests']} | "
        f"Successes: {result['successful_requests']} | "
        f"Failures: {result['failed_requests']}"
    )
    print(
        f"  Completed-throughput QPS: {result['queries_per_sec']:.4f} | "
        f"Docs/sec: {result['documents_per_sec']:.2f} | "
        f"Experiment duration incl. drain: {result['experiment_duration_s']:.2f}s"
    )
    print(
        f"  Mean latency: {result['mean_latency_s']} | "
        f"P95: {result['p95_latency_s']} | "
        f"Peak VRAM: {result['peak_vram_mb']} MiB | "
        f"Peak CPU: {result['peak_cpu_pct']}%"
    )

    return result


# =============================================================================
# 8. AGGREGATE METRICS FOR ONE CONFIGURATION
# =============================================================================


def summarize_configuration(
    workload_docs: int,
    concurrency: int,
    request_rows: list[dict[str, Any]],
    system_rows: list[dict[str, Any]],
    status_rows: list[dict[str, Any]],
    server_records: list[dict[str, Any]],
    experiment_duration_s: float,
    measurement_start_wall: datetime,
    experiment_end_wall: datetime,
    stop_reason: str | None,
) -> dict[str, Any]:
    """
    Calculate latency, throughput, reliability, server timing and resource
    metrics for one workload/concurrency configuration.

    Throughput counts every successful measured request, including requests
    completed during drain. The denominator is wall-clock time from the start
    of request submission until the final in-flight request has completed.
    """
    latencies = [
        float(row["latency_s"])
        for row in request_rows
        if row.get("latency_s") is not None
    ]

    successful = [row for row in request_rows if row.get("success") is True]
    failed = [row for row in request_rows if row.get("success") is not True]

    # Include every successful request, including completions during drain.
    qps = len(successful) / experiment_duration_s
    docs_per_sec = qps * workload_docs

    def timing_values(field: str) -> list[float]:
        return [
            float(row[field])
            for row in request_rows
            if row.get(field) is not None
        ]

    queue_times = timing_values("server_queue_wait_s")
    gpu_times = timing_values("server_gpu_s")
    postprocess_times = timing_values("server_postprocess_s")

    def system_values(field: str) -> list[float]:
        return [
            float(row[field])
            for row in system_rows
            if row.get(field) is not None
        ]

    gpu_util = system_values("gpu_utilization_pct")
    vram_used = system_values("vram_used_mb")
    vram_total = system_values("vram_total_mb")
    cpu = system_values("cpu_utilization_pct")
    ram_used = system_values("ram_used_mb")
    ram_pct = system_values("ram_utilization_pct")
    ram_total = system_values("ram_total_mb")
    disk_read = system_values("disk_read_mb_s")
    disk_write = system_values("disk_write_mb_s")
    network_rx = system_values("network_rx_mb_s")
    network_tx = system_values("network_tx_mb_s")

    active_values = [
        float(row["active"])
        for row in status_rows
        if row.get("active") is not None
    ]
    pending_values = [
        float(row["pending"])
        for row in status_rows
        if row.get("pending") is not None
    ]
    pending_pair_values = [
        float(row["pending_pairs"])
        for row in status_rows
        if row.get("pending_pairs") is not None
    ]

    step_records = [row for row in server_records if row.get("type") == "step"]
    oom_records = [row for row in server_records if row.get("type") == "oom"]
    request_server_records = [
        row for row in server_records if row.get("type") == "request"
    ]

    batch_pairs = [
        float(row["pairs"])
        for row in step_records
        if row.get("pairs") is not None
    ]
    step_seconds = [
        float(row["seconds"])
        for row in step_records
        if row.get("seconds") is not None
    ]

    total_requests = len(request_rows)
    failed_requests = len(failed)
    failure_rate = (
        failed_requests / total_requests if total_requests else None
    )

    p95 = percentile(latencies, 95)

    # Stability is a reporting label only; it never stops a run.
    client_reported_oom = any(row.get("is_oom") is True for row in request_rows)
    stable = (
        total_requests > 0
        and failed_requests == 0
        and len(oom_records) == 0
        and not client_reported_oom
        and stop_reason is None
    )

    return {
        "workload_docs": workload_docs,
        "concurrency": concurrency,
        "request_submission_window_s": MEASUREMENT_DURATION_S,
        "experiment_duration_s": experiment_duration_s,
        "measurement_start": measurement_start_wall.isoformat(),
        "experiment_end_after_drain": experiment_end_wall.isoformat(),
        "total_requests": total_requests,
        "successful_requests": len(successful),
        "failed_requests": failed_requests,
        "failure_rate": failure_rate,
        "failure_rate_pct": failure_rate * 100 if failure_rate is not None else None,
        "successful_requests_including_drain": len(successful),
        "queries_per_sec": qps,
        "documents_per_sec": docs_per_sec,
        "mean_latency_s": mean_or_none(latencies),
        "min_latency_s": min(latencies) if latencies else None,
        "max_latency_s": max(latencies) if latencies else None,
        "p50_latency_s": percentile(latencies, 50),
        "p90_latency_s": percentile(latencies, 90),
        "p95_latency_s": p95,
        "p99_latency_s": percentile(latencies, 99),
        "avg_queue_wait_s": mean_or_none(queue_times),
        "p95_queue_wait_s": percentile(queue_times, 95),
        "avg_inference_gpu_s": mean_or_none(gpu_times),
        "avg_postprocess_s": mean_or_none(postprocess_times),
        "avg_gpu_utilization_pct": mean_or_none(gpu_util),
        "peak_gpu_utilization_pct": max(gpu_util) if gpu_util else None,
        "avg_vram_mb": mean_or_none(vram_used),
        "peak_vram_mb": max(vram_used) if vram_used else None,
        "vram_total_mb": max(vram_total) if vram_total else None,
        "vram_headroom_mb": (
            max(vram_total) - max(vram_used)
            if vram_total and vram_used else None
        ),
        "vram_headroom_pct": (
            100.0 * (max(vram_total) - max(vram_used)) / max(vram_total)
            if vram_total and vram_used and max(vram_total) > 0 else None
        ),
        "avg_cpu_pct": mean_or_none(cpu),
        "peak_cpu_pct": max(cpu) if cpu else None,
        "avg_ram_mb": mean_or_none(ram_used),
        "peak_ram_mb": max(ram_used) if ram_used else None,
        "avg_ram_pct": mean_or_none(ram_pct),
        "peak_ram_pct": max(ram_pct) if ram_pct else None,
        "ram_total_mb": max(ram_total) if ram_total else None,
        "avg_disk_read_mb_s": mean_or_none(disk_read),
        "avg_disk_write_mb_s": mean_or_none(disk_write),
        "avg_network_rx_mb_s": mean_or_none(network_rx),
        "avg_network_tx_mb_s": mean_or_none(network_tx),
        "avg_active_requests": mean_or_none(active_values),
        "peak_active_requests": max(active_values) if active_values else None,
        "avg_pending_requests": mean_or_none(pending_values),
        "peak_pending_requests": max(pending_values) if pending_values else None,
        "peak_pending_pairs": max(pending_pair_values) if pending_pair_values else None,
        "gpu_steps": len(step_records),
        "avg_pairs_per_gpu_step": mean_or_none(batch_pairs),
        "max_pairs_per_gpu_step": max(batch_pairs) if batch_pairs else None,
        "avg_gpu_step_s": mean_or_none(step_seconds),
        "max_gpu_step_s": max(step_seconds) if step_seconds else None,
        "server_request_metric_records": len(request_server_records),
        "oom_events": len(oom_records),
        "stable": stable,
        "stop_reason": stop_reason,
    }


# =============================================================================
# 9. CAPACITY TABLE
# =============================================================================


def build_capacity_assessment(
    summary_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Produce one final capacity row for each document workload.

    Optimal concurrency:
        Lowest stable concurrency whose QPS is >= 95% of maximum stable QPS.

    Maximum stable concurrency:
        Highest tested concurrency with zero failed requests and no OOM.
    """
    capacity_rows = []

    for workload_docs in DOCUMENT_WORKLOADS:
        rows = [
            row for row in summary_rows
            if row.get("workload_docs") == workload_docs
            and row.get("stable") is True
        ]

        all_workload_rows = [
            row for row in summary_rows
            if row.get("workload_docs") == workload_docs
        ]

        if not rows:
            capacity_rows.append(
                {
                    "workload_docs": workload_docs,
                    "single_query_latency_s": None,
                    "optimal_concurrency": None,
                    "maximum_stable_concurrency": None,
                    "optimal_qps": None,
                    "maximum_qps": None,
                    "maximum_documents_per_sec": None,
                    "note": "No stable tested configuration.",
                }
            )
            continue

        # Baseline is concurrency=1, if that configuration was stable.
        baseline_rows = [row for row in rows if row["concurrency"] == 1]
        baseline_latency = (
            baseline_rows[0]["mean_latency_s"] if baseline_rows else None
        )

        maximum_qps = max(row["queries_per_sec"] for row in rows)
        qps_target = maximum_qps * OPTIMAL_QPS_FRACTION

        eligible = [
            row for row in rows
            if row["queries_per_sec"] >= qps_target
        ]
        optimal_row = min(eligible, key=lambda row: row["concurrency"])

        maximum_stable_row = max(rows, key=lambda row: row["concurrency"])
        max_qps_row = max(rows, key=lambda row: row["queries_per_sec"])

        # Saturation point: first stable tested level where QPS gain over the
        # previous stable tested level is below 5%. This is a diagnostic label.
        sorted_rows = sorted(rows, key=lambda row: row["concurrency"])
        saturation_concurrency = None

        for previous, current in zip(sorted_rows, sorted_rows[1:]):
            if previous["queries_per_sec"] > 0:
                gain = (
                    current["queries_per_sec"] - previous["queries_per_sec"]
                ) / previous["queries_per_sec"]

                if gain < 0.05:
                    saturation_concurrency = current["concurrency"]
                    break

        # A cautious heuristic. The raw metrics remain the evidence.
        gpu_avg = optimal_row.get("avg_gpu_utilization_pct")
        cpu_peak = optimal_row.get("peak_cpu_pct")
        vram_headroom_pct = optimal_row.get("vram_headroom_pct")

        if vram_headroom_pct is not None and vram_headroom_pct < 10:
            bottleneck = "VRAM headroom is low; inspect memory pressure."
        elif gpu_avg is not None and gpu_avg >= 95:
            bottleneck = "GPU heavily utilized; likely GPU-side saturation."
        elif cpu_peak is not None and cpu_peak >= 90:
            bottleneck = "CPU utilization is high; inspect CPU-side overhead."
        else:
            bottleneck = "Not conclusively identified; inspect latency and resource graphs."

        capacity_rows.append(
            {
                "workload_docs": workload_docs,
                "single_query_latency_s": baseline_latency,
                "optimal_concurrency": optimal_row["concurrency"],
                "maximum_stable_concurrency": maximum_stable_row["concurrency"],
                "mean_latency_at_optimal_s": optimal_row["mean_latency_s"],
                "p50_latency_at_optimal_s": optimal_row["p50_latency_s"],
                "p95_latency_at_optimal_s": optimal_row["p95_latency_s"],
                "p99_latency_at_optimal_s": optimal_row["p99_latency_s"],
                "average_queue_wait_at_optimal_s": optimal_row["avg_queue_wait_s"],
                "average_inference_time_at_optimal_s": optimal_row["avg_inference_gpu_s"],
                "optimal_queries_per_sec": optimal_row["queries_per_sec"],
                "maximum_queries_per_sec": max_qps_row["queries_per_sec"],
                "maximum_documents_per_sec": max_qps_row["documents_per_sec"],
                "gpu_utilization_at_optimal_pct": optimal_row["avg_gpu_utilization_pct"],
                "peak_vram_mb": max(
                    (row["peak_vram_mb"] for row in rows if row["peak_vram_mb"] is not None),
                    default=None,
                ),
                "peak_cpu_pct": max(
                    (row["peak_cpu_pct"] for row in rows if row["peak_cpu_pct"] is not None),
                    default=None,
                ),
                "peak_ram_mb": max(
                    (row["peak_ram_mb"] for row in rows if row["peak_ram_mb"] is not None),
                    default=None,
                ),
                "failure_rate_at_optimal_pct": optimal_row["failure_rate_pct"],
                "saturation_concurrency": saturation_concurrency,
                "primary_bottleneck_heuristic": bottleneck,
                "operational_vram_headroom_mb": optimal_row["vram_headroom_mb"],
                "operational_vram_headroom_pct": optimal_row["vram_headroom_pct"],
                "maximum_qps_concurrency": max_qps_row["concurrency"],
                "note": (
                    "Optimal = lowest stable concurrency reaching at least "
                    f"{OPTIMAL_QPS_FRACTION:.0%} of maximum stable QPS. "
                    "Maximum stable = highest tested stable level."
                ),
            }
        )

    return capacity_rows


# =============================================================================
# 10. GRAPHS
# =============================================================================


def generate_graphs(summary_rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Generate the requested performance graphs using measured summary data."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping graphs.")
        return

    valid = [
        row for row in summary_rows
        if row.get("queries_per_sec") is not None
    ]

    if not valid:
        print("No benchmark summary data available for plotting.")
        return

    def plot_metric(
        y_fields: list[tuple[str, str]],
        ylabel: str,
        filename: str,
        title: str,
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))

        for workload_docs in DOCUMENT_WORKLOADS:
            subset = sorted(
                [row for row in valid if row["workload_docs"] == workload_docs],
                key=lambda row: row["concurrency"],
            )

            if not subset:
                continue

            x = [row["concurrency"] for row in subset]

            for field, label in y_fields:
                y = [row.get(field) for row in subset]
                if any(value is not None for value in y):
                    ax.plot(
                        x,
                        y,
                        marker="o",
                        label=f"{workload_docs} docs — {label}",
                    )

        ax.set_title(title)
        ax.set_xlabel("Concurrent requests")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)

    plot_metric(
        [
            ("mean_latency_s", "mean"),
            ("p50_latency_s", "P50"),
            ("p95_latency_s", "P95"),
            ("p99_latency_s", "P99"),
        ],
        "Latency (seconds)",
        "latency_vs_concurrency.png",
        "Latency vs concurrency",
    )

    plot_metric(
        [("queries_per_sec", "queries/sec")],
        "Successful queries/sec",
        "throughput_vs_concurrency.png",
        "Throughput vs concurrency",
    )

    plot_metric(
        [("peak_vram_mb", "peak VRAM")],
        "Peak VRAM (MiB)",
        "peak_vram_vs_concurrency.png",
        "Peak VRAM vs concurrency",
    )

    plot_metric(
        [
            ("avg_gpu_utilization_pct", "GPU utilization"),
            ("avg_cpu_pct", "CPU utilization"),
            ("avg_ram_pct", "RAM utilization"),
        ],
        "Utilization (%)",
        "resource_utilization_vs_concurrency.png",
        "Resource utilization vs concurrency",
    )

    plot_metric(
        [
            ("avg_queue_wait_s", "queue wait"),
            ("avg_inference_gpu_s", "GPU inference"),
            ("avg_postprocess_s", "response postprocess"),
        ],
        "Average time (seconds)",
        "latency_breakdown_vs_concurrency.png",
        "Server-side latency breakdown vs concurrency",
    )


# =============================================================================
# 11. MAIN EXPERIMENT LOOP
# =============================================================================


async def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("YUANBAO HOSTING CONCURRENT BENCHMARK")
    print("=" * 78)
    print(f"API: {BASE_URL}")
    print(f"Dataset directory: {DATASET_DIR.resolve()}")
    print(f"Output: {OUTPUT_DIR.resolve()}")
    print(f"Workloads: {DOCUMENT_WORKLOADS}")
    print(f"Concurrency levels: {CONCURRENCY_LEVELS}")
    print("Warm-up requests: disabled")
    print(f"Request-submission window: {MEASUREMENT_DURATION_S}s")
    print("Client request timeout: disabled (wait indefinitely)")
    print()

    dataset_files = download_dataset()
    pools = load_question_pools(dataset_files)

    request_rows: list[dict[str, Any]] = []
    system_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    server_metric_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    limits = httpx.Limits(
        max_connections=max(CONCURRENCY_LEVELS) + 10,
        max_keepalive_connections=max(CONCURRENCY_LEVELS) + 10,
    )

    async with httpx.AsyncClient(
        timeout=None,
        limits=limits,
        headers={"User-Agent": "Yuanbao-Concurrency-Benchmark/1.0"},
    ) as client:
        await wait_until_ready(client)

        for workload_docs in DOCUMENT_WORKLOADS:
            print("\n" + "#" * 78)
            print(f"STARTING DOCUMENT WORKLOAD: {workload_docs}")
            print("#" * 78)

            for concurrency in CONCURRENCY_LEVELS:
                try:
                    result = await run_configuration(
                        client=client,
                        pools=pools,
                        workload_docs=workload_docs,
                        concurrency=concurrency,
                        all_request_rows=request_rows,
                        all_system_rows=system_rows,
                        all_status_rows=status_rows,
                        all_server_metric_rows=server_metric_rows,
                    )
                    summary_rows.append(result)

                except Exception as exc:
                    print(
                        f"Configuration failed: workload={workload_docs}, "
                        f"concurrency={concurrency}: {type(exc).__name__}: {exc}"
                    )

                    summary_rows.append(
                        {
                            "workload_docs": workload_docs,
                            "concurrency": concurrency,
                            "stable": False,
                            "skipped": False,
                            "stop_reason": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    # Record the configuration error and continue to the next
                    # requested concurrency level. No latency/error threshold
                    # automatically skips later experiments.

                # Save progress after every configuration. If the process is
                # interrupted, already completed experiments remain on disk.
                write_csv(OUTPUT_DIR / "request_results.csv", request_rows)
                write_csv(OUTPUT_DIR / "system_metrics.csv", system_rows)
                write_csv(OUTPUT_DIR / "status_samples.csv", status_rows)
                write_csv(OUTPUT_DIR / "server_metrics.csv", server_metric_rows)
                write_csv(OUTPUT_DIR / "benchmark_summary.csv", summary_rows)

                await asyncio.sleep(COOLDOWN_BETWEEN_CONFIGS_S)

    # Build the final capacity assessment from measured stable configurations.
    capacity_rows = build_capacity_assessment(summary_rows)
    write_csv(OUTPUT_DIR / "capacity_assessment.csv", capacity_rows)

    # Graphs use measured rows only.
    generate_graphs(summary_rows, OUTPUT_DIR)

    # Save a machine-readable copy of the benchmark settings.
    settings = {
        "base_url": BASE_URL,
        "dataset_repo_id": DATASET_REPO_ID,
        "dataset_directory": str(DATASET_DIR.resolve()),
        "dataset_subjects": DATASET_SUBJECTS,
        "expected_queries_per_subject": EXPECTED_QUERIES_PER_SUBJECT,
        "expected_documents_per_query": EXPECTED_DOCUMENTS_PER_QUERY,
        "document_workloads": DOCUMENT_WORKLOADS,
        "concurrency_levels": CONCURRENCY_LEVELS,
        "warmup_requests": False,
        "request_submission_window_s": MEASUREMENT_DURATION_S,
        "client_timeout": None,
        "monitor_interval_s": MONITOR_INTERVAL_S,
        "status_poll_interval_s": STATUS_POLL_INTERVAL_S,
        "optimal_qps_fraction": OPTIMAL_QPS_FRACTION,
        "top_n": TOP_N,
        "return_documents": RETURN_DOCUMENTS,
        "created_at": utc_now_iso(),
    }

    (OUTPUT_DIR / "benchmark_settings.json").write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("BENCHMARK FINISHED")
    print("=" * 78)
    print(f"Results directory: {OUTPUT_DIR.resolve()}")
    print("Files:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"  - {path.name}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user. Progress CSVs are saved.")
        sys.exit(130)
