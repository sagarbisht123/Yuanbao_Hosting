"""
run_logging.py - creates the per-run output folder and the two log files.

Folder layout, created fresh every time the server starts:

    runs/<timestamp>/
        results/            one JSON file per answered request (the re-ranked output)
        metrics/metrics.jsonl   numbers only, one JSON object per line
        logs/activity.log   short human-readable lifecycle + queue events (tail -f this)
        logs/server.log     everything: activity lines + library logs + errors + tracebacks

Everyone else just calls activity(...) for the live log, or logging.getLogger(name)
for the technical log.
"""
import logging
import logging.handlers
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import config


@dataclass
class RunContext:
    run_dir: str
    results_dir: str
    metrics_dir: str
    logs_dir: str
    metrics_file: str
    activity_log: str
    server_log: str


_run: Optional[RunContext] = None
_activity_logger = logging.getLogger("activity")


class _SkipActivity(logging.Filter):
    """Keep activity lines off the console copy of the root logger (activity prints them itself)."""

    def filter(self, record):
        return record.name != "activity"


def init_run() -> RunContext:
    """Create the folder and attach the log handlers. Safe to call twice (second call is a no-op)."""
    global _run
    if _run is not None:
        return _run

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.abspath(os.path.join(config.RUNS_DIR, stamp))
    ctx = RunContext(
        run_dir=run_dir,
        results_dir=os.path.join(run_dir, "results"),
        metrics_dir=os.path.join(run_dir, "metrics"),
        logs_dir=os.path.join(run_dir, "logs"),
        metrics_file=os.path.join(run_dir, "metrics", "metrics.jsonl"),
        activity_log=os.path.join(run_dir, "logs", "activity.log"),
        server_log=os.path.join(run_dir, "logs", "server.log"),
    )
    for d in (ctx.results_dir, ctx.metrics_dir, ctx.logs_dir):
        os.makedirs(d, exist_ok=True)

    # ---- server.log: the root logger, so every library and our own modules end up here ----
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    server_handler = logging.handlers.RotatingFileHandler(
        ctx.server_log, maxBytes=config.SERVER_LOG_MAX_BYTES,
        backupCount=config.SERVER_LOG_BACKUPS, encoding="utf-8")
    server_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))
    root.addHandler(server_handler)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.WARNING)
    console.addFilter(_SkipActivity())
    console.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root.addHandler(console)

    # ---- activity.log: the live, readable one (also printed to the console) ----
    activity_fmt = logging.Formatter("%(asctime)s.%(msecs)03d  %(message)s", datefmt="%H:%M:%S")
    activity_handler = logging.handlers.RotatingFileHandler(
        ctx.activity_log, maxBytes=config.ACTIVITY_LOG_MAX_BYTES,
        backupCount=config.ACTIVITY_LOG_BACKUPS, encoding="utf-8")
    activity_handler.setFormatter(activity_fmt)
    activity_console = logging.StreamHandler(sys.stdout)
    activity_console.setFormatter(activity_fmt)
    _activity_logger.setLevel(logging.INFO)
    _activity_logger.addHandler(activity_handler)
    _activity_logger.addHandler(activity_console)
    _activity_logger.propagate = True        # so server.log also contains every activity line

    # Anything that escapes everywhere else still lands in server.log.
    def _log_uncaught(exc_type, exc, tb):
        logging.getLogger("uncaught").critical("uncaught exception", exc_info=(exc_type, exc, tb))
        sys.__excepthook__(exc_type, exc, tb)
    sys.excepthook = _log_uncaught

    _run = ctx
    return ctx


def activity(kind: str, text: str = "", req: Optional[str] = None,
             queue: Optional[Tuple[int, int]] = None, level: int = logging.INFO) -> None:
    """
    Write one line to activity.log, e.g.

        07:56:04.120  DONE         r-a1f3ef  docs=240 latency=5.1s  | queue: active=1 pending=2

    kind  - short event name (RECEIVED, ACTIVATED, STEP, DONE, OOM, ...)
    req   - request id, or None for server-wide events
    queue - (active, pending) to append the queue state
    """
    line = f"{kind:<13} {req or '-':<9} {text}"
    if queue is not None:
        line = f"{line}  | queue: active={queue[0]} pending={queue[1]}"
    _activity_logger.log(level, line.rstrip())


def exit_process(code: int) -> None:
    """Flush every log file, then terminate immediately (used after fatal errors)."""
    logging.shutdown()
    os._exit(code)
