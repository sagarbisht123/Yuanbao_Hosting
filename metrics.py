"""
metrics.py - the metrics log file.

Everything is written to ONE file, metrics/metrics.jsonl, one JSON object per line.
Each line has a "type":

  request   one per finished/failed/rejected request: latency breakdown, doc count, status
  step      one per GPU step: how many requests/pairs, padded tokens, seconds
  oom       one per OOM event
  snapshot  every few seconds: active/pending, queries/sec, docs/sec, GPU memory, counters

Load it later with pandas:   pd.read_json("metrics.jsonl", lines=True)
"""
import asyncio
import collections
import datetime
import json
import logging
import time
from typing import Callable, Dict

import config

log = logging.getLogger("metrics")


class Metrics:
    def __init__(self, path: str):
        self.path = path
        self.counters: collections.Counter = collections.Counter()
        self._fh = open(path, "a", buffering=1, encoding="utf-8")   # line-buffered: each line hits disk

    def inc(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    def write(self, rtype: str, **fields) -> None:
        """Append one record. Never raises: a metrics problem must not break a request."""
        record = {"type": rtype, "ts": datetime.datetime.now().isoformat(timespec="milliseconds")}
        record.update(fields)
        try:
            self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:                                  # noqa: BLE001
            log.exception("could not write metrics record")
            self.inc("metrics_write_errors")

    async def snapshot_loop(self, get_state: Callable[[], Dict]) -> None:
        """
        Every SNAPSHOT_INTERVAL_S seconds write a snapshot with rates computed over
        that interval. While completely idle it writes only every IDLE_SNAPSHOT_EVERY_S.

        get_state() must return a dict with at least: active, pending, pending_pairs, gpu_mem_mb.
        """
        last_time = time.monotonic()
        last_counters = dict(self.counters)
        last_written = 0.0
        while True:
            await asyncio.sleep(config.SNAPSHOT_INTERVAL_S)
            now = time.monotonic()
            dt = max(now - last_time, 1e-9)
            state = get_state()
            idle = state["active"] == 0 and state["pending"] == 0
            unchanged = dict(self.counters) == last_counters
            if idle and unchanged and (now - last_written) < config.IDLE_SNAPSHOT_EVERY_S:
                continue
            ok_delta = self.counters["requests_ok"] - last_counters.get("requests_ok", 0)
            docs_delta = self.counters["docs_scored"] - last_counters.get("docs_scored", 0)
            self.write("snapshot", interval_s=round(dt, 3),
                       queries_per_sec=round(ok_delta / dt, 3),
                       docs_per_sec=round(docs_delta / dt, 3),
                       counters=dict(self.counters), **state)
            last_time, last_counters, last_written = now, dict(self.counters), now

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:                                  # noqa: BLE001
            pass
