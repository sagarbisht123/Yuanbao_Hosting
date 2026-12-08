"""
config.py - every tunable number lives here, hardcoded.

Change a value, restart the server. Nothing else in the project has a magic
number; if you want to tune behaviour, this is the only file you edit.

Values marked (TUNE) are STARTING GUESSES. They must be checked against your
real GPU: run the server, read the "MODEL_READY" line in activity.log (it shows
GPU memory after the worst-case warm-up step) and adjust.
"""
import os

# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
MODEL_NAME = "Yuanbao-Search/Yuanbao-Reranker-0.6B"

# True  -> load full weights and quantise to 4-bit (bitsandbytes NF4) while loading.
# False -> load as-is in FP16 (use this if the repo already ships quantised weights
#          or if you want FP16 weights and have the VRAM).
# (TUNE) check the model card to see which one applies to you.
QUANTIZE_4BIT_ON_LOAD = True

# ----------------------------------------------------------------------------
# Batching: the C x b rule
#   One GPU "step" takes up to BATCH_SIZE (b) documents from EACH of up to
#   MAX_ACTIVE_REQUESTS (C) requests, so one step scores up to C*b documents
#   belonging to C different queries.
# ----------------------------------------------------------------------------
BATCH_SIZE = 8                 # b  (TUNE)
MAX_ACTIVE_REQUESTS = 3        # C  (TUNE)

# ----------------------------------------------------------------------------
# Token limits (these protect GPU memory)
# ----------------------------------------------------------------------------
MAX_QUERY_TOKENS = 100          # longer queries are truncated (and logged)
MAX_DOC_TOKENS = 1500           # longer documents are truncated (and logged)
PROMPT_OVERHEAD_TOKENS = 48    # estimate of instruction/template tokens the model adds
# Hard per-pair cap handed to the library as a last-resort safety net.
MAX_TOKENS_PER_PAIR = MAX_QUERY_TOKENS + MAX_DOC_TOKENS + PROMPT_OVERHEAD_TOKENS  # = 512

# Max "padded tokens" in one forward pass = (pairs in the pass) x (longest pair).
# A step that would exceed this is split into several smaller forward passes.
# (TUNE) with the defaults, a full step of C*b = 24 pairs x 512 tokens = 12288 fits exactly.
MAX_BATCH_TOKENS = 12288

# ----------------------------------------------------------------------------
# Input limits (reject, 413 / 422)
# ----------------------------------------------------------------------------
MAX_DOCS_PER_REQUEST = 500
MAX_QUERY_CHARS = 2_000
MAX_DOC_CHARS = 50_000         # above this we refuse before even tokenising

# ----------------------------------------------------------------------------
# Queue / overload (reject with 429 + Retry-After)
# ----------------------------------------------------------------------------
MAX_QUEUE_SIZE = 20            # requests allowed to WAIT for a GPU slot
MAX_PENDING_PAIRS = 2_000      # total documents allowed to wait (a 500-doc request is heavier than a 2-doc one)
RETRY_AFTER_S = 5

# ----------------------------------------------------------------------------
# Timeouts (seconds)
# ----------------------------------------------------------------------------
QUEUE_WAIT_TIMEOUT_S = 60      # max time waiting for a free slot        -> 503
REQUEST_TIMEOUT_S = 180        # max total time since the request arrived -> 504   (TUNE from measured step time)
STEP_WATCHDOG_S = 60           # a single GPU step slower than this marks the server not-ready
STARTUP_TIMEOUT_S = 1_800      # model load / warm-up limit; first run downloads the weights
SHUTDOWN_DRAIN_S = 10          # on shutdown, wait this long for active requests

# ----------------------------------------------------------------------------
# OOM handling
#   Policy: split the step in half and retry. No persistent back-off.
#   If a single document still OOMs, only its request fails (413).
#   Escalation: this many OOM events inside the window marks the server not-ready.
# ----------------------------------------------------------------------------
OOM_ESCALATION_THRESHOLD = 5
OOM_ESCALATION_WINDOW_S = 300

# ----------------------------------------------------------------------------
# Logging / metrics / outputs
# ----------------------------------------------------------------------------
RUNS_DIR = os.environ.get("RERANKER_RUNS_DIR", "runs")   # env override exists only so tests can use a temp dir
SNAPSHOT_INTERVAL_S = 5                  # metrics snapshot period
IDLE_SNAPSHOT_EVERY_S = 60               # while completely idle, write a snapshot this often instead
ACTIVITY_LOG_MAX_BYTES = 10_000_000      # rotate activity.log at 10 MB ...
ACTIVITY_LOG_BACKUPS = 5                 # ... keeping 5 old files
SERVER_LOG_MAX_BYTES = 50_000_000
SERVER_LOG_BACKUPS = 5
MAX_TRUNCATION_LINES_IN_ACTIVITY = 10    # per request; the complete list always goes to server.log

# ----------------------------------------------------------------------------
# HTTP server
# ----------------------------------------------------------------------------
HOST = "0.0.0.0"
PORT = int(os.environ.get("RERANKER_PORT", "8000"))

# ----------------------------------------------------------------------------
# Test switch (used only by smoke_test.py).
# RERANKER_FAKE=1 swaps the 8B model for a tiny CPU stand-in that can simulate
# slow steps, OOM and fatal CUDA errors, and shrinks the limits below so the
# failure paths can be tested in seconds. Production values above are untouched.
# ----------------------------------------------------------------------------
USE_FAKE_MODEL = os.environ.get("RERANKER_FAKE") == "1"
if USE_FAKE_MODEL:
    MAX_QUEUE_SIZE = 3
    MAX_PENDING_PAIRS = 300
    QUEUE_WAIT_TIMEOUT_S = 2
    REQUEST_TIMEOUT_S = 5
    STEP_WATCHDOG_S = 1.5
    OOM_ESCALATION_THRESHOLD = 3
    OOM_ESCALATION_WINDOW_S = 4
    SNAPSHOT_INTERVAL_S = 1
    STARTUP_TIMEOUT_S = 60
