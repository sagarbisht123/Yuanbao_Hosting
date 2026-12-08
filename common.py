"""
common.py - small shared pieces used by the real model runner, the fake runner
and the scheduler. Nothing here touches the GPU, HTTP or files.

Contents
  Truncation / Prepared     data containers
  JobError / AdmissionError errors that map to an HTTP status
  FatalCudaError            "the GPU is broken, the process must exit"
  is_oom / is_fatal_cuda    decide what kind of exception we caught
  prepare_texts             token-count + truncate query/documents (and report it)
  score_with_oom_recovery   the split-in-half-and-retry OOM policy
"""
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional

import config


# ----------------------------------------------------------------------------
# Data containers
# ----------------------------------------------------------------------------
@dataclass
class Truncation:
    """One thing we had to cut. where is 'query' or 'doc'."""
    where: str
    index: Optional[int]       # document index, None for the query
    original_tokens: int
    limit: int
    over_by: int

    def to_dict(self):
        return asdict(self)


@dataclass
class Prepared:
    """A request after tokenising: texts (already truncated) plus token counts."""
    query: str
    documents: List[str]
    query_tokens: int
    doc_tokens: List[int]      # token count AFTER truncation, one per document
    truncations: List[Truncation]


# ----------------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------------
class JobError(Exception):
    """A request failed. status is the HTTP status, reason a short machine-readable code."""

    def __init__(self, status: int, reason: str, detail: str = "", retry_after: Optional[int] = None):
        super().__init__(f"{reason}: {detail}")
        self.status = status
        self.reason = reason
        self.detail = detail
        self.retry_after = retry_after


class AdmissionError(JobError):
    """A request was refused before any work started (overload, not ready, ...)."""


class FatalCudaError(Exception):
    """An unrecoverable CUDA error. The only safe response is to exit the process."""


def fmt_mb(value: Optional[float]) -> str:
    """GPU memory for log lines: '6123.4MB', or 'n/a' when there is no GPU (fake mode)."""
    return "n/a" if value is None else f"{value}MB"


# ----------------------------------------------------------------------------
# Exception classification (string based on purpose: works without importing torch)
# ----------------------------------------------------------------------------
def is_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or type(exc).__name__ == "OutOfMemoryError"


_FATAL_MARKERS = (
    "cuda error",
    "device-side assert",
    "illegal memory access",
    "unspecified launch failure",
    "cublas_status",
    "cudnn_status",
)


def is_fatal_cuda(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _FATAL_MARKERS)


# ----------------------------------------------------------------------------
# Truncation
# ----------------------------------------------------------------------------
def prepare_texts(query: str, documents: List[str],
                  tokenize: Callable[[List[str]], List[list]],
                  detokenize: Callable[[list], str]) -> Prepared:
    """
    Count tokens and cut anything over the limits, recording exactly how far
    over each item was so the logs can say "1203 tokens > limit 400, over by 803".

    tokenize(list_of_texts)  -> list of token-id lists
    detokenize(token_ids)    -> text
    The real runner passes the HF tokenizer; the fake runner passes str.split.
    """
    truncations: List[Truncation] = []

    q_ids = tokenize([query])[0]
    q_len = len(q_ids)
    if q_len > config.MAX_QUERY_TOKENS:
        truncations.append(Truncation("query", None, q_len, config.MAX_QUERY_TOKENS,
                                      q_len - config.MAX_QUERY_TOKENS))
        query = detokenize(q_ids[:config.MAX_QUERY_TOKENS])
        q_len = config.MAX_QUERY_TOKENS

    out_docs, doc_lens = [], []
    for i, (doc, ids) in enumerate(zip(documents, tokenize(documents))):
        n = len(ids)
        if n > config.MAX_DOC_TOKENS:
            truncations.append(Truncation("doc", i, n, config.MAX_DOC_TOKENS, n - config.MAX_DOC_TOKENS))
            doc = detokenize(ids[:config.MAX_DOC_TOKENS])
            n = config.MAX_DOC_TOKENS
        out_docs.append(doc)
        doc_lens.append(n)

    return Prepared(query, out_docs, q_len, doc_lens, truncations)


# ----------------------------------------------------------------------------
# OOM policy
# ----------------------------------------------------------------------------
def score_with_oom_recovery(raw_fn: Callable[[list], list], pairs: list, events: list,
                            memory_fn: Callable[[], Optional[float]] = lambda: None,
                            cleanup_fn: Callable[[], None] = lambda: None) -> list:
    """
    Score pairs with raw_fn. If the GPU runs out of memory, split the pairs in
    half and retry each half (recursively).

    Returns one entry per pair, in order: a float score, or None for a pair that
    ran out of memory even when scored alone (the caller fails only that request).

    Every OOM is appended to `events` so the caller can log and count it.
    A non-OOM CUDA error raises FatalCudaError; any other exception propagates.
    """
    oom = False
    try:
        return list(raw_fn(pairs))
    except Exception as exc:               # noqa: BLE001 - we classify below
        if is_oom(exc):
            oom = True
        elif is_fatal_cuda(exc):
            raise FatalCudaError(str(exc)) from exc
        else:
            raise
    # IMPORTANT: the recovery runs OUTSIDE the except block. Inside it, Python keeps the
    # exception (and its traceback, which references GPU tensors) alive, so the memory
    # we are trying to free would stay allocated.
    assert oom
    events.append({"pairs": len(pairs), "single": len(pairs) == 1, "gpu_mem_mb": memory_fn()})
    cleanup_fn()
    if len(pairs) == 1:
        return [None]
    mid = len(pairs) // 2
    return (score_with_oom_recovery(raw_fn, pairs[:mid], events, memory_fn, cleanup_fn)
            + score_with_oom_recovery(raw_fn, pairs[mid:], events, memory_fn, cleanup_fn))
