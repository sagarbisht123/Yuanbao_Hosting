"""
fake_runner.py - a CPU stand-in for model_runner.RerankModel, used ONLY for testing.

Same four methods as the real runner, but:
  * "tokens" are whitespace-separated words
  * score = fraction of query words that appear in the document (0..1), halved for
    prompt_name="code_search" so tests can see that prompts are not mixed up
  * special words inside a document trigger the failure paths we need to test:

      TRIGGER_SLOW         the step takes 1.0 s
      TRIGGER_VERYSLOW     the step takes 3.0 s (trips the 1.5 s step watchdog)
      TRIGGER_OOM          the step OOMs unless it contains a single pair (tests split-and-retry)
      TRIGGER_OOM_SINGLE   OOMs even when that document is scored alone (tests the 413 path)
      TRIGGER_FATAL        raises an unrecoverable CUDA error (tests exit-on-fatal)

It runs through the SAME score_with_oom_recovery code as the real runner, so the
recovery logic is genuinely exercised.
"""
import time
from typing import List, Optional, Tuple

from common import Prepared, prepare_texts, score_with_oom_recovery


class FakeRunner:
    def __init__(self):
        self.prompt_names = ["default", "code_search"]
        self.loaded = False

    def load(self) -> None:
        time.sleep(0.5)                       # pretend loading takes a moment
        self.loaded = True

    def prepare(self, query: str, documents: List[str]) -> Prepared:
        return prepare_texts(query, documents,
                             tokenize=lambda texts: [t.split() for t in texts],
                             detokenize=lambda toks: " ".join(toks))

    def score(self, pairs: List[Tuple[str, str]], prompt_name: Optional[str]):
        events: list = []
        scores = score_with_oom_recovery(
            lambda p: self._raw(p, prompt_name), pairs, events, memory_fn=self.gpu_memory_mb)
        return scores, events

    def _raw(self, pairs, prompt_name):
        docs = [d for _, d in pairs]
        if any("TRIGGER_FATAL" in d for d in docs):
            raise RuntimeError("CUDA error: an illegal memory access was encountered (simulated)")
        if any("TRIGGER_OOM_SINGLE" in d for d in docs):
            raise RuntimeError("CUDA out of memory. (simulated)")
        if len(pairs) > 1 and any("TRIGGER_OOM" in d for d in docs):
            raise RuntimeError("CUDA out of memory. (simulated)")
        time.sleep(0.01 + 0.0001 * len(pairs))
        if any("TRIGGER_VERYSLOW" in d for d in docs):
            time.sleep(3.0)
        elif any("TRIGGER_SLOW" in d for d in docs):
            time.sleep(1.0)
        factor = 0.5 if prompt_name == "code_search" else 1.0
        out = []
        for query, doc in pairs:
            q, d = set(query.lower().split()), set(doc.lower().split())
            out.append(factor * len(q & d) / max(1, len(q)))
        return out

    def warmup(self) -> dict:
        self._raw([("warm up", "warm up")], None)
        return {"pairs": 1, "seconds_per_worst_step": 0.0, "peak_gpu_mb": None}

    def gpu_memory_mb(self) -> Optional[float]:
        return None
