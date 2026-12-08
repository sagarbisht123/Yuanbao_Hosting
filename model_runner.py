"""
model_runner.py - the GPU layer. The ONLY file that imports torch / sentence-transformers.

It exposes four things to the rest of the server:

    load()                      load the model (4-bit) onto the GPU
    prepare(query, documents)   count tokens, truncate over-long text, report what was cut
    score(pairs, prompt_name)   [(query, doc), ...] -> (scores, oom_events)
    warmup()                    run the worst-case step once so problems show up at startup

It knows nothing about HTTP, queues or requests.

All GPU calls (load, score, warmup) must run on the single "gpu" thread owned by app.py.
prepare() runs on a different thread, which is why it has its own tokenizer copy:
HF fast tokenizers raise "Already borrowed" if two threads share one instance.
"""
import gc
import logging
import time
from typing import List, Optional, Tuple

import config
from common import Prepared, is_oom, prepare_texts, score_with_oom_recovery

log = logging.getLogger("model_runner")


class RerankModel:
    def __init__(self):
        self.model = None                 # sentence_transformers.CrossEncoder
        self.prep_tokenizer = None        # separate tokenizer used only by prepare()
        self.prompt_names: List[str] = []
        self._torch = None

    # ------------------------------------------------------------------
    def load(self) -> None:
        """
        Load the CrossEncoder in FP16 compute, optionally quantising to 4-bit on the fly.

        Raises RuntimeError if there is no GPU (this server is GPU-only by spec).
        """
        import torch
        from sentence_transformers import CrossEncoder
        from transformers import AutoTokenizer, BitsAndBytesConfig

        self._torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU found: this server requires a GPU runtime")

        # model_kwargs is passed straight to transformers' from_pretrained().
        model_kwargs = {"dtype": torch.float16}          # FP16 compute (works on T4, which has no BF16)
        if config.QUANTIZE_4BIT_ON_LOAD:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model_kwargs["device_map"] = {"": 0}         # put everything on GPU 0

        log.info("loading %s (4bit=%s)", config.MODEL_NAME, config.QUANTIZE_4BIT_ON_LOAD)
        self.model = CrossEncoder(
            config.MODEL_NAME,
            max_length=config.MAX_TOKENS_PER_PAIR,       # library-level safety net behind our own truncation
            model_kwargs=model_kwargs,
            device=None if config.QUANTIZE_4BIT_ON_LOAD else "cuda",
        )
        self.model.eval()                                # inference mode: no dropout
        self.prep_tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
        self.prompt_names = [name for name in self.model.prompts.keys() if name]
        log.info("model loaded; available prompt names: %s", self.prompt_names)

    # ------------------------------------------------------------------
    def prepare(self, query: str, documents: List[str]) -> Prepared:
        """Tokenise (without special tokens) just to COUNT, and cut anything over the limits."""
        tok = self.prep_tokenizer

        def tokenize(texts):
            # verbose=False: we only COUNT tokens here, so silence the "sequence longer than max" warning
            return tok(texts, add_special_tokens=False, verbose=False)["input_ids"]

        def detokenize(ids):
            return tok.decode(ids, skip_special_tokens=True)

        return prepare_texts(query, documents, tokenize, detokenize)

    # ------------------------------------------------------------------
    def score(self, pairs: List[Tuple[str, str]], prompt_name: Optional[str]):
        """
        Score (query, document) pairs.

        Returns (scores, oom_events):
          scores      list aligned with `pairs`; None marks a pair that ran out of memory even alone
          oom_events  list of dicts, one per OOM that happened (and was recovered from)
        Raises FatalCudaError on an unrecoverable CUDA error.
        """
        events: list = []
        scores = score_with_oom_recovery(
            lambda p: self._raw(p, prompt_name), pairs, events,
            memory_fn=self.gpu_memory_mb, cleanup_fn=self._cleanup)
        return scores, events

    def _raw(self, pairs, prompt_name):
        # batch_size=len(pairs) -> exactly ONE forward pass for this call.
        # predict() internally sorts by length to cut padding, then restores input order.
        arr = self.model.predict(
            pairs,
            prompt_name=prompt_name,
            batch_size=len(pairs),
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(x) for x in arr]

    # ------------------------------------------------------------------
    def warmup(self) -> dict:
        """
        Run the biggest step the scheduler can ever create: as many max-length pairs
        as fit in MAX_BATCH_TOKENS (capped at C*b). An OOM here stops startup with a
        clear message instead of surprising the first real user.
        """
        torch = self._torch
        n = max(1, min(config.MAX_ACTIVE_REQUESTS * config.BATCH_SIZE,
                       config.MAX_BATCH_TOKENS // config.MAX_TOKENS_PER_PAIR))
        query = " ".join(["warmup"] * 8)
        doc = " ".join(["warmup"] * config.MAX_DOC_TOKENS)     # over-long on purpose: library truncates to the cap
        pairs = [(query, doc)] * n

        torch.cuda.reset_peak_memory_stats()
        try:
            self._raw(pairs, None)                             # first call: kernel setup, allocator growth
            t0 = time.monotonic()
            self._raw(pairs, None)                             # second call: representative timing
            seconds = time.monotonic() - t0
        except Exception as exc:                               # noqa: BLE001
            if is_oom(exc):
                raise RuntimeError(
                    f"Warm-up ran out of GPU memory with a worst-case step of {n} pairs x "
                    f"{config.MAX_TOKENS_PER_PAIR} tokens. Lower BATCH_SIZE, MAX_ACTIVE_REQUESTS "
                    f"or MAX_BATCH_TOKENS in config.py.") from exc
            raise
        return {
            "pairs": n,
            "seconds_per_worst_step": round(seconds, 3),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        }

    # ------------------------------------------------------------------
    def gpu_memory_mb(self) -> Optional[float]:
        if self._torch is None or not self._torch.cuda.is_available():
            return None
        return round(self._torch.cuda.memory_allocated() / 2**20, 1)

    def _cleanup(self) -> None:
        gc.collect()
        if self._torch is not None:
            self._torch.cuda.empty_cache()
