"""
state.py - one small object that answers "can this server take traffic right now?"

The /ready endpoint, the admission check and the scheduler all read it, so the
answer is the same everywhere.
"""
import time
from typing import Optional


class ServerState:
    def __init__(self):
        self.loaded = False                 # weights are in GPU memory
        self.warmed_up = False              # worst-case step has run once
        self.shutting_down = False
        self.fatal: Optional[str] = None    # set after an unrecoverable CUDA error / failed startup
        self.step_stuck = False             # a GPU step is exceeding the watchdog limit
        self.oom_escalated_until = 0.0      # monotonic time until which too many OOMs mark us not-ready
        self.started_at = time.time()

    def not_ready_reason(self) -> Optional[str]:
        """None means ready. Otherwise a short code saying why not."""
        if self.fatal:
            return "fatal_error"
        if self.shutting_down:
            return "shutting_down"
        if not self.loaded:
            return "model_loading"
        if not self.warmed_up:
            return "warming_up"
        if self.step_stuck:
            return "gpu_step_stuck"
        if time.monotonic() < self.oom_escalated_until:
            return "oom_escalation"
        return None

    @property
    def ready(self) -> bool:
        return self.not_ready_reason() is None
