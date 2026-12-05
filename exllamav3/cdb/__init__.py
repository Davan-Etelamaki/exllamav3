"""Continuous depth batching (CDB) scheduler for looped models — core, default OFF.

Queue model, priority rule and latency model follow Schwethelm, Rückert &
Kaissis, "Depth-adaptive Inference of Looped Language Models via Continuous
Depth Batching", arXiv:2608.09444v2 (CC BY 4.0). The paper's formulas are
quoted verbatim where they appear (in roofline.py); all implementation code
here is written for this codebase.

The package is pure stdlib: no torch, no CUDA extension, no I/O. Nothing in
the engine imports it, so it is inert until a scheduler integration wires it
into the generation loop; the device-side executor is defined as a Protocol
(interfaces.py) for that future wiring. Importing this package directly is
safe and side-effect free.

A looped architecture runs a prelude, a shared recurrent core iterated per
token, and a coda. CDB schedules those three stages as separate batches with
four queues (§4.1), a refill priority rule (§4.1), and a lookahead exit gate
that defers each exit decision by one loop step so the host can assemble the
next batch while the device runs the current one (§4.3).
"""
from .queues import CdbQueues, LoopItem, PromptItem
from .scheduler import CdbScheduler, SchedulerConfig, Stage
from .roofline import (recurrent_step_latency, saturation_batch, decode_speedup_bound,
                       e2e_speedup, step_latency_at_context, refill_helps)
from .interfaces import StageExecutor, PrefillAdmission

__all__ = [
    "CdbQueues", "LoopItem", "PromptItem",
    "CdbScheduler", "SchedulerConfig", "Stage",
    "recurrent_step_latency", "saturation_batch", "decode_speedup_bound", "e2e_speedup",
    "step_latency_at_context", "refill_helps",
    "StageExecutor", "PrefillAdmission",
]