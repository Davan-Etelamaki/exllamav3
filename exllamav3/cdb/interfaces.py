"""Protocols for the device-side executor and the prefill admission gate.

Written against the generation-loop interfaces of this codebase:
Generator.iterate() (one scheduler pass), Generator.iterate_gen() (decode
batch assembly), Generator.iterate_start_jobs() with generator/admission.py
(the VRAM tier gate, a CanPrefill analogue), Job.prefill() (chunked prompt
ingestion), Model.forward() (full-depth uniform forward today) and the
relayered loop core for looped architectures (pre-loop layers = prelude,
looped range = recurrent core, post-loop + LM head = coda).

The Protocols are decision-shape only: importable without torch, no device
calls. A concrete executor wraps stage-range forwards over the layer map and
reuses the decode batch's per-row block-table staging so rows at different
loop depths can share one batched step.
"""
from __future__ import annotations
from typing import List, Optional, Protocol, runtime_checkable

from .queues import LoopItem, PromptItem


@runtime_checkable
class PrefillAdmission(Protocol):
    """Mirrors generator/admission.py: decision-only, importable without torch."""

    def admits(self, free_bytes: int, prompt_tokens: int, margin_granules: int) -> bool:
        ...


@runtime_checkable
class StageExecutor(Protocol):
    """Device work for one stage. In a real integration each method wraps a
    Model.forward restricted to a stage range of the looped model's layer
    relayering (pre-loop layers = prelude; loop range = one core pass;
    post-loop + LM head = coda), reusing the per-pass state addressing the
    loop core already uses."""

    def first_token_after_prefill(self, item: PromptItem) -> Optional[LoopItem]:
        """FullDepthForward(B_pre) in Algorithm 2: ingest the remaining prompt
        chunk(s) and sample the first token (prefill + first received sample)."""
        ...

    def prelude(self, items: List[LoopItem]) -> List[LoopItem]:
        """Embedding + pre-loop layers; returns rows ready for Q_R."""
        ...

    def core(self, items: List[LoopItem]) -> List[LoopItem]:
        """One recurrent-core pass over mixed-depth rows (same weights every
        pass); returns rows with the gate signal computed (exit verdict)."""
        ...

    def coda(self, items: List[LoopItem]) -> List[LoopItem]:
        """Post-loop layers + LM head + sampling; returns the next-token rows
        (finished flagged when max_new_tokens or EOS is reached)."""
        ...