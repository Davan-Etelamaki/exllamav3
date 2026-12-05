"""Refill / no-refill stage scheduler — our own implementation of the
priority rule and the two execution modes of arXiv:2608.09444v2 §4.1, §4.3,
Alg. 1–2 (© the authors, CC BY 4.0; the governing passages are quoted below).

Priority rule quoted verbatim (§4.1): "We let prelude run directly after
prefill or coda, as there is no routing decision between these stages. Among
the remaining stages, coda has highest priority because it predicts next
tokens for refill and finishing requests. Prefill comes next, since admitting
prompts early allows for larger decode batches. Otherwise, we run the
recurrent core. ... We therefore introduce a minimum coda batch size K: coda
takes priority only after at least K exits have accumulated."

Lookahead gate quoted verbatim (§4.3): "The exit signal at step r determines
whether a token participates in step r+2 instead of r+1, giving the CPU a full
loop step to prepare the next batch."

All code below is ours. The scheduler is a pure decision function over the
four queues; a StageExecutor (interfaces.py) performs the device work,
mirroring how Generator.iterate() drives prefill rounds and one decode round
per call. Every tick appends to a stage trace (stage, queue depths) so a run
can be audited after the fact.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

from .queues import CdbQueues, LoopItem, PromptItem


class Stage(str, Enum):
    PREFILL = "prefill"
    PRELUDE = "prelude"
    CORE = "core"
    CODA = "coda"
    IDLE = "idle"


@dataclass
class SchedulerConfig:
    # Paper parameter names (§A.2), mapped onto engine analogues:
    max_seqs: int = 64                 # W — analogue: the generator's max batch size
    max_batched_tokens: int = 8192     # M — analogue: the prefill chunk cap
    min_free_slots: int = 8            # S — analogue: admission slack (paper: max(1, W//8))
    kv_headroom: float = 0.0           # rho_KV — analogue: the admission margin
    min_coda_batch: int = 1            # K — 1 = aggressive refill; W/4 for costly codas
    r_max: int = 3                     # recurrent-core pass ceiling for the served looped model
    r_min: int = 2                     # lookahead gate constrains min exit depth (§4.3/E.2)
    lookahead: bool = True             # r+2 gate; False = synchronous exits (device idle bubbles)


class CdbScheduler:
    """Chooses the next stage per tick and applies its result to the queues.

    can_prefill() mirrors the paper's CanPrefill(W, S, rho_KV) and the pair
    iterate_start_jobs()/admission.refusal_reason(): admit only when a slot
    reserve and the KV headroom both hold. The engine's tiered admission gate
    stays authoritative at the call site; this is the scheduler-side view used
    for planning the next tick."""

    def __init__(self, cfg: SchedulerConfig, queues: CdbQueues,
                 free_kv_frac: float = 1.0, active_state_rows: int = 0):
        self.cfg = cfg
        self.q = queues
        self.free_kv_frac = free_kv_frac   # 1.0 - used/capacity of the KV pool
        self.active_rows = active_state_rows
        self.last_stage: Optional[Stage] = None
        self.trace: List[tuple] = []

    # -- admission ----------------------------------------------------------
    def can_prefill(self) -> bool:
        """CanPrefill(W, S, rho_KV): slots free above S and KV above headroom."""
        free_slots = self.cfg.max_seqs - self.q.active_rows()
        return (free_slots > self.cfg.min_free_slots
                and self.free_kv_frac > self.cfg.kv_headroom)

    # -- planning (Algorithm 2 priority order) ------------------------------
    def choose_stage(self) -> Stage:
        cfg = self.cfg
        # Rule 1 (verbatim): prelude directly after prefill or coda.
        if self.q.q_dec and self.last_stage in (Stage.PREFILL, Stage.CODA, None):
            return Stage.PRELUDE
        # Rule 2: coda, but only once K exits have accumulated.
        if len(self.q.q_c) >= cfg.min_coda_batch:
            return Stage.CODA
        # Rule 3: prefill when admission allows.
        if self.q.q_pre and self.can_prefill():
            return Stage.PREFILL
        # Rule 4: otherwise the recurrent core.
        if self.q.q_r:
            return Stage.CORE
        # Nothing runnable this tick: prefill anyway if a prompt waits (the
        # engine still ingests below S when the queue would otherwise drain —
        # matches the paper's starvation allowance and the loud-refusal
        # convention: a waiting prompt is never silently parked).
        if self.q.q_pre:
            return Stage.PREFILL
        return Stage.IDLE

    # -- application ---------------------------------------------------------
    def apply_gate(self, batch: List[LoopItem], gate_exit: List[bool],
                   step: int) -> None:
        """Route rows after one core step.

        Without lookahead, gate_exit[i] removes the row before step+1. With
        the r+2 lookahead gate, the verdict computed at step r is applied at
        the boundary of step r+1 (the decision was taken one step early), so
        rows marked exit_planned leave the recurrent queue now."""
        continuing, exiting = [], []
        for item, will_exit in zip(batch, gate_exit):
            item.depth += 1
            forced = item.depth >= self.cfg.r_max
            if self.cfg.lookahead:
                if item.exit_planned or forced:
                    exiting.append(item)
                else:
                    if will_exit:
                        item.exit_planned = True   # applies at step r+2
                    continuing.append(item)
            else:
                (exiting if (will_exit or forced) else continuing).append(item)
        self.q.q_r.extend(continuing)
        self.q.q_c.extend(exiting)

    def tick(self, executor, gate_exit: Optional[List[bool]] = None) -> Stage:
        """One scheduler tick: choose a stage, run it on the executor, route
        results. `gate_exit` is the precomputed per-row exit verdict for the
        core batch (from the lookahead predictor); None on non-core stages."""
        stage = self.choose_stage()
        cfg = self.cfg
        if stage is Stage.CODA:
            e = self.q.take_coda_batch()
            nxt = executor.coda(e)                      # sampled next tokens
            pre = executor.prelude([i for i in nxt if not i.finished])
            self.q.q_r.extend(pre)
        elif stage is Stage.PREFILL:
            items = []
            budget = cfg.max_batched_tokens
            while self.q.q_pre and budget > 0:
                it = self.q.q_pre[0]
                take = min(it.prompt_tokens, budget)
                budget -= take
                it.prompt_tokens -= take
                items.append(it)
                if it.prompt_tokens == 0:
                    self.q.q_pre.popleft()
                    # FullDepthForward yields the first generated token -> decode queue
                    tok = executor.first_token_after_prefill(it)
                    if tok is not None and not tok.finished:
                        self.q.q_dec.append(tok)
            if not items:
                stage = Stage.IDLE
        elif stage is Stage.PRELUDE:
            b = self.q.take_prelude_batch(cfg.max_seqs)
            self.q.q_r.extend(executor.prelude(b))
        elif stage is Stage.CORE:
            b = self.q.take_recurrence_batch(cfg.max_seqs)
            exits = gate_exit if gate_exit is not None else [False] * len(b)
            self.apply_gate(b, exits, step=b[0].depth if b else 0)
        self.trace.append((stage.value, len(self.q.q_r), len(self.q.q_c), len(self.q.q_pre)))
        if stage is not Stage.IDLE:
            self.last_stage = stage
        return stage

    # -- no-refill mode (Algorithm 1) ----------------------------------------
    def run_no_refill(self, executor) -> None:
        """Fixed order: prefill until CanPrefill fails, prelude, then core
        until every row exits (shrink, no replacement), then one batched coda."""
        cfg = self.cfg
        while True:
            while self.q.q_pre and self.can_prefill():
                it = self.q.q_pre.popleft()
                tok = executor.first_token_after_prefill(it)
                if tok is not None and not tok.finished:
                    self.q.q_dec.append(tok)
            if not self.q.q_dec:
                break
            h = executor.prelude(self.q.take_prelude_batch(cfg.max_seqs))
            e: List[LoopItem] = []
            for _ in range(cfg.r_max):
                if not h:
                    break
                exits = [item.exit_planned or item.depth + 1 >= cfg.r_max for item in h]
                item: LoopItem
                for item, x in zip(h, exits):
                    item.depth += 1
                e.extend(i for i, x in zip(h, exits) if x)
                h = [i for i, x in zip(h, exits) if not x]
            nxt = executor.coda(e)
            for i in nxt:
                if not i.finished:
                    self.q.q_dec.append(i)