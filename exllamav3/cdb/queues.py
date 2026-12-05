"""Four-queue model for continuous depth batching.

Queue model quoted from arXiv:2608.09444v2, §4.1 (verbatim, © the authors,
CC BY 4.0):
  "We conceptually split each request's path from prompt to completed response
   into four queues: inactive requests waiting for prefill, decode tokens
   awaiting the prelude, recurrent items ready for their next loop step, and
   exited tokens awaiting the coda."

Implementation is ours. Pure stdlib; no torch, no device access.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
from typing import Deque, List


@dataclass
class PromptItem:
    """An inactive request waiting for prefill (queue Q_pre).

    The analogue of a Job whose prompt is not yet ingested."""
    job_id: int
    prompt_tokens: int          # tokens still to ingest
    max_new_tokens: int         # tokens to generate after prefill


@dataclass
class LoopItem:
    """One decode token in flight: at the prelude, in the loop, or at the coda.

    The analogue of one row (job sequence) in the decode batch. depth counts
    completed recurrent-core steps."""
    job_id: int
    depth: int = 0              # recurrent steps completed so far
    exit_planned: bool = False  # lookahead-gate verdict for step+2 (see scheduler)
    finished: bool = False      # max_new_tokens reached after coda


class CdbQueues:
    """The four queues of §4.1, plus the prelude staging list.

    Naming follows Algorithm 2 (refill): Q_pre prompt queue, Q_R recurrent
    queue, Q_C coda queue; Q_dec (decode tokens awaiting the prelude) is the
    paper's Algorithm-1 decode queue and our post-prefill staging list."""

    def __init__(self) -> None:
        self.q_pre: Deque[PromptItem] = deque()
        self.q_dec: List[LoopItem] = []      # awaiting prelude
        self.q_r: List[LoopItem] = []        # ready for next loop step
        self.q_c: List[LoopItem] = []        # exited, awaiting coda

    def admit_prompt(self, item: PromptItem) -> None:
        self.q_pre.append(item)

    def pending_total(self) -> int:
        return len(self.q_pre) + len(self.q_dec) + len(self.q_r) + len(self.q_c)

    def active_rows(self) -> int:
        """Rows holding live KV/state — the W-capacity analogue (the engine's
        max batch size)."""
        return len(self.q_dec) + len(self.q_r) + len(self.q_c)

    def take_recurrence_batch(self, cap: int) -> List[LoopItem]:
        """Pack up to `cap` rows for one recurrent-core step (mixing depths
        is legal: every step loads the same core weights — §A.4)."""
        batch, self.q_r = self.q_r[:cap], self.q_r[cap:]
        return batch

    def take_coda_batch(self) -> List[LoopItem]:
        batch, self.q_c = self.q_c, []
        return batch

    def take_prelude_batch(self, cap: int) -> List[LoopItem]:
        batch, self.q_dec = self.q_dec[:cap], self.q_dec[cap:]
        return batch