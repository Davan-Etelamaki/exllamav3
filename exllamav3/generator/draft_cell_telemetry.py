"""Per-cell draft-acceptance telemetry (aggregated counters).

Same per-round outcome as record_draft_stats — accepted tokens against a
drafted window — aggregated into cells keyed (rows-bucket, ctx-bucket, draft
width, optional lane) and emitted as [GS-DCELL-TEL] lines when the window
drains, one line per filled cell. Judge by accepted tokens (acc) per round,
not by proposal length.

Opt-in: EXL3_DRAFT_CELL_TEL=1, read ONCE at import. When off, new_rec()
returns None and every call site costs one `is not None` check — no
allocation, no import heavier than logging/os/time.

Buckets: the ctx bucket is a 4096-token step (16 pages x PAGE_SIZE), the same
padding the forward-graph block-table key is bucketed on, so a context
crossing into the next ctx bucket is exactly one priced re-capture. The rows
bucket is the next power-of-two rung at or above the round's block rows,
clamped at the ladder top: pricing bands care about the concurrency level,
not the exact batch height. Width is recorded as given: width menus are
width-exact and a width change is itself a new graph key.

Clamps at the boundary: width < 0 (no draft this round) is skipped; accepted
lands in [0, width]. New keys initialize to explicit zeros, so a recorder
that arrived with stale entries cannot fold old counts into a fresh cell.

Cadence: drain every FLUSH_ROUNDS recorded rounds, floored at MIN_SECONDS
wall clock, so the line rate does not tie to engine speed. Between drains
the key set stays bounded by (row rungs x ctx buckets x widths).

Threading: the recorder is generator-owned and touched only by the generator
thread resolving verify rounds; no locks by design.
"""

import logging
import os
import time

logger = logging.getLogger(__name__)

CTX_BUCKET_TOKENS = 4096  # 16 pages x PAGE_SIZE (256): the fwd_graph block-table step
ROW_LADDER = (1, 2, 4, 8, 16, 32, 64)
FLUSH_ROUNDS = 512
MIN_SECONDS = 60.0
ON = os.environ.get("EXL3_DRAFT_CELL_TEL", "0") == "1"


def ctx_bucket(tokens):
    """Bucket index for a context length: a ceil-div step over
    CTX_BUCKET_TOKENS, so an exact multiple stays in the lower bucket (page
    padding is ceil-div too). tokens <= 0 is bucket 0 (prefill not done)."""
    if tokens <= 0:
        return 0
    return (tokens + CTX_BUCKET_TOKENS - 1) // CTX_BUCKET_TOKENS


def rows_bucket(rows):
    """Next ROW_LADDER rung at or above `rows`; anything above the ladder
    clamps to the top rung, anything below 1 lands on 1."""
    for rung in ROW_LADDER:
        if rows <= rung:
            return rung
    return ROW_LADDER[-1]


class Rec:
    __slots__ = ("cells", "recorded", "last_drain")

    def __init__(self):
        self.cells = {}
        self.recorded = 0
        self.last_drain = time.monotonic()

    def reset(self):
        """Empty every cell and restart the cadence clock."""
        self.cells.clear()
        self.recorded = 0
        self.last_drain = time.monotonic()

    def record(self, ctx_tokens, rows, width, accepted, lane = None):
        """Hot path: one bucket arithmetic and three int bumps per resolved
        verify round. lane is the batch row the round resolved on; a recorded
        lane extends the cell key and adds a lane field to the line, so
        per-lane comparison of same-path cells is possible."""
        if width < 0:
            return
        if accepted < 0:
            accepted = 0
        elif accepted > width:
            accepted = width
        key = (rows_bucket(rows), ctx_bucket(ctx_tokens), width)
        if lane is not None:
            key += (lane,)
        cell = self.cells.get(key)
        if cell is None:
            cell = self.cells[key] = [0, 0, 0]
        cell[0] += 1
        cell[1] += width
        cell[2] += accepted
        self.recorded += 1
        if self.recorded % FLUSH_ROUNDS == 0 and \
                time.monotonic() - self.last_drain >= MIN_SECONDS:
            self.flush()

    def flush(self):
        """Emit one [GS-DCELL-TEL] line per non-empty cell (sorted keys for
        stable parsing), then leave the counters empty for the next window.
        prop = summed drafted columns, acc = summed accepted draft tokens.
        Lines for lane-keyed cells carry a trailing lane field."""
        drained = self.cells
        self.cells = {}
        self.recorded = 0
        self.last_drain = time.monotonic()
        for key, (rounds, prop, acc) in sorted(drained.items()):
            rb, cb, width = key[:3]
            lane = key[3] if len(key) > 3 else None
            rate = acc / prop if prop else 0.0
            tail = f" lane={lane}" if lane is not None else ""
            logger.warning(f"[GS-DCELL-TEL] rows={rb} ctx={cb} W={width} "
                           f"rounds={rounds} prop={prop} acc={acc} rate={rate:.3f}{tail}")

    def snapshot(self):
        """Copy of the current window's cells without draining, for fences
        and diagnostics."""
        return {k: list(v) for k, v in self.cells.items()}


def new_rec():
    """Fresh recorder, or None when the gate is off."""
    if not ON:
        return None
    return Rec()
