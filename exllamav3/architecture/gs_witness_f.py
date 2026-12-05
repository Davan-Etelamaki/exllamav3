"""
Throttled diagnostic probe for drafting-acceptance investigations.

Four call sites (A-D) each emit at most one [GS-WITNESS-F] line per round for the first
GS_WITNESS_F_LIMIT rounds, reducing tensors to scalars CPU-side only on those throttled
lines (a bounded number of syncs, never a per-token sync storm). They discriminate between
(i) semantic fuse/norm binding, (ii) context-ring starvation/dirty-cache, and (iii) slot
mispairing of the verifier taps vs the drafter's expectations. Logging only: no tensor that
reaches the engine is changed by this module.

Signatures expected:
A  per-column stats of the stacked target taps: col3 ~= unit RMS => norm tap live; an
   anomalous col0-2 gradient => slot mispairing
B  committed-page write vs read: page_write == page_read expected; |taps| == 0 on the first
   draft => dirty/never-written cache
C  alpha matrix rows (uniform/permutation => fuse row misbind) and mixed RMS vs tap RMS
   (mixed >> taps x 10 => wrong norm module)
D  per-layer ctx k/v RMS written to the cache: all-zero => ring unpopulated; healthy O(1)
"""
import os
import torch

LIMIT = int(os.environ.get("GS_WITNESS_F_LIMIT", "50"))
_counts = {}


def fire(site: str) -> bool:
    n = _counts.setdefault(site, 0)
    if n >= LIMIT:
        return False
    _counts[site] = n + 1
    return True


def line(site: str, msg: str):
    print("[GS-WITNESS-F] %s #%d %s" % (site, _counts.get(site, 0), msg), flush=True)


def rms(t) -> float:
    return float(t.detach().float().pow(2).mean().sqrt())