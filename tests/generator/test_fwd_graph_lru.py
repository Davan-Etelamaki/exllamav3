"""CPU fence: a replay hit must refresh recency so eviction is true LRU, not FIFO.

Before the fix, ForwardGraphRunner.run never called move_to_end on a hit, so the
oldest-inserted bucket (usually the steady-state decode graph) was evicted first
once >_MAX_GRAPHS keys were live, forcing a ~100 ms re-capture per ~10 ms step.
Fake graph entries exercise the hit path with no CUDA.
"""
from collections import OrderedDict
import torch
from exllamav3.generator.fwd_graph import ForwardGraphRunner, _MAX_GRAPHS, make_key


class _FakeGraph:
    def replay(self):
        pass


class _FakeOut:
    def clone(self):
        return self


def _runner_with(keys):
    r = ForwardGraphRunner()
    r.enabled = True
    r.disabled_reason = None
    r.graphs = OrderedDict()
    for k in keys:
        r.graphs[k] = (_FakeGraph(), _FakeOut(), None, None)
    return r


def test_replay_hit_refreshes_recency():
    keys = [("k", i, 0, 0) for i in range(_MAX_GRAPHS)]
    r = _runner_with(keys)
    hot = keys[0]                      # oldest-inserted = the steady-state bucket
    r.run(hot, {}, lambda **kw: None)  # replay hit
    assert list(r.graphs.keys())[-1] == hot, "hit must move the key to most-recent"
    # the next eviction (popitem(last=False)) must take the NEXT-oldest, not the hot one
    evicted, _ = r.graphs.popitem(last=False)
    assert evicted == keys[1]
    assert hot in r.graphs


def test_replay_hit_returns_clone_and_counts():
    r = _runner_with([("a", 0, 0, 0)]) 
    out = r.run(("a", 0, 0, 0), {}, lambda **kw: None)
    assert isinstance(out, _FakeOut)
    assert r.stats["replay"] == 1


def test_key_mints_on_state_identity_not_only_geometry():
    # [GS] GDN-GRAPH-EXEMPT companion check (audit §5 key-pinning): a captured graph bakes the
    # buffers it recorded, so state identity must be IN the key — different state ids can never
    # hit a graph captured against someone else's caches, while identical geometry+state must
    # hit (that hit is what the LRU recency test above rides on). make_key is a pure tuple
    # builder, so this is honest CPU-only evidence about the key contract.
    geo = dict(rows=2, ids_width=16, use_offsets=False, has_draft=False, max_pages_batch=8)
    k_a = make_key(state_ids=(111, 222), **geo)
    k_b = make_key(state_ids=(111, 333), **geo)   # same geometry, one different cache identity
    k_a2 = make_key(state_ids=(111, 222), **geo)
    assert k_a != k_b, "distinct state identities must mint distinct keys (no cross-cache replay)"
    assert k_a == k_a2 and hash(k_a) == hash(k_a2), "identical geometry+state must mint a hittable key"
    d = OrderedDict()
    d[k_a] = object()
    assert k_a2 in d, "minted keys must work as the runner's OrderedDict keys"
