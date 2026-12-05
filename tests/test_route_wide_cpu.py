"""CPU fence for the restored dsh-route-wide MoE routing graph (rebase-drop restore).

Proves, on CPU at the lesson-0048 fence shapes (A_rt 160/260/960/1280/2560/5120):
  1. _RoutingGraph._prelude routing outputs are BYTE-EQUAL to the eager reference
     (local ids, token_sorted, weight_sorted, expert_count, inv_order, tables),
     for both the full-expert case (first=None) and a TP/CPU shard (first set).
  2. The capture-kill identity: order // top_k == interleaved_arange[order].
  3. Structural: the admission gate uses _RG_MAX_A (not fused_rows), planner_route
     exists, and _prelude contains NO buffered_interleaved_arange call (the CPU-copy
     that killed CUDA graph capture at every size).
  4. SABOTAGE ARM (law 21): poisoning token_sorted to order % top_k MUST make the
     equivalence check fail — a fence that cannot go RED is not a fence.

CUDA graph capture itself and the latency win are GPU-only (dot26 lane, boot-pending);
this fence covers the routing math and the capture-safety precondition.
"""
import ast
import pathlib

import pytest
import torch

from exllamav3.modules import block_sparse_mlp as bsm

SHAPES = [160, 260, 960, 1280, 2560, 5120]
TOP_K = 10
E_GLOBAL = 512


def _eager_reference(sel, w, num_tokens, top_k, E, first):
    """Independent mirror of the module's eager routing branch."""
    if first is None:
        local = sel
    else:
        local = sel - first
        valid = (local >= 0) & (local < E)
        local = torch.where(valid, local, torch.full_like(local, E))
    order = local.argsort()
    ft = torch.arange(num_tokens).repeat_interleave(top_k)
    token_sorted = ft[order]
    weight_sorted = w[order]
    expert_count = torch.zeros(E + 1, dtype=torch.int64)
    expert_count.scatter_add_(0, local, torch.ones_like(local))
    A = local.shape[0]
    inv_order = torch.empty_like(order).scatter_(0, order, torch.arange(A))
    expert_start = torch.cumsum(expert_count, 0) - expert_count
    tables = torch.stack([expert_start, expert_start, (expert_count > 0).long()])
    return local, token_sorted, weight_sorted, expert_count, inv_order, tables


def _make_graph(sel, w, num_tokens, top_k, E, first):
    rg = bsm._RoutingGraph.__new__(bsm._RoutingGraph)  # skip CUDA __init__
    rg.sel_in = sel.clone()
    rg.w_in = w.clone()
    rg.num_tokens, rg.top_k, rg.E, rg.first = num_tokens, top_k, E, first
    return rg


def _compare(rg, sel, w, num_tokens, top_k, E, first):
    got = rg._prelude()
    want = _eager_reference(sel, w, num_tokens, top_k, E, first)
    assert len(got) == len(want) == 6
    for i, (g, wnt) in enumerate(zip(got, want)):
        assert torch.equal(g, wnt), f"output {i} differs at A_rt={num_tokens * top_k}"


@pytest.mark.parametrize("a_rt", SHAPES)
@pytest.mark.parametrize("first", [None, 128])
def test_prelude_byte_equal_eager(a_rt, first):
    torch.manual_seed(a_rt + (0 if first is None else first))
    num_tokens = a_rt // TOP_K
    E = E_GLOBAL if first is None else 256
    sel = torch.randint(0, E_GLOBAL, (a_rt,), dtype=torch.int64)
    w = torch.rand(a_rt, dtype=torch.float32)
    rg = _make_graph(sel, w, num_tokens, TOP_K, E, first)
    _compare(rg, sel, w, num_tokens, TOP_K, E, first)


def test_capture_safe_token_identity():
    for a_rt in SHAPES:
        num_tokens = a_rt // TOP_K
        order = torch.randperm(a_rt)
        ft = torch.arange(num_tokens).repeat_interleave(TOP_K)
        assert torch.equal(ft[order], order.div(TOP_K, rounding_mode="floor"))


def test_sabotage_poisoned_token_sorted_fails():
    """Law 21: prove the fence fires. order % top_k is NOT the token index."""
    a_rt = 960
    num_tokens = a_rt // TOP_K
    sel = torch.randint(0, E_GLOBAL, (a_rt,), dtype=torch.int64)
    w = torch.rand(a_rt, dtype=torch.float32)

    class Poisoned(bsm._RoutingGraph):
        def _prelude(self):
            outs = list(super()._prelude())
            order = outs[0].argsort()
            outs[1] = order % self.top_k  # SABOTAGE
            return tuple(outs)

    rg = Poisoned.__new__(Poisoned)
    rg.sel_in, rg.w_in = sel.clone(), w.clone()
    rg.num_tokens, rg.top_k, rg.E, rg.first = num_tokens, TOP_K, E_GLOBAL, None
    with pytest.raises(AssertionError):
        _compare(rg, sel, w, num_tokens, TOP_K, E_GLOBAL, None)


def test_structural_restore_markers():
    src = pathlib.Path(bsm.__file__).read_text()
    tree = ast.parse(src)
    # gate widened to _RG_MAX_A, planner split present, FIFO + disable state present
    assert "A_rt <= _RG_MAX_A" in src
    assert "planner_route = True" in src
    assert "while len(_rgc) > _RG_MAX_CACHED:" in src
    assert '_RG_STATE["disabled"] = True' in src
    assert "elif planner_route:" in src
    assert "num_tokens * top_k <= self.fused_rows" in src
    # _prelude must not call the capture-killing buffered arange
    prelude = next(n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name == "_prelude")
    calls = [n.func.id for n in ast.walk(prelude)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert "buffered_interleaved_arange" not in calls
    assert "get_for_device" not in calls
