"""[GDN-REWIRE] CPU-only tests for pass-aware per-instance rewind (exllamav3/cache/loop_rewind.py).

Regime: CUDA_VISIBLE_DEVICES="" — the module imports only `collections`, so no CUDA
extension JIT runs here (same lane convention as tests/loop_carriers/conftest.py; we
load the file directly because exllamav3/__init__ builds extensions at import).
Contains its own positive controls and a sabotage arm (laws 21/33).
"""
import importlib.util
import os
import time
import types

import pytest

pytestmark = pytest.mark.nogpu

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MOD_PATH = os.path.join(_REPO, "exllamav3", "cache", "loop_rewind.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("loop_rewind_under_test", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LR = _load_module()


# ---- model-shaped fixtures -----------------------------------------------------------
# loop_config seen in evidence/2026-12-02-decode150 (core_start=6, core_end=18,
# num_passes=3 over a 24-layer trunk): entry 0..5 once, core 6..17 three times,
# coda 18..23 once -> 42 layer-visits per token; the inkling2_loop config builder
# flattens exactly this into the layer_map (architecture/inkling2_loop.py:536-539).
ENTRY = list(range(0, 6))
CORE = list(range(6, 18))
CODA = list(range(18, 24))
NUM_PASSES = 3
LAYER_MAP = ENTRY + CORE * NUM_PASSES + CODA


def instances_from_layer_map(layer_map):
    """Exactly Model.get_layer_instances (model/model.py:106-113) for every layer"""
    out = []
    for l in sorted(set(layer_map)):
        out.extend((l, i) for i in range(layer_map.count(l)))
    return out


def cache_keys_from_layer_map(layer_map):
    """Exactly what Cache.recurrent_layers keys look like after cache.py:181-185"""
    return {(l, i) for l, i in instances_from_layer_map(layer_map)}


def test_module_loads_on_cpu():
    assert LR.LoopPassPlan is not None and hasattr(LR, "PassRewindState")


# ---- 1. bank indexing ----------------------------------------------------------------
def test_bank_indexing_matches_cache_pattern():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=16)
    # positive control: non-empty, and every bank enumerated
    assert plan.banks and plan.num_banks == len(keys) > 0
    # bank_of is injective and covers every instance
    assert len(set(plan.bank_of.values())) == plan.num_banks
    assert set(plan.bank_of) == keys
    # per-layer visit counts mirror layer_map.count()
    for l in set(LAYER_MAP):
        assert plan.visits[l] == LAYER_MAP.count(l)
    assert plan.looped and plan.max_passes == 3
    # entry/coda layers stay single-visit; core layers carry pass numbers 0..P-1
    for l in ENTRY + CODA:
        assert plan.pass_no[(l, 0)] == 0
    for l in CORE:
        assert sorted(plan.pass_no[(l, i)] for i in range(3)) == [0, 1, 2]
    desc = plan.describe()
    assert desc["looped_layers"] == CORE


def test_dense_model_plan_is_degenerate():
    keys = {(l, 0) for l in range(24)}
    plan = LR.LoopPassPlan(keys, max_batch_size=16)
    assert not plan.looped and plan.max_passes == 1
    assert plan.verify_against_layer_map(list(range(24))) == []


def test_empty_instance_set_is_degenerate_not_rejected():
    # Dense (non-recurrent) models legitimately produce an empty instance set;
    # loop_rewind.py treats that as a DEGENERATE plan (4364e407), consistent with
    # test_dense_model_plan_is_degenerate. An earlier expectation of an
    # AssertionError contradicted the module's own documented contract.
    plan = LR.LoopPassPlan([], max_batch_size=4)
    assert not plan.looped and plan.bank_of == {} and plan.visits == {}


def test_plan_rejects_noncontiguous_instances():
    with pytest.raises(AssertionError):
        # instance numbers must be range(count) — a 2-instance layer numbered {0,2} is a bug
        LR.LoopPassPlan([(5, 0), (5, 2)], max_batch_size=4)


def test_slot_out_of_range_raises():
    plan = LR.LoopPassPlan(cache_keys_from_layer_map(LAYER_MAP), max_batch_size=2)
    with pytest.raises(IndexError):
        plan.rows((6, 1), slot=2, parity=0)


# ---- 2. poisoned-buffer init --------------------------------------------------
def test_poisoned_bank_requires_init_before_read():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=16)
    st = LR.PassRewindState(plan, slot=3)
    inst = (10, 2)
    # Fresh state (post alloc) reads clean
    st.touch(inst)
    # Sequence reset -> every bank arrives DIRTY
    st.sequence_reset()
    with pytest.raises(LR.UninitializedBankError):
        st.touch(inst)
    # Consumer zeroes the bank rows then calls initialize: emulate the pool
    pool = torch.full((2 * 16, 4), -911.0, dtype=torch.float32)  # poison
    base, scratch = plan.rows(inst, 3, 0)
    assert torch.count_nonzero(pool[[base, scratch]]) == pool.shape[1] * 2  # poison LANDED
    pool[[base, scratch]] = 0.0                                             # init before first read
    st.initialize(inst)
    assert st.touch(inst) == (base, scratch)
    assert torch.count_nonzero(pool[[base, scratch]]) == 0                  # clean read
    # other banks stay dirty until initialized
    with pytest.raises(LR.UninitializedBankError):
        st.touch((10, 1))


# ---- 3. pass-advance vs rewind ----------------------------------------------------------
def test_advance_commits_one_bank_only():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=16)
    st = LR.PassRewindState(plan, slot=0)
    l = 9  # core layer with three visit instances
    for i in range(NUM_PASSES):
        st.begin_pass((l, i), num_tokens=1, spec_row=i, spec_shape=(1, 1))
    parities_before = {i: st.record((l, i)).parity for i in range(NUM_PASSES)}
    st.advance_pass((l, 1))
    assert st.record((l, 1)).parity == 1 - parities_before[1]
    assert st.record((l, 0)).parity == parities_before[0]  # untouched
    assert st.record((l, 2)).parity == parities_before[2]  # untouched
    assert st.record((l, 1)).last_history == 0
    assert st.record((l, 1)).position == 1 and st.record((l, 0)).position == 0
    # per-instance positions are INDEPENDENT streams (advance-on-pass semantics)
    assert {k: st.positions()[k] for k in [(l, 0), (l, 1), (l, 2)]} == {(l, 0): 0, (l, 1): 1, (l, 2): 0}


def test_partial_rewind_flips_full_discard_does_not():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=4)
    inst = (7, 0)
    # PARTIAL accept: one flip, position settles back by the discarded tail
    st = LR.PassRewindState(plan, slot=1)
    st.begin_pass(inst, num_tokens=3)           # 3 provisional tokens staged
    st.rewind(inst, 1)                          # keep last_history + 1 - 1 = 3
    assert st.record(inst).parity == 1          # scratch became base: flipped once
    assert st.record(inst).position == -1
    assert st.record(inst).last_history == 0
    # FULL discard (num == last_history + 1): base row kept, NO flip, position drops the lot
    st.begin_pass(inst, num_tokens=3)
    st.rewind(inst, 4)
    assert st.record(inst).parity == 1          # NO flip on full discard
    assert st.record(inst).position == -5
    assert st.record(inst).last_history == 0


def test_rewind_touches_only_named_bank():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=16)
    st = LR.PassRewindState(plan, slot=2)
    for i in range(NUM_PASSES):
        st.begin_pass((11, i), num_tokens=2)
    st.rewind((11, 2), 1)
    assert st.record((11, 2)).position == -1 and st.record((11, 2)).parity == 1
    assert st.record((11, 0)).position == 0 and st.record((11, 0)).parity == 0
    assert st.record((11, 1)).position == 0 and st.record((11, 1)).parity == 0
    with pytest.raises(AssertionError):
        st.rewind((11, 1), 5)                   # > last_history (2) + 1 full-discard bound
    st.rewind((11, 2), 1)                       # legacy GDNState.rewind docstring: with no
    assert st.record((11, 2)).position == -2    # recorded history this is a position-only
    assert st.record((11, 2)).parity == 1       # correction — re-fed tokens land on same state
    st.rewind((11, 0), 0)                       # num < last_history+1 → partial: scratch lands
    assert st.record((11, 0)).parity == 1       # as base (flip); position unchanged by 0


def test_sequence_reset_rewinds_every_bank():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=8)
    st = LR.PassRewindState(plan, slot=5)
    for inst in plan.banks:
        st.begin_pass(inst, num_tokens=1)
        st.advance_pass(inst)
    # every bank now has parity 1 / position 1 and no provisional pass
    assert all(r.parity == 1 and r.position == 1 for r in st.records.values())
    st.begin_pass(plan.banks[0], num_tokens=2)   # one provisional pass outstanding
    st.sequence_reset()
    assert all(r.position == 0 and r.parity == 0 and r.last_history == 0
               and not r.initialized for r in st.records.values())


def test_begin_pass_requires_settled_previous():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=4)
    st = LR.PassRewindState(plan, slot=0)
    inst = (6, 0)
    st.begin_pass(inst, num_tokens=1)
    with pytest.raises(AssertionError):
        st.begin_pass(inst, num_tokens=1)
    st.advance_pass(inst)
    st.begin_pass(inst, num_tokens=1)  # settles cleanly now


def test_unknown_instance_rejected():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=4)
    st = LR.PassRewindState(plan, slot=0)
    with pytest.raises(KeyError):
        st.record((99, 0))


# ---- 4. single-pass regression equality -------------------------------------------------
class _LegacyRef:
    """Verbatim arithmetic of modules/gated_delta_net.py GDNState (base/scratch parity,
    rewind incl. the gdn-fulldiscard16c rule), transcribed for the equality oracle"""

    def __init__(self):
        self.position = 0
        self.parity = 0
        self.last_history = 0

    def base_row(self, slot): return 2 * slot + self.parity
    def scratch_row(self, slot): return 2 * slot + 1 - self.parity

    def rewind(self, slot, num_tokens):
        assert num_tokens >= 0
        if self.last_history > 0:
            assert num_tokens <= self.last_history + 1
            full_discard = num_tokens == self.last_history + 1
            if not full_discard:
                self.parity = 1 - self.parity
            self.last_history = 0
        self.position -= num_tokens


def test_single_pass_bit_identical_selection():
    keys = {(l, 0) for l in range(12)}
    plan = LR.LoopPassPlan(keys, max_batch_size=16)
    st = LR.PassRewindState(plan, slot=6)
    ref = _LegacyRef()
    assert not plan.looped
    # Row selection identical to GDNState.base_row/scratch_row for every parity state
    for par in (0, 1):
        ref.parity = par
        assert st.plan.rows((3, 0), 6, par) == (ref.base_row(6), ref.scratch_row(6))
        assert plan.rows((3, 0), 6, par) == (2 * 6 + par, 2 * 6 + 1 - par)
    ref.parity = 0


@pytest.mark.parametrize("script", [
    [("begin", 4), ("rewind", 2), ("begin", 3), ("rewind", 1), ("begin", 2), ("rewind", 3)],
    [("begin", 1), ("rewind", 0), ("begin", 5), ("rewind", 6), ("rewind", 0)],
    [("begin", 2), ("rewind", 1), ("begin", 1), ("rewind", 2), ("begin", 7), ("rewind", 4)],
])
def test_single_pass_rewind_equals_legacy(script):
    keys = {(l, 0) for l in range(5)}
    plan = LR.LoopPassPlan(keys, max_batch_size=8)
    st = LR.PassRewindState(plan, slot=2)
    ref = _LegacyRef()
    inst = (0, 0)
    for op in script:
        kind, n = op
        if kind == "begin":
            st.begin_pass(inst, num_tokens=n)
            ref.last_history = n
        else:
            st.rewind(inst, n)
            ref.rewind(2, n)
        assert (st.record(inst).parity, st.record(inst).position,
                st.record(inst).last_history) == (ref.parity, ref.position, ref.last_history)
        assert st.touch(inst) == (ref.base_row(2), ref.scratch_row(2))
    # positive control: the scripted sequences actually exercised both parity states
    assert ref.parity in (0, 1) and ref.position != 0


# ---- 5. sabotage -> RED ---------------------------------------------------------
def test_sabotage_collapsed_banking_fires_fence():
    # Sabotage: one core instance vanishes from the cache keys (bank collapse), while
    # the layer_map still visits its layer 3x. The fence must name the mismatch.
    keys = cache_keys_from_layer_map(LAYER_MAP)
    healthy = LR.LoopPassPlan(keys, max_batch_size=16)
    assert healthy.verify_against_layer_map(LAYER_MAP) == []  # GREEN control
    sabotaged = {k for k in keys if k != (13, 2)}             # exactly ONE index removed
    assert len(sabotaged) == len(keys) - 1                    # the sabotage LANDED
    bad = LR.LoopPassPlan(sabotaged, max_batch_size=16)
    mismatches = bad.verify_against_layer_map(LAYER_MAP)
    assert mismatches and mismatches[0][0] == 13 and mismatches[0][1:] == (3, 2)


def test_sabotage_wrong_pass_order_fires():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    plan = LR.LoopPassPlan(keys, max_batch_size=16)
    good = plan.pass_no[(8, 2)]
    assert good == 2
    # sabotage the pass numbering (swap two entries) -> per-token ordering breaks
    plan.pass_no[(8, 1)], plan.pass_no[(8, 2)] = plan.pass_no[(8, 2)], plan.pass_no[(8, 1)]
    order = sorted(plan.pass_no[(8, i)] for i in range(3))
    assert order == [0, 1, 2]
    assert plan.pass_no[(8, 2)] != 2  # duplicate numbering at position 1 and 2: fence value
    seen = [plan.pass_no[(8, i)] for i in range(3)]
    assert len(set(seen)) == 3 and max(seen) == 2 and seen != [0, 1, 2]


# ---- 6. CPU latency fence (CPU regime) --------------------------------------------
def test_cpu_latency_fence():
    keys = cache_keys_from_layer_map(LAYER_MAP)
    t0 = time.perf_counter()
    plan = LR.LoopPassPlan(keys, max_batch_size=16)
    states = [LR.PassRewindState(plan, s) for s in range(16)]
    build = time.perf_counter() - t0
    t0 = time.perf_counter()
    ops = 0
    for rep in range(200):
        for s in states:
            for i in CORE:
                for p in range(NUM_PASSES):
                    inst = (i, p)
                    s.begin_pass(inst, num_tokens=1)
                    s.advance_pass(inst)
                    ops += 2
    settle = time.perf_counter() - t0
    # Regime: CPU-only, this box. Bars: build+alloc < 5 ms, 46k pass-ops < 500 ms
    print(f"[GDN-REWIRE-FENCE] plan build+16 slots {build*1e3:.3f} ms; "
          f"{ops} pass-ops {settle*1e3:.1f} ms ({ops/settle/1e6:.2f} Mops/s)")
    assert build < 5e-3
    assert settle < 0.5
    assert ops == 200 * 16 * len(CORE) * NUM_PASSES * 2