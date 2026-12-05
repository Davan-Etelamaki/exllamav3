# fence: the loop-module tap gate honors BOTH verifier contracts identically.
# Proves (1) generic export_state_layers (int@instance-0 and (layer,instance) pair forms,
# mirroring modules/transformer.py:153-158) and (2) legacy export_state_layer_instances
# export IDENTICAL tap sequences for the same pair set, plus the pre-fix RED: the old
# legacy-only gate exports ZERO taps for the generic contract (the acceptance-collapse
# mechanism, wheel A witness). Static seam guard keeps forward() wired to the helper.
import inspect
import pytest

from exllamav3.modules.arch_specific import inkling2_loop as loop_mod
from exllamav3.modules.arch_specific.inkling2_loop import export_state_requested

pytestmark = pytest.mark.nogpu


def _hits(events, params):
    return [(l, i) for (l, i) in events if export_state_requested(l, i, params)]


# Execution timeline of the served inkling-2-mini loop model shape: pre-loop blocks 0-1
# once, loop body (layers 2-3) executed 4 passes, post-loop block 4 once. model_ls.py
# threads params["layer_instance"] per pass (model_ls.py:486/495).
EVENTS = [(0, 0), (1, 0)] + [(2, p) for p in range(4)] + [(3, p) for p in range(4)] + [(4, 0)]


def _reference_pairs(target_layer_ids):
    # read_inkling2_mtp_config (architecture/inkling2_loop_mtp.py:67-79): taps reference
    # LAYER EXECUTIONS - (layer, occurrence-count-before-this-visit) pairs, ascending visits.
    visits = sorted(v for v in target_layer_ids)  # upstream iterates ascending visits
    out = []
    seq = EVENTS
    cursor = 0
    # map each visited layer id to the (layer, occ) of its NEXT execution in run order
    occ_seen = {}
    for (l, i) in seq:
        if l in target_layer_ids and i == occ_seen.get(l, 0):
            out.append((l, i))
        occ_seen[l] = occ_seen.get(l, 0) + 1
    assert len(out) == len(set(out)) > 0  # policy: non-empty positive control
    return set(out)


def test_both_keys_identical():
    pairs = _reference_pairs([1, 2, 4])
    legacy = {"export_state_layer_instances": pairs}
    generic = {"export_state_layers": set(pairs)}
    hits_legacy = _hits(EVENTS, legacy)
    hits_generic = _hits(EVENTS, generic)
    assert hits_legacy  # positive control: measurement happened
    assert hits_generic == hits_legacy == sorted(pairs, key=lambda x: EVENTS.index(x))


def test_generic_int_form_matches_instance_zero_only():
    params = {"export_state_layers": {4}}
    hits = _hits(EVENTS, params)
    assert hits == [(4, 0)]


def test_union_when_both_present():
    generic_only = {(2, 2)}
    legacy_only = {(3, 1)}
    params = {"export_state_layers": set(generic_only), "export_state_layer_instances": set(legacy_only)}
    hits = set(_hits(EVENTS, params))
    assert hits == generic_only | legacy_only


def test_no_keys_exports_nothing():
    assert _hits(EVENTS, {}) == []
    assert _hits(EVENTS, {"export_state_layers": set(), "export_state_layer_instances": set()}) == []


def test_prefix_old_gate_starved_generic_contract():
    # The pre-fix seam (documents the motivating RED, policy): legacy-only membership
    # against the GENERIC contract exports zero taps - drafter context frozen at zeros.
    pairs = {(1, 0), (2, 1), (4, 0)}
    old_pred = lambda l, i, p: p.get("export_state_layer_instances") is not None and (l, i) in p["export_state_layer_instances"]
    assert [(l, i) for (l, i) in EVENTS if old_pred(l, i, {"export_state_layers": set(pairs)})] == []
    assert [(l, i) for (l, i) in EVENTS if old_pred(l, i, {"export_state_layer_instances": set(pairs)})]  # legacy arm fires


def test_seam_uses_helper():
    # Static guard: forward() must route through the shared helper, never re-inline a
    # single-key gate (drift trap - the helper test alone would stay green on drift).
    src = inspect.getsource(loop_mod.TensorLinearAttentionBlock.forward) if hasattr(loop_mod, "TensorLinearAttentionBlock") else None
    if src is None:
        src_full = inspect.getsource(loop_mod)
        assert "export_state_requested(self.layer_idx, inst, params)" in src_full
        assert "[GS-TAPFIX]" in src_full
    else:
        assert "export_state_requested(self.layer_idx, inst, params)" in src