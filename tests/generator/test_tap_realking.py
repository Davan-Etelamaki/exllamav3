#/ wheel E fence. Wheel D's fence drove the pure helper only; this one
# drives the ACTUAL InklingLayer.forward (the production gate + export seam execute) and the
# actual dflash.check_tap_count boundary, and asserts EXPORT COUNT == len(declared layers) + norm
# for each verifier contract separately: legacy export_state_layer_instances, generic
# export_state_layers pair form, and generic int@instance-0 form. Sabotage arms live in
# test_wheelE_sabotage_raware.sh (RED -> restore -> GREEN).
import inspect
import types

import pytest
import torch

from exllamav3.modules.arch_specific import inkling2_loop as loop_mod
from exllamav3.modules.arch_specific.inkling2_loop import InklingLayer
from exllamav3.architecture.dflash import check_tap_count, dflash_update_kv_from_target

pytestmark = pytest.mark.nogpu


@pytest.fixture(autouse=True)
def _stub_block_read(monkeypatch):
    # Cross-pass messages need real query tensors/ext math; irrelevant to the tap decision
    monkeypatch.setattr(loop_mod, "block_read", lambda mq, bank, hid, eps: (None, None, None, None))

SEQ = [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (2, 2), (3, 2), (4, 0)]
PAIRS = {(1, 0), (2, 1), (4, 0)}


class _Passthru:
    def forward(self, x, params, **kw):
        return x

    def forward_attn(self, hq, hk, hv, params, **kw):
        return hq

    def read(self, bank, x, *a):
        return [x, x, x] if not isinstance(x, tuple) else [x]

    def conv(self, name, t, params, **kw):
        return t

    def gate(self, x, m, **kw):
        return x


def _mk_layer(layer_idx, is_loop):
    # Real InklingLayer class, real forward(); heavy submodules replaced by passthroughs so the
    # gate and export seam (the code under test) run on CPU. Constructor wires config/quant
    # machinery that is irrelevant to the tap decision.
    lay = object.__new__(InklingLayer)
    lay.layer_idx = layer_idx
    lay.sliding = False
    lay.is_loop = is_loop
    lay.loop_j = 0
    lay.loop_start = 2
    lay.loop_end = 4
    lay.num_pre_loop_blocks = 2
    lay.is_boundary = True
    lay.hidden_size = 8
    lay.rms_norm_eps = 1e-6
    lay.attn_read = None
    lay.msg_query = None
    p = _Passthru()
    lay.input_norm = lay.q_norm = lay.k_norm = lay.v_norm = lay.mlp_norm = p
    lay.gate_q = lay.gate_k = lay.gate_v = lay.gate_mlp = types.SimpleNamespace(forward=p.gate)
    lay.convs = p
    lay.attn = p
    lay.mlp_read = p
    lay.moe = p
    return lay


def _drive(params):
    layers = {i: _mk_layer(i, i in (2, 3)) for i in (1, 2, 3, 4)}
    for (l, inst) in SEQ:
        params["layer_instance"] = inst
        layers[l].forward(torch.ones(1, 3, 8), params)
    # The model's final norm appends once per forward through the rmsnorm.py:191-195 seam
    # (key membership -> append half), last in contract order (inkling2_loop_mtp.py:68-70)
    if "model.llm.norm" in params.get("export_state_norm_keys", ()):
        params.setdefault("export_states", []).append(torch.zeros(1, 3, 8).half())
    return params.get("export_states", [])


def test_real_layer_generic_pair_contract_counts():
    # Generic (pair) contract as published by architecture/inkling2_loop_mtp.py:241-243
    params = {"export_state_layers": set(PAIRS), "export_state_norm_keys": {"model.llm.norm"}}
    hits = _drive(params)
    assert len(hits) == len(PAIRS) + 1  # declared layer taps + final-norm tap
    assert all(h.dtype == torch.half for h in hits)  # policy positive control: real exports


def test_real_layer_legacy_instances_contract_counts():
    # Legacy OURS contract (architecture/inkling2_mtp.py:187) stays LIVE: same pair set,
    # legacy key only, NO norm tap declared
    params = {"export_state_layer_instances": set(PAIRS)}
    hits = _drive(params)
    assert len(hits) == len(PAIRS)


def test_real_layer_generic_int_form_counts_instance_zero():
    # Plain int members match only instance 0 (mirrors modules/transformer.py:153-158)
    params = {"export_state_layers": {3}, "export_state_norm_keys": {"model.llm.norm"}}
    hits = _drive(params)
    assert len(hits) == 2  # (3, 0) occurrence + norm


def test_real_layer_no_contract_exports_nothing():
    assert len(_drive({})) == 0


# ---- count guard at the dflash consume boundary --------------------------------

def _fake_drafter(pairs, norm_on):
    dvp = {"export_state_layers": set(pairs)}
    if norm_on:
        dvp["export_state_norm_keys"] = {"model.llm.norm"}
    return types.SimpleNamespace(
        config=types.SimpleNamespace(target_layer_ids=None),
        draft_verifier_params=dvp,
    )


def _taps(n):
    return [torch.zeros(1, 4, 8) for _ in range(n)]


def test_guard_passes_on_exact_count():
    check_tap_count(_fake_drafter(PAIRS, True), _taps(4))  # 3 pairs + norm: must not raise


def test_guard_fires_with_names_on_short_stack():
    # The wheel-B state: only the norm tap fired -> 1 stacked tap against a 4-tap contract
    with pytest.raises(RuntimeError, match=r"\[GS-TAPGUARD\].*stacked 1 .*declared 4"):
        check_tap_count(_fake_drafter(PAIRS, True), _taps(1))


def test_guard_ignores_plain_int_contracts():
    m = types.SimpleNamespace(draft_verifier_params={"export_state_layers": {5, 9}})
    check_tap_count(m, _taps(1))  # other drafters untouched


def test_guard_honors_legacy_pairs_without_norm():
    m = types.SimpleNamespace(draft_verifier_params={"export_state_layer_instances": {(1, 0), (2, 1)}})
    check_tap_count(m, _taps(2))
    with pytest.raises(RuntimeError, match=r"\[GS-TAPGUARD\]"):
        check_tap_count(m, _taps(1))


def test_seam_calls_guard():
    # Static drift trap: the consume seam must route through check_tap_count
    src = inspect.getsource(dflash_update_kv_from_target)
    assert "check_tap_count(model, target_hidden)" in src