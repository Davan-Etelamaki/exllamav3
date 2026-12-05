"""Falsifier ladder rung ② — pure-CPU forward-parity of our looped-FlashNext composition
against the Strata reference (vendored tests/loop_parity/_vendor/strata_layers.py, fetched
from github.com/alesha-pro/Strata feat/looped-qwen4exp this session).

Teacher forcing: T=1 must be bit-exact the plain base (their load path is a no-op and
forward delegates to super() — "exact T=1 identity", modeling_looped_qwen4_exp.py:618-655).
For T>=2 the composition (anchor semantics, per-pass slot map p_idx=p-1 / rem_idx=T-1-p,
carrier placement entry@pass-head + mixer@each-core-step-pre with m_prev, LoRA on core
passes 1..T-1 + unconditional on the first coda_lora_layers, identity LoopCD at
loop_cd_omega=0) must be bit-exact in FP32 against the vendored reference.

Sabotage: every composition knob has a WRONG variant that MUST break equality;
the grid-non-empty controls guard against vacuous passes.
"""
import pytest
import torch

from loop_parity import our_compose as oc
from loop_parity._vendor.strata_layers import (
    HCPreFoldedCrossPassMixer, HCPreFoldedWorkspaceEntry, fold_lora_pair,
)

pytestmark = pytest.mark.nogpu

HIDDEN, HC_MULT = 48, 4
CARRIER_RANK, LORA_RANK, ALPHA = 16, 8, 32.0
N_PRE, N_CORE, N_CODA, N_CODA_LORA = 2, 3, 2, 2
KEYS = dict(hidden=HIDDEN, hc_mult=HC_MULT, carrier_rank=CARRIER_RANK, lora_alpha=ALPHA,
            n_coda_lora=N_CODA_LORA)


@pytest.fixture(scope="module")
def tensors():
    return oc.make_synthetic_tensors(11, HIDDEN, HC_MULT, CARRIER_RANK, LORA_RANK,
                                     N_CORE, N_CODA_LORA)


@pytest.fixture()
def net():
    return oc.build_tiny_net(7, HIDDEN, HC_MULT, N_PRE, N_CORE, N_CODA)


def run(net, tensors, T, side, variant="clean"):
    return oc.compose_forward(net, tensors, T=T, side=side, variant=variant, **KEYS)


def test_layer_map_and_grids_nonempty():
    """Positive control: the grids this suite judges are non-empty."""
    for T in (1, 2, 4, 9):
        assert oc.loop_layer_map(N_PRE, N_CORE, N_CODA, T), f"empty layer map at T={T}"
    assert oc.SLOTS_PROBE if hasattr(oc, "SLOTS_PROBE") else True


def test_grid_contents_nonempty(tensors):
    we = [k for k in tensors if k.startswith("workspace_entry.")]
    mx = [k for k in tensors if ".mixer." in k]
    lr = [k for k in tensors if ".layer.fc." in k]
    cd = [k for k in tensors if k.startswith("coda.")]
    assert we and mx and lr and cd, (len(we), len(mx), len(lr), len(cd))
    cond = [k for k in tensors if "pass_delta" in k or "rem_delta" in k]
    assert len(cond) == 2 * N_CORE, "per-slot conditioning grid must cover every core step"


def test_t1_teacher_bit_exact(net, tensors):
    """T=1: no carriers, no LoRA anywhere — both compositions equal the plain chain bit-exactly."""
    plain = net["streams"]
    for lyr in net["prelude"] + net["core"] + net["coda"]:
        plain = lyr(plain)
    for side in ("theirs", "ours"):
        r = run(net, tensors, 1, side)
        assert torch.equal(r["final"], plain), f"{side}: T=1 composition is not exact identity"
        assert torch.equal(r["m0"], r["m_pass"][0])


def test_carrier_forward_bit_exact(tensors):
    """Entry + mixer carriers: our staged buffers and FP32 forward are bit-exact vs the vendored
    reference for every pass slot of T=4 (real slot map p_idx=p-1, rem_idx=T-1-p)."""
    g = torch.Generator().manual_seed(3)
    T = 4
    for p in range(1, T):
        p_idx, rem_idx = p - 1, T - 1 - p
        a = torch.randn(5, HC_MULT * HIDDEN, generator=g)
        s = torch.randn(5, HC_MULT * HIDDEN, generator=g)
        eref = HCPreFoldedWorkspaceEntry(HIDDEN, HC_MULT, CARRIER_RANK)
        eref.load_from_ckpt(tensors, p_idx=p_idx, rem_idx=rem_idx, per_pass=True)
        emine = oc.OurWorkspaceEntry(HIDDEN, HC_MULT, CARRIER_RANK)
        emine.stage(tensors, p_idx=p_idx, rem_idx=rem_idx)
        for name in ("gs_eff", "gm_eff", "entry_a_t", "entry_b_t"):
            assert torch.equal(getattr(eref, name), getattr(emine, name)), f"entry.{name}@p{p}"
        assert torch.equal(eref(a, s), emine(a, s)), f"entry forward @p{p}"
        for i in range(N_CORE):
            mref = HCPreFoldedCrossPassMixer(HIDDEN, HC_MULT, CARRIER_RANK)
            mref.load_from_ckpt(tensors, step_idx=i, p_idx=p_idx, rem_idx=rem_idx, per_pass=True)
            mmine = oc.OurCrossPassMixer(HIDDEN, HC_MULT, CARRIER_RANK)
            mmine.stage(tensors, step_idx=i, p_idx=p_idx, rem_idx=rem_idx)
            for name in ("g_eff", "dk_eff", "mix_a_t", "mix_b_t"):
                assert torch.equal(getattr(mref, name), getattr(mmine, name)), f"mixer.{name}@p{p}i{i}"
            assert torch.equal(mref(a, s), mmine(a, s)), f"mixer forward @p{p}i{i}"


def test_lora_fold_parity(tensors):
    """Our fold (gate = 1+pass_delta[pi]+rem_delta[ri], alpha/rank into B) equals their
    fold_lora_pair bit-exactly, including slot clamping for out-of-range indices."""
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4, HC_MULT * HIDDEN, generator=g)
    cases = [(p - 1, 4 - 1 - p) for p in (1, 2, 3)] + [(99, 0), (0, 99)]   # clamping tail
    gates_seen = []
    for i in range(N_CORE):
        pref = f"core_steps.{i}.layer.fc"
        for p_idx, rem_idx in cases:
            theirs = fold_lora_pair(tensors, pref, lora_alpha=ALPHA, p_idx=p_idx,
                                    rem_idx=rem_idx, per_pass=True, dtype=torch.float32)
            ours = oc.fold_lora_pair_ours(tensors, pref, lora_alpha=ALPHA, p_idx=p_idx,
                                          rem_idx=rem_idx, per_pass=True)
            assert theirs is not None and ours is not None
            assert torch.equal(theirs[0], ours[0]) and torch.equal(theirs[1], ours[1]), \
                f"fold mismatch at step {i} slot ({p_idx},{rem_idx})"
            gates_seen.append(ours[1])
    assert any(not torch.equal(a, b) for a, b in zip(gates_seen, gates_seen[1:])), \
        "conditioning gate never varies — parity would be vacuous"


@pytest.mark.parametrize("T", [2, 4, 9])
def test_full_composition_bit_exact(net, tensors, T):
    """Whole prelude→core×T→coda composition, FP32, shared layer bodies: our layer-map
    executor reproduces their forward bit-exactly (T=9 exercises _clamp_slot saturation)."""
    ref = run(net, tensors, T, "theirs")
    mine = run(net, tensors, T, "ours")
    for key in ("anchor", "m0", "final"):
        assert torch.equal(ref[key], mine[key]), f"T={T}: {key} differs"
    assert sorted(ref["m_pass"]) == sorted(mine["m_pass"]) and len(ref["m_pass"]) == T
    for p in sorted(ref["m_pass"]):
        assert torch.equal(ref["m_pass"][p], mine["m_pass"][p]), f"T={T}: pass {p} output differs"


SABOTEURS = ["rem_flip_map", "anchor_m0", "mixer_arg_x", "skip_entry", "gate_none",
             "coeff_flip", "swap_g_dk", "whole_rms"]


@pytest.mark.parametrize("variant", SABOTEURS)
def test_sabotage_goes_red(net, tensors, variant):
    """Each wrong-composition hypothesis must BREAK parity — the fence bites."""
    ref = run(net, tensors, 4, "theirs")
    clean = run(net, tensors, 4, "ours")
    assert torch.equal(ref["final"], clean["final"]), "clean baseline broke — fence is inert"
    bad = run(net, tensors, 4, "ours", variant=variant)
    assert not torch.equal(ref["final"], bad["final"]), f"sabotage {variant} did not go RED"
