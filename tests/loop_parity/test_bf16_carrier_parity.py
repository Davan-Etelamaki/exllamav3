"""Falsifier ladder rung ③ — SCAFFOLD for the bf16-carrier parity (the bf16-carrier lever:
"carrier mixers/entries halve to bf16 … mixer FP32 accumulation stays fp32 inside hc_mix").

Stated numerics tolerance (this is the contract, tuned to bf16's 8-bit mantissa):
  * bf16-STORED carrier weights + FP32 accumulation must satisfy
        rel_rms(out_bf16stored - out_fp32) <= 5e-3   (empirical value printed per case;
        bf16 element relative error <= 2^-8 ~= 3.9e-3 before two rank-sum contractions)
  * the error must be STRICTLY POSITIVE (comparison is non-vacuous) and STRICTLY SMALLER
    than a naive all-bf16 compute chain — that gap is the measured justification for
    fp32 accumulation in hc_mix.
  * staging (slot selection/clamp/fold) must remain BIT-EXACT vs the reference regardless
    of the storage dtype decision — dtype is a storage choice, never a semantics change.

When the real WorkspaceEntry/CrossPassMixer modules land in exllamav3/architecture, replace
the our_compose carriers with engine imports; the tolerance constants below are the fence.
"""
import json
import os

import pytest
import torch

from loop_parity import our_compose as oc
from loop_parity._vendor.strata_layers import HCPreFoldedCrossPassMixer, HCPreFoldedWorkspaceEntry

pytestmark = pytest.mark.nogpu

REL_TOL_FP32ACCUM = 5e-3
OVERLAY_DIR = os.environ.get(
    "EXL3_X3_OVERLAY_DIR", "")

HIDDEN, HC_MULT, CARRIER_RANK = 48, 4, 16
REAL_HIDDEN, REAL_HC, REAL_RANK = 2560, 4, 128        # ckpt_final.json hidden 2560 / rank 128


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    ref = b.double()
    return float(((a.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-30)))


def stage_pair(tensors, cls_ref, cls_ours, ctor, load):
    # vendor classes take (hidden_size, hc_count, rank); ours mirror them (hc_mult name)
    ref = cls_ref(*ctor)
    ours = cls_ours(*ctor)
    ref.load_from_ckpt(tensors, per_pass=True, **load)
    ours.stage(tensors, per_pass=True, **load)
    return ref, ours


def stage_bf16_like(module) -> torch.nn.Module:
    """Clone a staged carrier with every FLOAT buffer rounded to bf16 (storage halving);
    forward still promotes to fp32 — our planned bf16-carrier + fp32-accumulate regime."""
    import copy
    m = copy.deepcopy(module)
    for name, buf in list(m.named_buffers()):
        if buf.is_floating_point():
            buf.copy_(buf.to(torch.bfloat16).to(buf.dtype))
        if name.endswith(".weight"):     # norm weights inside submodules
            buf.copy_(buf.to(torch.bfloat16).to(buf.dtype))
    return m


def stage_bf16_compute(module) -> torch.nn.Module:
    """Same storage but forward kept fully in bf16 (naive half-precision chain)."""
    import copy
    m = copy.deepcopy(module).to(torch.bfloat16)
    return m


def naive_bf16_mixer(lo, x, m_prev) -> torch.Tensor:
    """Fully-bf16 delta chain (their fp32_lora_eval=false regime analogue): the matmuls
    themselves happen in bf16 instead of our planned fp32 accumulation inside hc_mix."""
    u = lo.norm(m_prev.float()).to(torch.bfloat16)
    d = (u @ lo.mix_a_t.to(torch.bfloat16)).to(torch.bfloat16).float()
    d = (d.to(torch.bfloat16) @ lo.mix_b_t.to(torch.bfloat16)).to(torch.bfloat16).float()
    xf = x.float()
    return xf + lo.dk_eff.to(torch.bfloat16).float() * xf + lo.g_eff.to(torch.bfloat16).float() * d


@pytest.fixture(scope="module")
def synth():
    t = oc.make_synthetic_tensors(13, HIDDEN, HC_MULT, CARRIER_RANK, 8, 3, 2)
    g = torch.Generator().manual_seed(17)
    x = torch.randn(6, HC_MULT * HIDDEN, generator=g)
    m = torch.randn(6, HC_MULT * HIDDEN, generator=g)
    return t, x, m


def test_bf16_storage_fp32_accum_tolerance_synth(synth):
    tensors, x, m_prev = synth
    stats = []
    ctor = (HIDDEN, HC_MULT, CARRIER_RANK)
    for step in range(3):
        ref, ours = stage_pair(tensors, HCPreFoldedCrossPassMixer, oc.OurCrossPassMixer,
                               ctor, dict(step_idx=step, p_idx=1, rem_idx=2))
        assert torch.equal(ref(x, m_prev), ours(x, m_prev)), "staged parity broke"
        lo = stage_bf16_like(ours)
        out_hi = ours(x, m_prev)
        out_lo = lo(x, m_prev)
        e = rel_rms(out_lo, out_hi)
        assert 0.0 < e <= REL_TOL_FP32ACCUM, f"mixer step {step}: bf16-storage rel_rms {e:.2e}"
        e_naive = rel_rms(naive_bf16_mixer(lo, x, m_prev), out_hi)
        assert e < e_naive, f"fp32-accum saves nothing: {e:.2e} vs naive bf16 {e_naive:.2e}"
        stats.append((step, e, e_naive))
    entry_ref, entry_ours = stage_pair(tensors, HCPreFoldedWorkspaceEntry, oc.OurWorkspaceEntry,
                                       ctor, dict(p_idx=2, rem_idx=1))
    assert torch.equal(entry_ref(m_prev, x), entry_ours(m_prev, x))
    e_lo = rel_rms(stage_bf16_like(entry_ours)(m_prev, x), entry_ours(m_prev, x))
    assert 0.0 < e_lo <= REL_TOL_FP32ACCUM
    print("[bf16-synth] mixer rel_rms(fp32acc, naive) per step:", stats, "| entry:", e_lo)


# ---- real overlay staging (header-lazy load; CPU-only per task) -------------------------

_has_overlay = os.path.isfile(os.path.join(OVERLAY_DIR, "alesha_ckpt_final.safetensors"))
pytestmark_real = pytest.mark.skipif(not _has_overlay, reason=f"X3 overlay absent: {OVERLAY_DIR}")


def _load_overlay_names():
    from safetensors import safe_open
    wanted = ([f"workspace_entry.{k}" for k in
               ("entry_a", "entry_b", "g_state_base", "g_mix_base", "g_state_pass", "g_state_rem",
                "g_mix_pass", "g_mix_rem", "norm_s.weight", "norm_a.weight")]
              + [f"core_steps.{s}.mixer.{k}" for s in (0, 15) for k in
                 ("mix_a", "mix_b", "gamma", "delta_kappa", "gamma_pass", "gamma_rem",
                  "dkappa_pass", "dkappa_rem", "norm.weight")]
              + [f"core_steps.0.layer.linear_attn.in_proj_qkv.{k}" for k in
                 ("lora_a", "lora_b", "pass_delta", "rem_delta")])
    census = json.load(open(os.path.join(OVERLAY_DIR, "alesha_ckpt_final_tensors.json")))["tensors"]
    out = {}
    with safe_open(os.path.join(OVERLAY_DIR, "alesha_ckpt_final.safetensors"), framework="pt") as f:
        for n in wanted:
            assert n in census, f"{n} not in the 863-name overlay census"
            t = f.get_tensor(n).float()
            assert list(t.shape) == list(census[n]["shape"]), f"{n} shape drift vs census"
            out[n] = t
    assert len(out) == len(wanted) and len(wanted) >= 29, "overlay staging grid must be non-empty"
    return out, census


@pytest.mark.skipif(not _has_overlay, reason=f"X3 overlay absent: {OVERLAY_DIR}")
def test_real_overlay_staging_bit_exact_and_bf16_tolerance():
    tensors, census = _load_overlay_names()
    g = torch.Generator().manual_seed(23)
    hc_hidden = REAL_HC * REAL_HIDDEN
    a = torch.randn(2, hc_hidden, generator=g) * 0.1
    s = torch.randn(2, hc_hidden, generator=g) * 0.1
    T = 4                                                  # alesha ckpt_final.json num_passes
    for p in (1, 2, 3):
        pk, rk = p - 1, T - 1 - p
        eref = HCPreFoldedWorkspaceEntry(REAL_HIDDEN, REAL_HC, REAL_RANK)
        eref.load_from_ckpt(tensors, p_idx=pk, rem_idx=rk, per_pass=True)
        emine = oc.OurWorkspaceEntry(REAL_HIDDEN, REAL_HC, REAL_RANK)
        emine.stage(tensors, p_idx=pk, rem_idx=rk)
        assert torch.equal(eref(a, s), emine(a, s)), f"real entry parity broke at p={p}"
        e_lo = rel_rms(stage_bf16_like(emine)(a, s), emine(a, s))
        assert 0.0 < e_lo <= REL_TOL_FP32ACCUM, f"real entry bf16 rel_rms {e_lo:.2e} at p={p}"
        for step in (0, 15):
            mref = HCPreFoldedCrossPassMixer(REAL_HIDDEN, REAL_HC, REAL_RANK)
            mref.load_from_ckpt(tensors, step_idx=step, p_idx=pk, rem_idx=rk, per_pass=True)
            mmine = oc.OurCrossPassMixer(REAL_HIDDEN, REAL_HC, REAL_RANK)
            mmine.stage(tensors, step_idx=step, p_idx=pk, rem_idx=rk)
            assert torch.equal(mref(a, s), mmine(a, s)), f"real mixer parity broke step {step} p={p}"
            e2 = rel_rms(stage_bf16_like(mmine)(a, s), mmine(a, s))
            assert 0.0 < e2 <= REL_TOL_FP32ACCUM, f"real mixer bf16 rel_rms {e2:.2e}"
            if (p, step) == (2, 15):
                print(f"[bf16-real] entry p{p}: {e_lo:.3e}  mixer step{step} p{p}: {e2:.3e}")
    pref = "core_steps.0.layer.linear_attn.in_proj_qkv"
    from loop_parity._vendor.strata_layers import fold_lora_pair
    theirs = fold_lora_pair(tensors, pref, lora_alpha=32.0, p_idx=1, rem_idx=2,
                            per_pass=True, dtype=torch.float32)
    ours = oc.fold_lora_pair_ours(tensors, pref, lora_alpha=32.0, p_idx=1, rem_idx=2, per_pass=True)
    assert theirs is not None and ours is not None
    assert torch.equal(theirs[0], ours[0]) and torch.equal(theirs[1], ours[1]), \
        "real in_proj_qkv rank-16 fold mismatch (GDN linear target)"
