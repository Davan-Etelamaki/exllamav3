"""Engine HCWorkspaceEntry / HCCrossPassMixer judged against the vendored Strata
oracle (tests/loop_parity/_vendor/strata_layers.py) on REAL carrier tensors at
REAL dimensions (hidden 2560, hc_mult 4, carrier rank 128).

Contract being made REAL here: parity rung ③ — bf16-STORED carriers with FP32
accumulation must satisfy rel_rms <= 5e-3 vs the fp32 reference, strictly > 0,
and strictly better than a naive all-bf16 chain (the bf16-carrier lever).
"""
import copy

import pytest
import torch

from exllamav3.modules.hyperconnection_carriers import (
    HCCrossPassMixer, HCWorkspaceEntry, clamp_slot, pass_slots)
from loop_parity._vendor.strata_layers import (
    HCPreFoldedCrossPassMixer, HCPreFoldedWorkspaceEntry)

pytestmark = pytest.mark.nogpu

REAL_HIDDEN, REAL_HC, REAL_RANK = 2560, 4, 128
REL_TOL = 5e-3          # same fence constant as test_bf16_carrier_parity.py


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    ref = b.double()
    return float(((a.double() - ref).pow(2).mean().sqrt()
                  / ref.pow(2).mean().sqrt().clamp_min(1e-30)))


def _entry_names() -> list[str]:
    return sorted(HCWorkspaceEntry.CONSUMED_NAMES)


def _mixer_names(step: int) -> list[str]:
    return sorted(HCCrossPassMixer.consumed_names(step))


def _load(overlay_dir, names):
    from conftest import load_overlay_tensors
    return load_overlay_tensors(f"{overlay_dir}/alesha_ckpt_final.safetensors", names)


def _poison(module):
    """Buffers arrive dirty — NaN-fill every float buffer BEFORE staging
    and prove the poison landed (else a green parity run could be pre-seeded)."""
    for buf in module.buffers(recurse=True):
        if buf.is_floating_point():
            buf.fill_(float("nan"))
    assert all(bool(torch.isnan(b).any()) for b in module.buffers(recurse=True)
               if b.is_floating_point())


# ── staging algebra: bit-exact vs oracle on real tensors ────────────────────

@pytest.mark.parametrize("p", [1, 2, 3])
def test_entry_bit_exact_vs_oracle_real_tensors(overlay_dir, p):
    pi, ri = pass_slots(p, 4)                       # alesha num_passes=4, T_max 9
    t = _load(overlay_dir, _entry_names())
    ours = HCWorkspaceEntry(REAL_HIDDEN, REAL_HC, REAL_RANK)
    ref = HCPreFoldedWorkspaceEntry(REAL_HIDDEN, REAL_HC, REAL_RANK)
    _poison(ours)
    ours.load_from_ckpt(t, p_idx=pi, rem_idx=ri, per_pass=True)
    ref.load_from_ckpt(t, p_idx=pi, rem_idx=ri, per_pass=True)
    ob, rb = dict(ours.named_buffers()), dict(ref.named_buffers())
    assert set(ob) == set(rb)
    for k in ob:                                 # same names on both sides
        assert torch.equal(ob[k].float(), rb[k]), k
    torch.manual_seed(1234 + p)
    anchor = torch.randn(2, REAL_HC * REAL_HIDDEN)
    s_prev = torch.randn(2, REAL_HC * REAL_HIDDEN)
    out_o, out_r = ours(anchor, s_prev), ref(anchor, s_prev)
    assert torch.equal(out_o, out_r)                 # bit-exact, real dims, real weights
    assert torch.isfinite(out_o).all()               # poison fully overwritten


@pytest.mark.parametrize("step,p", [(0, 1), (7, 2), (15, 3)])
def test_mixer_bit_exact_vs_oracle_real_tensors(overlay_dir, step, p):
    pi, ri = pass_slots(p, 4)
    t = _load(overlay_dir, _mixer_names(step))
    ours = HCCrossPassMixer(REAL_HIDDEN, REAL_HC, REAL_RANK)
    ref = HCPreFoldedCrossPassMixer(REAL_HIDDEN, REAL_HC, REAL_RANK)
    _poison(ours)
    ours.load_from_ckpt(t, step_idx=step, p_idx=pi, rem_idx=ri, per_pass=True)
    ref.load_from_ckpt(t, step_idx=step, p_idx=pi, rem_idx=ri, per_pass=True)
    torch.manual_seed(99 + step)
    x = torch.randn(2, REAL_HC * REAL_HIDDEN)
    m = torch.randn(2, REAL_HC * REAL_HIDDEN)
    assert torch.equal(ours(x, m), ref(x, m))


# ── rung ③: bf16 storage + fp32 accumulation ────────────────────────────────

def _forward_bf16_naive(m, x, second):
    """Naive all-bf16 chain: operands and every intermediate in bf16."""
    if isinstance(m, HCWorkspaceEntry):
        nf = m.norm_s(second.bfloat16()).bfloat16()
        na = m.norm_a(x.bfloat16()).bfloat16()
        import torch as T
        v = x.bfloat16().view(-1, m.hc_mult, m.hidden_size)
        rms = (v.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        s_hat = (nf.view_as(rms.expand_as(v)) * rms).flatten(1)  # approx: ns broadcast
        cat = T.cat([nf, na], dim=-1)
        delta = ((cat.bfloat16() @ m.entry_a_t.bfloat16()) @ m.entry_b_t.bfloat16())
        out = (x.bfloat16() + m.gs_eff.bfloat16() * (s_hat.bfloat16() - x.bfloat16())
               + m.gm_eff.bfloat16() * delta)
        return out.float()
    u = m.norm(second.bfloat16()).bfloat16()
    delta = ((u.bfloat16() @ m.mix_a_t.bfloat16()) @ m.mix_b_t.bfloat16())
    xb = x.bfloat16()
    return (xb + m.dk_eff.bfloat16() * xb + m.g_eff.bfloat16() * delta).float()


def test_rung3_bf16_stored_fp32_accum_real_entry(overlay_dir, alesha_config):
    assert alesha_config["per_pass_conditioning"] is True
    t = _load(overlay_dir, _entry_names())
    fp32 = HCWorkspaceEntry(REAL_HIDDEN, REAL_HC, REAL_RANK)
    fp32.load_from_ckpt(t, p_idx=1, rem_idx=1, per_pass=True)
    bf16 = HCWorkspaceEntry(REAL_HIDDEN, REAL_HC, REAL_RANK, storage_dtype=torch.bfloat16)
    bf16.load_from_ckpt(t, p_idx=1, rem_idx=1, per_pass=True)   # rounds buffers on commit
    for buf in bf16.buffers(recurse=True):                       # storage really halved
        if buf.is_floating_point():
            assert buf.dtype == torch.bfloat16
    torch.manual_seed(7)
    anchor = torch.randn(1, REAL_HC * REAL_HIDDEN)
    s_prev = torch.randn(1, REAL_HC * REAL_HIDDEN)
    ref = fp32(anchor, s_prev)
    stored = bf16(anchor, s_prev)                                # fp32 accumulate inside
    naive = _forward_bf16_naive(bf16, anchor, s_prev)
    r, rn = rel_rms(stored, ref), rel_rms(naive, ref)
    print(f"RUNG3-entry rel_rms(bf16stored+fp32acc)={r:.3e} naive={rn:.3e}")
    assert r <= REL_TOL and r > 0.0 and r < rn


def test_rung3_bf16_stored_fp32_accum_real_mixer(overlay_dir):
    t = _load(overlay_dir, _mixer_names(15))
    fp32 = HCCrossPassMixer(REAL_HIDDEN, REAL_HC, REAL_RANK)
    fp32.load_from_ckpt(t, step_idx=15, p_idx=1, rem_idx=1, per_pass=True)
    bf16 = HCCrossPassMixer(REAL_HIDDEN, REAL_HC, REAL_RANK, storage_dtype=torch.bfloat16)
    bf16.load_from_ckpt(t, step_idx=15, p_idx=1, rem_idx=1, per_pass=True)
    torch.manual_seed(11)
    x = torch.randn(1, REAL_HC * REAL_HIDDEN)
    m = torch.randn(1, REAL_HC * REAL_HIDDEN)
    ref, stored, naive = fp32(x, m), bf16(x, m), _forward_bf16_naive(bf16, x, m)
    r, rn = rel_rms(stored, ref), rel_rms(naive, ref)
    print(f"RUNG3-mixer rel_rms(bf16stored+fp32acc)={r:.3e} naive={rn:.3e}")
    assert r <= REL_TOL and r > 0.0 and r < rn


# ── clamp/slot edge: T=9 saturation probe vs oracle ─────────────────────────

def test_clamp_saturation_matches_oracle():
    from loop_parity._vendor.strata_layers import _clamp_slot
    for idx, n, mx in [(0, 7, None), (6, 7, None), (7, 7, None), (99, 7, None),
                       (-3, 7, None), (5, 7, 3), (9, 7, 3), (9, 7, 0)]:
        assert clamp_slot(idx, n, mx) == _clamp_slot(idx, n, mx), (idx, n, mx)
    assert pass_slots(9, 9) == (8, -1) and pass_slots(1, 9) == (0, 7)
    # T=9 saturation probe: beyond-trained indices PIN to the last trained slot / 0
    assert clamp_slot(pass_slots(9, 9)[0], 7) == 6          # == oracle _clamp_slot(8,7)
    assert clamp_slot(pass_slots(9, 9)[1], 7) == 0


# ── latency fence (CPU regime — GPU numbers pending an on-card run) ───────

def test_latency_fence_cpu(overlay_dir):
    import time
    t = _load(overlay_dir, _entry_names() + _mixer_names(0))
    e = HCWorkspaceEntry(REAL_HIDDEN, REAL_HC, REAL_RANK)
    e.load_from_ckpt(t, p_idx=1, rem_idx=1, per_pass=True)
    mx = HCCrossPassMixer(REAL_HIDDEN, REAL_HC, REAL_RANK)
    mx.load_from_ckpt(t, step_idx=0, p_idx=1, rem_idx=1, per_pass=True)
    a = torch.randn(1, REAL_HC * REAL_HIDDEN)
    s = torch.randn(1, REAL_HC * REAL_HIDDEN)
    torch.manual_seed(3)
    for _ in range(3):                          # warm
        e(a, s); mx(a, s)
    t0 = time.perf_counter()
    for _ in range(50):
        e(a, s); mx(a, s)
    us = (time.perf_counter() - t0) / 50 * 1e6
    print(f"LATENCY-FENCE cpu entry+mixer pair: {us:.0f} us/call (fp32, bs1)")
    assert us < 20000.0                          # generous CPU fence; real fence is pending an on-card run