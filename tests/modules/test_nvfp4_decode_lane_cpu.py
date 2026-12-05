# CPU-side checks for the NVFP4 decode lane:
#   1. the arithmetic f16 bit-assembly lattice decoder formula, bit-identical to the
#      cache/nvfp4 reference decoder over all 256 packed byte codes;
#   2. the lane eligibility gate (nvfp4_online_supported) decline matrix;
#   3. dispatch's online branch, with the _NVFP4_ONLINE_PORT toggle monkey-flipped on,
#      actually routes packed uint8 pages + E4M3 scales into the fp8 pool (never the
#      fp16 staging pool), and the toggle default stays False.
# The GPU correctness + latency checks live in
# tests/kernels/attention/test_nvfp4_decode_lane_gpu.py (module-skips without CUDA).
import types

import pytest
import torch
from pytest import mark

from exllamav3.cache.nvfp4 import nvfp4_dequantize
from exllamav3.modules.attention_fn import dispatch as dispatch_mod
from exllamav3.modules.attention_fn.common import AttnArgs
from exllamav3.modules.attention_fn.triton_paged import (
    fn_nvfp4_paged_decode,
    nvfp4_lane_stats,
    nvfp4_online_supported,
)

pytestmark = mark.nogpu

LATTICE = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}


def _lattice_f16(codes: torch.Tensor) -> torch.Tensor:
    """CPU mirror of triton_paged._nvfp4_dq_codes with scale 1: f16 bit-pattern assembly
    of the E2M1 lattice (the kernel's decoder formula, exercised here without CUDA)."""
    m = codes & 7
    bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
    bits = torch.where(m == 1, torch.full_like(m, 0x3800), bits)
    bits = torch.where(m == 0, torch.zeros_like(m), bits)
    bits = bits ^ ((codes >> 3) << 15)
    return bits.to(torch.int16).view(torch.float16)


def test_lattice_decoder_bit_exact_all_256_codes():
    packed = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(1, 1, 1, 256)  # every byte value = every (lo,hi) nibble pair
    scales = torch.ones(1, 1, 1, 32, dtype=torch.float8_e4m3fn)
    ref = nvfp4_dequantize(packed, scales).view(-1)             # reference cascade decoder
    codes = packed.to(torch.int32).view(-1)
    lo = codes & 15                                             # nibbles exactly as the reference unpacks them
    hi = codes >> 4
    mine = torch.stack((_lattice_f16(lo), _lattice_f16(hi)), dim=-1).flatten()   # 256 bytes = 512 elements
    assert mine.shape == ref.shape
    assert torch.equal(mine, ref), "bit-assembly lattice != reference cascade dequant"
    # positive control: the comparison must cover the whole lattice, not zeros
    mags = {abs(float(v)) for v in mine.tolist()}
    assert mags == LATTICE, f"decoder exercised magnitudes {sorted(mags)}, expected {sorted(LATTICE)}"
    # 224 = the 7 strictly-negative nibbles (9..15) × 32 occurrences each; nibble 8 decodes to
    # -0.0, which is not < 0, and the unsigned nibbles 0..7 never flip
    assert sum(1 for v in mine.tolist() if v < 0) == 224, "sign nibble must flip exactly the nonzero negative codes"


def test_lattice_decoder_scaled_matches_reference():
    # non-unit e4m3 scales: the f16 lattice value times the exact e4m3->f16 scale must
    # reproduce the reference product bit-for-bit (no rounding: <= 7 significant bits)
    g = torch.Generator().manual_seed(7)
    packed = torch.randint(0, 256, (1, 1, 32, 64), generator=g, dtype=torch.int32).to(torch.uint8)
    scales = torch.randint(0, 120, (1, 1, 32, 8), generator=g, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn)
    ref = nvfp4_dequantize(packed, scales)
    lo = packed.to(torch.int32) & 15
    hi = (packed.to(torch.int32) >> 4) & 15
    vals = torch.stack((_lattice_f16(lo), _lattice_f16(hi)), dim=-1)     # (..., 64, 2)
    sc = scales.to(torch.float16).repeat_interleave(16, dim=-1)                  # (..., 64*2)
    mine = (vals.flatten(-2) * sc)
    assert torch.equal(mine, ref), "scaled lattice decode != reference at e4m3 scales"


def _good_args(**over) -> AttnArgs:
    bsz, q_len, q_heads, kv_heads, dim = 1, 1, 4, 2, 128
    f = dict(
        q=torch.zeros(bsz, q_len, q_heads, dim, dtype=torch.float16),
        k=torch.zeros(bsz, q_len, kv_heads, dim, dtype=torch.float16),
        v=torch.zeros(bsz, q_len, kv_heads, dim, dtype=torch.float16),
        k_cache=torch.zeros(4, 64, kv_heads, dim // 2, dtype=torch.uint8),
        v_cache=torch.zeros(4, 64, kv_heads, dim // 2, dtype=torch.uint8),
        block_table=torch.zeros(bsz, 4, dtype=torch.int32),
        cache_seqlens=torch.tensor([5], dtype=torch.int32),
        causal=True, sm_scale=0.1, num_q_heads=q_heads, num_kv_heads=kv_heads,
        q_len=q_len, dim=dim, bsz=bsz, kv_len=5, max_seqlen=5,
        window_size=None, softcap=0.0, cu_seqlens=None,
        k_scales=torch.zeros(4, 64, kv_heads, dim // 16, dtype=torch.float8_e4m3fn),
        v_scales=torch.zeros(4, 64, kv_heads, dim // 16, dtype=torch.float8_e4m3fn),
    )
    f.update(over)
    return AttnArgs(**f)


def test_gate_accepts_eligible_call():
    assert nvfp4_online_supported(_good_args())


@mark.parametrize("mutate", [
    lambda a: a._replace(k_cache=a.k_cache.to(torch.float16)),      # not packed uint8
    lambda a: a._replace(v_cache=a.v_cache.to(torch.float16)),
    lambda a: a._replace(k_scales=None),                             # no scale plane
    lambda a: a._replace(v_scales=None),
    lambda a: a._replace(q=a.q.to(torch.bfloat16)),                  # bf16 engine band
    lambda a: a._replace(q_len=17, q=a.q[:, :17].expand(1, 17, 4, 128).contiguous()),  # online band ceiling
    lambda a: a._replace(dim=96),                                   # G=6 not pow2
    lambda a: a._replace(cu_seqlens=torch.tensor([0, 1], dtype=torch.int32)),           # varlen
    lambda a: a._replace(k=a.k.transpose(1, 2).transpose(1, 2)[:, :], q_cache=(a.q, a.q, a.q, a.q, 4, 4)),
])
def test_gate_declines(mutate):
    args = mutate(_good_args())
    assert not nvfp4_online_supported(args)
    assert fn_nvfp4_paged_decode(args) is None


def test_gate_declines_noncontiguous_append():
    k = torch.zeros(1, 2, 2, 128, dtype=torch.float16).transpose(1, 2)   # non-contiguous
    args = _good_args(k=k, v=k.clone(), q_len=2, q=torch.zeros(1, 2, 4, 128, dtype=torch.float16))
    assert not k.is_contiguous()
    assert not nvfp4_online_supported(args)


def test_toggle_default_off_and_stats_exist():
    assert dispatch_mod._NVFP4_ONLINE_PORT is False, "lane gate must default off until GPU validation"
    assert isinstance(nvfp4_lane_stats(), dict) and set(nvfp4_lane_stats()) == {"served", "declined"}


def test_online_branch_routes_packed_pages_when_flag_on():
    # behavior with the toggle monkey-flipped on: the fp8 pool must see packed uint8 pages
    # + E4M3 scales (the online route), NOT the fp16 staging pool. The lane itself declines
    # CPU tensors only inside the kernel wrapper (CUDA check), past the eligibility gate.
    from exllamav3.cache.nvfp4 import CacheLayer_nvfp4, PAGE_SIZE
    attn = types.SimpleNamespace(num_kv_heads=2, head_dim=128)
    layer = CacheLayer_nvfp4(None, attn, 0, PAGE_SIZE * 4)
    layer.alloc(torch.device("cpu"))
    seen = []

    def rec(args):
        seen.append((args.k_cache.dtype if args.k_cache is not None else None,
                     args.k_scales is not None and args.v_scales is not None))
        return None

    saved = (dispatch_mod._NVFP4_ONLINE_PORT, dispatch_mod._fns_fp8, dispatch_mod.attn_fns)
    try:
        dispatch_mod._NVFP4_ONLINE_PORT = True
        dispatch_mod._fns_fp8 = [rec]
        dispatch_mod.attn_fns = [rec]
        q = torch.randn(1, 1, 4, 128, dtype=torch.float16)
        k = torch.randn(1, 1, 2, 128, dtype=torch.float16)
        v = torch.randn(1, 1, 2, 128, dtype=torch.float16)
        try:
            dispatch_mod.attn_dispatch(
                q=q, k=k, v=v, cache=layer, cache_idx=0, causal=True,
                block_table=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
                cache_seqlens=torch.tensor([5], dtype=torch.int32),
            )
        except Exception as exc:
            # the real lane reaches the CUDA tensor check (proof of the online route), or
            # the pool exhausts with the recorder-only setup; anything else is a regression
            if "CUDA tensor" not in str(exc) and "No matching attention function" not in str(exc):
                raise
    finally:
        (dispatch_mod._NVFP4_ONLINE_PORT, dispatch_mod._fns_fp8, dispatch_mod.attn_fns) = saved

    assert seen, "no candidate ever saw the call — the probe did not land"
    assert seen[0] == (torch.uint8, True), f"online branch did not route packed pages+scales: {seen[0]}"