from __future__ import annotations
import os
from typing_extensions import override
import torch
from ..constants import PAGE_SIZE
from ..util import tensor as utensor
from ..util.tensor import host_values
from .cache import CacheLayer
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..modules import Attention
    from ..model import Model, Config
import numpy as np
import triton
import triton.language as tl


_DEV_CAP_SM120: dict[int, bool] = {}


def _is_sm120(device) -> bool:
    """Return True when `device` is a CUDA GPU with compute capability >= 12.0."""
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DEV_CAP_SM120.get(idx)
    if cached is None:
        try:
            cached = torch.cuda.get_device_capability(idx) >= (12, 0)
        except Exception:
            cached = False
        _DEV_CAP_SM120[idx] = cached
    return cached


def _nvfp4_fast_dq() -> bool:
    return os.environ.get("EXL3_NVFP4_FAST_DQ", "0") == "1"


def _nvfp4_fast_update() -> bool:
    return os.environ.get("EXL3_NVFP4_FAST_UPDATE", "0") == "1"


def _nvfp4_fast_q() -> bool:
    return os.environ.get("EXL3_NVFP4_FAST_Q", "0") == "1"


def _nvfp4_update_warps() -> int:
    try:
        w = int(os.environ.get("EXL3_NVFP4_UPDATE_WARPS", "4"))
    except ValueError:
        return 4
    return w if w in (2, 4) else (2 if w < 3 else 4)


def _nvfp4_stage_fp8() -> bool:
    return os.environ.get("EXL3_NVFP4_STAGE_FP8", "0") == "1" and hasattr(torch, "float8_e4m3fn")


def _sealkv_enabled() -> bool:
    return os.environ.get("EXL3_SEALKV", "0") == "1"


def _sealkv_tail_pages() -> int:
    try:
        return max(1, int(os.environ.get("EXL3_SEALKV_TAIL_PAGES", "1")))
    except ValueError:
        return 1


def _nvfp4_quant_consts(device) -> dict:
    fast_q = _nvfp4_fast_q()
    return {
        "FAST_Q": fast_q,
        "USE_CVT_E2M1": fast_q and _is_sm120(device),
        "num_warps": _nvfp4_update_warps(),
    }


# Register-LUT E2M1 dequant via prmt.b32 (high byte of f16 magnitudes: 0, .5, 1, 1.5, 2, 3, 4, 6).
_NVFP4_PRMT_ASM = tl.constexpr("""
{
.reg .b32 cc, aa, bb, dd, ss, v1, v2;
.reg .b16 l1, h2;
mov.u32 cc, $2;
mov.u32 aa, 0x3E3C3800;
mov.u32 bb, 0x46444240;
and.b32 ss, cc, 7;
prmt.b32 dd, aa, bb, ss;
shl.b32 v1, dd, 8;
and.b32 dd, cc, 8;
shl.b32 dd, dd, 12;
xor.b32 v1, v1, dd;
shr.u32 ss, cc, 4;
and.b32 ss, ss, 7;
prmt.b32 dd, aa, bb, ss;
shl.b32 v2, dd, 8;
and.b32 dd, cc, 0x80;
shl.b32 dd, dd, 8;
xor.b32 v2, v2, dd;
mov.b32 {l1, h2}, v1;
mov.b16 $0, l1;
mov.b32 {l1, h2}, v2;
mov.b16 $1, l1;
}
""")

# SM120a hardware E2M1x2 -> F16x2 conversion (low byte holds low/high nibble pair).
_NVFP4_CVT_E2M1_ASM = tl.constexpr("""
{
.reg .b8 b0, b1;
.reg .b16 ht, h0, h1;
.reg .b32 r0;
cvt.u16.u32 ht, $2;
mov.b16 {b0, b1}, ht;
cvt.rn.f16x2.e2m1x2 r0, b0;
mov.b32 {h0, h1}, r0;
mov.b16 $0, h0;
mov.b16 $1, h1;
}
""")

# SM120a hardware F32 pair -> packed E2M1x2 byte ($1=even/low nibble, $2=odd/high nibble).
_NVFP4_CVT_Q_E2M1_ASM = tl.constexpr("""
{
.reg .b8 b0;
.reg .b16 h0;
cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;
mov.b16 h0, {b0, 0};
cvt.u32.u16 $0, h0;
}
""")


@triton.jit
def _nvfp4_dq_elem(codes, scale):
    # codes int32 nibbles -> fp32 values, matching nvfp4_dequantize exactly: magnitudes
    # {0,.5,1,1.5,2,3,4,6} are exact in f16, sign flip exact, so the single f32 product
    # rounds to the same f16 as torch's f16 multiply
    idx = codes & 7
    ge = ((idx >= 1).to(tl.float32) + (idx >= 2).to(tl.float32) + (idx >= 3).to(tl.float32)
          + (idx >= 4).to(tl.float32)) * 0.5 + (idx == 5).to(tl.float32) \
         + (idx == 6).to(tl.float32) * 2.0 + (idx == 7).to(tl.float32) * 4.0
    return ge * tl.where(((codes >> 3) & 1) == 1, -1.0, 1.0) * scale


@triton.jit
def _nvfp4_dq_byte_prmt(byte_i32, scale_f32, USE_CVT_E2M1: tl.constexpr = False):
    """Dequantize packed E2M1 bytes (int32) to interleaved fp32 elements via prmt.b32 or cvt.e2m1x2."""
    if USE_CVT_E2M1:
        vlo, vhi = tl.inline_asm_elementwise(
            _NVFP4_CVT_E2M1_ASM, "=h,=h,r", [byte_i32],
            dtype = (tl.float16, tl.float16), is_pure = True, pack = 1,
        )
    else:
        vlo, vhi = tl.inline_asm_elementwise(
            _NVFP4_PRMT_ASM, "=h,=h,r", [byte_i32],
            dtype = (tl.float16, tl.float16), is_pure = True, pack = 1,
        )
    return tl.interleave(vlo.to(tl.float32) * scale_f32, vhi.to(tl.float32) * scale_f32)


@triton.jit
def _nvfp4_dq_elem_fast(byte_i32, scale_f32, USE_CVT_E2M1: tl.constexpr = False):
    return _nvfp4_dq_byte_prmt(byte_i32, scale_f32, USE_CVT_E2M1)


@triton.jit
def _nvfp4_bulk_dequant_kernel(
        k4_ptr, ks_ptr, v4_ptr, vs_ptr, ok_ptr, ov_ptr, bt_ptr, cs_ptr,
        extra, stride_bt_b, starts_ptr,
        k_mean_ptr, k_fp16_ptr, v_fp16_ptr, fp16_slot_ptr,
        H: tl.constexpr, HALF: tl.constexpr, HSC: tl.constexpr, FULL: tl.constexpr,
        PAGE: tl.constexpr, ROWS: tl.constexpr, SPLITS: tl.constexpr,
        FAST_DQ: tl.constexpr = False, USE_CVT_E2M1: tl.constexpr = False,
        OUT_FP8: tl.constexpr = False, HAS_SEALKV: tl.constexpr = False):
    # One program per (sequence, page, row-slab): dequantizes ROWS rows of one physical
    # page of K and V into the contiguous staging pool. Whole pages are staged, including
    # rows past the sequence length in the last page; attention masks those rows via
    # cache_seqlens.
    b = tl.program_id(0)
    j = tl.program_id(1)
    eff = tl.load(cs_ptr + b).to(tl.int32) + extra
    if j >= (eff + PAGE - 1) // PAGE:
        return
    base = tl.load(starts_ptr + b).to(tl.int32)
    phys = tl.load(bt_ptr + b * stride_bt_b + j).to(tl.int64)
    slot = base + j
    r_lo = tl.program_id(2) * (PAGE // SPLITS)
    rows = tl.arange(0, ROWS)
    hs = tl.arange(0, H)
    cb = tl.arange(0, HALF)
    cq = tl.arange(0, HSC)
    cf = tl.arange(0, FULL)

    if HAS_SEALKV:
        fp16_slot = tl.load(fp16_slot_ptr + phys).to(tl.int32)
        if fp16_slot >= 0:
            for rr in range(0, PAGE // SPLITS, ROWS):
                r0 = r_lo + rr
                src_fp16 = ((fp16_slot.to(tl.int64) * PAGE + r0 + rows)[:, None, None] * (H * FULL)
                            + hs[None, :, None] * FULL + cf[None, None, :])
                dst_tok = (slot.to(tl.int64) * PAGE + r0) + rows
                dst = dst_tok[:, None, None] * (H * FULL) + hs[None, :, None] * FULL + cf[None, None, :]
                kf = tl.load(k_fp16_ptr + src_fp16)
                vf = tl.load(v_fp16_ptr + src_fp16)
                if OUT_FP8:
                    tl.store(ok_ptr + dst, kf.to(tl.float8e4nv))
                    tl.store(ov_ptr + dst, vf.to(tl.float8e4nv))
                else:
                    tl.store(ok_ptr + dst, kf.to(tl.float16))
                    tl.store(ov_ptr + dst, vf.to(tl.float16))
            return
        km = tl.load(k_mean_ptr + phys * (H * FULL) + hs[:, None] * FULL + cf[None, :]).to(tl.float32)

    for rr in range(0, PAGE // SPLITS, ROWS):
        r0 = r_lo + rr
        tok = (phys * PAGE + r0).to(tl.int64) + rows
        dst_tok = (slot.to(tl.int64) * PAGE + r0) + rows
        src = tok[:, None, None] * (H * HALF) + hs[None, :, None] * HALF + cb[None, None, :]
        src_s = tok[:, None, None] * (H * HSC) + hs[None, :, None] * HSC + cq[None, None, :]
        dst = dst_tok[:, None, None] * (H * FULL) + hs[None, :, None] * FULL + cf[None, None, :]
        kb = tl.load(k4_ptr + src).to(tl.int32)
        vb = tl.load(v4_ptr + src).to(tl.int32)
        ksc = tl.reshape(tl.broadcast_to(tl.load(ks_ptr + src_s).to(tl.float32)[:, :, :, None],
                                         (ROWS, H, HSC, 8)), (ROWS, H, HALF))
        vsc = tl.reshape(tl.broadcast_to(tl.load(vs_ptr + src_s).to(tl.float32)[:, :, :, None],
                                         (ROWS, H, HSC, 8)), (ROWS, H, HALF))
        if FAST_DQ:
            ko = _nvfp4_dq_byte_prmt(kb, ksc, USE_CVT_E2M1)
            vo = _nvfp4_dq_byte_prmt(vb, vsc, USE_CVT_E2M1)
        else:
            ko = tl.interleave(_nvfp4_dq_elem(kb & 15, ksc), _nvfp4_dq_elem((kb >> 4) & 15, ksc))
            vo = tl.interleave(_nvfp4_dq_elem(vb & 15, vsc), _nvfp4_dq_elem((vb >> 4) & 15, vsc))
        if HAS_SEALKV:
            ko = ko + km[None, :, :]
        if OUT_FP8:
            tl.store(ok_ptr + dst, ko.to(tl.float8e4nv))
            tl.store(ov_ptr + dst, vo.to(tl.float8e4nv))
        else:
            tl.store(ok_ptr + dst, ko.to(tl.float16))
            tl.store(ov_ptr + dst, vo.to(tl.float16))

# NVFP4 element format: E2M1 (1 sign, 2 exp, 1 mantissa), 16 levels
#   code: [s | 2 exp bits | 1 mantissa bit]; positive magnitudes by idx (code & 7):
#   0:0  1:0.5  2:1  3:1.5  4:2  5:3  6:4  7:6
# Block scale: one E4M3 per 16 elements = amax/6 (clamped to E4M3 range). Two 4-bit
# codes per uint8 byte, low nibble = even element index (RadixArk NVFP4 checkpoint
# layout).

_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)   # nearest-level boundaries


def nvfp4_quantize(x: torch.Tensor):
    """fp16/bf16 [..., G] with G % 16 == 0 -> (packed uint8 [..., G//2], scales e4m3 [..., G//16])"""
    x = x.half()
    g = x.shape[-1]
    xg = x.reshape(*x.shape[:-1], g // 16, 16)
    amax = xg.abs().amax(dim = -1, keepdim = True)
    scale = (amax / 6.0).clamp(max = 448.0).to(torch.float8_e4m3fn)
    sc = scale.half()                                     # decoded scale
    t = (xg / torch.where(sc == 0, torch.ones_like(sc), sc)).abs().clamp(max = 6.0)
    idx = torch.zeros_like(t, dtype = torch.uint8)
    for b in _E2M1_BOUNDS:
        idx += (t > b).to(torch.uint8)
    codes = idx | ((xg < 0).to(torch.uint8) << 3)
    codes = codes.reshape(*x.shape[:-1], g)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.contiguous(), scale.squeeze(-1).contiguous()


def nvfp4_dequantize(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Inverse of nvfp4_quantize -> fp16 [..., G]"""
    codes_lo = (packed & 0xF).to(torch.uint8)
    codes_hi = (packed >> 4).to(torch.uint8)
    codes = torch.stack((codes_lo, codes_hi), dim = -1).flatten(-2)
    idx = codes & 7
    sgn = (codes >> 3).half()
    t = idx.half()
    mag = torch.zeros_like(t)
    for i, v in enumerate((0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)):
        mag += torch.where(idx == i + 1, torch.full_like(t, v), torch.zeros_like(t))
    g = codes.shape[-1]
    sc = scales.half().repeat_interleave(16, dim = -1)   # [.., G/16] -> [.., G]
    val = mag * torch.where(sgn > 0, torch.full_like(mag, -1.0), torch.ones_like(mag))
    return (val * sc).contiguous()


@triton.jit
def _nvfp4_quant_pack_row(x, G: tl.constexpr, FAST_Q: tl.constexpr, USE_CVT_E2M1: tl.constexpr):
    """Quantize a (G, 16) fp16 tile into packed uint8 (G, 8) and E4M3 scales (G,)."""
    amax = tl.max(tl.abs(x), axis = 1)
    scl = tl.minimum((amax.to(tl.float32) / 6.0).to(tl.float16).to(tl.float32), 448.0).to(tl.float8e4nv)
    sc16 = scl.to(tl.float16).to(tl.float32)
    den = tl.where(sc16 == 0.0, 1.0, sc16)
    if FAST_Q and USE_CVT_E2M1:
        xf = x.to(tl.float32) / den[:, None]
        x_lo, x_hi = tl.split(tl.reshape(xf, (G, 8, 2)))
        packed = tl.inline_asm_elementwise(
            _NVFP4_CVT_Q_E2M1_ASM, "=r,f,f", [x_lo, x_hi],
            dtype = tl.int32, is_pure = True, pack = 1,
        ).to(tl.uint8)
        return packed, scl
    vq = tl.minimum(tl.abs(x.to(tl.float32) / den[:, None]), 6.0).to(tl.float16).to(tl.float32)
    if FAST_Q:
        # Branchless 3-step binary search over _E2M1_BOUNDS, bit-identical to the 7-step loop.
        b2 = vq > 1.75
        b1 = vq > tl.where(b2, 3.5, 0.75)
        b0 = vq > tl.where(b2, tl.where(b1, 5.0, 2.5), tl.where(b1, 1.25, 0.25))
        idx = (b2.to(tl.uint8) << 2) | (b1.to(tl.uint8) << 1) | b0.to(tl.uint8)
    else:
        idx = tl.zeros((G, 16), dtype = tl.uint8)
        for bb in tl.static_range(7):
            bd = tl.where(bb == 0, 0.25, tl.where(bb == 1, 0.75, tl.where(bb == 2, 1.25,
                 tl.where(bb == 3, 1.75, tl.where(bb == 4, 2.5, tl.where(bb == 5, 3.5, 5.0))))))
            idx += (vq > bd).to(tl.uint8)
    code = idx | ((x < 0).to(tl.uint8) << 3)
    lo, hi = tl.split(tl.reshape(code, (G, 8, 2)))
    return (lo | (hi << 4)), scl


@triton.jit
def _nvfp4_quant_append_kernel(
        k_ptr, v_ptr, bk_ptr, bs_ptr, bv_ptr, vs_ptr, bt_ptr, cs_ptr,
        L, stride_bt_b,
        H: tl.constexpr, G: tl.constexpr,   # kv heads; groups of 16 per head (head_dim = 16 * G)
        PAGE: tl.constexpr,
        FAST_Q: tl.constexpr = False, USE_CVT_E2M1: tl.constexpr = False):
    # One program per (sequence, token): quantizes one new K/V row to NVFP4 (E2M1 codes +
    # E4M3 scale per 16) and scatters it into its physical page. Mirrors nvfp4_quantize and
    # the update_kv scatter op-for-op (including the f16 rounding of the /6 scale before
    # the e4m3 cast) so packed bytes and scales are bit-identical to the Python reference;
    # cache_seqlens/block_table are read on-device — no host syncs, no eager-op swarm.
    pid = tl.program_id(0)
    b = pid // L
    t = pid % L
    pos = tl.load(cs_ptr + b).to(tl.int32) + t
    page = pos // PAGE
    off = pos % PAGE
    phys = tl.load(bt_ptr + b * stride_bt_b + page).to(tl.int64)
    dst = (phys * PAGE + off).to(tl.int64)
    cg = tl.arange(0, G)
    c16 = tl.arange(0, 16)
    c8 = tl.arange(0, 8)
    for hh in tl.static_range(H):
        src = ((b * L + t).to(tl.int64) * H + hh) * (G * 16) + cg[:, None] * 16 + c16[None, :]
        x = tl.load(k_ptr + src).to(tl.float16)
        kp, scl = _nvfp4_quant_pack_row(x, G, FAST_Q, USE_CVT_E2M1)
        tl.store(bk_ptr + dst * (H * G * 8) + hh * (G * 8) + cg[:, None] * 8 + c8[None, :], kp)
        tl.store(bs_ptr + dst * (H * G) + hh * G + cg, scl)
        x = tl.load(v_ptr + src).to(tl.float16)
        vp, scl = _nvfp4_quant_pack_row(x, G, FAST_Q, USE_CVT_E2M1)
        tl.store(bv_ptr + dst * (H * G * 8) + hh * (G * 8) + cg[:, None] * 8 + c8[None, :], vp)
        tl.store(vs_ptr + dst * (H * G) + hh * G + cg, scl)


_stage_pools: dict = {}

# Persistent staging pool budget: fraction of the device's total VRAM that the cached
# pools may hold at most, counted per (device, kv-shape) key. None removes the bound.
_STAGE_POOL_BUDGET_FRACTION = 1.0 / 8.0


def _stage_pool_ceiling_pages(device, h: int, half_d: int, dtype: torch.dtype = torch.float16):
    """Upper bound in pages for the persistent pool of one (device, kv-shape) key, or
    None when the bound is disabled or device properties are unavailable."""
    frac = _STAGE_POOL_BUDGET_FRACTION
    if frac is None:
        return None
    try:
        total_bytes = torch.cuda.get_device_properties(torch.device(device).index or 0).total_memory \
            if torch.cuda.is_available() else None
    except Exception:
        total_bytes = None
    if not total_bytes:
        return None
    elem_bytes = 1 if dtype == getattr(torch, "float8_e4m3fn", None) else torch.finfo(dtype).bits // 8
    page_bytes = 2 * PAGE_SIZE * h * (half_d * 2) * elem_bytes
    return int(frac * total_bytes) // page_bytes


def _stage_pool(total: int, h: int, half_d: int, device, dtype: torch.dtype = torch.float16) -> tuple:
    # Cached staging pool: reused across calls keyed by (device, kv-shape[, dtype])
    # instead of a fresh torch.empty per attention layer per pass, sized from the allocation
    # site's own total and zero-initialised on every (re)allocation so a reused pool
    # never arrives dirty. Growth policy: geometric doubling, capped at the budget share
    # of device VRAM; a request above the cap stages through per-call buffers instead of
    # growing the persistent pool.
    """Return (ks_pool, vs_pool) with at least `total` pages of (PAGE_SIZE, h, half_d*2) `dtype`."""
    key = (str(device), h, half_d) if dtype == torch.float16 else (str(device), h, half_d, dtype)
    cap, ks_p, vs_p = _stage_pools.get(key, (0, None, None))
    if cap < total:
        ceiling = _stage_pool_ceiling_pages(device, h, half_d, dtype)
        if ceiling is not None and total > ceiling:
            ks_p = torch.zeros((total, PAGE_SIZE, h, half_d * 2), dtype = dtype, device = device)
            vs_p = torch.zeros_like(ks_p)
            return ks_p, vs_p
        cap = min(max(total, 2 * cap), ceiling) if ceiling is not None else max(total, 2 * cap)
        # Release the previous pair before allocating the grown one so a resize peaks at
        # the new size, not at the sum of old plus new.
        _stage_pools.pop(key, None)
        del ks_p, vs_p
        ks_p = torch.zeros((cap, PAGE_SIZE, h, half_d * 2), dtype = dtype, device = device)
        vs_p = torch.zeros_like(ks_p)
        _stage_pools[key] = (cap, ks_p, vs_p)
    return ks_p, vs_p


def _wj1_dev_maps(cache_seqlens: torch.Tensor, extra: int, wide: int,
                  return_starts: bool = False) -> tuple:
    # Device-side page arithmetic: page counts, cumulated slot starts and the remapped
    # block_table computed entirely on the tensor's own device — no host read of
    # cache_seqlens. Equivalent to the Python comprehension + arange loop (same
    # floor-then-min-1 clamp, same slot order, same zero padding), pinned by
    # tests/cache/test_nvfp4_stage_range_wj1.py.
    """cache_seqlens (1-D CUDA int tensor) -> (nb int32, bt_stage int32 (bsz, wide)[, starts int32])."""
    nb = ((cache_seqlens + extra + PAGE_SIZE - 1) // PAGE_SIZE).clamp_(min = 1).to(torch.int32)
    starts = torch.cumsum(nb, 0, dtype = torch.int32) - nb
    cols = torch.arange(wide, device = nb.device, dtype = torch.int32)
    bt_stage = torch.where(cols[None, :] < nb[:, None],
                           starts[:, None] + cols[None, :],
                           torch.zeros((), dtype = torch.int32, device = nb.device))
    if return_starts:
        return nb, bt_stage, starts
    return nb, bt_stage


class CacheLayer_nvfp4(CacheLayer):
    """KV cache stored in the NVFP4 format: E2M1 elements + E4M3 block scales (16 elems/
    block), 4.5 bits per element. Reads take the Triton online-dequant path; the generic
    get_kv returns dequantized fp16 tensors for non-Triton backends and diagnostics."""

    def __init__(
        self,
        config: Config | None,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
        **kwargs,   # accept k_bits/v_bits/compand_a for Cache(**layer_kwargs) compatibility
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."
        assert attention is None or attention.head_dim % 32 == 0, \
            "NVFP4 cache requires head_dim % 32 == 0 (byte and block alignment)"

        if attention:
            pages = max_num_tokens // PAGE_SIZE
            h, d = attention.num_kv_heads, attention.head_dim
            self.shape4 = (pages, PAGE_SIZE, h, d // 2)
            self.shape_s = (pages, PAGE_SIZE, h, d // 16)
        else:
            self.shape4 = None
            self.shape_s = None
        self.shape = None
        self.k = None
        self.v = None
        self.ks = None
        self.vs = None
        self.device = None
        self.sealkv = _sealkv_enabled()
        self.sealkv_tail_pages = _sealkv_tail_pages()
        self.k_mean = None
        self.k_fp16 = None
        self.v_fp16 = None
        self.page_fp16_slot = None
        self._fp16_slot_host = []
        self._sealkv_free_slots = []
        self._sealkv_seq_tails = {}


    @override
    def alloc(self, device: torch.device):
        self.device = device
        self.k = torch.zeros(self.shape4, dtype = torch.uint8, device = device) if self.shape4 else None
        self.v = torch.zeros(self.shape4, dtype = torch.uint8, device = device) if self.shape4 else None
        self.ks = torch.zeros(self.shape_s, dtype = torch.float8_e4m3fn, device = device) if self.shape_s else None
        self.vs = torch.zeros(self.shape_s, dtype = torch.float8_e4m3fn, device = device) if self.shape_s else None
        if self.sealkv and self.shape4:
            pages, _, h, half_d = self.shape4
            head_dim = half_d * 2
            init_slots = min(pages, max(8, 16 * (1 + self.sealkv_tail_pages)))
            self.k_mean = torch.zeros((pages, h, head_dim), dtype = torch.float16, device = device)
            self.k_fp16 = torch.zeros((init_slots, PAGE_SIZE, h, head_dim), dtype = torch.float16, device = device)
            self.v_fp16 = torch.zeros((init_slots, PAGE_SIZE, h, head_dim), dtype = torch.float16, device = device)
            self.page_fp16_slot = torch.full((pages,), -1, dtype = torch.int32, device = device)
            self._fp16_slot_host = [-1] * pages
            self._sealkv_free_slots = list(range(init_slots - 1, -1, -1))
            self._sealkv_seq_tails = {}
        else:
            self.k_mean = None
            self.k_fp16 = None
            self.v_fp16 = None
            self.page_fp16_slot = None
            self._fp16_slot_host = []
            self._sealkv_free_slots = []
            self._sealkv_seq_tails = {}


    @override
    def free(self):
        self.device = None
        self.k = self.v = self.ks = self.vs = None
        self.k_mean = self.k_fp16 = self.v_fp16 = self.page_fp16_slot = None
        self._fp16_slot_host = []
        self._sealkv_free_slots = []
        self._sealkv_seq_tails = {}


    @override
    def get_qkv(self):
        return None    # not a packed-int quant layer


    def get_paged(self) -> tuple:
        """(k4, k_scales, v4, v_scales) for the Triton online-dequant path."""
        return self.k, self.ks, self.v, self.vs


    def get_sealkv(self) -> tuple | None:
        """(k_mean, k_fp16, v_fp16, page_fp16_slot) when SealKV is active, else None."""
        if not getattr(self, "sealkv", False) or self.k_mean is None:
            return None
        return self.k_mean, self.k_fp16, self.v_fp16, self.page_fp16_slot


    def _sealkv_alloc_slot(self, phys: int) -> int:
        s = self._fp16_slot_host[phys]
        if s >= 0:
            return s
        if not self._sealkv_free_slots:
            cur = self.k_fp16.shape[0]
            grow = min(self.shape4[0] - cur, max(8, cur))
            if grow <= 0:
                grow = max(8, cur)
            _, _, h, head_dim = self.k_fp16.shape
            extra_k = torch.zeros((grow, PAGE_SIZE, h, head_dim), dtype = torch.float16, device = self.k_fp16.device)
            extra_v = torch.zeros_like(extra_k)
            self.k_fp16 = torch.cat((self.k_fp16, extra_k), dim = 0)
            self.v_fp16 = torch.cat((self.v_fp16, extra_v), dim = 0)
            self._sealkv_free_slots.extend(range(cur + grow - 1, cur - 1, -1))
        s = self._sealkv_free_slots.pop()
        self.k_fp16[s].zero_()
        self.v_fp16[s].zero_()
        self._fp16_slot_host[phys] = s
        self.page_fp16_slot[phys] = s
        return s


    def _sealkv_release_slot(self, phys: int):
        s = self._fp16_slot_host[phys]
        if s >= 0:
            self._fp16_slot_host[phys] = -1
            self.page_fp16_slot[phys] = -1
            self._sealkv_free_slots.append(s)


    def _sealkv_seal_page(self, phys: int, k_page: torch.Tensor, v_page: torch.Tensor):
        """Seal a full physical page: store per-page K channel mean, center K, and quantize K/V."""
        k_half = k_page.half()
        v_half = v_page.half()
        km = k_half.float().mean(dim = 0).half()
        self.k_mean[phys].copy_(km)
        kq, ksc = nvfp4_quantize(k_half - km.unsqueeze(0))
        vq, vsc = nvfp4_quantize(v_half)
        self.k[phys].copy_(kq)
        self.ks[phys].copy_(ksc)
        self.v[phys].copy_(vq)
        self.vs[phys].copy_(vsc)
        self._sealkv_release_slot(phys)


    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1) -> tuple:
        # Raw tensors are uint8; only meaningful to callers that know the format. The
        # attention dispatch dequantizes when handing pages to generic backends.
        return self.k, self.v


    def stage_range(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, extra: int) -> tuple:
        # Device-side tier: on CUDA the page arithmetic, staging pool and remapped
        # block_table stay on-device, so both the eager decode hot path and a captured
        # whole-forward issue no host read of cache_seqlens and no per-pass torch.empty;
        # the CPU fallback below runs the original Python path.
        """Dequantize only the pages each uses (+ ``extra`` rows of new K/V, which the
        caller has just written) into a contiguous staging pool with a remapped block_table."""
        stage_fp8 = _nvfp4_stage_fp8()
        stage_dtype = torch.float8_e4m3fn if stage_fp8 else torch.float16
        fast_dq = _nvfp4_fast_dq()
        use_cvt = fast_dq and _is_sm120(self.k.device)
        has_sealkv = getattr(self, "sealkv", False) and self.k_mean is not None
        km_ptr = self.k_mean if has_sealkv else self.k
        kfp16_ptr = self.k_fp16 if has_sealkv else self.k
        vfp16_ptr = self.v_fp16 if has_sealkv else self.k
        slot_ptr = self.page_fp16_slot if has_sealkv else self.k

        if cache_seqlens.is_cuda:
            # Eager device-side tier: arithmetic, staging and block_table all stay
            # on the tensor's device; zero host syncs on this path.
            bsz = block_table.shape[0]
            wide = int(block_table.shape[1]) + 1
            total = bsz * wide
            h, half_d = self.shape4[2], self.shape4[3]
            ks_pool, vs_pool = _stage_pool(total, h, half_d, self.k.device, stage_dtype)
            ks = ks_pool[:total]
            vs = vs_pool[:total]
            _, bt_stage, starts = _wj1_dev_maps(cache_seqlens, extra, wide, return_starts = True)
            from ..modules.attention_fn.triton_paged import _fast_dispatch
            _fast_dispatch(
                _nvfp4_bulk_dequant_kernel, (bsz, wide, 8),
                (self.k, self.ks, self.v, self.vs, ks, vs, block_table, cache_seqlens,
                 extra, block_table.stride(0), starts,
                 km_ptr, kfp16_ptr, vfp16_ptr, slot_ptr),
                dict(H = h, HALF = half_d, HSC = self.ks.shape[3], FULL = half_d * 2,
                     PAGE = PAGE_SIZE, ROWS = 32, SPLITS = 8,
                     FAST_DQ = fast_dq, USE_CVT_E2M1 = use_cvt,
                     OUT_FP8 = stage_fp8, HAS_SEALKV = has_sealkv, num_warps = 4))
            return ks, vs, bt_stage
        bsz = block_table.shape[0]
        host_lens = host_values(cache_seqlens, ("nvfp4", "stage_lens"))
        h, half_d = self.shape4[2], self.shape4[3]
        nblocks = [max(1, (int(host_lens[b]) + extra + PAGE_SIZE - 1) // PAGE_SIZE)
                   for b in range(bsz)]
        total = sum(nblocks)
        ks = torch.empty((total, PAGE_SIZE, h, half_d * 2), dtype = stage_dtype, device = self.k.device)
        vs = torch.empty_like(ks)
        bt_stage = torch.zeros((bsz, max(nblocks)), dtype = torch.int32, device = block_table.device)
        starts_list = []
        slot = 0
        for b in range(bsz):
            nb = nblocks[b]
            starts_list.append(slot)
            bt_stage[b, :nb] = torch.arange(slot, slot + nb, dtype = torch.int32, device = block_table.device)
            slot += nb
        if self.k.is_cuda:
            starts = torch.tensor(starts_list, dtype = torch.int32, device = block_table.device)
            _nvfp4_bulk_dequant_kernel[(bsz, max(nblocks), 8)](
                self.k, self.ks, self.v, self.vs, ks, vs, block_table, cache_seqlens,
                extra, block_table.stride(0), starts,
                km_ptr, kfp16_ptr, vfp16_ptr, slot_ptr,
                H = h, HALF = half_d, HSC = self.ks.shape[3], FULL = half_d * 2,
                PAGE = PAGE_SIZE, ROWS = 32, SPLITS = 8,
                FAST_DQ = fast_dq, USE_CVT_E2M1 = use_cvt,
                OUT_FP8 = stage_fp8, HAS_SEALKV = has_sealkv, num_warps = 4)
        else:
            slot = 0
            for b in range(bsz):
                nb = nblocks[b]
                phys = block_table[b, :nb].long()
                if has_sealkv:
                    for pi, p_idx in enumerate(phys.tolist()):
                        s_fp16 = self._fp16_slot_host[p_idx]
                        if s_fp16 >= 0:
                            ks[slot + pi] = self.k_fp16[s_fp16].to(stage_dtype)
                            vs[slot + pi] = self.v_fp16[s_fp16].to(stage_dtype)
                        else:
                            kd = nvfp4_dequantize(self.k[p_idx].int(), self.ks[p_idx].half())
                            kd = kd + self.k_mean[p_idx].unsqueeze(0)
                            ks[slot + pi] = kd.to(stage_dtype)
                            vs[slot + pi] = nvfp4_dequantize(self.v[p_idx].int(), self.vs[p_idx].half()).to(stage_dtype)
                else:
                    ks[slot:slot + nb] = nvfp4_dequantize(self.k[phys].int(), self.ks[phys].half()).to(stage_dtype)
                    vs[slot:slot + nb] = nvfp4_dequantize(self.v[phys].int(), self.vs[phys].half()).to(stage_dtype)
                slot += nb
        return ks, vs, bt_stage


    def dequant_full(self) -> tuple:
        k = nvfp4_dequantize(self.k.int(), self.ks.half()) if self.k is not None else None
        v = nvfp4_dequantize(self.v.int(), self.vs.half()) if self.v is not None else None
        if k is not None and getattr(self, "sealkv", False) and self.k_mean is not None:
            k = k + self.k_mean.unsqueeze(1)
            mask = self.page_fp16_slot >= 0
            if mask.any():
                slots = self.page_fp16_slot[mask].long()
                k[mask] = self.k_fp16[slots]
                v[mask] = self.v_fp16[slots]
        return k, v


    @override
    def update_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor,
                  k: torch.Tensor, v: torch.Tensor, length: int):
        if getattr(self, "sealkv", False) and self.k_mean is not None:
            self._update_kv_sealkv(cache_seqlens, block_table, k, v, length)
            return
        # Fast path: one Triton launch, no host syncs. Falls back to the Python reference
        # for CPU caches, odd dtypes/dims, non-contiguous inputs and non-pow2 group counts.
        if (self.k is not None and k.is_cuda
                and k.dtype in (torch.float16, torch.bfloat16)
                and k.shape[2] == self.shape4[2] and k.shape[3] == self.shape4[3] * 2
                and k.is_contiguous() and v.is_contiguous()
                and (g := k.shape[3] // 16) & (g - 1) == 0):
            consts = dict(H = k.shape[2], G = g, PAGE = PAGE_SIZE, **_nvfp4_quant_consts(k.device))
            args = (k, v, self.k, self.ks, self.v, self.vs, block_table, cache_seqlens,
                    length, block_table.stride(0))
            if _nvfp4_fast_update():
                from ..modules.attention_fn.triton_paged import _fast_dispatch
                _fast_dispatch(_nvfp4_quant_append_kernel, (k.shape[0] * length,), args, consts)
            else:
                _nvfp4_quant_append_kernel[(k.shape[0] * length,)](*args, **consts)
            return
        self._update_kv_python(cache_seqlens, block_table, k, v, length)


    def _update_kv_sealkv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor,
                          k: torch.Tensor, v: torch.Tensor, length: int):
        if length <= 0:
            return
        bsz = k.shape[0]
        if cache_seqlens.is_cuda:
            lens_host = host_values(cache_seqlens, ("nvfp4", "sealkv_lens")).tolist()
        else:
            lens_host = cache_seqlens.tolist()
        if block_table.is_cuda:
            bt_flat = host_values(block_table.contiguous().reshape(-1), ("nvfp4", "sealkv_bt"))
            bt_host = bt_flat.view(block_table.shape).tolist()
        else:
            bt_host = block_table.tolist()

        tail_pages = self.sealkv_tail_pages
        for b in range(bsz):
            pos = int(lens_host[b])
            end_pos = pos + length
            bt_b = bt_host[b]
            phys_0 = int(bt_b[0])
            if pos == 0:
                old_tails = self._sealkv_seq_tails.pop(phys_0, [])
                for _, old_phys in old_tails:
                    self._sealkv_release_slot(old_phys)
                self.k_mean[phys_0].zero_()

            p_start = pos // PAGE_SIZE
            p_end = (end_pos - 1) // PAGE_SIZE
            seal_cutoff = p_end - tail_pages
            tails = self._sealkv_seq_tails.setdefault(phys_0, [])
            tail_map = dict(tails)

            for p in range(p_start, p_end + 1):
                phys = int(bt_b[p])
                g0 = max(pos, p * PAGE_SIZE)
                g1 = min(end_pos, (p + 1) * PAGE_SIZE)
                off0 = g0 - p * PAGE_SIZE
                off1 = g1 - p * PAGE_SIZE
                ks_in = k[b, g0 - pos : g1 - pos].half()
                vs_in = v[b, g0 - pos : g1 - pos].half()
                if p == 0:
                    s0 = self._sealkv_alloc_slot(phys)
                    self.k_fp16[s0, off0:off1].copy_(ks_in)
                    self.v_fp16[s0, off0:off1].copy_(vs_in)
                elif p <= seal_cutoff:
                    if off0 == 0 and off1 == PAGE_SIZE:
                        self._sealkv_release_slot(phys)
                        self._sealkv_seal_page(phys, ks_in, vs_in)
                    else:
                        sp = self._sealkv_alloc_slot(phys)
                        self.k_fp16[sp, off0:off1].copy_(ks_in)
                        self.v_fp16[sp, off0:off1].copy_(vs_in)
                        self._sealkv_seal_page(phys, self.k_fp16[sp], self.v_fp16[sp])
                    tail_map.pop(p, None)
                else:
                    sp = self._sealkv_alloc_slot(phys)
                    self.k_fp16[sp, off0:off1].copy_(ks_in)
                    self.v_fp16[sp, off0:off1].copy_(vs_in)
                    tail_map[p] = phys

            new_tails = []
            for tp, tphys in sorted(tail_map.items()):
                if tp <= seal_cutoff:
                    sp = self._fp16_slot_host[tphys]
                    if sp >= 0:
                        self._sealkv_seal_page(tphys, self.k_fp16[sp], self.v_fp16[sp])
                else:
                    new_tails.append((tp, tphys))
            self._sealkv_seq_tails[phys_0] = new_tails


    def _update_kv_python(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        # Torch quantize + scatter (fallback path and pre-write callers). The Triton fast
        # path quantizes and appends in-kernel instead
        bsz = k.shape[0]
        for b in range(bsz):
            pos = int(cache_seqlens[b])
            rows = torch.arange(pos, pos + length, device = k.device)
            page_idx = rows // PAGE_SIZE
            page_off = rows - page_idx * PAGE_SIZE
            phys = block_table[b].index_select(0, page_idx)
            kq, ksc = nvfp4_quantize(k[b, : length])
            vq, vsc = nvfp4_quantize(v[b, : length])
            self.k[phys, page_off] = kq
            self.ks[phys, page_off] = ksc
            self.v[phys, page_off] = vq
            self.vs[phys, page_off] = vsc


    @override
    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        self.update_kv(cache_seqlens, block_table, k, v, length)


    @override
    def copy_page(self, source: CacheLayer_nvfp4, from_page: int, to_page: int, num_tokens: int):
        assert self.shape4 == source.shape4
        self.k[to_page, :num_tokens].copy_(source.k[from_page, :num_tokens], non_blocking = True)
        self.v[to_page, :num_tokens].copy_(source.v[from_page, :num_tokens], non_blocking = True)
        self.ks[to_page, :num_tokens].copy_(source.ks[from_page, :num_tokens], non_blocking = True)
        self.vs[to_page, :num_tokens].copy_(source.vs[from_page, :num_tokens], non_blocking = True)
        if getattr(self, "sealkv", False) and self.k_mean is not None:
            if getattr(source, "sealkv", False) and source.k_mean is not None:
                self.k_mean[to_page].copy_(source.k_mean[from_page], non_blocking = True)
                src_slot = source._fp16_slot_host[from_page]
                if src_slot >= 0:
                    dst_slot = self._sealkv_alloc_slot(to_page)
                    self.k_fp16[dst_slot, :num_tokens].copy_(source.k_fp16[src_slot, :num_tokens], non_blocking = True)
                    self.v_fp16[dst_slot, :num_tokens].copy_(source.v_fp16[src_slot, :num_tokens], non_blocking = True)
                else:
                    self._sealkv_release_slot(to_page)
            else:
                self.k_mean[to_page].zero_()
                self._sealkv_release_slot(to_page)


    @override
    def get_tensors(self):
        if getattr(self, "sealkv", False) and self.k_mean is not None:
            return [t for t in (self.k, self.v, self.ks, self.vs, self.k_mean,
                                self.k_fp16, self.v_fp16, self.page_fp16_slot) if t is not None]
        return [self.k, self.v, self.ks, self.vs]


    @override
    def storage_size(self):
        if not self.shape4:
            return 0
        # K and V have identical packed layouts (bytes + one fp8 scale per 16 elems)
        base = (np.prod(self.shape4) + np.prod(self.shape_s)) * 2
        if getattr(self, "sealkv", False):
            pages, _, h, half_d = self.shape4
            base += pages * h * (half_d * 2) * 2
        return base


    @override
    def overhead_size(self):
        if getattr(self, "sealkv", False) and self.k_fp16 is not None:
            return (self.k_fp16.numel() + self.v_fp16.numel()) * 2 + self.page_fp16_slot.numel() * 4
        return 0


    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_nvfp4,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens
            }
        }
