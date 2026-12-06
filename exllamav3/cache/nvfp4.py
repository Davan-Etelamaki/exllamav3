from __future__ import annotations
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
def _nvfp4_bulk_dequant_kernel(
        k4_ptr, ks_ptr, v4_ptr, vs_ptr, ok_ptr, ov_ptr, bt_ptr, cs_ptr,
        extra, stride_bt_b,
        H: tl.constexpr, HALF: tl.constexpr, HSC: tl.constexpr, FULL: tl.constexpr,
        PAGE: tl.constexpr, ROWS: tl.constexpr, SPLITS: tl.constexpr):
    # One program per (sequence, page, row-slab): dequantizes ROWS rows of one physical
    # page of K and V into the contiguous staging pool. SPLITS-way row parallelism keeps
    # small pools (few pages) off the latency floor on 188-SM parts. Whole pages are
    # staged, including rows past the sequence length in the last page — the format
    # decodes to finite values for any bit pattern and attention masks those rows out
    # via cache_seqlens.
    b = tl.program_id(0)
    j = tl.program_id(1)
    eff = tl.load(cs_ptr + b).to(tl.int32) + extra
    if j >= (eff + PAGE - 1) // PAGE:
        return
    base = 0
    for bb in range(0, b):
        base += (tl.load(cs_ptr + bb).to(tl.int32) + extra + PAGE - 1) // PAGE
    phys = tl.load(bt_ptr + b * stride_bt_b + j).to(tl.int64)
    slot = base + j
    r_lo = tl.program_id(2) * (PAGE // SPLITS)
    rows = tl.arange(0, ROWS)
    hs = tl.arange(0, H)
    cb = tl.arange(0, HALF)
    cq = tl.arange(0, HSC)
    cf = tl.arange(0, FULL)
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
        ko = tl.interleave(_nvfp4_dq_elem(kb & 15, ksc), _nvfp4_dq_elem((kb >> 4) & 15, ksc))
        vo = tl.interleave(_nvfp4_dq_elem(vb & 15, vsc), _nvfp4_dq_elem((vb >> 4) & 15, vsc))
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
def _nvfp4_quant_append_kernel(
        k_ptr, v_ptr, bk_ptr, bs_ptr, bv_ptr, vs_ptr, bt_ptr, cs_ptr,
        L, stride_bt_b,
        H: tl.constexpr, G: tl.constexpr,   # kv heads; groups of 16 per head (head_dim = 16 * G)
        PAGE: tl.constexpr):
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
        amax = tl.max(tl.abs(x), axis = 1)
        scl = tl.minimum((amax.to(tl.float32) / 6.0).to(tl.float16).to(tl.float32), 448.0).to(tl.float8e4nv)
        sc16 = scl.to(tl.float16).to(tl.float32)
        den = tl.where(sc16 == 0.0, 1.0, sc16)
        vq = tl.minimum(tl.abs(x.to(tl.float32) / den[:, None]), 6.0).to(tl.float16).to(tl.float32)
        idx = tl.zeros((G, 16), dtype = tl.uint8)
        for bb in tl.static_range(7):
            bd = tl.where(bb == 0, 0.25, tl.where(bb == 1, 0.75, tl.where(bb == 2, 1.25,
                 tl.where(bb == 3, 1.75, tl.where(bb == 4, 2.5, tl.where(bb == 5, 3.5, 5.0))))))
            idx += (vq > bd).to(tl.uint8)
        code = idx | ((x < 0).to(tl.uint8) << 3)
        lo, hi = tl.split(tl.reshape(code, (G, 8, 2)))
        tl.store(bk_ptr + dst * (H * G * 8) + hh * (G * 8) + cg[:, None] * 8 + c8[None, :], lo | (hi << 4))
        tl.store(bs_ptr + dst * (H * G) + hh * G + cg, scl)
        x = tl.load(v_ptr + src).to(tl.float16)
        amax = tl.max(tl.abs(x), axis = 1)
        scl = tl.minimum((amax.to(tl.float32) / 6.0).to(tl.float16).to(tl.float32), 448.0).to(tl.float8e4nv)
        sc16 = scl.to(tl.float16).to(tl.float32)
        den = tl.where(sc16 == 0.0, 1.0, sc16)
        vq = tl.minimum(tl.abs(x.to(tl.float32) / den[:, None]), 6.0).to(tl.float16).to(tl.float32)
        idx = tl.zeros((G, 16), dtype = tl.uint8)
        for bb in tl.static_range(7):
            bd = tl.where(bb == 0, 0.25, tl.where(bb == 1, 0.75, tl.where(bb == 2, 1.25,
                 tl.where(bb == 3, 1.75, tl.where(bb == 4, 2.5, tl.where(bb == 5, 3.5, 5.0))))))
            idx += (vq > bd).to(tl.uint8)
        code = idx | ((x < 0).to(tl.uint8) << 3)
        lo, hi = tl.split(tl.reshape(code, (G, 8, 2)))
        tl.store(bv_ptr + dst * (H * G * 8) + hh * (G * 8) + cg[:, None] * 8 + c8[None, :], lo | (hi << 4))
        tl.store(vs_ptr + dst * (H * G) + hh * G + cg, scl)


_stage_pools: dict = {}

# Persistent staging pool budget: fraction of the device's total VRAM that the cached
# pools may hold at most, counted per (device, kv-shape) key. None removes the bound.
_STAGE_POOL_BUDGET_FRACTION = 1.0 / 8.0


def _stage_pool_ceiling_pages(device, h: int, half_d: int):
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
    page_bytes = 2 * PAGE_SIZE * h * (half_d * 2) * torch.finfo(torch.float16).bits // 8
    return int(frac * total_bytes) // page_bytes


def _stage_pool(total: int, h: int, half_d: int, device) -> tuple:
    # Cached fp16 staging pool: reused across calls keyed by (device, kv-shape)
    # instead of a fresh torch.empty per attention layer per pass, sized from the allocation
    # site's own total and zero-initialised on every (re)allocation so a reused pool
    # never arrives dirty. Growth policy: geometric doubling, capped at the budget share
    # of device VRAM; a request above the cap stages through per-call buffers instead of
    # growing the persistent pool.
    """Return (ks_pool, vs_pool) with at least `total` pages of (PAGE_SIZE, h, half_d*2) fp16.
    Consumers take a [:total] slice; the dequant write covers every slot the remapped
    block_table references, so reuse only exposes stale data at slots no sequence points at
    (and at the reserved row of a zero-length sequence, whose attention is fully masked —
    identical to the garbage a fresh torch.empty left there)."""
    key = (str(device), h, half_d)
    cap, ks_p, vs_p = _stage_pools.get(key, (0, None, None))
    if cap < total:
        ceiling = _stage_pool_ceiling_pages(device, h, half_d)
        if ceiling is not None and total > ceiling:
            ks_p = torch.zeros((total, PAGE_SIZE, h, half_d * 2), dtype = torch.float16, device = device)
            vs_p = torch.zeros_like(ks_p)
            return ks_p, vs_p
        cap = min(max(total, 2 * cap), ceiling) if ceiling is not None else max(total, 2 * cap)
        # Release the previous pair before allocating the grown one so a resize peaks at
        # the new size, not at the sum of old plus new.
        _stage_pools.pop(key, None)
        del ks_p, vs_p
        ks_p = torch.zeros((cap, PAGE_SIZE, h, half_d * 2), dtype = torch.float16, device = device)
        vs_p = torch.zeros_like(ks_p)
        _stage_pools[key] = (cap, ks_p, vs_p)
    return ks_p, vs_p


def _wj1_dev_maps(cache_seqlens: torch.Tensor, extra: int, wide: int) -> tuple:
    # Device-side page arithmetic: page counts, cumulated slot starts and the remapped
    # block_table computed entirely on the tensor's own device — no host read of
    # cache_seqlens. Equivalent to the Python comprehension + arange loop (same
    # floor-then-min-1 clamp, same slot order, same zero padding), pinned by
    # tests/cache/test_nvfp4_stage_range_wj1.py.
    """cache_seqlens (1-D CUDA int tensor) -> (nb int32, bt_stage int32 (bsz, wide))."""
    nb = ((cache_seqlens + extra + PAGE_SIZE - 1) // PAGE_SIZE).clamp_(min = 1).to(torch.int32)
    starts = torch.cumsum(nb, 0, dtype = torch.int32) - nb
    cols = torch.arange(wide, device = nb.device, dtype = torch.int32)
    bt_stage = torch.where(cols[None, :] < nb[:, None],
                           starts[:, None] + cols[None, :],
                           torch.zeros((), dtype = torch.int32, device = nb.device))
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


    @override
    def alloc(self, device: torch.device):
        self.device = device
        self.k = torch.zeros(self.shape4, dtype = torch.uint8, device = device) if self.shape4 else None
        self.v = torch.zeros(self.shape4, dtype = torch.uint8, device = device) if self.shape4 else None
        self.ks = torch.zeros(self.shape_s, dtype = torch.float8_e4m3fn, device = device) if self.shape_s else None
        self.vs = torch.zeros(self.shape_s, dtype = torch.float8_e4m3fn, device = device) if self.shape_s else None


    @override
    def free(self):
        self.device = None
        self.k = self.v = self.ks = self.vs = None


    @override
    def get_qkv(self):
        return None    # not a packed-int quant layer


    def get_paged(self) -> tuple:
        """(k4, k_scales, v4, v_scales) for the Triton online-dequant path."""
        return self.k, self.ks, self.v, self.vs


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
        caller has just written) into a contiguous fp16 staging pool with a remapped block_table.
        O(used) work and allocation instead of O(pool); the resulting (k_stage, v_stage, bt_stage)
        triple has the pool layout the generic-tier backends already understand.

        Two tiers share this body: on CUDA (eager AND under graph capture), the device-side
        tier — no host read of cache_seqlens at all, page arithmetic on-device
        (_wj1_dev_maps), fp16 pages from the cached _stage_pool and a host-known grid
        (block_table width + one spare page; the bulk kernel early-exits rows beyond
        ceil((cs+extra)/PAGE), so spare width wastes CTAs, never correctness). Under
        capture this tier is REQUIRED, not just faster: the fallback's Python
        nblocks = [int(host_lens[b]) ...] loop freezes per-sequence page counts into op
        shapes at capture time, so a bucketed replay at a deeper context inside the same
        bucket would attend over a stale window; the device tier instead re-reads the
        per-round cache_seqlens on-device at replay, which is what makes the bucketed
        fwd_graph key sound. _stage_pool is filled during the runner's eager warmups
        (outside capture) and the grid depends only on block_table.shape — zero allocations,
        zero host syncs inside the capture region. On the CPU fallback, the original
        Python path runs."""
        if cache_seqlens.is_cuda:
            # Eager device-side tier: arithmetic, staging and block_table all stay
            # on the tensor's device; zero host syncs on this path.
            bsz = block_table.shape[0]
            wide = int(block_table.shape[1]) + 1
            total = bsz * wide
            h, half_d = self.shape4[2], self.shape4[3]
            ks_pool, vs_pool = _stage_pool(total, h, half_d, self.k.device)
            ks = ks_pool[:total]
            vs = vs_pool[:total]
            _, bt_stage = _wj1_dev_maps(cache_seqlens, extra, wide)
            from ..modules.attention_fn.triton_paged import _fast_dispatch
            _fast_dispatch(
                _nvfp4_bulk_dequant_kernel, (bsz, wide, 8),
                (self.k, self.ks, self.v, self.vs, ks, vs, block_table, cache_seqlens,
                 extra, block_table.stride(0)),
                dict(H = h, HALF = half_d, HSC = self.ks.shape[3], FULL = half_d * 2,
                     PAGE = PAGE_SIZE, ROWS = 32, SPLITS = 8, num_warps = 4))
            return ks, vs, bt_stage
        bsz = block_table.shape[0]
        # The page counts are Python row counts, so they must reach the host without a pageable
        # copy: inside a CUDA graph capture torch refuses a CPU<->CUDA copy whose host side is not
        # pinned, and the inkling2 global gather calls this from inside that region. host_values
        # snapshots through a pinned slot - event-completed and stream-nonblocking when eager,
        # recorded when capturing.
        host_lens = host_values(cache_seqlens, ("nvfp4", "stage_lens"))
        h, half_d = self.shape4[2], self.shape4[3]
        nblocks = [max(1, (int(host_lens[b]) + extra + PAGE_SIZE - 1) // PAGE_SIZE)
                   for b in range(bsz)]
        total = sum(nblocks)
        ks = torch.empty((total, PAGE_SIZE, h, half_d * 2), dtype = torch.float16, device = self.k.device)
        vs = torch.empty_like(ks)
        bt_stage = torch.zeros((bsz, max(nblocks)), dtype = torch.int32, device = block_table.device)
        slot = 0
        for b in range(bsz):
            nb = nblocks[b]
            bt_stage[b, :nb] = torch.arange(slot, slot + nb, dtype = torch.int32, device = block_table.device)
            slot += nb
        if self.k.is_cuda:
            _nvfp4_bulk_dequant_kernel[(bsz, max(nblocks), 8)](
                self.k, self.ks, self.v, self.vs, ks, vs, block_table, cache_seqlens,
                extra, block_table.stride(0),
                H = h, HALF = half_d, HSC = self.ks.shape[3], FULL = half_d * 2,
                PAGE = PAGE_SIZE, ROWS = 32, SPLITS = 8, num_warps = 4)
        else:
            slot = 0
            for b in range(bsz):
                nb = nblocks[b]
                phys = block_table[b, :nb].long()
                ks[slot:slot + nb] = nvfp4_dequantize(self.k[phys].int(), self.ks[phys].half())
                vs[slot:slot + nb] = nvfp4_dequantize(self.v[phys].int(), self.vs[phys].half())
                slot += nb
        return ks, vs, bt_stage


    def dequant_full(self) -> tuple:
        k = nvfp4_dequantize(self.k.int(), self.ks.half()) if self.k is not None else None
        v = nvfp4_dequantize(self.v.int(), self.vs.half()) if self.v is not None else None
        return k, v


    @override
    def update_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor,
                  k: torch.Tensor, v: torch.Tensor, length: int):
        # Fast path: one Triton launch, no host syncs. Falls back to the Python reference
        # for CPU caches, odd dtypes/dims, non-contiguous inputs and non-pow2 group counts.
        if (self.k is not None and k.is_cuda
                and k.dtype in (torch.float16, torch.bfloat16)
                and k.shape[2] == self.shape4[2] and k.shape[3] == self.shape4[3] * 2
                and k.is_contiguous() and v.is_contiguous()
                and (g := k.shape[3] // 16) & (g - 1) == 0):
            _nvfp4_quant_append_kernel[(k.shape[0] * length,)](
                k, v, self.k, self.ks, self.v, self.vs, block_table, cache_seqlens,
                length, block_table.stride(0),
                H = k.shape[2], G = g, PAGE = PAGE_SIZE, num_warps = 4)
            return
        self._update_kv_python(cache_seqlens, block_table, k, v, length)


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


    @override
    def get_tensors(self):
        return [self.k, self.v, self.ks, self.vs]


    @override
    def storage_size(self):
        if not self.shape4:
            return 0
        # K and V have identical packed layouts (bytes + one fp8 scale per 16 elems)
        return (np.prod(self.shape4) + np.prod(self.shape_s)) * 2


    @override
    def overhead_size(self):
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
