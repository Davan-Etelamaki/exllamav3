"""
Triton kernels for the QSA indexer stages of the graph-captured decode path (BC_Attention,
Qwen3.8-Flash-Next). The selection machinery is shared with the DSA/kpool stack: the raw-key
plane append reuses _mla_plane_update_kernel, scoring reuses _dsa_indexer_fewq_kernel over the
pooled plane (QSA's relu(q.k).sum(heads) * dk**-0.5 is the DSA weighted-relu score with uniform
head weights), top-k is the capture-safe radix top-k, and the block->token expansion reuses
_dsa_pool_expand_kernel. Its tail convention (the query's incomplete pool as raw tokens)
matches QSA's forced tail block.

QSA-specific:

  - _qsa_stage_kernel: split the fused index_qk_proj output into compact per-head RMS-normed
    queries and compact raw keys (the projection emits [q_heads || raw_k] in one row).
  - _qsa_pool_update_kernel: (re)build the pooled block keys touched by an append: fp32 mean
    over the block's raw keys, RMS norm, partial NEOX rope at the block START position, computed
    on the fly from inv_freq (no cached sin/cos tables). Partial blocks are written but never
    selected (the scoring bound admits only complete blocks), and the write that completes a
    block sees all its members. Every write is idempotent and capture/warmup-safe.
  - _qsa_sparse_split_kernel: gathered GQA flash-decoding over the selected token indices.
    Structure and partial layout follow _paged_attn_decode_split_kernel (one program per
    (batch, kv_head, h_block, split), same partial_o/partial_ml layout), so the standard
    _paged_attn_decode_combine_kernel reduces the splits unchanged. Causality lives in
    the selection: -1 indices mask out, everything else was emitted <= the query position.
    PAGED = 0 drops the block-table indirection: indices address flat (rows, kvh, hd) K/V
    directly (the nc path, where each "batch" is one query row of a from-scratch forward).

The sparse kernels assume one index list per query row (rows cannot share K/V tiles): the
paged/BC form runs decode rows (q_len == 1), the flat form any (B * S) row set. All bounds are
runtime arguments or derived on device, so the kernels are CUDA-graph-safe.
"""

import os
import torch

import triton
import triton.language as tl

from ...util.backend import ROCM
from ...util.tensor import g_tensor_cache
from ...cache.nvfp4 import _nvfp4_quant_pack_row, _nvfp4_dq_elem_fast
from .smem import pick_config, shared_bytes, halving_ladder, NoFittingConfig
from .triton_paged import (combine_subtiles, _qc_load_kt, _qc_load_v, _rot_h32, _get_h32,
                           _get_dummy_f32, _nvfp4_load_kt, _nvfp4_load_v)

# Exact union-grouped QSA sparse prefill: groups G consecutive query rows so shared selected
# blocks are loaded once from K/V cache into SRAM and masked per (query, block). 0 disables.
_qsa_union_enable = os.environ.get("EXL3_QSA_UNION", "1") != "0"
_QSA_UNION_MIN_R = 256
_QSA_UNION_MAX_BM_BYTES = 64 << 20   # 64 MiB cap on transient [n_groups, nb] uint8 bitmap

@triton.jit(do_not_specialize = ["R"])
def _qsa_stage_kernel(
    qk,                  # (R, (H_i + 1) * D) fp16 fused index_qk_proj output
    q_norm_w,            # (D,) fp16
    q_out,               # (R, H_i, D) fp16, RMS-normed (rope is applied afterwards)
    k_out,               # (R, D) fp16 raw keys, unnormed/unroped
    R,
    eps: tl.constexpr,
    H_i: tl.constexpr,
    D: tl.constexpr,
):
    """One program per (row, head): heads 0..H_i-1 are query heads (normed with the
    RMSNorm's +1 constant bias), head H_i is the raw key (plain copy-out)."""
    row = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, D)
    x = tl.load(qk + row * ((H_i + 1) * D) + h * D + offs)
    if h < H_i:
        xf = x.to(tl.float32)
        var = tl.sum(xf * xf, axis = 0) / D
        y = xf * tl.rsqrt(var + eps) * (tl.load(q_norm_w + offs).to(tl.float32) + 1.0)
        tl.store(q_out + (row * H_i + h) * D + offs, y.to(tl.float16))
    else:
        tl.store(k_out + row * D + offs, x)


@triton.jit(do_not_specialize = ["append_len", "num_pages_per_seq"])
def _qsa_raw_k_nvfp4_update_kernel(
    rows_new,            # (R, D) fp16 raw indexer keys
    raw_k_cache,         # (pages, page_size, D // 2) uint8 packed E2M1
    raw_ks_cache,        # (pages, page_size, D // 16) float8e4nv per-16 scales
    block_table,
    cache_seqlens,
    num_pages_per_seq,
    append_len,
    page_size: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    USE_CVT_E2M1: tl.constexpr = False,
):
    """Quantize raw indexer keys to NVFP4 (packed E2M1 bytes + per-16 E4M3 scales)
    and scatter them into their physical cache page slot."""
    row = tl.program_id(0)
    batch = row // append_len
    pos = row - batch * append_len

    abs_pos = tl.load(cache_seqlens + batch) + pos
    page = abs_pos // page_size
    page_off = abs_pos - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page)
    tok = phys.to(tl.int64) * page_size + page_off

    offs_g = tl.arange(0, G)
    offs_e = tl.arange(0, 16)
    offs_b = tl.arange(0, 8)
    x = tl.load(rows_new + row.to(tl.int64) * D + offs_g[:, None] * 16 + offs_e[None, :])
    packed, scl = _nvfp4_quant_pack_row(x, G, True, USE_CVT_E2M1)
    tl.store(raw_k_cache + tok * (D // 2) + offs_g[:, None] * 8 + offs_b[None, :], packed)
    tl.store(raw_ks_cache + tok * G + offs_g, scl)


@triton.jit(do_not_specialize = ["num_pages_per_row", "append_len"])
def _qsa_pool_update_kernel(
    raw_plane,           # flat (pages * page_size, D // 2) uint8 packed E2M1 raw keys
    raw_ks_plane,        # flat (pages * page_size, D // 16) float8e4nv per-16 scales
    pool_plane,          # flat (pages * page_size // P, D) fp8/fp16 pooled keys
    k_norm_w,            # (D,) fp16
    inv_freq,            # (ROPE_R // 2,) fp32
    block_table,         # (bsz, num_pages_per_row) i32
    cache_seqlens,       # (bsz,) i32, pre-append counts
    num_pages_per_row,
    append_len,
    page_size: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    ROPE_R: tl.constexpr,        # partial rotary width (the main attention's rotate_dims)
    attn_factor: tl.constexpr,
    eps: tl.constexpr,
    MAXPOOLS: tl.constexpr,      # grid height: append_len // P + 1
    USE_CVT_E2M1: tl.constexpr = False,
):
    """(Re)build the pooled keys of the blocks touched by this append: dequantize
    NVFP4 raw keys, fp32 mean, RMS norm (+1 constant bias), partial NEOX rope at block start."""
    b = tl.program_id(0)
    pi = tl.program_id(1)
    pos0 = tl.load(cache_seqlens + b)
    t_end = pos0 + append_len
    pool = pos0 // P + pi
    if pool * P >= t_end:
        return

    HALF: tl.constexpr = ROPE_R // 2
    PASS: tl.constexpr = D - ROPE_R
    # The pass-through lanes as their own vector where their count is a power of two, else as the whole row
    # masked down to them
    PS_W: tl.constexpr = PASS if (PASS & (PASS - 1)) == 0 else D
    HB: tl.constexpr = HALF // 2
    HG: tl.constexpr = HALF // 16
    DB: tl.constexpr = D // 2
    DG: tl.constexpr = D // 16
    offs_h = tl.arange(0, HALF)
    offs_hb = tl.arange(0, HB)
    offs_hg = tl.arange(0, HG)
    if PASS > 0:
        offs_p = D - PS_W + tl.arange(0, PS_W)
        ps_ok = offs_p >= ROPE_R
        PS_B: tl.constexpr = PS_W // 2
        PS_G: tl.constexpr = PS_W // 16
        offs_pb = (D - PS_W) // 2 + tl.arange(0, PS_B)
        offs_pg = (D - PS_W) // 16 + tl.arange(0, PS_G)
        ps_b_ok = offs_pb >= (ROPE_R // 2)
        ps_g_ok = offs_pg >= (ROPE_R // 16)
    bt = block_table + b * num_pages_per_row
    # Pools never straddle pages (page_size % P == 0): one scalar page lookup per pool
    phys0 = tl.load(bt + (pool * P) // page_size)
    row0 = phys0.to(tl.int64) * page_size + (pool * P) % page_size

    if (P & (P - 1)) == 0:
        offs_j = tl.arange(0, P)
        valid_j = (pool * P + offs_j) < t_end
        rows = row0 + offs_j
        kb_lo = tl.load(raw_plane + rows[:, None] * DB + offs_hb[None, :],
                        mask = valid_j[:, None], other = 0).to(tl.int32)
        ks_lo = tl.load(raw_ks_plane + rows[:, None] * DG + offs_hg[None, :],
                        mask = valid_j[:, None], other = 0.0).to(tl.float32)
        ks_lo_b = tl.reshape(tl.broadcast_to(ks_lo[:, :, None], (P, HG, 8)), (P, HB))
        dq_lo = _nvfp4_dq_elem_fast(kb_lo, ks_lo_b, USE_CVT_E2M1)
        acc_lo = tl.sum(tl.where(valid_j[:, None], dq_lo, 0.0), axis = 0)

        kb_hi = tl.load(raw_plane + rows[:, None] * DB + (HB + offs_hb)[None, :],
                        mask = valid_j[:, None], other = 0).to(tl.int32)
        ks_hi = tl.load(raw_ks_plane + rows[:, None] * DG + (HG + offs_hg)[None, :],
                        mask = valid_j[:, None], other = 0.0).to(tl.float32)
        ks_hi_b = tl.reshape(tl.broadcast_to(ks_hi[:, :, None], (P, HG, 8)), (P, HB))
        dq_hi = _nvfp4_dq_elem_fast(kb_hi, ks_hi_b, USE_CVT_E2M1)
        acc_hi = tl.sum(tl.where(valid_j[:, None], dq_hi, 0.0), axis = 0)

        if PASS > 0:
            kb_ps = tl.load(raw_plane + rows[:, None] * DB + offs_pb[None, :],
                            mask = valid_j[:, None] & ps_b_ok[None, :], other = 0).to(tl.int32)
            ks_ps = tl.load(raw_ks_plane + rows[:, None] * DG + offs_pg[None, :],
                            mask = valid_j[:, None] & ps_g_ok[None, :], other = 0.0).to(tl.float32)
            ks_ps_b = tl.reshape(tl.broadcast_to(ks_ps[:, :, None], (P, PS_G, 8)), (P, PS_B))
            dq_ps = _nvfp4_dq_elem_fast(kb_ps, ks_ps_b, USE_CVT_E2M1)
            acc_ps = tl.sum(tl.where(valid_j[:, None] & ps_ok[None, :], dq_ps, 0.0), axis = 0)
        cnt = tl.sum(valid_j.to(tl.float32), axis = 0)
    else:
        acc_lo = tl.zeros((HALF,), tl.float32)
        acc_hi = tl.zeros((HALF,), tl.float32)
        if PASS > 0:
            acc_ps = tl.zeros((PS_W,), tl.float32)
        cnt = 0.0
        for j in range(P):
            if pool * P + j < t_end:
                r = row0 + j
                rb = raw_plane + r * DB
                rs = raw_ks_plane + r * DG
                kb_lo = tl.load(rb + offs_hb[None, :]).to(tl.int32)
                ks_lo = tl.load(rs + offs_hg[None, :]).to(tl.float32)
                ks_lo_b = tl.reshape(tl.broadcast_to(ks_lo[:, :, None], (1, HG, 8)), (1, HB))
                acc_lo += tl.sum(_nvfp4_dq_elem_fast(kb_lo, ks_lo_b, USE_CVT_E2M1), axis = 0)

                kb_hi = tl.load(rb + (HB + offs_hb)[None, :]).to(tl.int32)
                ks_hi = tl.load(rs + (HG + offs_hg)[None, :]).to(tl.float32)
                ks_hi_b = tl.reshape(tl.broadcast_to(ks_hi[:, :, None], (1, HG, 8)), (1, HB))
                acc_hi += tl.sum(_nvfp4_dq_elem_fast(kb_hi, ks_hi_b, USE_CVT_E2M1), axis = 0)

                if PASS > 0:
                    kb_ps = tl.load(rb + offs_pb[None, :], mask = ps_b_ok[None, :], other = 0).to(tl.int32)
                    ks_ps = tl.load(rs + offs_pg[None, :], mask = ps_g_ok[None, :], other = 0.0).to(tl.float32)
                    ks_ps_b = tl.reshape(tl.broadcast_to(ks_ps[:, :, None], (1, PS_G, 8)), (1, PS_B))
                    dq_ps = tl.sum(_nvfp4_dq_elem_fast(kb_ps, ks_ps_b, USE_CVT_E2M1), axis = 0)
                    acc_ps += tl.where(ps_ok, dq_ps, 0.0)
                cnt += 1.0

    # fp32 mean -> fp16 (the norm reads the rounded values, like the eager path)
    m_lo = (acc_lo / cnt).to(tl.float16).to(tl.float32)
    m_hi = (acc_hi / cnt).to(tl.float16).to(tl.float32)
    ssq = tl.sum(m_lo * m_lo, axis = 0) + tl.sum(m_hi * m_hi, axis = 0)
    if PASS > 0:
        m_ps = (acc_ps / cnt).to(tl.float16).to(tl.float32)
        ssq += tl.sum(m_ps * m_ps, axis = 0)
    rstd = tl.rsqrt(ssq / D + eps)
    y_lo = (m_lo * rstd * (tl.load(k_norm_w + offs_h).to(tl.float32) + 1.0)).to(tl.float16)
    y_hi = (m_hi * rstd * (tl.load(k_norm_w + HALF + offs_h).to(tl.float32) + 1.0)).to(tl.float16)

    # Partial NEOX rope at the block start: pair (d, d + HALF) shares frequency d
    pos_f = (pool * P).to(tl.float32)
    fr = tl.load(inv_freq + offs_h) * pos_f
    cosv = (tl.cos(fr) * attn_factor).to(tl.float16)
    sinv = (tl.sin(fr) * attn_factor).to(tl.float16)
    r_lo = y_lo * cosv - y_hi * sinv
    r_hi = y_hi * cosv + y_lo * sinv

    prow = pool_plane + (phys0.to(tl.int64) * (page_size // P) + pool % (page_size // P)) * D
    out_ty = pool_plane.dtype.element_ty
    tl.store(prow + offs_h, r_lo.to(out_ty))
    tl.store(prow + HALF + offs_h, r_hi.to(out_ty))
    if PASS > 0:
        y_ps = (m_ps * rstd * (tl.load(k_norm_w + offs_p, mask = ps_ok, other = 0.0).to(tl.float32) + 1.0)).to(tl.float16)
        tl.store(prow + offs_p, y_ps.to(out_ty), mask = ps_ok)


@triton.jit(do_not_specialize = ["k_len", "num_pages_per_seq", "num_splits", "split_len"])
def _qsa_sparse_split_kernel(
    q,                   # (bsz, 1, n_q_heads, head_dim) fp16, normed + roped
    k_cache,             # fp16 (pages, page_size, n_kv_heads, head_dim)
    v_cache,
    block_table,
    indices,             # (bsz, K_pad) i32 selected token positions, -1 padded
    partial_o,
    partial_ml,
    k_len,               # runtime: valid width of the index rows
    num_pages_per_seq,
    num_splits,
    split_len,
    k_scales,            # (rows, token_dim // 32) fp16 group scales (QCK > 0)
    v_scales,            # same for V (QCV > 0)
    h32,                 # (32, 32) fp16 H32 / sqrt(32) (QCK or QCV > 0)
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    K_pad: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGED: tl.constexpr = 1,
    QCK: tl.constexpr = 0,   # packed quantized K pages (bits), 0 = fp16
    QCV: tl.constexpr = 0,   # packed quantized V pages (bits), 0 = fp16
    KFMT: tl.constexpr = 0,  # QCK == 0 storage: 1 = fp8 E4M3 plane (cast), 2 = NVFP4 packed nibbles
    VFMT: tl.constexpr = 0,  # QCV == 0 storage: 1 = fp8 E4M3 plane (cast), 2 = NVFP4 packed nibbles
    FINAL: tl.constexpr = False, # single-split direct fp16 write to partial_o (skips combine)
    k_mean_ptr = None,
    k_fp16_ptr = None,
    v_fp16_ptr = None,
    fp16_slot_ptr = None,
    HAS_K_MEAN: tl.constexpr = False,
    HAS_SEALKV_FP16: tl.constexpr = False,
):
    """Gathered GQA flash-decoding phase 1 over an index list, q_len == 1: one program per
    (batch, kv_head, h_block, split), iterating the row's indices instead of the sequential
    kv range. Same partial layout as _paged_attn_decode_split_kernel, so the standard
    combine kernel reduces the splits. When FINAL=True (num_splits == 1), normalizes,
    inverse-rotates (if QCV > 0), and stores fp16 directly to partial_o."""
    pid = tl.program_id(0)
    split = tl.program_id(1)

    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(group_size, BLOCK_H)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads

    rows = tl.arange(0, BLOCK_H)
    row_h_local = h_block * BLOCK_H + rows
    q_head = kv_head * group_size + row_h_local
    valid_row = row_h_local < group_size

    n_start = split * split_len
    n_end = tl.minimum(n_start + split_len, k_len)

    offs_d = tl.arange(0, head_dim)
    q_base = (batch.to(tl.int64) * n_q_heads + q_head) * head_dim

    if n_start >= n_end:
        if FINAL:
            tl.store(partial_o + q_base[:, None] + offs_d[None, :],
                     tl.zeros((BLOCK_H, head_dim), tl.float16),
                     mask = valid_row[:, None])
        else:
            if split < num_splits:
                ml_base = (pid * num_splits + split) * BLOCK_H * 2
                tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_H,), -float("inf"), tl.float32))
                tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_H,), tl.float32))
        return

    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask = valid_row[:, None], other = 0.0)
    if QCK > 0:
        # Packed keys live in the H32-rotated domain: rotate q once, scores stay exact
        q_tile = _rot_h32(q_tile, h32, BLOCK_H, head_dim)

    qk_scale_log2e = scale * 1.4426950408889634
    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_H,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_H, head_dim), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        idx = tl.load(indices + batch * K_pad + offs_n, mask = offs_n < n_end, other = -1)
        # On the single-split prefill path (FINAL=True), skipping all-(-1) padded tiles
        # yields ~1.7-2x on padded rows and improves occupancy; on split-decode (FINAL=False,
        # 1-2 tiles/split) keep the loop branch-free so pipelining stays intact.
        has_any = (tl.max(idx, axis = 0) >= 0) if FINAL else True
        if has_any:
            valid_n = idx >= 0
            idx_c = tl.where(valid_n, idx, 0)
            if PAGED:
                phys = tl.load(block_table + batch * num_pages_per_seq + idx_c // page_size,
                               mask = valid_n, other = 0)
                tok = phys.to(tl.int64) * page_size + idx_c % page_size
            else:
                tok = idx_c.to(tl.int64)

            if KFMT == 2:
                # NVFP4 pages: nibble decode + per-16 E4M3 scales, raw domain (no H32)
                k_tile = _nvfp4_load_kt(k_cache, k_scales, tok, valid_n, kv_head,
                                        BLOCK_N, n_kv_heads, head_dim, head_dim,
                                        page_size, k_mean_ptr, k_fp16_ptr, fp16_slot_ptr,
                                        HAS_K_MEAN, HAS_SEALKV_FP16)
            elif QCK > 0:
                k_tile = _qc_load_kt(k_cache, k_scales, tok, kv_head, offs_d, valid_n, QCK, n_kv_heads, head_dim, head_dim)
            else:
                k_ptrs = k_cache + ((tok[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
                k_tile = tl.trans(tl.load(k_ptrs, mask = valid_n[:, None], other = 0.0))
                if KFMT == 1:
                    k_tile = k_tile.to(tl.float16)
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

            valid = valid_row[:, None] & valid_n[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)

            if VFMT == 2:
                # NVFP4 pages: nibble decode + per-16 E4M3 scales, unrotated (combine does not rotate)
                v_tile = _nvfp4_load_v(v_cache, v_scales, tok, valid_n, kv_head,
                                       BLOCK_N, n_kv_heads, head_dim, head_dim,
                                       page_size, v_fp16_ptr, fp16_slot_ptr,
                                       HAS_SEALKV_FP16)
            elif QCV > 0:
                # Rotated-domain values: partials stay rotated when FINAL=False
                v_tile = _qc_load_v(v_cache, v_scales, tok, kv_head, offs_d, valid_n, QCV, n_kv_heads, head_dim, head_dim)
            else:
                v_ptrs = v_cache + ((tok[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
                v_tile = tl.load(v_ptrs, mask = valid_n[:, None], other = 0.0)
                if VFMT == 1:
                    v_tile = v_tile.to(tl.float16)
            acc *= alpha[:, None]
            acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
            m = m_new

    if FINAL:
        denom = tl.where(l == 0.0, 1.0, l)
        o_tile = (acc / denom[:, None]).to(tl.float16)
        if QCV > 0:
            o_tile = _rot_h32(o_tile, h32, BLOCK_H, head_dim)
        tl.store(partial_o + q_base[:, None] + offs_d[None, :], o_tile, mask = valid_row[:, None])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_H * head_dim
            tl.store(partial_o + po_base + rows[:, None] * head_dim + offs_d[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_H * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


_sm_counts = {}

def _get_sms(dev):
    if dev.index not in _sm_counts:
        _sm_counts[dev.index] = torch.cuda.get_device_properties(dev.index).multi_processor_count
    return _sm_counts[dev.index]


def qsa_sparse_attend_rows(
    q: torch.Tensor,               # (R, n_q_heads, head_dim) fp16, normed + roped
    k: torch.Tensor,               # (rows, n_kv_heads, head_dim) fp16 (paged: flat cache view)
    v: torch.Tensor,
    indices: torch.Tensor,         # (R, K_pad) int32, -1 padded: flat k/v row indices, or
                                   # per-sequence cache positions in the paged form
    sm_scale: float,
    block_table: torch.Tensor | None = None,   # (R, num_pages) int32, one row per query row
    page_size: int = 0,
    qc: tuple | None = None,       # (k_scales, v_scales, k_bits, v_bits): k / v are the packed
                                   # int32 pages (CacheLayer_quant), dequantized online
    n_kv_heads: int | None = None, # required with qc (the packed rows carry no head axis)
    kv_format: str = "fp16",       # "fp16" | "fp8" | "nvfp4" page storage (ignored with qc)
    k_scales: torch.Tensor | None = None,   # NVFP4 per-16 E4M3 scales (kv_format = "nvfp4")
    v_scales: torch.Tensor | None = None,
    sealkv: tuple | None = None,            # SealKV: (k_mean, k_fp16, v_fp16, page_fp16_slot)
) -> torch.Tensor:
    """Eager gathered GQA attention, one index list per query row: the sparse prefill /
    eager-fallback form of the BC sparse decode kernels. block_table = None runs the flat
    (non-paged) variant over contiguous K/V (the nc path); with a block table, indices are
    cache positions mapped through it (the cached path). Splits size to the grid, so few
    rows (decode fallback) still fill the device. Returns (R, n_q_heads, head_dim) fp16."""
    from .triton_paged import _paged_attn_decode_combine_kernel
    R, H, hd = q.shape
    kfmt = vfmt = 0
    if qc is not None:
        k_scales, v_scales, k_bits, v_bits = qc
        assert n_kv_heads is not None and block_table is not None, \
            "qsa_sparse_attend_rows: packed K/V requires n_kv_heads and a block table"
        kvh = n_kv_heads
        h32 = _get_h32(q.device)
    elif kv_format == "nvfp4":
        assert k_scales is not None and v_scales is not None and block_table is not None, \
            "qsa_sparse_attend_rows: nvfp4 K/V requires k_scales/v_scales and a block table"
        kfmt = vfmt = 2
        k_bits = v_bits = 0
        kvh = k.shape[1] if n_kv_heads is None else n_kv_heads
        assert k.shape[1] == kvh and v.shape[1] == kvh, \
            "qsa_sparse_attend_rows: nvfp4 K/V rows must carry the kv-head axis"
        h32 = q
    elif kv_format == "fp8":
        assert block_table is not None, \
            "qsa_sparse_attend_rows: fp8 K/V requires a block table"
        kfmt = vfmt = 1
        k_bits = v_bits = 0
        k_scales = v_scales = q
        kvh = k.shape[1] if n_kv_heads is None else n_kv_heads
        assert k.shape[1] == kvh and v.shape[1] == kvh, \
            "qsa_sparse_attend_rows: fp8 K/V rows must carry the kv-head axis"
        h32 = q
    else:
        k_scales, v_scales, k_bits, v_bits = q, q, 0, 0
        kvh = k.shape[1]
        h32 = q
    group = H // kvh
    BLOCK_H = 16
    BLOCK_N = 32
    h_blocks = triton.cdiv(group, BLOCK_H)
    programs = R * kvh * h_blocks
    K_pad = indices.shape[1]
    dev = q.device
    paged = block_table is not None
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous() \
        and indices.is_contiguous() and k_scales.is_contiguous() and v_scales.is_contiguous()
    assert not paged or (block_table.is_contiguous() and block_table.shape[0] == R)

    splits = max(1, min(2 * _get_sms(dev) // programs, -(-K_pad // BLOCK_N), 128))
    final = splits == 1
    o = torch.empty((R, H, hd), dtype = torch.half, device = dev)
    bt_arg = block_table if paged else indices
    npr = block_table.shape[1] if paged else 0
    ps = page_size if paged else 1

    # Triton JIT launches on the CURRENT device; with a model split across GPUs this
    # layer's device need not be current
    with torch.cuda.device(dev):
        has_sealkv = kv_format == "nvfp4" and sealkv is not None
        km_ptr, kfp16_ptr, vfp16_ptr, slot_ptr = sealkv if has_sealkv else (q, q, q, q)
        ladder = [(bn, ns) for ns in (2, 1) for bn in halving_ladder(BLOCK_N)]
        pick_key = (H, kvh, hd, K_pad, paged, k_bits, v_bits, kfmt, vfmt, final, has_sealkv, BLOCK_H, ladder[0])
        dummy_f = _get_dummy_f32(dev)
        block_n, num_stages = pick_config(
            dev, "qsa_sparse_split", pick_key, ladder,
            lambda cfg: shared_bytes(
                _qsa_sparse_split_kernel,
                (q, k, v, bt_arg, indices, o if final else dummy_f, dummy_f,
                 K_pad, npr, splits, K_pad, k_scales, v_scales, h32),
                n_q_heads = H, n_kv_heads = kvh, page_size = ps,
                head_dim = hd, K_pad = K_pad, scale = float(sm_scale),
                BLOCK_H = BLOCK_H, BLOCK_N = cfg[0], PAGED = 1 if paged else 0,
                QCK = k_bits, QCV = v_bits, KFMT = kfmt, VFMT = vfmt, FINAL = final,
                k_mean_ptr = km_ptr, k_fp16_ptr = kfp16_ptr, v_fp16_ptr = vfp16_ptr,
                fp16_slot_ptr = slot_ptr, HAS_K_MEAN = has_sealkv, HAS_SEALKV_FP16 = has_sealkv,
                num_warps = 4, num_stages = cfg[1],
            ),
        )
        per_split = -(-K_pad // splits)
        split_len = -(-per_split // block_n) * block_n
        if final:
            _qsa_sparse_split_kernel[(programs, 1)](
                q, k, v, bt_arg, indices, o, dummy_f,
                K_pad, npr, 1, split_len,
                k_scales, v_scales, h32,
                n_q_heads = H, n_kv_heads = kvh, page_size = ps,
                head_dim = hd, K_pad = K_pad, scale = float(sm_scale),
                BLOCK_H = BLOCK_H, BLOCK_N = block_n, PAGED = 1 if paged else 0,
                QCK = k_bits, QCV = v_bits, KFMT = kfmt, VFMT = vfmt, FINAL = True,
                k_mean_ptr = km_ptr, k_fp16_ptr = kfp16_ptr, v_fp16_ptr = vfp16_ptr,
                fp16_slot_ptr = slot_ptr, HAS_K_MEAN = has_sealkv, HAS_SEALKV_FP16 = has_sealkv,
                num_warps = 4, num_stages = num_stages,
            )
        else:
            partial_o = g_tensor_cache.get_scratch(dev, programs * splits * BLOCK_H * hd, torch.float, "qsa_part_o", R)
            partial_ml = g_tensor_cache.get_scratch(dev, programs * splits * BLOCK_H * 2, torch.float, "qsa_part_ml", R)
            _qsa_sparse_split_kernel[(programs, splits)](
                q, k, v, bt_arg, indices, partial_o, partial_ml,
                K_pad, npr, splits, split_len,
                k_scales, v_scales, h32,
                n_q_heads = H, n_kv_heads = kvh, page_size = ps,
                head_dim = hd, K_pad = K_pad, scale = float(sm_scale),
                BLOCK_H = BLOCK_H, BLOCK_N = block_n, PAGED = 1 if paged else 0,
                QCK = k_bits, QCV = v_bits, KFMT = kfmt, VFMT = vfmt, FINAL = False,
                k_mean_ptr = km_ptr, k_fp16_ptr = kfp16_ptr, v_fp16_ptr = vfp16_ptr,
                fp16_slot_ptr = slot_ptr, HAS_K_MEAN = has_sealkv, HAS_SEALKV_FP16 = has_sealkv,
                num_warps = 4, num_stages = num_stages,
            )
            rows_sub, d_sub = combine_subtiles(BLOCK_H, hd)
            _paged_attn_decode_combine_kernel[(programs, (BLOCK_H // rows_sub) * (hd // d_sub))](
                partial_o, partial_ml, o, h32, splits, partial_ml,
                QCV = v_bits, HAS_SINKS = False, q_len = 1, n_q_heads = H, n_kv_heads = kvh,
                head_dim = hd, HD_PAD = hd, V_DIM = hd, BLOCK_ROWS = BLOCK_H,
                ROWS_SUB = rows_sub, D_SUB = d_sub,
                num_warps = 4, num_stages = 1,
            )
    return o


# ----------------------------------------------------------------------------------------------
# Exact union-grouped QSA sparse prefill (fp16 K/V, R >= 256)
#
# Consecutive query tokens select heavily overlapping sets of compressed blocks (~60-75%
# overlap for G=5 tokens on Qwen3.8). Packing G * group_size query heads into BM=64 and
# iterating the sorted union of their selected blocks loads each shared K/V block once instead
# of G times while keeping exact per-(query, block) selection + causal masking.
# ----------------------------------------------------------------------------------------------

@triton.jit(do_not_specialize = ["R", "pos0", "nb", "nb_words"])
def _qsa_union_scatter_kernel(
    pool_idx,       # (R, KP_pool) i32 selected complete pool ids, -1 padded
    bitmap_i32,     # (n_groups, nb_words) i32 zeroed; 4 uint8 block masks packed per int32
    R,
    pos0,           # absolute cache position of row 0
    nb,             # total blocks visible to the last row (including any incomplete tail block)
    nb_words,       # cdiv(nb, 4)
    K_sel: tl.constexpr,    # valid columns in pool_idx (block_topk)
    KP_pool: tl.constexpr,  # row stride of pool_idx
    CR: tl.constexpr,       # compress_ratio
    G: tl.constexpr,        # query rows per group (<= 8)
    BK: tl.constexpr,
):
    g = tl.program_id(0)
    j = tl.program_id(1)
    row = g * G + j
    if row >= R:
        return
    bit = 1 << j
    bm_base = bitmap_i32 + g.to(tl.int64) * nb_words
    p_base = pool_idx + row.to(tl.int64) * KP_pool

    for k0 in range(0, K_sel, BK):
        ok = k0 + tl.arange(0, BK)
        blk = tl.load(p_base + ok, mask = ok < K_sel, other = -1)
        valid = (blk >= 0) & (blk < nb)
        bc = tl.where(valid, blk, 0)
        tl.atomic_or(bm_base + (bc >> 2), tl.where(valid, bit << ((bc & 3) * 8), 0), mask = valid)

    # Mark the incomplete tail block iff this query does not finish a complete pool
    # (matches _dsa_pool_expand_kernel: vis = pos + 1, tcount = vis % CR)
    vis = pos0 + row + 1
    if (vis % CR) != 0:
        tb = vis // CR
        if tb < nb:
            tl.atomic_or(bm_base + (tb >> 2), bit << ((tb & 3) * 8))


@triton.jit(do_not_specialize = ["nb", "nb_words", "max_u"])
def _qsa_union_compact_kernel(
    bitmap_i32,     # (n_groups, nb_words) i32
    block_table,    # (num_pages,) i32 (unused when PAGED == 0)
    union_phys,     # (n_groups, max_u) i32 physical start token of each block
    union_blks,     # (n_groups, max_u) i32 logical block id
    union_masks,    # (n_groups, max_u) u8 bitmask of queries in group selecting each block
    union_len,      # (n_groups,) i32 compacted count per group
    nb,
    nb_words,
    max_u,
    CR: tl.constexpr,
    page_size: tl.constexpr,
    PAGED: tl.constexpr,
    BC: tl.constexpr,
):
    g = tl.program_id(0)
    bm_base = bitmap_i32 + g.to(tl.int64) * nb_words
    up_base = union_phys + g.to(tl.int64) * max_u
    ub_base = union_blks + g.to(tl.int64) * max_u
    um_base = union_masks + g.to(tl.int64) * max_u
    out_pos = 0
    ob = tl.arange(0, BC)
    for b0 in range(0, nb, BC):
        blk = b0 + ob
        in_rng = blk < nb
        w = tl.load(bm_base + (blk >> 2), mask = in_rng, other = 0)
        m = ((w >> ((blk & 3) * 8)) & 0xFF).to(tl.uint8)
        nz = in_rng & (m != 0)
        cnt = tl.sum(nz.to(tl.int32), axis = 0)
        if cnt > 0:
            dst = out_pos + tl.cumsum(nz.to(tl.int32), axis = 0) - 1
            tok0 = blk * CR
            if PAGED:
                phys = tl.load(block_table + tok0 // page_size, mask = nz, other = 0)
                ptok0 = phys * page_size + tok0 % page_size
            else:
                ptok0 = tok0
            tl.store(up_base + dst, ptok0, mask = nz)
            tl.store(ub_base + dst, blk, mask = nz)
            tl.store(um_base + dst, m, mask = nz)
            out_pos += cnt
    tl.store(union_len + g, out_pos)


@triton.jit(do_not_specialize = ["R", "pos0", "kv_rows", "max_u"])
def _qsa_union_attn_kernel(
    q,              # (R, n_q_heads, head_dim) fp16
    k_cache,        # (kv_rows, n_kv_heads, head_dim) fp16
    v_cache,        # (kv_rows, n_kv_heads, head_dim) fp16
    union_phys,     # (n_groups, max_u) i32
    union_blks,     # (n_groups, max_u) i32
    union_masks,    # (n_groups, max_u) u8
    union_len,      # (n_groups,) i32
    o,              # (R, n_q_heads, head_dim) fp16
    R,
    pos0,
    kv_rows,
    max_u,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    CR: tl.constexpr,
    scale: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_BLKS: tl.constexpr,
    SPLIT_D: tl.constexpr,
):
    kv_head = tl.program_id(0)
    g = tl.program_id(1)
    GROUP_SIZE: tl.constexpr = n_q_heads // n_kv_heads
    BLOCK_N: tl.constexpr = BLOCK_BLKS * CR
    HD2: tl.constexpr = head_dim // 2
    # Sorted union_blks: only the trailing blocks can hold any query's incomplete tail block
    TAIL_GUARD: tl.constexpr = (G + CR - 1) // CR + 1

    om = tl.arange(0, BM)
    q_local = om // GROUP_SIZE
    h_local = om - q_local * GROUP_SIZE
    q_row = g * G + q_local
    valid_m = (q_local < G) & (q_row < R)
    q_head = kv_head * GROUP_SIZE + h_local
    q_bit = (1 << tl.minimum(q_local, 7)).to(tl.uint8)
    q_pos = pos0 + q_row
    qk_scale_log2e: tl.constexpr = scale * 1.4426950408889634
    q_base = q + (q_row[:, None].to(tl.int64) * n_q_heads + q_head[:, None]) * head_dim

    if SPLIT_D:
        od0 = tl.arange(0, HD2)
        od1 = HD2 + od0
        q0 = tl.load(q_base + od0[None, :], mask = valid_m[:, None], other = 0.0)
        q1 = tl.load(q_base + od1[None, :], mask = valid_m[:, None], other = 0.0)
        acc0 = tl.zeros((BM, HD2), tl.float32)
        acc1 = tl.zeros((BM, HD2), tl.float32)
    else:
        offs_d = tl.arange(0, head_dim)
        q_tile = tl.load(q_base + offs_d[None, :], mask = valid_m[:, None], other = 0.0)
        acc = tl.zeros((BM, head_dim), tl.float32)

    U = tl.load(union_len + g)
    up_base = union_phys + g.to(tl.int64) * max_u
    ub_base = union_blks + g.to(tl.int64) * max_u
    um_base = union_masks + g.to(tl.int64) * max_u

    m = tl.full((BM,), -float("inf"), tl.float32)
    l = tl.full((BM,), 0.0, tl.float32)
    on = tl.arange(0, BLOCK_N)
    ob_idx = on // CR
    or_idx = on - ob_idx * CR

    for u0 in range(0, U, BLOCK_BLKS):
        u_off = u0 + ob_idx
        u_valid = u_off < U
        ptok = tl.load(up_base + u_off, mask = u_valid, other = 0).to(tl.int64) + or_idx
        kv_valid = u_valid & (ptok < kv_rows)
        bmask = tl.load(um_base + u_off, mask = u_valid, other = 0)
        kv_row_base = (ptok[:, None] * n_kv_heads + kv_head) * head_dim

        if SPLIT_D:
            k0 = tl.trans(tl.load(k_cache + kv_row_base + od0[None, :], mask = kv_valid[:, None], other = 0.0))
            scores = tl.dot(q0, k0)
            k1 = tl.trans(tl.load(k_cache + kv_row_base + od1[None, :], mask = kv_valid[:, None], other = 0.0))
            scores = tl.dot(q1, k1, scores) * qk_scale_log2e
        else:
            k_tile = tl.trans(tl.load(k_cache + kv_row_base + offs_d[None, :], mask = kv_valid[:, None], other = 0.0))
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

        valid = valid_m[:, None] & kv_valid[None, :] & ((bmask[None, :] & q_bit[:, None]) != 0)
        if u0 + BLOCK_BLKS + TAIL_GUARD >= U:
            blk = tl.load(ub_base + u_off, mask = u_valid, other = 0)
            valid = valid & ((blk * CR + or_idx)[None, :] <= q_pos[:, None])
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        ph = p.to(tl.float16)

        if SPLIT_D:
            v0 = tl.load(v_cache + kv_row_base + od0[None, :], mask = kv_valid[:, None], other = 0.0)
            acc0 = tl.dot(ph, v0, acc0 * alpha[:, None])
            v1 = tl.load(v_cache + kv_row_base + od1[None, :], mask = kv_valid[:, None], other = 0.0)
            acc1 = tl.dot(ph, v1, acc1 * alpha[:, None])
        else:
            v_tile = tl.load(v_cache + kv_row_base + offs_d[None, :], mask = kv_valid[:, None], other = 0.0)
            acc = tl.dot(ph, v_tile, acc * alpha[:, None])
        m = m_new

    denom = tl.where(l == 0.0, 1.0, l)
    o_base = o + (q_row[:, None].to(tl.int64) * n_q_heads + q_head[:, None]) * head_dim
    if SPLIT_D:
        tl.store(o_base + od0[None, :], (acc0 / denom[:, None]).to(tl.float16), mask = valid_m[:, None])
        tl.store(o_base + od1[None, :], (acc1 / denom[:, None]).to(tl.float16), mask = valid_m[:, None])
    else:
        tl.store(o_base + offs_d[None, :], (acc / denom[:, None]).to(tl.float16), mask = valid_m[:, None])


def qsa_union_eligible(
    R: int,
    pos0: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    cr: int,
    page_size: int = 0,
) -> bool:
    """Whether a single-sequence QSA sparse prefill qualifies for the exact union-grouped path."""
    if not _qsa_union_enable or R < _QSA_UNION_MIN_R:
        return False
    if cr < 2 or (cr & (cr - 1)) != 0 or cr > 32:
        return False
    if head_dim < 32 or (head_dim & (head_dim - 1)) != 0:
        return False
    if page_size > 0 and page_size % cr != 0:
        return False
    group_size = n_q_heads // n_kv_heads
    G = min(8, 64 // group_size)
    if G < 2:
        return False
    nb = triton.cdiv(pos0 + R, cr)
    n_groups = triton.cdiv(R, G)
    if n_groups * triton.cdiv(nb, 4) * 4 > _QSA_UNION_MAX_BM_BYTES:
        return False
    return True


def qsa_sparse_attend_union(
    q: torch.Tensor,               # (R, n_q_heads, head_dim) fp16 contiguous
    k: torch.Tensor,               # (rows, n_kv_heads, head_dim) fp16 contiguous
    v: torch.Tensor,               # (rows, n_kv_heads, head_dim) fp16 contiguous
    pool_idx: torch.Tensor,        # (R, KP_pool) i32 contiguous, -1 padded
    pos0: int,
    k_sel: int,                    # block_topk
    cr: int,                       # compress_ratio
    sm_scale: float,
    block_table: torch.Tensor | None = None,   # (num_pages,) i32 contiguous (PAGED=1) or None
    page_size: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact union-grouped QSA sparse attention for one sequence of R consecutive query rows."""
    R, H, hd = q.shape
    kvh = k.shape[1]
    dev = q.device
    kp_pool = pool_idx.shape[1]
    group_size = H // kvh
    BM = 64
    G = min(8, BM // group_size)
    n_groups = triton.cdiv(R, G)
    nb = triton.cdiv(pos0 + R, cr)
    nb_words = triton.cdiv(nb, 4)
    max_u = max(1, min(nb, G * k_sel + G))
    paged = block_table is not None
    bt_arg = block_table if paged else pool_idx
    ps = page_size if paged else 1
    o = out if out is not None else torch.empty((R, H, hd), dtype = torch.half, device = dev)

    bitmap = torch.zeros((n_groups, nb_words), dtype = torch.int32, device = dev)
    union_phys = torch.empty((n_groups, max_u), dtype = torch.int32, device = dev)
    union_blks = torch.empty((n_groups, max_u), dtype = torch.int32, device = dev)
    union_masks = torch.empty((n_groups, max_u), dtype = torch.uint8, device = dev)
    union_len = torch.empty((n_groups,), dtype = torch.int32, device = dev)

    split_d = hd >= 256
    if ROCM:
        bn_cands = [(64, 4, 1), (32, 4, 1)]
    elif split_d:
        bn_cands = [(128, 8, 1), (64, 8, 1), (64, 4, 1), (32, 4, 2), (32, 4, 1)]
    else:
        bn_cands = [(128, 8, 1), (64, 4, 2), (64, 4, 1), (32, 4, 2), (32, 4, 1)]
    cands = [(bn // cr, nw, ns) for bn, nw, ns in bn_cands if bn >= cr and bn % cr == 0]

    with torch.cuda.device(dev):
        bk_sc = min(256, triton.next_power_of_2(max(k_sel, 32)))
        _qsa_union_scatter_kernel[(n_groups, G)](
            pool_idx, bitmap, R, pos0, nb, nb_words,
            K_sel = k_sel, KP_pool = kp_pool, CR = cr, G = G, BK = bk_sc,
            num_warps = 4,
        )
        _qsa_union_compact_kernel[(n_groups,)](
            bitmap, bt_arg, union_phys, union_blks, union_masks, union_len,
            nb, nb_words, max_u,
            CR = cr, page_size = ps, PAGED = 1 if paged else 0, BC = 256,
            num_warps = 4,
        )
        kv_rows = k.shape[0]
        pick_key = (H, kvh, hd, cr, G, BM, split_d)
        block_blks, nw, ns = pick_config(
            dev, "qsa_union_attn", pick_key, cands,
            lambda c: shared_bytes(
                _qsa_union_attn_kernel,
                (q, k, v, union_phys, union_blks, union_masks, union_len, o,
                 R, pos0, kv_rows, max_u),
                n_q_heads = H, n_kv_heads = kvh, head_dim = hd, CR = cr,
                scale = float(sm_scale), G = G, BM = BM, BLOCK_BLKS = c[0], SPLIT_D = split_d,
                num_warps = c[1], num_stages = c[2],
            ),
        )
        _qsa_union_attn_kernel[(kvh, n_groups)](
            q, k, v, union_phys, union_blks, union_masks, union_len, o,
            R, pos0, kv_rows, max_u,
            n_q_heads = H, n_kv_heads = kvh, head_dim = hd, CR = cr,
            scale = float(sm_scale), G = G, BM = BM, BLOCK_BLKS = block_blks, SPLIT_D = split_d,
            num_warps = nw, num_stages = ns,
        )
    return o
