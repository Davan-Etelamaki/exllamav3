"""LoopCD-Hidden extrapolation, engine-side mirror of the reference mechanics.

Reference: github.com/alesha-pro/Strata @ feat/looped-qwen4exp,
vllm_looped_qwen38/loop_guards.py:248-300 (outlier_guarded_loopcd_hidden) and
loop_guards.py:33-39 (rms_match_fp32, vendored in tests/loop_parity/_vendor/
_rms_shim.py — formulas mirrored verbatim, conformance judged by
tests/loop_fin against that oracle).

Semantics (reference conformance contract):
  m <- (1+w)*m - w*m_ref on NON-outlier channels (delta form: h = m + w*(m - m_ref)),
  ratio-preserving RMS renorm to m's own RMS afterwards (eps 1e-6), outlier channels
  (> thresh * rms(m)) excluded from both the delta and the renorm.
  omega == 0.0 returns the input UNTOUCHED (reference fast path, loop_guards.py:275
  — published RLVR checkpoints ship loop_cd_omega: 0.0, ckpt_final.json, so the
  first-boot behaviour is provably identity, bit-for-bit).

Thinking-mask gating and per-token masks (reference tensor-omega variant) are the
draft-mode extras we do not need at boot: published recipe passes bool thinking and
scalar omega; the tensor variant is intentionally not ported (improved-deviation:
same output for the shipped config; extra machinery would be dead code here).
"""
from __future__ import annotations

import torch


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # verbatim mirror of loop_guards.py:33-39 (ratio-preserving scale, fp32)
    src_f = src.float()
    ref_f = ref.float()
    src_rms = torch.sqrt(torch.mean(src_f * src_f, dim=-1, keepdim=True) + float(eps))
    ref_rms = torch.sqrt(torch.mean(ref_f * ref_f, dim=-1, keepdim=True) + float(eps))
    return src_f * (ref_rms / src_rms)


def detect_outlier_mask_fp32(x: torch.Tensor, *, thresh: float, eps: float = 1e-6):
    """Channels exceeding thresh*rms(row) are outliers → excluded from the delta
    and from rms_match. Mirrors loop_guards.detect_outlier_mask_fp32 (row-wise rms,
    coord-wise mask), verified by tests/loop_fin/test_loopcd_conformance.py."""
    hf = x.float()
    rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + float(eps))
    if thresh == 0.0:
        return torch.ones_like(hf, dtype=torch.bool), rms
    return torch.abs(hf) <= float(thresh) * rms, rms


def outlier_guarded_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    omega: float,
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 8.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    if m_prev.shape != m_ref.shape:
        raise ValueError(f"LoopCD shape mismatch: {tuple(m_prev.shape)} vs {tuple(m_ref.shape)}")
    if float(omega) == 0.0:
        # reference fast path (loop_guards.py:275-277): returns m_prev unchanged
        return m_prev
    mf = m_prev.float()
    rf = m_ref.float()
    keep_mask, _ = detect_outlier_mask_fp32(mf, thresh=outlier_rms_thresh, eps=eps)
    delta = torch.where(keep_mask, mf - rf, torch.zeros_like(mf))
    h = mf + float(omega) * delta
    if rms_match_enabled:
        if float(outlier_rms_thresh) == 0.0:
            h = rms_match_fp32(h, mf, eps=eps)
        else:
            # reference masked renorm (loop_guards.py:300-312) verbatim: kept-support
            # mean-square scale, eps inside the roots, outliers restored to m_prev
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
            h = torch.where(cnt > 0.0, h * scale, h)
            h = torch.where(keep_mask, h, mf)
    return h.to(m_prev.dtype)