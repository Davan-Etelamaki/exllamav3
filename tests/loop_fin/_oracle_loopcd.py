"""VENDORED VERBATIM from github.com/alesha-pro/Strata @ feat/looped-qwen4exp,
vllm_looped_qwen38/loop_guards.py (loop_guards.py). Mechanical ast extract; no edits except
the _require/_is_compiling/math/Union shims below. Golden oracle for
tests/loop_fin/test_loopcd_conformance.py."""
import math
from typing import Any, Union
import torch
def _require(cond, msg):
    assert cond, msg
def _is_compiling():
    return False
def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-token RMS norm of ``src`` to ``ref`` in FP32."""
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + float(eps))
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + float(eps))
    return sf * (ref_rms / src_rms)
def detect_outlier_mask_fp32(
    h: torch.Tensor,
    outlier_rms_thresh: float = 8.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(keep_mask, rms)`` in FP32 where ``keep_mask`` is True on normal channels.

    Channels with ``|h_i| > outlier_rms_thresh * rms(h)`` are flagged False so
    LoopCD extrapolation does not amplify massive outlier coordinates.
    """
    _require(math.isfinite(float(outlier_rms_thresh)) and float(outlier_rms_thresh) >= 0.0,
             f"outlier_rms_thresh must be finite and >= 0, got {outlier_rms_thresh!r}")
    hf = h.float()
    rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + float(eps))
    if float(outlier_rms_thresh) == 0.0:
        return torch.ones_like(hf, dtype=torch.bool), rms
    lim = float(outlier_rms_thresh) * rms
    keep_mask = torch.abs(hf) <= lim
    return keep_mask, rms
def outlier_guarded_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    omega: Union[float, torch.Tensor],
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 8.0,
    thinking: Union[bool, torch.Tensor] = True,
    eps: float = 1e-6,
    return_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply LoopCD-Hidden extrapolation with FP32 outlier-channel masking and thinking gating.

    When ``outlier_rms_thresh == 0.0`` and ``thinking is True``, this matches
    standard ``LoopCD-Hidden`` extrapolation bit-for-bit. When ``outlier_rms_thresh > 0``,
    coordinates exceeding ``outlier_rms_thresh * rms(m_prev)`` remain exact and are
    excluded from ``rms_match`` so outlier magnitudes do not skew normal-channel scale.
    """
    _require(m_prev.shape == m_ref.shape, f"Shape mismatch: m_prev={tuple(m_prev.shape)}, m_ref={tuple(m_ref.shape)}")
    if isinstance(omega, torch.Tensor):
        omega_f = omega.to(device=m_prev.device, dtype=torch.float32)
        if return_stats and not _is_compiling():
            _require(bool(torch.isfinite(omega_f).all().item()), "omega tensor must be finite")
        omega_nonzero = omega_f != 0.0
    else:
        _require(math.isfinite(float(omega)), f"omega must be finite, got {omega!r}")
        if float(omega) == 0.0:
            return m_prev, {"applied": False, "outlier_count": 0, "thinking_gated": False}
        omega_f = float(omega)
        omega_nonzero = None

    if isinstance(thinking, bool) and not thinking:
        return m_prev, {"applied": False, "outlier_count": 0, "thinking_gated": True}

    mf = m_prev.float()
    rf = m_ref.float()
    keep_mask, _ = detect_outlier_mask_fp32(mf, outlier_rms_thresh=outlier_rms_thresh, eps=eps)

    if isinstance(thinking, torch.Tensor):
        t_mask = thinking.to(device=mf.device, dtype=torch.bool)
        while t_mask.ndim < mf.ndim:
            t_mask = t_mask.unsqueeze(-1)
        active_mask = keep_mask & t_mask
    else:
        t_mask = None
        active_mask = keep_mask

    delta = torch.where(active_mask, mf - rf, torch.zeros_like(mf))
    h_cd = mf + omega_f * delta
    if rms_match_enabled:
        if float(outlier_rms_thresh) == 0.0 and t_mask is None:
            h_cd = rms_match_fp32(h_cd, mf, eps=eps)
        else:
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(active_mask, h_scaled, mf)

    h_out = h_cd.to(m_prev.dtype)
    if omega_nonzero is not None:
        h_out = torch.where(omega_nonzero, h_out, m_prev)

    if return_stats and not _is_compiling():
        outlier_count = int((~keep_mask).sum().item()) if float(outlier_rms_thresh) > 0.0 else 0
        thinking_gated = bool((~t_mask).any().item()) if t_mask is not None else False
        info: dict[str, Any] = {
            "applied": True,
            "outlier_count": outlier_count,
            "thinking_gated": thinking_gated,
        }
    else:
        info = {"applied": True, "outlier_count": None, "thinking_gated": None}
    return h_out, info
