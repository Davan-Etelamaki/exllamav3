"""Roofline / speedup model — formulas VERBATIM from arXiv:2608.09444v2 §5
and Appendix B (© Schwethelm et al., CC BY 4.0); the Python below is our own.

Verbatim (Eq. 1, §5): "Let F_r be the FLOPs of one recurrent-core application
for a single token, and F_0 the loop-independent FLOPs of the prelude and coda
(i.e., the boundary stages). Fixed-depth decoding requires F_0 + r_max·F_r and
adaptive-depth decoding F_0 + r_t·F_r. ... the FLOP-based upper bound on decode
speedup is
    S_dec = (F_0 + r_max·F_r) / (F_0 + d̄·F_r) ≤ r_max / d̄.                (1)
"
Verbatim (Eq. 2, §5): "Let α denote the measured fraction of time spent on
prefill. Adjusting the decode-only bound gives the end-to-end speedup estimate
    S_e2e = (α + (1−α)/S_dec)^(−1).                                       (2)
"
Verbatim (§5, recurrent batch latency): "With N_b batch tokens and N_c context
tokens (KV entries), we model the total recurrent step latency as
    t(N_c, N_b) = δ + γ·N_b + α·N_c,
where δ is the fixed weight-reload cost, γ·N_b the core computation cost, and
α·N_c the KV cache streaming cost.
"
Verbatim (Eq. 4, App. B): "At a fixed context length L, each of the N_b = B
batch tokens reads L KV entries, so N_c = B·L and the model reduces to
    t(B) = δ + (γ + α·L)·B.                                               (4)
... The saturation batch size is B* = δ/(γ + α·L), which falls with L as the
KV-cache streaming cost α·L grows."

NOTE (ours): the paper overloads α — prefill time fraction in Eq. 2, KV-stream
coefficient in t(N_c, N_b). Distinct names below: alpha_prefill vs alpha_kv.
Coefficients are per-device and must be fitted from measured points before
any extrapolation.
"""
from __future__ import annotations


def decode_speedup_bound(f0: float, fr: float, r_max: float, mean_depth: float) -> float:
    """Eq. 1: S_dec = (F0 + r_max·F_r) / (F0 + d̄·F_r)."""
    if mean_depth <= 0:
        raise ValueError("mean exit depth must be positive")
    return (f0 + r_max * fr) / (f0 + mean_depth * fr)


def e2e_speedup(s_dec: float, alpha_prefill: float) -> float:
    """Eq. 2: S_e2e = (α + (1−α)/S_dec)^(−1), α = measured prefill time fraction."""
    if not 0.0 <= alpha_prefill < 1.0:
        raise ValueError("prefill fraction must be in [0, 1)")
    return 1.0 / (alpha_prefill + (1.0 - alpha_prefill) / s_dec)


def recurrent_step_latency(delta: float, gamma: float, alpha_kv: float,
                           n_b: int, n_c: int) -> float:
    """§5 model: t(N_c, N_b) = δ + γ·N_b + α·N_c (seconds; coefficients fit per device)."""
    return delta + gamma * n_b + alpha_kv * n_c


def step_latency_at_context(delta: float, gamma: float, alpha_kv: float,
                            batch: int, context_len: float) -> float:
    """Eq. 4 (N_c = B·L): t(B) = δ + (γ + α·L)·B."""
    return delta + (gamma + alpha_kv * context_len) * batch


def saturation_batch(delta: float, gamma: float, alpha_kv: float, context_len: float) -> float:
    """App. B: B* = δ/(γ + α·L) — memory-bound/compute-bound transition."""
    denom = gamma + alpha_kv * context_len
    if denom <= 0:
        raise ValueError("slope must be positive")
    return delta / denom


def refill_helps(delta: float, gamma: float, alpha_kv: float,
                 context_len: float, batch: int) -> bool:
    """§5 regime criterion (ours as code): refill pays where the step is
    memory-bound, i.e. batch below B*(L): shrinking the batch there saves
    little latency, so filling freed slots is near-free. Above B*
    (compute-bound), no-refill already benefits from exits."""
    return batch < saturation_batch(delta, gamma, alpha_kv, context_len)