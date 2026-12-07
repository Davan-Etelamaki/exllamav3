"""FP32 HyperConnection carrier modules for the looped-FlashNext overlay.

These are the two net-new modules named by the loop-readiness design
("HC carrier modules: WorkspaceEntry + CrossPassMixer — author as Modules
consuming/producing the 4x2560 stream at the core seam"). They consume EXACTLY
the tensor families enumerated in X3_overlays/alesha_ckpt_final_tensors.json:

    workspace_entry.{entry_a, entry_b, g_state_base, g_mix_base,
                     g_state_pass, g_state_rem, g_mix_pass, g_mix_rem,
                     norm_s.weight, norm_a.weight}                      10 tensors
    core_steps.<i>.mixer.{mix_a, mix_b, gamma, delta_kappa,
                          gamma_pass, gamma_rem, dkappa_pass, dkappa_rem,
                          norm.weight}                                  9 per core step

Semantics are the 4-stream HyperConnection algebra of the vendored Strata oracle
(tests/loop_parity/_vendor/strata_layers.py: HCPreFoldedWorkspaceEntry /
HCPreFoldedCrossPassMixer), reproduced operation-for-operation: per-stream
grouped RMS, per-pass (p_idx, rem_idx) gate pre-fold at staging time with slot
clamping, rank-limited delta, and the final gated blend. Every (p_idx, rem_idx)
gate is pre-folded ONCE per pass at load/stage time, so the hot forward has zero
dynamic indexing (their CUDA-Graph/compile compatibility contract, layers.py:12-14).

Numerics contract (rung ③): storage defaults to FP32
(`storage_dtype=torch.float32`) and forward ALWAYS accumulates in FP32; a
BF16-stored carrier (the bf16-carrier lever, halves resident bytes) keeps the identical
forward — buffers simply promote at use, so bf16-storage vs fp32 reference must
stay inside rel_rms <= 5e-3 (fenced in tests/loop_carriers).

Like every module in this directory this file imports nothing but torch: it is
CPU-importable and CUDA-extension-free, which is what the CPU-only parity lane
requires (tests/loop_parity/conftest.py rationale).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn


def clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    """Slot clamp mirror of their _clamp_slot (Strata layers.py:27-31). The
    conditioning grids carry n_slots = max_passes - 1 rows (7 in both shipped
    checkpoints); passes beyond the trained horizon saturate at the last row."""
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def pass_slots(p: int, T: int) -> tuple[int, int]:
    """(p_idx, rem_idx) conditioning slots for loop pass p (1-based) of T total.
    Pinned to their loader algebra (modeling_looped_qwen4_exp.py:673-681 via
    tests/loop_parity/our_compose.py:46-48): p_idx = p - 1, rem_idx = T - 1 - p."""
    return p - 1, T - 1 - p


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    """Per-(token, stream) RMS in FP32, broadcast across each stream of width
    D // hc_count (oracle: strata_layers.py:70-75; whole-vector RMS was
    falsified RED by the rung-2 whole_rms sabotage)."""
    d = x.shape[-1] // hc_count
    grouped = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + eps)
    return rms.expand_as(grouped).reshape(x.shape)


class CarrierGroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm matching qwen4_exp_mlx.GroupedRMSNorm(hc_count*hidden,
    hidden) — identical algebra to the oracle GroupedStandardRMSNorm
    (strata_layers.py:78-92), weight centered at 1.0, eps 1e-6 default."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6,
                 storage_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.dims, dtype=storage_dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        w = self.weight.float()
        grouped = x.reshape(*orig_shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + self.eps)
        return normed.reshape(orig_shape) * w


def _resolve_buf(mod: nn.Module, dotted: str) -> torch.Tensor:
    cur: nn.Module = mod
    parts = dotted.split(".")
    for part in parts[:-1]:
        cur = getattr(cur, part)
    return getattr(cur, parts[-1])


def _validate_staged(mod: nn.Module, staged: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    for name, val in staged.items():
        tgt = _resolve_buf(mod, name)
        if tuple(tgt.shape) != tuple(val.shape):
            # Looped-Qwen4-35B producers store some carriers per-stream
            # ([hc, H, r]) where buffers are stream-contiguous flat rows
            # ([hc*H, r]): a row-major reshape is memory-order-identical
            # (flatten of stream-row order == the flat layout). Different
            # numel stays RED. X3 tensors already arrive flat — no-op there.
            if val.numel() == tgt.numel():
                staged[name] = val = val.reshape(tuple(tgt.shape))
            else:
                raise ValueError(
                    f"Buffer shape mismatch for {type(mod).__name__}.{name}: "
                    f"expected {tuple(tgt.shape)}, got {tuple(val.shape)}"
                )
    return staged


def _commit_staged(mod: nn.Module, staged: Dict[str, torch.Tensor]) -> None:
    # Cached buffers arrive dirty: every commit is a full in-place
    # overwrite of the destination buffer (copy_ over the whole tensor), never a
    # partial write, so stale contents from a previous stage/adapters cannot leak.
    for name, val in staged.items():
        tgt = _resolve_buf(mod, name)
        tgt.data.copy_(val.to(device=tgt.device, dtype=tgt.dtype))


class HCWorkspaceEntry(nn.Module):
    """Carrier #1: 4-stream HyperConnection recurrent entry gate at the core
    seam. Consumes the 10 `workspace_entry.*` tensors (CONSUMED_NAMES).

    forward(anchor, s_prev):
        ns = norm_s(s_prev); na = norm_a(anchor)
        s_hat = ns * rms_per_stream(anchor)          # per-stream, NOT whole-vector
        delta = (cat([ns, na]) @ entry_a.T) @ entry_b.T
        out   = anchor + gs_eff*(s_hat - anchor) + gm_eff*delta
    with gs_eff = tanh(g_state_base + g_state_pass[p_idx] + g_state_rem[rem_idx])
    and gm_eff  = g_mix_base  + g_mix_pass[p_idx]  + g_mix_rem[rem_idx]  pre-folded
    at staging time for the pass this instance serves.
    """

    #: overlay tensor names this module consumes (no suffix guessing: exact list)
    ENTRY_PREFIX = "workspace_entry."
    CONSUMED_NAMES = frozenset({
        "workspace_entry." + n for n in (
            "entry_a", "entry_b", "g_state_base", "g_mix_base",
            "g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem",
            "norm_s.weight", "norm_a.weight",
        )
    })

    def __init__(self, hidden_size: int, hc_mult: int, rank: int, eps: float = 1e-6,
                 storage_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.storage_dtype = storage_dtype
        hc_hidden = self.hc_mult * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm_s = CarrierGroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps,
                                            storage_dtype=storage_dtype)
        self.norm_a = CarrierGroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps,
                                            storage_dtype=storage_dtype)
        # Stored TRANSPOSED for the forward matmuls, exactly like the oracle
        # (entry_a ckpt shape [rank, 2*hc_hidden] -> entry_a_t [2*hc_hidden, rank]).
        self.register_buffer("entry_a_t", torch.zeros(hc_hidden * 2, eff_rank, dtype=storage_dtype))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, hc_hidden, dtype=storage_dtype))
        self.register_buffer("gs_eff", torch.zeros(hc_hidden, dtype=storage_dtype))
        self.register_buffer("gm_eff", torch.zeros(hc_hidden, dtype=storage_dtype))

    @property
    def hc_hidden(self) -> int:
        return self.hc_mult * self.hidden_size

    @torch.no_grad()
    def stage_from_ckpt(self, tensors: Dict[str, torch.Tensor], *, p_idx: int, rem_idx: int,
                        per_pass: bool = True, max_slot: Optional[int] = None,
                        missing_ok: bool = False) -> Dict[str, torch.Tensor]:
        """Compute the pre-folded buffers for one pass gate (p_idx, rem_idx) —
        the SAME staging algebra as the oracle stage_from_ckpt
        (strata_layers.py:111-136): fp32 arithmetic, slot clamp, tanh on the
        state gate."""
        have = all(k in tensors for k in self.CONSUMED_NAMES)
        if not have and not missing_ok:
            missing = sorted(self.CONSUMED_NAMES - set(tensors))
            raise KeyError(f"workspace_entry overlay tensors missing: {missing}")
        gs = tensors[self.ENTRY_PREFIX + "g_state_base"].float().clone()
        gm = tensors[self.ENTRY_PREFIX + "g_mix_base"].float().clone()
        if per_pass and self.ENTRY_PREFIX + "g_state_pass" in tensors:
            ns = tensors[self.ENTRY_PREFIX + "g_state_pass"].shape[0]
            pi, ri = clamp_slot(p_idx, ns, max_slot), clamp_slot(rem_idx, ns, max_slot)
            gs = gs + tensors[self.ENTRY_PREFIX + "g_state_pass"][pi].float() \
                    + tensors[self.ENTRY_PREFIX + "g_state_rem"][ri].float()
            gm = gm + tensors[self.ENTRY_PREFIX + "g_mix_pass"][pi].float() \
                    + tensors[self.ENTRY_PREFIX + "g_mix_rem"][ri].float()
        staged = {
            "norm_s.weight": tensors[self.ENTRY_PREFIX + "norm_s.weight"].float(),
            "norm_a.weight": tensors[self.ENTRY_PREFIX + "norm_a.weight"].float(),
            "entry_a_t": tensors[self.ENTRY_PREFIX + "entry_a"].float().t().contiguous(),
            "entry_b_t": tensors[self.ENTRY_PREFIX + "entry_b"].float().t().contiguous(),
            "gs_eff": torch.tanh(gs),
            "gm_eff": gm,
        }
        return _validate_staged(self, staged)

    @torch.no_grad()
    def commit_staged(self, staged: Dict[str, torch.Tensor]) -> None:
        _commit_staged(self, staged)

    @torch.no_grad()
    def load_from_ckpt(self, tensors: Dict[str, torch.Tensor], *, p_idx: int, rem_idx: int,
                       per_pass: bool = True, max_slot: Optional[int] = None) -> None:
        self.commit_staged(self.stage_from_ckpt(
            tensors, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, max_slot=max_slot))

    @staticmethod
    def _flat(t: torch.Tensor, hc_mult: int, hidden_size: int) -> torch.Tensor:
        if t.ndim >= 2 and t.shape[-1] == hidden_size and t.shape[-2] == hc_mult:
            return t.reshape(*t.shape[:-2], hc_mult * hidden_size)
        return t

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        """FP32 accumulation always; returns in the caller's dtype (oracle
        strata_layers.py:157-167 — bit-for-bit at fp32 storage)."""
        orig_dtype = anchor.dtype
        orig_shape = anchor.shape
        af = self._flat(anchor.float(), self.hc_mult, self.hidden_size)
        sf = self._flat(s_prev.float(), self.hc_mult, self.hidden_size)
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * rms_per_stream(af, self.hc_mult, eps=1e-6)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t.float()) @ self.entry_b_t.float()
        out = af + self.gs_eff.float() * (s_hat - af) + self.gm_eff.float() * delta
        return out.reshape(orig_shape).to(orig_dtype)


class HCCrossPassMixer(nn.Module):
    """Carrier #2: rank-128 cross-pass message mixer, one per core step i, run
    before core layer i of every pass p >= 1. Consumes the 9
    `core_steps.<i>.mixer.*` tensors for its step.

    forward(x, m_prev):
        u = norm(m_prev); delta = (u @ mix_a.T) @ mix_b.T
        out = x + dk_eff*x + g_eff*delta
    with g_eff / dk_eff pre-folded from base + gamma_pass/rem (clamped slots),
    matching oracle strata_layers.py:170-239.
    """

    def __init__(self, hidden_size: int, hc_mult: int, rank: int, eps: float = 1e-6,
                 storage_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.storage_dtype = storage_dtype
        hc_hidden = self.hc_mult * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm = CarrierGroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps,
                                          storage_dtype=storage_dtype)
        self.register_buffer("mix_a_t", torch.zeros(hc_hidden, eff_rank, dtype=storage_dtype))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, hc_hidden, dtype=storage_dtype))
        self.register_buffer("g_eff", torch.zeros(hc_hidden, dtype=storage_dtype))
        self.register_buffer("dk_eff", torch.zeros(hc_hidden, dtype=storage_dtype))

    @staticmethod
    def consumed_names(step_idx: int) -> frozenset:
        pfx = f"core_steps.{step_idx}.mixer."
        return frozenset(pfx + n for n in (
            "mix_a", "mix_b", "gamma", "delta_kappa",
            "gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem", "norm.weight",
        ))

    @torch.no_grad()
    def stage_from_ckpt(self, tensors: Dict[str, torch.Tensor], *, step_idx: int,
                        p_idx: int, rem_idx: int, per_pass: bool = True,
                        max_slot: Optional[int] = None) -> Dict[str, torch.Tensor]:
        names = self.consumed_names(step_idx)
        missing = names - set(tensors)
        if missing:
            raise KeyError(f"core_steps.{step_idx}.mixer overlay tensors missing: {sorted(missing)}")
        pfx = f"core_steps.{step_idx}.mixer."
        g = tensors[pfx + "gamma"].float().clone()
        dk = tensors[pfx + "delta_kappa"].float().clone()
        if per_pass and pfx + "gamma_pass" in tensors:
            ns = tensors[pfx + "gamma_pass"].shape[0]
            pi, ri = clamp_slot(p_idx, ns, max_slot), clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[pfx + "gamma_pass"][pi].float() + tensors[pfx + "gamma_rem"][ri].float()
            dk = dk + tensors[pfx + "dkappa_pass"][pi].float() + tensors[pfx + "dkappa_rem"][ri].float()
        staged = {
            "norm.weight": tensors[pfx + "norm.weight"].float(),
            "mix_a_t": tensors[pfx + "mix_a"].float().t().contiguous(),
            "mix_b_t": tensors[pfx + "mix_b"].float().t().contiguous(),
            "g_eff": g,
            "dk_eff": dk,
        }
        return _validate_staged(self, staged)

    @torch.no_grad()
    def commit_staged(self, staged: Dict[str, torch.Tensor]) -> None:
        _commit_staged(self, staged)

    @torch.no_grad()
    def load_from_ckpt(self, tensors: Dict[str, torch.Tensor], *, step_idx: int,
                       p_idx: int, rem_idx: int, per_pass: bool = True,
                       max_slot: Optional[int] = None) -> None:
        self.commit_staged(self.stage_from_ckpt(
            tensors, step_idx=step_idx, p_idx=p_idx, rem_idx=rem_idx,
            per_pass=per_pass, max_slot=max_slot))

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        """Oracle order (strata_layers.py:233-239): normalize m_prev, low-rank
        delta, gated blend on x. FP32 accumulation in storage dtype; returns in
        the caller's dtype."""
        orig_dtype = x.dtype
        orig_shape = x.shape
        xf = HCWorkspaceEntry._flat(x.float(), self.hc_mult, self.hidden_size)
        mf = HCWorkspaceEntry._flat(m_prev.float(), self.hc_mult, self.hidden_size)
        u = self.norm(mf)
        delta = (u @ self.mix_a_t.float()) @ self.mix_b_t.float()
        out = xf + self.dk_eff.float() * xf + self.g_eff.float() * delta
        return out.reshape(orig_shape).to(orig_dtype)