"""Looped-FlashNext composition CONTRACT (our side of the rung-② parity fence).

Transcribes what the loop-readiness design commits us to author:
  * the loop is a layer map (inkling2_loop.loop_layer_map form): prelude + core × T + coda,
    one module object per core step re-run per pass instance (quant weights shared by reference),
  * two new FP32 carrier modules at the core seam: WorkspaceEntry (anchor + previous-pass
    stream → gated re-entry) and CrossPassMixer (per-core-step cross-pass message),
  * per-pass LoRA conditioning: the SAME rank-16 LoRA halves per core step, gated at
    (p_idx, rem_idx) slots with clamping, folded into B at staging time (our lora.py already
    pre-scales B by alpha/rank at load: this contract extends that with the per-pass gate).

Slot algebra PINNED from their loader (modeling_looped_qwen4_exp.py:673-681): for pass
p in 1..T-1, p_idx = p - 1, rem_idx = T - 1 - p, per-pass conditioning ON, max_slot None
when t_max is None (alesha ckpt_final.json: t_max None, num_passes 4).

Forward-order semantics PINNED from their forward (:891-942):
  anchor = prelude output (NOT core-pass-0 output);  m0 = core pass-0 output;
  per pass p>=1: x = entry[p-1](anchor, m_prev); per core step i: x = mixer_i(x, m_prev);
  x = layer_i^p(x);  m_prev = x.  LoopCD-Hidden is identity (loop_cd_omega = 0.0 in both
  shipped ckpt_final.json files; outlier_guarded_loopcd_hidden returns m_prev when omega==0,
  loop_guards.py:274-275). Riccati guard default 0.0 (disabled, modeling_looped_qwen3_5.py:128).

This file is the CONTRACT: when the real modules land in exllamav3/architecture,
the carrier classes here are replaced by imports of the engine classes and the
executors collapse into the engine's own prepare_layer_map/replay path. Until then
it is the falsifiable statement of our composition model (fence, rung ②).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn


def clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    """Contract mirror of their _clamp_slot (Strata layers.py:22-26)."""
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def pass_slots(p: int, T: int) -> tuple[int, int]:
    """(p_idx, rem_idx) for loop pass p (1-based) of T total. Pinned to their loader."""
    return p - 1, T - 1 - p


class GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm over the hc_mult-stream stack; contract mirror (per-stream
    group = hidden_size), eps like theirs (1e-6 default in their HC carriers)."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        grouped = x.reshape(*orig[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + self.eps)
        return normed.reshape(orig) * self.weight


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    """Per-(token, stream) RMS broadcast across each stream (contract mirror)."""
    d = x.shape[-1] // hc_count
    grouped = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + eps)
    return rms.expand_as(grouped).reshape(x.shape)


def rms_match_whole(x: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Whole-vector RMS match — the NAIVE hypothesis the HC entry must NOT use
    (their HC variant scales per stream; test_rms_scope_matters quantifies the delta)."""
    xrms = torch.sqrt(torch.mean(x.float() * x.float(), dim=-1, keepdim=True) + eps)
    rrms = torch.sqrt(torch.mean(ref.float() * ref.float(), dim=-1, keepdim=True) + eps)
    return x.float() * (rrms / xrms)


class OurWorkspaceEntry(nn.Module):
    """Contract carrier #1 ('WorkspaceEntry'): 4-stream gated re-entry at the core seam.
    Forward algebra is the transcription of their HCPreFoldedWorkspaceEntry.forward —
    per-stream RMS scaling, NOT whole-vector (that is a falsifiable choice, see tests)."""

    def __init__(self, hidden_size: int, hc_mult: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        hc_hidden = self.hc_mult * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm_s = GroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.norm_a = GroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("entry_a_t", torch.zeros(hc_hidden * 2, eff_rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hc_hidden, dtype=torch.float32))

    def stage(self, tensors: Dict[str, torch.Tensor], *, p_idx: int, rem_idx: int,
              per_pass: bool = True, max_slot: Optional[int] = None, variant: str = "clean") -> None:
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = clamp_slot(p_idx, ns, max_slot), clamp_slot(rem_idx, ns, max_slot)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()
        if variant == "coeff_flip":                       # sabotage: one coefficient moves
            gs = gs + 1.0
        with torch.no_grad():
            self.norm_s.weight.copy_(tensors["workspace_entry.norm_s.weight"].float())
            self.norm_a.weight.copy_(tensors["workspace_entry.norm_a.weight"].float())
            self.entry_a_t.copy_(tensors["workspace_entry.entry_a"].float().t().contiguous())
            self.entry_b_t.copy_(tensors["workspace_entry.entry_b"].float().t().contiguous())
            self.gs_eff.copy_(torch.tanh(gs))
            self.gm_eff.copy_(gm)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor, variant: str = "clean") -> torch.Tensor:
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        if variant == "whole_rms":
            s_hat = rms_match_whole(ns, af)
        else:
            s_hat = ns * rms_per_stream(af, self.hc_mult, eps=1e-6)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        return af + self.gs_eff * (s_hat - af) + self.gm_eff * delta


class OurCrossPassMixer(nn.Module):
    """Contract carrier #2 ('CrossPassMixer'): rank-limited cross-pass message on the
    hc stream before each core step. Transcription of their HCPreFoldedCrossPassMixer."""

    def __init__(self, hidden_size: int, hc_mult: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        hc_hidden = self.hc_mult * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm = GroupedRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("mix_a_t", torch.zeros(hc_hidden, eff_rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hc_hidden, dtype=torch.float32))

    def stage(self, tensors: Dict[str, torch.Tensor], *, step_idx: int, p_idx: int, rem_idx: int,
              per_pass: bool = True, max_slot: Optional[int] = None, variant: str = "clean") -> None:
        pfx = f"core_steps.{step_idx}.mixer."
        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi, ri = clamp_slot(p_idx, ns, max_slot), clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()
        if variant == "coeff_flip":
            g = g + 1.0
        if variant == "swap_g_dk":
            g, dk = dk, g
        with torch.no_grad():
            self.norm.weight.copy_(tensors[f"{pfx}norm.weight"].float())
            self.mix_a_t.copy_(tensors[f"{pfx}mix_a"].float().t().contiguous())
            self.mix_b_t.copy_(tensors[f"{pfx}mix_b"].float().t().contiguous())
            self.g_eff.copy_(g)
            self.dk_eff.copy_(dk)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor, variant: str = "clean") -> torch.Tensor:
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        return xf + self.dk_eff * xf + self.g_eff * delta


class MultiSlotLoRA(nn.Module):
    """Runtime per-instance conditioned LoRA on a SHARED linear — our planned alternative to
    their per-pass clones with baked slices. Slice p (for core-pass instance p>=1) is the
    fold at (p_idx, rem_idx); the forward SELECTS the slice for the visiting instance
    (params['layer_instance'] in the engine; the integer `inst` here). delta is applied
    full-width in the same op order as their SlicedLoRALinear single-slice branch, so parity
    is bit-exact when the folds agree."""

    def __init__(self, base: nn.Linear, slots: List[Optional[tuple[torch.Tensor, torch.Tensor]]],
                 inst: int = 0) -> None:
        """slots[p] = (a_t, b_eff_t) for pass p, or None to run the bare base for that visit."""
        super().__init__()
        self.base = base
        self.slots = slots
        self.inst = inst                                 # set by the executor per visit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        inst = self.inst
        slot = self.slots[inst] if 0 <= inst < len(self.slots) else None
        if slot is None:
            return out
        a_t, b_eff_t = slot
        delta = (x @ a_t) @ b_eff_t
        return out + delta


def fold_lora_pair_ours(tensors: Dict[str, torch.Tensor], key_prefix: str, *,
                        lora_alpha: float, p_idx: Optional[int], rem_idx: Optional[int],
                        per_pass: bool, max_slot: Optional[int] = None,
                        dtype: torch.dtype = torch.float32):
    """Contract mirror of their fold_lora_pair (Strata layers.py:634-667) with OUR slot map
    spelled from pass_slots; returns (a_t, b_eff_t) or None."""
    ka, kb = f"{key_prefix}.lora_a", f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].float()                                            # [r, in]
    b = tensors[kb].float()                                            # [out, r]
    rank = a.shape[0]
    scale = (lora_alpha / float(rank)) if (rank > 0 and lora_alpha > 0.0) else (1.0 if rank > 0 else 0.0)
    gate = torch.ones(rank, dtype=torch.float32)
    if per_pass and p_idx is not None and rem_idx is not None:
        kp, kr = f"{key_prefix}.pass_delta", f"{key_prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            ns = tensors[kp].shape[0]
            pi, ri = clamp_slot(p_idx, ns, max_slot), clamp_slot(rem_idx, ns, max_slot)
            gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()
    b_eff = b * (gate * scale).unsqueeze(0)
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()


class TinyStreamLayer(nn.Module):
    """Deterministic stand-in for one FlashNext core/prelude/coda layer over the 4-stream
    flat stack: y = s + gelu(L(s)). L is the LoRA-able linear (shared across passes — the
    same module object re-run per instance, our relayering model)."""

    def __init__(self, hc_hidden: int, gen: torch.Generator) -> None:
        super().__init__()
        self.lin = nn.Linear(hc_hidden, hc_hidden, bias=False)
        with torch.no_grad():
            self.lin.weight.normal_(0.0, 1.0 / math.sqrt(hc_hidden), generator=gen)
        self.lora: Optional[nn.Module] = None                          # set by an executor

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        y = self.lora(s) if self.lora is not None else self.lin(s)
        return s + F.gelu(y)


def build_tiny_net(seed: int, hidden: int, hc_mult: int, n_pre: int, n_core: int, n_coda: int):
    g = torch.Generator().manual_seed(seed)
    hc_hidden = hidden * hc_mult
    prelude = [TinyStreamLayer(hc_hidden, g) for _ in range(n_pre)]
    core = [TinyStreamLayer(hc_hidden, g) for _ in range(n_core)]
    coda = [TinyStreamLayer(hc_hidden, g) for _ in range(n_coda)]
    emb = torch.randn(3, hidden, generator=g)
    streams = emb.repeat(1, hc_mult)                                   # tile to hc stack
    return dict(prelude=prelude, core=core, coda=coda, streams=streams, hc_hidden=hc_hidden)


def loop_layer_map(n_pre: int, n_core: int, n_coda: int, T: int) -> list[tuple[int, int]]:
    """Our inkling-form layer map: [(layer_id, instance)] — prelude instances 0, core × T,
    coda instance 0. Mirrors inkling2_loop.loop_layer_map():139-143."""
    mp: list[tuple[int, int]] = [(i, 0) for i in range(n_pre)]
    for inst in range(T):
        mp += [(n_pre + i, inst) for i in range(n_core)]
    mp += [(n_pre + n_core + i, 0) for i in range(n_coda)]
    return mp

def make_synthetic_tensors(seed: int, hidden: int, hc_mult: int, carrier_rank: int,
                           lora_rank: int, n_core: int, n_coda_lora: int,
                           n_slots: int = 7, lora_alpha: float = 32.0) -> Dict[str, torch.Tensor]:
    """Synthetic ckpt mirroring the overlay key families and shapes
    (X3_overlays/alesha_ckpt_final_tensors.json census; scaled dims)."""
    g = torch.Generator().manual_seed(seed)
    hc_hidden = hidden * hc_mult
    t: Dict[str, torch.Tensor] = {
        "workspace_entry.entry_a": torch.randn(carrier_rank, 2 * hc_hidden, generator=g) * 0.05,
        "workspace_entry.entry_b": torch.randn(hc_hidden, carrier_rank, generator=g) * 0.05,
        "workspace_entry.g_state_base": torch.randn(hc_hidden, generator=g) * 0.5,
        "workspace_entry.g_mix_base": torch.randn(hc_hidden, generator=g) * 0.1,
        "workspace_entry.g_state_pass": torch.randn(n_slots, hc_hidden, generator=g) * 0.1,
        "workspace_entry.g_state_rem": torch.randn(n_slots, hc_hidden, generator=g) * 0.1,
        "workspace_entry.g_mix_pass": torch.randn(n_slots, hc_hidden, generator=g) * 0.05,
        "workspace_entry.g_mix_rem": torch.randn(n_slots, hc_hidden, generator=g) * 0.05,
        "workspace_entry.norm_s.weight": 1.0 + torch.randn(hc_hidden, generator=g) * 0.05,
        "workspace_entry.norm_a.weight": 1.0 + torch.randn(hc_hidden, generator=g) * 0.05,
    }
    for i in range(n_core):
        p = f"core_steps.{i}.mixer."
        t[p + "mix_a"] = torch.randn(carrier_rank, hc_hidden, generator=g) * 0.05
        t[p + "mix_b"] = torch.randn(hc_hidden, carrier_rank, generator=g) * 0.05
        t[p + "gamma"] = torch.randn(hc_hidden, generator=g) * 0.1
        t[p + "delta_kappa"] = torch.randn(hc_hidden, generator=g) * 0.02
        t[p + "gamma_pass"] = torch.randn(n_slots, hc_hidden, generator=g) * 0.05
        t[p + "gamma_rem"] = torch.randn(n_slots, hc_hidden, generator=g) * 0.05
        t[p + "dkappa_pass"] = torch.randn(n_slots, hc_hidden, generator=g) * 0.02
        t[p + "dkappa_rem"] = torch.randn(n_slots, hc_hidden, generator=g) * 0.02
        t[p + "norm.weight"] = 1.0 + torch.randn(hc_hidden, generator=g) * 0.05
        lp = f"core_steps.{i}.layer.fc."
        t[lp + "lora_a"] = torch.randn(lora_rank, hc_hidden, generator=g) * 0.05
        t[lp + "lora_b"] = torch.randn(hc_hidden, lora_rank, generator=g) * 0.05
        t[lp + "pass_delta"] = torch.randn(n_slots, lora_rank, generator=g) * 0.1
        t[lp + "rem_delta"] = torch.randn(n_slots, lora_rank, generator=g) * 0.1
    for j in range(n_coda_lora):
        lp = f"coda.{j}.fc."
        t[lp + "lora_a"] = torch.randn(lora_rank, hc_hidden, generator=g) * 0.05
        t[lp + "lora_b"] = torch.randn(hc_hidden, lora_rank, generator=g) * 0.05
    return t


def compose_forward(net, tensors, *, T, hidden, hc_mult, carrier_rank, lora_alpha,
                    n_coda_lora, side: str, variant: str = "clean"):
    """One decode-token through the loop composition: side='theirs' runs the vendored
    Strata modules in their forward order; side='ours' runs our contract (shared
    modules, per-instance selection). Both share the identical TinyStreamLayer bodies —
    only loop mechanics differ, which is what this fence polices. Variants are WRONG
    hypotheses on OUR side; each must break equality (positive control)."""
    from ._vendor.strata_layers import (
        HCPreFoldedWorkspaceEntry, HCPreFoldedCrossPassMixer, SlicedLoRALinear, fold_lora_pair,
    )
    prelude, core, coda = net["prelude"], net["core"], net["coda"]
    n_pre, n_core, n_coda = len(prelude), len(core), len(coda)
    hc_hidden = net["hc_hidden"]
    assert loop_layer_map(n_pre, n_core, n_coda, T), "layer map grid must be non-empty"

    def slots_for(p):
        if variant == "rem_flip_map":
            return p - 1, T - p
        return p - 1, T - 1 - p

    def run_plain(layers, hs):
        for lyr in layers:
            assert lyr.lora is None
            hs = lyr(hs)
        return hs

    # prelude -> anchor; core pass 0 UNWRAPPED (their base layers carry no LoRA) -> m0
    hs = run_plain(prelude, net["streams"])
    anchor = hs
    hs = run_plain(core, hs)
    m0 = hs
    m_prev = m0

    entries, mixers, pass_loras = [], [], []
    for p in range(1, T):
        p_idx, rem_idx = slots_for(p)
        if variant == "gate_none":
            fold_pi, fold_ri = None, None
        else:
            fold_pi, fold_ri = p_idx, rem_idx
        if side == "theirs":
            e = HCPreFoldedWorkspaceEntry(hidden, hc_mult, carrier_rank)
            e.load_from_ckpt(tensors, p_idx=p_idx, rem_idx=rem_idx, per_pass=True)
            entries.append(e)
            ms = []
            for i in range(n_core):
                mx = HCPreFoldedCrossPassMixer(hidden, hc_mult, carrier_rank)
                mx.load_from_ckpt(tensors, step_idx=i, p_idx=p_idx, rem_idx=rem_idx, per_pass=True)
                ms.append(mx)
            mixers.append(ms)
            sl = []
            for i in range(n_core):
                folded = fold_lora_pair(tensors, f"core_steps.{i}.layer.fc", lora_alpha=lora_alpha,
                                        p_idx=fold_pi, rem_idx=fold_ri, per_pass=True, dtype=torch.float32)
                assert folded is not None, "synthetic grid must carry per-core-step LoRA pairs"
                sl.append(SlicedLoRALinear(core[i].lin, [(0, hc_hidden, folded[0], folded[1])], fp32_eval=False))
            pass_loras.append(sl)
        else:
            e = OurWorkspaceEntry(hidden, hc_mult, carrier_rank)
            e.stage(tensors, p_idx=p_idx, rem_idx=rem_idx,
                    variant="coeff_flip" if variant == "coeff_flip" else "clean")
            entries.append(e)
            ms = []
            for i in range(n_core):
                mx = OurCrossPassMixer(hidden, hc_mult, carrier_rank)
                mx.stage(tensors, step_idx=i, p_idx=p_idx, rem_idx=rem_idx,
                         variant={"coeff_flip": "coeff_flip", "swap_g_dk": "swap_g_dk"}.get(variant, "clean"))
                ms.append(mx)
            mixers.append(ms)

    if side == "ours":
        wrappers = []
        for i in range(n_core):
            slots_l: List[Optional[tuple[torch.Tensor, torch.Tensor]]] = [None] * T
            for p in range(1, T):
                p_idx, rem_idx = slots_for(p)
                if variant == "gate_none":
                    p_idx = rem_idx = None
                folded = fold_lora_pair_ours(tensors, f"core_steps.{i}.layer.fc", lora_alpha=lora_alpha,
                                             p_idx=p_idx, rem_idx=rem_idx, per_pass=True)
                assert folded is not None
                slots_l[p] = folded
            wrappers.append(MultiSlotLoRA(core[i].lin, slots_l))
        pass_loras = [[wrappers[i] for i in range(n_core)] for _ in range(T - 1)]

    # T==1: their load_loop_adapters() early-returns — adapters stay zero-initialized and the
    # model delegates to the plain base chain, coda LoRA included ("exact T=1 identity").
    coda_wrappers = []
    for j in range(min(n_coda_lora, n_coda) if T > 1 else 0):
        if side == "theirs":
            folded = fold_lora_pair(tensors, f"coda.{j}.fc", lora_alpha=lora_alpha,
                                    p_idx=None, rem_idx=None, per_pass=True, dtype=torch.float32)
            coda_wrappers.append(("theirs", SlicedLoRALinear(coda[j].lin, [(0, hc_hidden, folded[0], folded[1])], fp32_eval=False)))
        else:
            folded = fold_lora_pair_ours(tensors, f"coda.{j}.fc", lora_alpha=lora_alpha,
                                         p_idx=None, rem_idx=None, per_pass=True)
            coda_wrappers.append(("ours", MultiSlotLoRA(coda[j].lin, [None, folded])))

    m_pass = {0: m0}
    for p in range(1, T):
        if side == "theirs":
            x = entries[p - 1](anchor, m_prev)
        elif variant == "skip_entry":
            x = m_prev
        else:
            av = m0 if variant == "anchor_m0" else anchor
            x = entries[p - 1](av, m_prev, variant="whole_rms" if variant == "whole_rms" else "clean")
        for i in range(n_core):
            if side == "theirs":
                x = mixers[p - 1][i](x, m_prev)
            else:
                mv = x if variant == "mixer_arg_x" else m_prev
                x = mixers[p - 1][i](x, mv)
            if side == "ours":
                pass_loras[p - 1][i].inst = p
            core[i].lora = pass_loras[p - 1][i]
            x = core[i](x)
            core[i].lora = None
        m_prev = x
        m_pass[p] = x

    # LoopCD-Hidden: identity for the shipped configs (loop_cd_omega 0.0,
    # loop_guards.py:274-275) — no-oped on both sides by construction.
    hs = m_prev
    for j in range(n_coda):
        if j < len(coda_wrappers):
            kind, wr = coda_wrappers[j]
            if kind == "ours":
                wr.inst = 1
            coda[j].lora = wr
            hs = coda[j](hs)
            coda[j].lora = None
        else:
            hs = coda[j](hs)
    return dict(anchor=anchor, m0=m0, m_pass=m_pass, final=hs)
