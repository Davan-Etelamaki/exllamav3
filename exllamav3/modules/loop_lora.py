"""Per-pass conditioned LoRA slices for the looped-FlashNext overlay.

Closes the divergences recorded in the parity comparison (2-3):
our stock `exllamav3/model/lora.py` knows only ONE scalar pre-scale
(alpha/rank folded into B at load) and casts to fp16, while the looped
checkpoint conditions the SAME rank-16 / alpha-32 LoRA halves per loop pass:

    b_eff(pass p) = lora_b * ((1 + pass_delta[p_idx] + rem_delta[rem_idx]) * alpha/rank)

with (p_idx, rem_idx) = pass_slots(p, T) and per-axis slot clamping — a
PER-RANK vector gate, not a scalar. The gate is pre-folded at load time
(one fold per visited core-pass instance), so the hot path selects a slot by
`params["layer_instance"]` and does `x @ a @ b` — identical op order to the
stock scalar path and to their SlicedLoRALinear single-slice branch
(strata_layers.py:601-622), which is what keeps parity bit-exact.

Default runtime storage is float16 (our engine's long-standing LoRA dtype,
defaults are the interface); the bf16-carrier regime (their
fp32_lora_eval:false model-dtype evaluation, the bf16-carrier lever) is an explicit
config switch: pass `runtime_dtype=torch.bfloat16` at load. Storage dtype is
never a semantics change — the fold always computes in fp32 first.

This module imports only torch: it is loaded by `exllamav3/modules/linear.py`
(at module bottom, no cycles — nothing here imports back into the package)
and is CPU-importable for the parity lane.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


DEFAULT_RUNTIME_DTYPE = torch.float16       # our stock LoRA storage (unchanged default)
BF16_RUNTIME_DTYPE = torch.bfloat16         # honored opt-in regime (the bf16-carrier lever)

COND_SUFFIXES = ("pass_delta", "rem_delta")


def clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    """Mirror of their _clamp_slot (strata_layers.py:27-31). Single source: the
    gate fold below and the conditioning slice selection both go through here,
    so a mistake on this line must (and does, tests/loop_carriers) go RED."""
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def pass_slots(p: int, T: int) -> Tuple[int, int]:
    """(p_idx, rem_idx) for loop pass p in 1..T-1. Loader-pinned algebra
    (our_compose.pass_slots / modeling_looped_qwen4_exp.py:673-681)."""
    return p - 1, T - 1 - p


def fold_perpass_slice(
        tensors: Dict[str, torch.Tensor],
        key_prefix: str,
        *,
        lora_alpha: float,
        p_idx: Optional[int],
        rem_idx: Optional[int],
        per_pass: bool = True,
        max_slot: Optional[int] = None,
        runtime_dtype: torch.dtype = DEFAULT_RUNTIME_DTYPE,
        gate_mode: str = "perpass",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fold `(lora_a, lora_b)` at conditioning slot (p_idx, rem_idx) into
    `(a [in, r], b_eff [r, out])` ready for `x @ a @ b`, computing the gate in
    FP32 (mirror of their fold_lora_pair, strata_layers.py:639-672) before the
    single rounding to `runtime_dtype`.

    gate = (1 + pass_delta[clamp(p_idx)] + rem_delta[clamp(rem_idx)]) * alpha/rank
    b_eff = (b * gate).T — a PER-RANK vector, closing the scalar-only gap.

    `gate_mode` is the fence's sabotage vocabulary:
      "perpass" (default) — full conditioning above;
      "scalar"            — legacy pre-scale only (ignores the [7,r] slices):
                            reproduces the divergence this loader closes;
      "no_gate"           — gate = alpha/rank only with rem dropped (partial).
    Returns None when either half is absent (unconditional base pass).
    """
    ka, kb = f"{key_prefix}.lora_a", f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].float()                                   # [r, in]
    b = tensors[kb].float()                                   # [out, r]
    rank = a.shape[0]
    scale = (lora_alpha / float(rank)) if (rank > 0 and lora_alpha > 0.0) \
        else (1.0 if rank > 0 else 0.0)

    gate = torch.ones(rank, dtype=torch.float32)
    if gate_mode != "scalar" and per_pass and p_idx is not None and rem_idx is not None:
        kp, kr = f"{key_prefix}.pass_delta", f"{key_prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            ns = tensors[kp].shape[0]
            pi = clamp_slot(p_idx, ns, max_slot)
            gate = gate + tensors[kp][pi].float()
            if gate_mode != "no_gate":
                ri = clamp_slot(rem_idx, ns, max_slot)
                gate = gate + tensors[kr][ri].float()

    b_eff = b * (gate * scale).unsqueeze(0)                   # [out, r]
    return a.t().contiguous().to(runtime_dtype), b_eff.t().contiguous().to(runtime_dtype)


class PerPassLoRAAdapter:
    """Runtime state for one looped overlay adapter: per target module, one
    pre-folded (a, b) slot per core-pass instance; instance 0 (and any
    instance beyond the adapter's fold horizon) selects `None` = bare base,
    matching their load_loop_adapters() early-return at T=1 (the parity comparison).

    Registration model (how it rides the EXISTING apply_lora path): each target
    module gains `lora_perpass: dict[PerPassLoRAAdapter, list[Optional[(a, b)]]]`;
    `Linear.apply_lora` selects the slot by `params["layer_instance"]` and calls
    `apply_perpass_delta` below. Scalar PEFT adapters keep using
    `lora_a_tensors`/`lora_b_tensors` completely untouched.
    """

    def __init__(self, name: str, *, lora_r: int, lora_alpha: float, T: int,
                 runtime_dtype: torch.dtype = DEFAULT_RUNTIME_DTYPE,
                 per_pass: bool = True, max_slot: Optional[int] = None):
        self.name = name
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.T = int(T)
        self.runtime_dtype = runtime_dtype
        self.per_pass = bool(per_pass)
        self.max_slot = max_slot
        # module_key -> list of length T: slot[p] is (a, b) or None (bare base)
        self.slots: Dict[str, List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = {}
        self.targets: Dict[str, object] = {}

    def slot_for_instance(self, module_key: str, instance: int):
        return select_perpass_slot(self.slots.get(module_key, []), instance)

    def register(self, module_key: str, target, slots: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]) -> None:
        dev = getattr(target, "device", None)
        if dev is not None:
            slots = [
                None if s is None else (s[0].to(dev), s[1].to(dev))
                for s in slots
            ]
        self.slots[module_key] = slots
        self.targets[module_key] = target
        target.lora_perpass[self] = slots

    def unload(self) -> None:
        for target in self.targets.values():
            target.lora_perpass.pop(self, None)
        self.slots.clear()
        self.targets.clear()


def select_perpass_slot(slots: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
                        instance: int):
    """THE gate-plumbing selection line: map a visiting layer-instance index to
    its pre-folded slot. Out-of-horizon visits (including anything past the
    adapter's fold horizon) select the bare base — never an untrained depth.
    A mistake here must go RED in tests/loop_carriers."""
    if instance < 0 or instance >= len(slots):
        return None
    return slots[instance]


def apply_perpass_delta(perpass_map: dict, lora_input: torch.Tensor, x: torch.Tensor,
                        instance: int) -> None:
    """Accumulate every per-pass adapter's slot delta for THIS layer-instance
    visit into x, in-place, mirroring the stock scalar accumulation
    (linear.py apply_lora: flat view, dtype-align input, `x += (flat @ a @ b)`).
    `perpass_map` values are THIS module's slot lists (registered per target),
    so the hot path is selection + matmul only — all (p_idx, rem_idx) gate
    algebra was pre-folded at load (the whole point of the PRE-FOLDED design)."""
    if not perpass_map:
        return
    orig_shape = lora_input.shape
    flat = lora_input.view(-1, orig_shape[-1])
    for _adapter, slots in perpass_map.items():
        slot = select_perpass_slot(slots, instance)
        if slot is None:
            continue
        a, b = slot
        lora_in = flat if flat.dtype == a.dtype else flat.to(a.dtype)
        delta = lora_in @ a @ b
        x += delta.view(*orig_shape[:-1], -1).to(x.dtype)