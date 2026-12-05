"""Looped-Qwen overlay ingest: tensor classification, per-pass LoRA slice
loading and carrier staging for the looped-FlashNext checkpoint pair
(X3_overlays/{alesha,slider}_ckpt_final.safetensors).

Family taxonomy mirrors the overlay census exactly (863 names / 70,222,976
F32 params, both shipped checkpoints key-identical):

    workspace_entry.*                          -> HCWorkspaceEntry carrier  (10)
    core_steps.<i>.mixer.*                     -> HCCrossPassMixer carrier  (144 = 16x9)
    core_steps.<i>.layer.<suffix>.lora_{a,b}    -> LoRA halves on existing Linear (280)
    core_steps.<i>.layer.<suffix>.{pass,rem}_delta -> per-pass conditioning [7,r] (280)
    coda.<j>.<suffix>.lora_{a,b}               -> unconditional coda LoRA halves (140)
    dflash_bridges.*                           -> draft-path taps, CLASSIFIED_NOT_USED (9)

Every tensor must be CONSUMED (into a carrier module or a LoRA adapter slot) or
CLASSIFIED into a named family with a disposition — a name the classifier does
not recognize raises: silent drops are the failure mode this loader fences against,
and the loader-completeness test asserts 863/863 accounted.

Position -> model binding follows ckpt_final.json loop_config: core_steps index
i addresses model layer core_start + i (16 + i), coda index j addresses
coda_start + j; `suffix` is matched against model.modules_dict exactly like the
stock PEFT loader (model/lora.py:127-136 suffix walk), so binding is by the
engine's own key scheme, not string invention.

Pure-torch module-level (safetensors only inside helpers): the classification /
fold layer is CPU-importable for the parity suite; carrier classes are imported
lazily inside stage_carriers so importing this file never drags the CUDA ext.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import torch

from ..modules.loop_lora import (
    DEFAULT_RUNTIME_DTYPE,
    PerPassLoRAAdapter,
    clamp_slot,
    fold_perpass_slice,
    pass_slots,
)

FAMILY_ENTRY = "workspace_entry(new-HC-entry)"
FAMILY_MIXER = "core_mixers(new-cross-pass-mixer)"
FAMILY_CORE_LORA = "core_lora_base(existing-Linear)"
FAMILY_PERPASS = "core_lora_perpass_cond(existing-Linear+slices)"
FAMILY_CODA_LORA = "coda_lora(existing-Linear)"
FAMILY_DFLASH = "dflash_bridges(new-or-MTP-bypass)"
FAMILIES = (FAMILY_ENTRY, FAMILY_MIXER, FAMILY_CORE_LORA, FAMILY_PERPASS,
            FAMILY_CODA_LORA, FAMILY_DFLASH)

#: expected per-family tensor counts (positive control for the census)
OVERLAY_CENSUS_COUNTS = {
    FAMILY_ENTRY: 10,
    FAMILY_MIXER: 144,
    FAMILY_CORE_LORA: 280,
    FAMILY_PERPASS: 280,
    FAMILY_CODA_LORA: 140,
    FAMILY_DFLASH: 9,
}

_MIXER_LEAVES = {"mix_a", "mix_b", "gamma", "delta_kappa", "gamma_pass",
                 "gamma_rem", "dkappa_pass", "dkappa_rem"}
_LORA_ROLE_RE = ("lora_a", "lora_b", "pass_delta", "rem_delta")


@dataclass(frozen=True)
class ClassifiedTensor:
    name: str
    family: str
    role: str                       # leaf key: lora_a / gamma / entry_a / ...
    target_suffix: Optional[str]    # model-side linear suffix, e.g. linear_attn.in_proj_qkv
    position: Optional[Tuple[str, int]]   # ("core", step_idx) | ("coda", j)


def classify_tensor(name: str) -> ClassifiedTensor:
    """Assign every overlay tensor name to exactly one family with a binding
    disposition. Unknown shape => UnknownOverlayTensorError: classification is
    total over the shipped grammar and never silently swallows a new key."""
    parts = name.split(".")
    if parts[0] == "workspace_entry":
        leaf = ".".join(parts[1:])
        return ClassifiedTensor(name, FAMILY_ENTRY, leaf, None, None)
    if parts[0] == "dflash_bridges":
        return ClassifiedTensor(name, FAMILY_DFLASH, ".".join(parts[1:]), None, None)
    if parts[0] == "core_steps":
        step = _pos(parts[1], name)
        if parts[2] == "mixer":
            leaf = ".".join(parts[3:])
            if leaf == "norm.weight" or leaf in _MIXER_LEAVES:
                return ClassifiedTensor(name, FAMILY_MIXER, leaf, None, ("core", step))
            raise UnknownOverlayTensorError(f"unknown mixer leaf in {name!r}")
        if parts[2] == "layer":
            leaf = parts[-1]
            if leaf not in _LORA_ROLE_RE:
                raise UnknownOverlayTensorError(f"unknown layer leaf in {name!r}")
            suffix = ".".join(parts[3:-1])
            if not suffix:
                raise UnknownOverlayTensorError(f"missing linear suffix in {name!r}")
            fam = FAMILY_PERPASS if leaf in ("pass_delta", "rem_delta") else FAMILY_CORE_LORA
            return ClassifiedTensor(name, fam, leaf, suffix, ("core", step))
        raise UnknownOverlayTensorError(f"unknown core_steps branch in {name!r}")
    if parts[0] == "coda":
        j = _pos(parts[1], name)
        leaf = parts[-1]
        if leaf not in ("lora_a", "lora_b"):
            raise UnknownOverlayTensorError(f"unknown coda leaf in {name!r}")
        suffix = ".".join(parts[2:-1])
        if not suffix:
            raise UnknownOverlayTensorError(f"missing coda linear suffix in {name!r}")
        return ClassifiedTensor(name, FAMILY_CODA_LORA, leaf, suffix, ("coda", j))
    raise UnknownOverlayTensorError(f"unrecognized overlay tensor family: {name!r}")


def _pos(tok: str, name: str) -> int:
    try:
        return int(tok)
    except ValueError as e:
        raise UnknownOverlayTensorError(f"non-numeric position in {name!r}") from e


class UnknownOverlayTensorError(ValueError):
    pass


@dataclass
class OverlayCensus:
    total: int = 0
    params: int = 0
    by_family: Dict[str, int] = field(default_factory=dict)
    params_by_family: Dict[str, int] = field(default_factory=dict)
    consumed_names: List[str] = field(default_factory=list)   # loaded into modules
    classified_only_names: List[str] = field(default_factory=list)  # named disposition, not loaded

    @property
    def accounted(self) -> int:
        return len(self.consumed_names) + len(self.classified_only_names)


def census_overlay(entries: Iterable[Tuple[str, Tuple[int, ...]]]) -> OverlayCensus:
    """Classify (name, shape) pairs and count them. entries may be a safetensors
    header walk or the *_tensors.json census. Raises on any unknown name."""
    cen = OverlayCensus()
    for name, shape in entries:
        ct = classify_tensor(name)
        n_params = 1
        for d in shape:
            n_params *= int(d)
        cen.total += 1
        cen.params += n_params
        cen.by_family[ct.family] = cen.by_family.get(ct.family, 0) + 1
        cen.params_by_family[ct.family] = cen.params_by_family.get(ct.family, 0) + n_params
        # dflash bridges are explicitly classified-not-consumed (our MTP taps the
        # post-loop final mixer stream instead — reference composition notes, discrepancy 5)
        if ct.family == FAMILY_DFLASH:
            cen.classified_only_names.append(name)
        else:
            cen.consumed_names.append(name)
    return cen


def bind_target(suffix: str, position: Tuple[str, int], *, modules_dict: Dict[str, object],
                model_key_prefix: str = "model.language_model",
                core_start: int = 16, coda_start: int = 32) -> Optional[object]:
    """Resolve an overlay position+suffix to a live engine module, by the
    engine's own modules_dict keys (stock lora.py matching semantics).
    Returns None when the positioned target is absent (=> caller records an
    explicit unbound classification, never a silent drop)."""
    kind, pos = position
    layer_idx = core_start + pos if kind == "core" else coda_start + pos
    return modules_dict.get(f"{model_key_prefix}.layers.{layer_idx}.{suffix}")


def load_loop_lora(
        tensors: Dict[str, torch.Tensor],
        *,
        modules_dict: Dict[str, object],
        loop_config: dict,
        T: int,
        runtime_dtype: torch.dtype = DEFAULT_RUNTIME_DTYPE,
        per_pass: Optional[bool] = None,
        max_slot: Optional[int] = None,
        name: str = "looped-qwen-overlay",
        model_key_prefix: str = "model.language_model",
) -> Tuple[PerPassLoRAAdapter, OverlayCensus]:
    """Build ONE PerPassLoRAAdapter carrying pre-folded slots for every visited
    core-pass instance (fold per (p_idx, rem_idx) = pass_slots(p, T)) plus the
    unconditional coda halves, and register it on every bound target Linear's
    `lora_perpass` dict. Targets whose position does not resolve to a live
    module are recorded in the census as explicitly-unbound.

    Slot semantics: slots[0] = None (core pass 0 runs bare base — base weights
    are loop-shared and carry no adapter), slots[p] = fold at pass p, coda
    slots at instance 1 (coda visits are instance 0; the adapter distinguishes
    them by module, coda folds land on their own targets with [None, fold]).
    T == 1 => adapters load nothing (their load_loop_adapters early-return
    parity, discrepancy #1).
    """
    cfg = loop_config
    lora_alpha = float(cfg["lora_alpha"])
    per_pass = bool(cfg.get("per_pass_conditioning", True)) if per_pass is None else bool(per_pass)
    core_start, coda_start = int(cfg.get("core_start", 16)), int(cfg.get("core_end", 32))
    adapter = PerPassLoRAAdapter(name, lora_r=int(cfg["lora_rank"]), lora_alpha=lora_alpha,
                                 T=T, runtime_dtype=runtime_dtype, per_pass=per_pass,
                                 max_slot=max_slot)
    cen = OverlayCensus()

    # group overlay names by (position, suffix) so halves + conditioning meet at one fold
    grouped: Dict[Tuple[Tuple[str, int], str], Dict[str, str]] = {}
    for tname in tensors:
        ct = classify_tensor(tname)
        cen.total += 1
        shp = tuple(tensors[tname].shape)
        npar = 1
        for d in shp:
            npar *= int(d)
        cen.params += npar
        cen.by_family[ct.family] = cen.by_family.get(ct.family, 0) + 1
        cen.params_by_family[ct.family] = cen.params_by_family.get(ct.family, 0) + npar
        if ct.family == FAMILY_DFLASH:
            cen.classified_only_names.append(tname)
            continue
        if ct.family in (FAMILY_ENTRY, FAMILY_MIXER):
            cen.consumed_names.append(tname)   # consumed by carrier modules (stage_carriers)
            continue
        assert ct.position is not None and ct.target_suffix is not None
        grouped.setdefault((ct.position, ct.target_suffix), {})["_prefix"] = _fold_prefix(ct)
        grouped[(ct.position, ct.target_suffix)][ct.role] = tname

    unbound: List[str] = []
    for (position, suffix), roles in grouped.items():
        prefix = roles["_prefix"]
        target = bind_target(suffix, position, modules_dict=modules_dict,
                             model_key_prefix=model_key_prefix,
                             core_start=core_start, coda_start=coda_start)
        if target is None:
            for r in ("lora_a", "lora_b", "pass_delta", "rem_delta"):
                if r in roles:
                    unbound.append(roles[r])
            continue
        if getattr(target, "is_sliced", False):
            # tensor-parallel sliced modules refuse LoRA (stock lora.py:143-145)
            for r in ("lora_a", "lora_b", "pass_delta", "rem_delta"):
                if r in roles:
                    unbound.append(roles[r])
            continue
        sub = {roles[r]: tensors[roles[r]] for r in roles if r != "_prefix"}  # full-name keys = f"{prefix}.{role}"
        slots: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]
        if position[0] == "core":
            slots = [None] * T
            for p in range(1, T):
                p_idx, rem_idx = pass_slots(p, T)
                folded = fold_perpass_slice(sub, prefix, lora_alpha=lora_alpha,
                                            p_idx=p_idx, rem_idx=rem_idx,
                                            per_pass=per_pass, max_slot=max_slot,
                                            runtime_dtype=runtime_dtype)
                assert folded is not None, f"halves missing under {prefix}"
                slots[p] = folded
        else:                                   # coda: unconditional fold, instance-keyed like core
            folded = fold_perpass_slice(sub, prefix, lora_alpha=lora_alpha,
                                        p_idx=None, rem_idx=None,
                                        per_pass=per_pass, max_slot=max_slot,
                                        runtime_dtype=runtime_dtype)
            assert folded is not None, f"halves missing under {prefix}"
            # Coda LoRA is UNCONDITIONAL: it must apply at the coda block's visit.
            # Coda blocks appear once in the layer map -> visited at instance 0
            # (prepare_layer_map inner_count starts at 0). The old [None, folded]
            # put the fold at index 1, so instance 0 selected None and the coda
            # LoRA was silently skipped -> unadapted coda garbage. Carry the fold
            # at index 0 (and 1, harmless: coda is visited once) so it always lands.
            slots = [folded, folded]
        adapter.register(_model_key(position, suffix, model_key_prefix, core_start, coda_start),
                         target, slots)
        for r in ("lora_a", "lora_b", "pass_delta", "rem_delta"):
            if r in roles:
                cen.consumed_names.append(roles[r])

    if unbound:
        # explicit unbound classification (never a silent drop): keep them visible
        # in the census as consumed-or-classified with a named reason attached
        cen.classified_only_names.extend(unbound)
        adapter.unbound_names = unbound         # type: ignore[attr-defined]
    return adapter, cen


def _fold_prefix(ct: ClassifiedTensor) -> str:
    """Overlay-side fold prefix for a grouped (position, suffix) cell."""
    if ct.family == FAMILY_CODA_LORA:
        assert ct.position is not None
        return f"coda.{ct.position[1]}.{ct.target_suffix}"
    assert ct.position is not None
    return f"core_steps.{ct.position[1]}.layer.{ct.target_suffix}"


def _model_key(position, suffix, model_key_prefix, core_start, coda_start) -> str:
    kind, pos = position
    idx = core_start + pos if kind == "core" else coda_start + pos
    return f"{model_key_prefix}.layers.{idx}.{suffix}"


def stage_carriers(
        tensors: Dict[str, torch.Tensor],
        *,
        hidden_size: int,
        hc_mult: int,
        entry_rank: int,
        mixer_rank: int,
        core_steps: int,
        T: int,
        per_pass: bool = True,
        max_slot: Optional[int] = None,
        storage_dtype: torch.dtype = torch.float32,
):
    """Instantiate + stage the FP32 carriers for every visited pass:
    entry[T-1] (one per pass p>=1, slot pass_slots(p, T)) and
    mixers[p][step] for step in 0..core_steps-1. Returns (entries, mixers).
    Consumed names are exactly the union of the modules' CONSUMED_NAMES."""
    from ..modules.hyperconnection_carriers import HCWorkspaceEntry, HCCrossPassMixer
    entries, mixers = [], []
    for p in range(1, T):
        p_idx, rem_idx = pass_slots(p, T)
        e = HCWorkspaceEntry(hidden_size, hc_mult, entry_rank, storage_dtype=storage_dtype)
        e.load_from_ckpt(tensors, p_idx=p_idx, rem_idx=rem_idx,
                         per_pass=per_pass, max_slot=max_slot)
        entries.append(e)
        ms = []
        for step in range(core_steps):
            mx = HCCrossPassMixer(hidden_size, hc_mult, mixer_rank, storage_dtype=storage_dtype)
            mx.load_from_ckpt(tensors, step_idx=step, p_idx=p_idx, rem_idx=rem_idx,
                              per_pass=per_pass, max_slot=max_slot)
            ms.append(mx)
        mixers.append(ms)
    return entries, mixers


def carrier_consumed_names(core_steps: int, T: int) -> set:
    """Exact overlay names the carrier modules consume for a T-pass loop
    (used by the completeness test to prove consumed-or-classified = 863/863
    without name-pattern guessing)."""
    from ..modules.hyperconnection_carriers import HCWorkspaceEntry, HCCrossPassMixer
    names = set(HCWorkspaceEntry.CONSUMED_NAMES)
    # carriers are per-pass-staged but consume the same underlying tensor names
    for step in range(core_steps):
        names |= HCCrossPassMixer.consumed_names(step)
    return names