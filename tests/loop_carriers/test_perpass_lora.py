"""Per-pass LoRA conditioning closure: fold_perpass_slice vs the oracle
fold_lora_pair (fp32 bit-exact), the fp16-default / bf16-opt-in divergence
resolution, and the gate-plumbing line select_perpass_slot driven
through the REAL engine Linear.apply_lora (AST-extracted — no CUDA extension
import here).
"""
import ast
import os
from types import SimpleNamespace

import pytest
import torch

import exllamav3.modules.loop_lora as ll
from loop_parity._vendor.strata_layers import fold_lora_pair

pytestmark = pytest.mark.nogpu

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _prefixes(overlay_dir, n=2):
    """Real per-pass prefix(es) taken from the overlay itself (no name guessing):
    names ending .pass_delta are exactly the conditioned slices."""
    from conftest import load_overlay_names
    names = load_overlay_names(f"{overlay_dir}/alesha_ckpt_final.safetensors")
    return sorted(n[: -len(".pass_delta")] for n in names if n.endswith(".pass_delta"))[:n]


def _slice_tensors(overlay_dir, prefix):
    from conftest import load_overlay_tensors
    return load_overlay_tensors(
        f"{overlay_dir}/alesha_ckpt_final.safetensors",
        [f"{prefix}.{s}" for s in ("lora_a", "lora_b", "pass_delta", "rem_delta")])


# ── fold parity vs oracle ───────────────────────────────────────────────────

@pytest.mark.parametrize("p", [1, 2, 3])
def test_fold_bit_exact_vs_oracle_fp32(overlay_dir, alesha_config, p):
    pi, ri = ll.pass_slots(p, 4)
    for prefix in _prefixes(overlay_dir, 3):
        t = _slice_tensors(overlay_dir, prefix)
        ours = ll.fold_perpass_slice(t, prefix, lora_alpha=alesha_config["lora_alpha"],
                                     p_idx=pi, rem_idx=ri, runtime_dtype=torch.float32)
        ref = fold_lora_pair(t, prefix, lora_alpha=alesha_config["lora_alpha"],
                             p_idx=pi, rem_idx=ri, per_pass=True, dtype=torch.float32)
        assert ours is not None and ref is not None
        assert torch.equal(ours[0], ref[0]) and torch.equal(ours[1], ref[1]), prefix


def test_default_fp16_bf16_flag_opt_in(overlay_dir, alesha_config):
    """fp16 default unchanged; bf16 regime honored via explicit flag."""
    prefix = _prefixes(overlay_dir, 1)[0]
    t = _slice_tensors(overlay_dir, prefix)
    kw = dict(lora_alpha=alesha_config["lora_alpha"], p_idx=1, rem_idx=1)
    dflt = ll.fold_perpass_slice(t, prefix, **kw)
    assert dflt[0].dtype == torch.float16 and dflt[1].dtype == torch.float16
    assert ll.DEFAULT_RUNTIME_DTYPE is torch.float16
    bf = ll.fold_perpass_slice(t, prefix, runtime_dtype=torch.bfloat16, **kw)
    assert bf[0].dtype == torch.bfloat16
    ref32 = fold_lora_pair(t, prefix, lora_alpha=alesha_config["lora_alpha"],
                           p_idx=1, rem_idx=1, per_pass=True, dtype=torch.float32)
    assert torch.equal(dflt[1], ref32[1].to(torch.float16))   # single rounding at fold end


def test_scalar_gate_mode_diverges_positive_control(overlay_dir, alesha_config):
    """Legacy scalar-prescale must measurably DIFFER from per-pass folding
    (the divergence this closes) — proves the gate plumbing is live via the
    in-suite positive control."""
    prefix = _prefixes(overlay_dir, 1)[0]
    t = _slice_tensors(overlay_dir, prefix)
    kw = dict(lora_alpha=alesha_config["lora_alpha"], p_idx=2, rem_idx=1)
    perpass = ll.fold_perpass_slice(t, prefix, **kw)
    scalar = ll.fold_perpass_slice(t, prefix, gate_mode="scalar", **kw)
    assert not torch.equal(perpass[1], scalar[1])
    # gate = ones + deltas is NOT the scalar alpha/rank prescale
    pd = t[f"{prefix}.pass_delta"]; assert pd.ndim == 2 and pd.shape[0] == 7


# ── THE selection line ──────────────────────────────────────────────────────

def test_select_perpass_slot_horizon():
    slots = [None, ("a1", "b1"), ("a2", "b2")]
    assert ll.select_perpass_slot(slots, 0) is None
    assert ll.select_perpass_slot(slots, 1) == ("a1", "b1")
    assert ll.select_perpass_slot(slots, 3) is None      # beyond horizon: bare base
    assert ll.select_perpass_slot(slots, -1) is None


# ── engine seam: real Linear.apply_lora, AST-extracted (CPU-import-safe) ────

def _engine_apply_lora():
    src = open(f"{REPO}/exllamav3/modules/linear.py").read()
    tree = ast.parse(src)
    fn = None
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for st in cls.body:
            if isinstance(st, ast.FunctionDef) and st.name == "apply_lora":
                fn = st
    assert fn is not None, "apply_lora vanished from Linear — fence went blind"
    mod = ast.Module(body=[fn], type_ignores=[])
    ns = {"torch": torch, "__package__": "exllamav3.modules", "annotations": True}
    exec(compile(mod, "apply_lora_ast", "exec"), ns)
    return ns["apply_lora"]


def test_engine_apply_lora_selects_by_instance(overlay_dir, alesha_config):
    apply_lora = _engine_apply_lora()
    prefix = _prefixes(overlay_dir, 1)[0]
    t = _slice_tensors(overlay_dir, prefix)
    alpha = alesha_config["lora_alpha"]
    folds = {p: fold_lora_pair(t, prefix, lora_alpha=alpha,
                               p_idx=ll.pass_slots(p, 4)[0], rem_idx=ll.pass_slots(p, 4)[1],
                               per_pass=True, dtype=torch.float32) for p in (1, 2, 3)}
    slots = [None, folds[1], folds[2], folds[3]]
    adapter = object()
    target = SimpleNamespace(lora_a_tensors={}, lora_b_tensors={},
                             lora_perpass={adapter: slots})
    from exllamav3.modules.loop_lora import apply_perpass_delta  # noqa: F401 (what linear.py imports by name)
    torch.manual_seed(5)
    in_dim, out_dim = folds[1][0].shape[0], folds[1][1].shape[1]
    lin = torch.randn(2, in_dim)
    x_init = torch.randn(2, out_dim)
    for inst in (0, 1, 2, 3, 9):
        x = x_init.clone()
        apply_lora(target, lin, x, {"layer_instance": inst})
        if inst in (0, 9):                                    # bare base: untouched
            assert torch.equal(x, x_init), f"instance {inst} must be bare-base"
        else:
            a, b = folds[inst]
            want = x_init + ((lin @ a) @ b)
            assert torch.equal(x, want), f"instance {inst} wrong slot/gate"


def test_adapter_registration_unload_cycle(overlay_dir, alesha_config):
    """Poison-cycle: register on fake targets, unload must leave no
    residue in target.lora_perpass (dirty buffer arriving for the next load)."""
    prefix = _prefixes(overlay_dir, 1)[0]
    t = _slice_tensors(overlay_dir, prefix)
    ad = ll.PerPassLoRAAdapter("t", lora_r=alesha_config["lora_rank"],
                               lora_alpha=alesha_config["lora_alpha"], T=4)
    tgt = SimpleNamespace(lora_perpass={})
    fold = ll.fold_perpass_slice(t, prefix, lora_alpha=alesha_config["lora_alpha"],
                                 p_idx=1, rem_idx=1)
    ad.register("k", tgt, [None, fold, fold, fold])
    assert list(tgt.lora_perpass) == [ad]
    ad.unload()
    assert tgt.lora_perpass == {} and ad.slots == {}