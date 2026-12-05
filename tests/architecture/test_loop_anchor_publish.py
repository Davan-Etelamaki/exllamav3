"""CPU fence: the loop anchor seam must publish KEY_ANCHOR.

Regression for the T=2 garbage boot (2026-12-04): the anchor seam is created
with key_slot=KEY_ANCHOR, but the cap forward ignored key_slot, so KEY_ANCHOR
was never written and the workspace-entry carrier mixed against an unset
anchor. This fence execs the ACTUAL LoopSeamModule source (no GPU / package
import) and proves:
  GREEN  anchor cap publishes KEY_ANCHOR == its input; cap0 preserves it;
         entry reads the anchor (fail-closed on unmounted carrier, no KeyError).
  RED    a cap that drops the key_slot publish leaves KEY_ANCHOR unset and the
         entry KeyErrors — the sabotage arm proves the fence fires.
"""
import os
import re
import torch

SRC = os.path.join(os.path.dirname(__file__), "..", "..",
                   "exllamav3", "architecture", "qwen4_exp_loop.py")


def _load_seam_class():
    src = open(SRC, encoding="utf8").read()
    ns = {"torch": torch}
    for m in re.finditer(r'^(KEY_\w+)\s*=\s*"([^"]+)"', src, re.M):
        ns[m.group(1)] = m.group(2)
    cls = src[src.index("class LoopSeamModule"):src.index("class Qwen4ExpLoopCGConfig")]

    class Module:
        def __init__(self, *a, **k):
            self.key = k.get("key")

    ns["Module"] = Module
    ns["override"] = lambda f: f
    ns["outlier_guarded_loopcd_hidden"] = lambda x, ref, omega, rms_match_enabled: x
    exec(cls, ns)
    return ns["LoopSeamModule"], ns


def test_anchor_seam_publishes_key_anchor():
    LSM, ns = _load_seam_class()
    KA, KP, KM = ns["KEY_ANCHOR"], ns["KEY_PASS_PREV"], ns["KEY_M0"]
    anchor = LSM("loop.anchor", "cap", key_slot=KA)
    cap0 = LSM("loop.cap0", "cap", first=True)
    entry = LSM("loop.entry1", "entry", mode="gated_workspace")
    x = torch.randn(1, 4, 8)
    params = {}
    anchor.forward(x, params)
    assert KA in params and torch.equal(params[KA], x), "anchor seam did not publish KEY_ANCHOR"
    assert KP in params, "cap did not publish KEY_PASS_PREV"
    cap0.forward(x, params)
    assert KM in params, "cap0 did not publish KEY_M0"
    assert torch.equal(params[KA], x), "cap0 clobbered the anchor"
    try:
        entry.forward(x, params)
        raise AssertionError("entry should fail-closed on unmounted carrier")
    except RuntimeError as e:
        assert "carrier not mounted" in str(e)
    except KeyError as e:
        raise AssertionError(f"entry KeyError on anchor {e} — anchor not published")


def test_sabotage_dropping_publish_keyerrors():
    LSM, ns = _load_seam_class()
    KA, KP, KP2, KM = (ns["KEY_ANCHOR"], ns["KEY_PASS_PREV"],
                       ns["KEY_PASS_PREV2"], ns["KEY_M0"])

    class SabotageCap(LSM):
        def forward(self, x, params, out_dtype=None):
            prev = params.get(KP)
            if prev is not None:
                params[KP2] = prev
            params[KP] = x
            if self.first:
                params[KM] = x
            return x

    x = torch.randn(1, 4, 8)
    params = {}
    SabotageCap("loop.anchor", "cap", key_slot=KA).forward(x, params)
    assert KA not in params, "sabotage arm should leave anchor unset"
    entry = LSM("loop.entry1", "entry", mode="gated_workspace")
    try:
        entry.forward(x, params)
        raise AssertionError("sabotage entry should KeyError on unset anchor")
    except KeyError:
        pass  # fence fires: without the publish, the anchor is missing

def _load_lora_fns():
    import os
    p = os.path.join(os.path.dirname(__file__), "..", "..",
                     "exllamav3", "modules", "loop_lora.py")
    src = open(p, encoding="utf8").read()
    import typing
    ns = {"torch": torch, "Optional": typing.Optional, "Tuple": typing.Tuple,
          "List": typing.List, "Dict": typing.Dict}
    for fn in ("select_perpass_slot", "apply_perpass_delta"):
        s = src[src.index(f"def {fn}"):]
        s = s[:s.index("\n\n")] if "\n\n" in s else s
        exec(s, ns)
    return ns


def test_coda_lora_applies_at_instance0():
    ns = _load_lora_fns()
    apply = ns["apply_perpass_delta"]
    a = torch.randn(8, 4); b = torch.randn(4, 8)
    lin = torch.randn(1, 8)
    # FIXED coda slots=[folded, folded]: instance 0 must apply the delta
    x = torch.zeros(1, 8)
    apply({object(): [(a, b), (a, b)]}, lin, x, 0)
    assert not torch.equal(x, torch.zeros(1, 8)), "coda LoRA must apply at instance 0"


def test_sabotage_old_coda_slots_skips():
    ns = _load_lora_fns()
    apply = ns["apply_perpass_delta"]; sel = ns["select_perpass_slot"]
    a = torch.randn(8, 4); b = torch.randn(4, 8)
    lin = torch.randn(1, 8)
    # OLD buggy coda slots=[None, folded]: instance 0 selects None -> skipped
    assert sel([None, (a, b)], 0) is None
    x = torch.zeros(1, 8)
    apply({object(): [None, (a, b)]}, lin, x, 0)
    assert torch.equal(x, torch.zeros(1, 8)), "sabotage: old coda slots skip at inst0"
