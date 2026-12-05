"""Whole-forward CUDA-graph eligibility must see graph-managed state nested in a block.

Run standalone (no pytest needed):
    python tests/generator/test_fwd_guard_scan.py [<path to exllamav3 package dir>]

The scan lives inside a Generator method that needs a loaded model, so it cannot be called without
weights. Instead this test extracts the ACTUAL expression text from fwd_graph.py's
first_unsafe_module (balanced-paren slice starting at its 'return next(') and executes that text
against a fake module tree, so the shipped source is what is judged. [GS-TESTDEBT class A: the
rule moved out of generator.py into fwd_graph.first_unsafe_module -- "one home and one fence"
(generator.py:2597-2600) -- so the extractor follows the seam; a separate test below pins the
generator call-site so silent re-inlining also goes RED.]

Why a fake tree and the real contract: exllamav3's Module (modules/module.py:14) is an ABC whose
children sit in a plain list `self.modules` (module.py:44) filled by register_submodule, and whose
traversal is __iter__ (module.py:53: yield self, then recurse). FakeModule reproduces that contract
exactly, so the scan exercises the same protocol TransformerBlock uses when it registers block.attn
(modules/transformer.py:68, and qwen3_5 passes GatedDeltaNet there, qwen3_5.py:331).
"""

from __future__ import annotations

import os

try:
    import pytest

    pytestmark = pytest.mark.nogpu
except ImportError:  # the deployed engine venv ships no pytest; the file still runs standalone
    pytestmark = ()


class FakeModule:
    """Reproduces exllamav3 Module's child contract: list of children + __iter__ traversal."""

    def __init__(self, name):
        self.name = name
        self.modules = []

    def __iter__(self):
        yield self
        for module in self.modules:
            yield from module


class FakeGDN(FakeModule):
    pass


class FakeBSMLPCPU(FakeModule):
    pass


class FakeBSMLP(FakeBSMLPCPU):
    # Mirrors the real hierarchy trap (fwd_graph.py:77-85): BlockSparseMLP (GPU MoE) is a SUBCLASS
    # of BlockSparseMLP_CPU, so unsafe_types() alone still matches every serving MoE layer and the
    # shipped predicate must exempt the subclass first. A fake that is not a subclass would let a
    # broken exemption pass.
    pass


class FakePlain(FakeModule):
    pass


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def package_dir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, os.pardir, os.pardir, "exllamav3"))


def extract_predicate(pkg: str) -> str:
    """[GS-FWG-COLLIDE] Slice the shipped is_unsafe_module definition from fwd_graph.py.

    The union's moegraph arm decomposed the flat scan: first_unsafe_module now delegates to a
    sibling predicate is_unsafe_module (fwd_graph.py:76-85) for the GPU-subclass exemption, so the
    extracted next(...) expression's free names grew from (Module, types) to
    (Module, is_unsafe_module). The pre-union extractor executed only the next(...) text and died
    NameError on the combined tree -- same seam-following rule as the generator.py move this fence
    already tracks ("one home and one fence"): the fence judges the SHIPPED predicate text, so it
    slices that definition too. Lazy 'from exllamav3...' imports inside are stripped (they exist to
    dodge import cycles; the fakes below stand in for the classes they bind, same contract).
    """
    with open(os.path.join(pkg, "generator", "fwd_graph.py"), encoding = "utf-8") as fh:
        lines = fh.readlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("def is_unsafe_module("))
    except StopIteration:
        return ""  # pre-decomposition tree: no sibling to bind, next(...) stays self-contained
    end = start + 1
    while end < len(lines) and (lines[end].startswith((" ", "\t", "#")) or not lines[end].strip()):
        if lines[end].strip():
            end += 1
        else:
            break
    body = "".join(lines[start:end])
    body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("from exllamav3"))
    assert "is_unsafe_module" in body and "isinstance" in body, \
        "extracted sibling predicate slice is empty or wrong (extraction anchors rotted)"
    return body + "\n"


def extract_expr(pkg: str) -> str:
    """Return the shipped 'next(...)' expression text that fwd_graph.first_unsafe_module returns."""
    with open(os.path.join(pkg, "generator", "fwd_graph.py"), encoding = "utf-8") as fh:
        text = fh.read()
    start = text.index("def first_unsafe_module(")
    start = text.index("return next(", start)
    i = text.index("next(", start) + len("next(")
    depth = 1
    while depth:
        char = text[i]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        i += 1
    expr = "next(" + text[text.index("next(", start) + len("next("):i - 1] + ")"
    assert expr.strip() != "next()", "extracted scan expression is empty"  # policy
    return expr


def delegate_call_text(pkg: str) -> str:
    """The generator.py line that must DELEGATE to the single-home scan (guards re-inlining)."""
    with open(os.path.join(pkg, "generator", "generator.py"), encoding = "utf-8") as fh:
        return fh.read()


def build_tree():
    block_plain = FakeModule("block_plain")
    block_plain.modules = [FakePlain("qkv"), FakePlain("mlp_norm")]
    block_gdn = FakeModule("block_gdn")
    gdn = FakeGDN("linear_attn")
    block_gdn.modules = [FakePlain("norm"), gdn]
    return block_plain, block_gdn, gdn


def run(expr: str, fwd_modules) -> object:
    # The extracted text is the shipped first_unsafe_module's own 'next(...)'. Its free names are
    # Module (the function's local import in the shipped source), is_unsafe_module (its sibling,
    # sliced from the shipped source and exec'd into this same env below), and the data both bind.
    # The fakes stand in for the classes exactly as module.py:14/44/53 + the unsafe_types()
    # contract require -- including the GPU-subclass hierarchy the shipped exemption keys on.
    env = {
        "Module": FakeModule,
        "BlockSparseMLP": FakeBSMLP,                    # what the predicate's lazy import binds
        "unsafe_types": lambda: (FakeBSMLPCPU, FakeGDN), # shipped tuple, fakes for real classes
        "fwd_modules": fwd_modules,
    }
    pred = extract_predicate(package_dir())
    if pred:
        exec(pred, env)      # judge the SHIPPED predicate text, not a hand-written copy
    elif "is_unsafe_module" in expr:
        raise AssertionError("scan references is_unsafe_module but no shipped definition was sliced")
    return eval(expr, env)


def test_generator_delegates_to_single_home():
    # the eligibility rule must keep ONE home: generator.py wires
    # its seam through fwd_graph.first_unsafe_module; if it ever re-inlines a private copy, the
    # scan this file extracts is no longer the scan that ships.
    text = delegate_call_text(package_dir())
    assert "_fg_scan.first_unsafe_module(self.model.fwd_modules)" in text, \
        "generator.py no longer delegates the eligibility scan to fwd_graph.first_unsafe_module"


def test_nested_recurrent_layer_disqualifies_the_block():
    expr = extract_expr(package_dir())
    block_plain, block_gdn, gdn = build_tree()
    assert run(expr, [(block_gdn, 0, 0), (block_plain, 0, 1)]) is gdn


def test_dense_model_stays_eligible():
    expr = extract_expr(package_dir())
    block_plain, _, _ = build_tree()
    assert run(expr, [(block_plain, 0, 0)]) is None


def test_top_level_recurrent_layer_still_disqualifies():
    expr = extract_expr(package_dir())
    top = FakeGDN("toplevel_gdn")
    assert run(expr, [(top, 0, 0)]) is top


def test_gpu_moe_subclass_stays_exempt():
    # Positive control for the sibling predicate just bound: FakeBSMLP is a
    # FAKEBSMLPCPU subclass (mirrors block_sparse_mlp.py's real MRO), so the naive unsafe_types()
    # match alone would disqualify every serving MoE layer -- the shipped is_unsafe_module must
    # exempt it FIRST (fwd_graph.py:83-84). If the exemption breaks, this returns the MoE and REDs.
    expr = extract_expr(package_dir())
    pred = extract_predicate(package_dir())
    assert pred, "sibling predicate vanished from fwd_graph.py: the hierarchy trap has no guard again"
    block = FakeModule("block_moe")
    moe = FakeBSMLP("ffn")
    block.modules = [FakePlain("norm"), moe]
    assert run(expr, [(block, 0, 0)]) is None


def test_flat_pre_fix_scan_missed_the_nested_layer():
    # Positive control: mutate the shipped scan back to the flat isinstance pass it replaced and the
    # nested layer becomes invisible again, which is the defect this commit fixes.
    expr = extract_expr(package_dir())
    flat = expr.replace("for sub in m ", "for sub in (m,) ")
    assert flat != expr, "RED-arm mutation did not land"
    _, block_gdn, gdn = build_tree()
    assert run(flat, [(block_gdn, 0, 0)]) is None


def test_nn_module_style_traversal_is_not_available_on_this_module():
    # The first attempt borrowed torch's API. Module.modules is a plain list, so the nn.Module reflex
    # either misses the tree or raises inside the decode path; both mean it fixes nothing.
    expr = extract_expr(package_dir())
    att1 = expr.replace("for sub in m ",
                        "for sub in (m.modules() if hasattr(m, \"modules\") else (m,)) ")
    assert att1 != expr, "attempt-1 mutation did not land"
    _, block_gdn, gdn = build_tree()
    try:
        found = run(att1, [(block_gdn, 0, 0)])
    except TypeError as exc:
        assert "not callable" in str(exc)
        return
    assert found is not gdn


def _main() -> int:
    import sys
    pkg = sys.argv[1] if len(sys.argv) > 1 else package_dir()
    globals()["package_dir"] = lambda: pkg
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print("ok   %s" % fn.__name__)
        except Exception as exc:  # noqa: BLE001 - standalone runner reports every failure mode
            failed += 1
            print("FAIL %s: %s" % (fn.__name__, exc))
    print("RAN %d tests, %d failed" % (len(tests), failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_main())