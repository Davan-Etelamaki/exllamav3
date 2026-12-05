"""[GS-MOEG-ELIG] graph-lane eligibility fence — the rule has one home (fwd_graph) and
this fence. Proven GREEN (UNIT_RC=0) with BOTH directions:
GPU MoE flips to eligible AND nested GDN/CPU-MoE still flag (positive controls).
Hierarchy trap it pins down: BlockSparseMLP subclasses BlockSparseMLP_CPU, so tuple-deletion
alone is a silent no-op; is_unsafe_module() exempts the GPU subclass first.

[GDN-GRAPH-EXEMPT] adds the GatedDeltaNet capture-exemption matrix: veto with the knob off
(today's behaviour), eligible with knob ON only while the module reports it forces its torch
path, veto again when the forcing is neutered under the knob, and the other veto members
(CPU MoE, Inkling classes) unchanged by the knob. Two structural controls assert the forcing
is actually consumed by GatedDeltaNet.forward and that the runner opens/closes the capture
window, so a fence-green eligibility rule cannot coexist with a dead forcing branch.

Runs two ways: standalone (`python tests/cpu/moegraph_eligibility_test.py`) and under
pytest (the test_* wrappers). The tree it imports is resolved from this file's own location,
or from MOEGRAPH_WT (historically /tmp/moegraph-wt), and asserted via fg.__file__."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     os.pardir, os.pardir))
_ALT = os.environ.get("MOEGRAPH_WT") or "/tmp/moegraph-wt"
_TREE = _ALT if os.path.isdir(_ALT) else _ROOT
sys.path.insert(0, _TREE)  # identity assert below makes this auditable
import importlib
import types

# A standalone run has no tests/conftest.py, which on a CPU-only box stubs exllamav3.ext so
# ext.py's import-time JIT build (183 CUDA files) is skipped. Install the same stub here —
# identical guard and shape as conftest's — so this fence is honest when executed as a
# script. Under pytest conftest already installed it and this block is a no-op; on a GPU
# lane (dot26) neither installs anything and the real compiled ext is used.
import torch
if not torch.cuda.is_available() and "exllamav3.ext" not in sys.modules:
    from unittest.mock import MagicMock
    _stub = types.ModuleType("exllamav3.ext")
    _ext = MagicMock(name="exllamav3_ext_cpu_stub")
    _ext.exl3_moe_cpu_core_order.return_value = (list(range(16)), 8)
    _ext.exl3_gemv_int8_max_k.return_value = 0
    _ext.exl3_moe_max_concurrency.return_value = 1
    _stub.exllamav3_ext = _ext
    sys.modules["exllamav3.ext"] = _stub

def main():
    fg = importlib.import_module("exllamav3.generator.fwd_graph")
    assert fg.__file__.startswith(_TREE), fg.__file__
    print("MOEGRAPH_ELIG_TREE", _TREE)

    from exllamav3.modules.module import Module
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP, BlockSparseMLP_CPU
    from exllamav3.modules.gated_delta_net import GatedDeltaNet

    def mock(cls, subs=()):
        Leaf = type("Leaf_" + cls.__name__, (cls,),
                    {"__iter__": lambda self: iter([self] + list(getattr(self, "modules", []))),
                     "forward": lambda self, *a, **k: None,
                     "optimizer_targets": lambda self: []})
        i = object.__new__(Leaf)
        i.modules = list(subs)
        return i

    def block(*subs):
        return mock(Module, subs)

    assert not fg.is_unsafe_module(mock(BlockSparseMLP))
    assert fg.is_unsafe_module(mock(BlockSparseMLP_CPU))
    assert fg.is_unsafe_module(mock(GatedDeltaNet))
    assert fg.first_unsafe_module([(block(mock(BlockSparseMLP), block()), None, None)]) is None
    hit = fg.first_unsafe_module([(block(mock(BlockSparseMLP), block()), None, None),
                                  (block(mock(BlockSparseMLP), mock(GatedDeltaNet)), None, None)])
    assert hit is not None and isinstance(hit, GatedDeltaNet), repr(hit)
    hit2 = fg.first_unsafe_module([(block(mock(BlockSparseMLP_CPU)), None, None)])
    assert hit2 is not None and isinstance(hit2, BlockSparseMLP_CPU) and not isinstance(hit2, BlockSparseMLP)
    print("MOEGRAPH_ELIGIBILITY_GREEN")

if __name__ == "__main__":
    main()

# ---- tap-list scenarios: same list primitives run() uses (poison -> trim ->
# restore). S3 is the sabotage/positive control: WITHOUT the trims the PoC#1
# witness count (12 stacked vs 4 declared) must reproduce, proving the scenario bites.
def _round_with_trims(capture_ok = False):
    es = []
    mark = len(es)
    for _ in range(2):                               # two warmups, 4 taps each
        for i in range(4):
            es.append("w%d" % i)
    if len(es) > mark:
        del es[mark:]                                # post-warmup trim
    static = None
    if capture_ok:
        for i in range(4):
            es.append("c%d" % i)                     # taps baked by the capture
        static = list(es[mark:])
        for i in range(4):
            es.append("e%d" % i)                     # post-capture eager round
        es[mark:] = static                           # restore captured set
    else:
        try:
            raise RuntimeError("simulate capture abort mid-forward")
        except RuntimeError:
            for i in range(2):
                es.append("p%d" % i)                 # partial exports before the raise
            if len(es) > mark:
                del es[mark:]                        # except-path trim
        for i in range(4):
            es.append("e%d" % i)                     # eager fallback round
    return es, static

es_f, st_f = _round_with_trims(capture_ok = False)
assert len(es_f) == 4, ("F1 fail-path", es_f)
assert all(t.startswith("e") for t in es_f)
es_s, st_s = _round_with_trims(capture_ok = True)
assert len(es_s) == 4 and all(t.startswith("c") for t in es_s), ("F1 success-path", es_s)
es_s[:] = []                                         # consumer clears
es_s[:] = st_s                                       # replay restores captured refs
assert es_s == ["c0", "c1", "c2", "c3"], ("F1 replay-restore", es_s)
es_bad = []
for _ in range(2):                                   # pre-F1 code: no trims anywhere
    for i in range(4):
        es_bad.append("w%d" % i)
es_bad.extend(["e0", "e1", "e2", "e3"])
assert len(es_bad) == 12 and 12 != 4, "sabotage control lost its bite"
print("F1_TAP_SCENARIOS_GREEN (fail=4, success=4-captured-refs, replay=4, sabotage=12)")

# ---- lazy-created export_states scenarios (ladder ARM1 hole, policy controls) ----
def _round_lazy(capture_ok = True, trim = True):
    pk = {}; phase = ["warm"]
    def fwd():
        pk.setdefault("export_states", []).extend([f"tap{n}" for n in range(4)])
        if phase[0] == "capture" and not capture_ok:
            raise RuntimeError("abort mid-capture (partial taps already appended)")
    phase[0] = "warm"; fwd(); fwd()  # two warmups inflate a list born INSIDE warmup
    mark = None  # snapshot at run() entry saw no list — the F1 hole
    if trim:
        el = pk.get("export_states")
        if isinstance(el, list): del el[:]  # F1B lazy branch: every tap so far is phantom
    phase[0] = "capture"
    try:
        fwd()                                        # capture forward: its taps are the baked set
        static = list(pk["export_states"])
        phase[0] = "eager"; fwd()                    # post-capture eager appends again
        if trim: pk["export_states"][:] = static     # F1B lazy replacement
        return len(pk["export_states"]), static
    except RuntimeError:
        if trim: del pk["export_states"][:]          # F1B except-path trim
        phase[0] = "eager"; fwd()                    # eager fallback
        return len(pk["export_states"]), None

_n_fail, _ = _round_lazy(capture_ok = False)
assert _n_fail == 4, _n_fail
_n_ok, _st = _round_lazy(capture_ok = True)
assert _n_ok == 4 and len(_st) == 4
assert _round_lazy(capture_ok = True, trim = False)[0] == 16  # warmup+capture+eager all inflate unchecked
_n_sab, _ = _round_lazy(capture_ok = False, trim = False)
assert _n_sab == 16, _n_sab  # positive control: no trim -> inflation reaches the fence
print("F1B_LAZY_SCENARIOS_GREEN (fail=4, success=4-captured-refs, sabotage=16)")

# ---- pin-shim branch guard: capture pins, eager provably unpinned ----
import importlib as _il
_dc = _il.import_module("exllamav3.util.device_copy")
import torch as _torch
_pin_calls = {"n": 0}
_orig_pin = _torch.Tensor.pin_memory
def _spy(self, *a, **k):
    _pin_calls["n"] += 1
    return self
_torch.Tensor.pin_memory = _spy
_avail = _torch.cuda.is_available
_torch.cuda.is_available = lambda: True
_cap_attr = getattr(_torch.cuda, "is_current_stream_capturing", None)
_torch.cuda.is_current_stream_capturing = lambda: True
_dc.host_to_device(_torch.tensor([1, 2, 3]), "cpu")
assert _pin_calls["n"] == 1, "capture-mode H2D must pin"
assert len(_dc._pin_hold) >= 1 and _dc._pin_sites, "held buffer + site log must fire"
_torch.cuda.is_current_stream_capturing = lambda: False
_before = _pin_calls["n"]
_dc.host_to_device(_torch.tensor([4, 5, 6]), "cpu")
assert _pin_calls["n"] == _before, "eager path must not pin (transform-free)"
_torch.Tensor.pin_memory = _orig_pin
_torch.cuda.is_available = _avail
if _cap_attr is not None:
    _torch.cuda.is_current_stream_capturing = _cap_attr
print("F3_PINSHIM_BRANCHES_GREEN (capture pins+holds+logs one site, eager untouched)")

# ---- [GS][GDN-GRAPH-EXEMPT] capture-exemption matrix ----------------------------------
# Every verdict here compares two evaluations of the SAME shipped rule, and the sabotage run
# proves the assertions bite (laws 5/21), exactly like the 12-vs-4 S3 control above.
def gdn_matrix(sabotage = ""):
    """Evaluate the shipped eligibility rule over the (knob, forcing) matrix.

    sabotage ""      → the rule as shipped.
    sabotage "rule"  → the exemption branch neutered so it exempts on the knob ALONE, never
                       consulting the module's forcing truth: the (knob on / forcing off) leg
                       must then disagree with the shipped verdict. That RED is the control
                       proving the "ONLY IF forced eager" half of the rule has teeth.
    """
    fg = importlib.import_module("exllamav3.generator.fwd_graph")
    gdn = importlib.import_module("exllamav3.modules.gated_delta_net")
    from exllamav3.modules.module import Module
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP, BlockSparseMLP_CPU
    from exllamav3.modules.arch_specific.inkling2_loop import InklingAttention, InklingMoE
    from exllamav3.modules.gated_delta_net import GatedDeltaNet

    def leaf(cls, subs = ()):
        Leaf = type("Leaf_" + cls.__name__, (cls,),
                    {"__iter__": lambda self: iter([self] + list(getattr(self, "modules", []))),
                     "forward": lambda self, *a, **k: None,
                     "optimizer_targets": lambda self: []})
        i = object.__new__(Leaf)
        i.modules = list(subs)
        return i

    def block(*subs):
        return leaf(Module, subs)

    keep = (fg._GDN_EXEMPT, gdn._GDN_EAGER_UNDER_CAPTURE, fg.gdn_exempt_active)
    try:
        if sabotage == "rule":
            fg.gdn_exempt_active = lambda: bool(fg._GDN_EXEMPT)   # never asks the module
        gdn_leaf = leaf(GatedDeltaNet)
        matrix = [(False, False, True),    # today's permanent model-class veto (hybrid qwen4)
                  (True, False, True),    # knob on but the module does NOT force eager ⇒ veto
                  (True, True, False),    # knob on + forcing ⇒ GDN eligible (the new path)
                  (False, True, True)]    # forcing alone never opens the lane: knob is the switch
        for knob, forcing, want in matrix:
            fg._GDN_EXEMPT = knob
            gdn._GDN_EAGER_UNDER_CAPTURE = forcing
            got = bool(fg.is_unsafe_module(gdn_leaf))
            assert got == want, (f"GDN matrix[{sabotage or 'ship'}] knob={knob} "
                                 f"forcing={forcing} got_unsafe={got} want_unsafe={want}")
        # tree level: the walk that generator.py runs once per generator (first_unsafe_module)
        gdn_tree = [(block(leaf(BlockSparseMLP), leaf(GatedDeltaNet)), None, None),
                    (block(leaf(BlockSparseMLP)), None, None)]
        fg._GDN_EXEMPT = False
        gdn._GDN_EAGER_UNDER_CAPTURE = False
        hit = fg.first_unsafe_module(gdn_tree)
        assert hit is not None and isinstance(hit, GatedDeltaNet), ("veto without knob", hit)
        fg._GDN_EXEMPT = True
        gdn._GDN_EAGER_UNDER_CAPTURE = True
        assert fg.first_unsafe_module(gdn_tree) is None, "hybrid tree must be eligible with knob+forcing"
        # the knob exempts GDN ONLY: every other veto member keeps firing with it on
        assert not fg.is_unsafe_module(leaf(BlockSparseMLP)), "GPU MoE must stay eligible"
        assert fg.is_unsafe_module(leaf(BlockSparseMLP_CPU)), "CPU MoE must stay vetoed"
        assert fg.is_unsafe_module(leaf(InklingAttention)), "InklingAttention must stay vetoed"
        assert fg.is_unsafe_module(leaf(InklingMoE)), "InklingMoE must stay vetoed"
        # the forcing predicate itself: off-knob short-circuit, window balance, capture state
        gdn._GDN_EAGER_UNDER_CAPTURE = False
        assert gdn._capture_forces_eager() is False, "knob off must never force eager"
        gdn._GDN_EAGER_UNDER_CAPTURE = True
        assert fg.in_capture_window() is False, "no capture in flight here"
        assert gdn._capture_forces_eager() is False, "outside the window the fused tier stays live"
        fg.enter_capture_window()
        try:
            assert gdn._capture_forces_eager() is True, "inside the window GDN must take the torch path"
        finally:
            fg.exit_capture_window()
        assert fg.in_capture_window() is False, "window counter must be balanced"
    finally:
        fg._GDN_EXEMPT, gdn._GDN_EAGER_UNDER_CAPTURE, fg.gdn_exempt_active = keep


def gdn_structure():
    """The wiring controls: the forcing must be CONSUMED by the module branch and by the
    runner window, and both files must read the SAME knob. A fence-green eligibility rule
    sitting on top of a dead forcing branch is exactly the failure this catches.

    Comments are stripped before the check: the first version of this control counted the
    explanatory comment as a hit and stayed GREEN with the real guard deleted (the sabotage
    run caught it), so only executable lines may satisfy it."""
    import inspect
    fg = importlib.import_module("exllamav3.generator.fwd_graph")
    gdn = importlib.import_module("exllamav3.modules.gated_delta_net")
    code = lambda src: "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))
    knob = "EXL3_FWD_GRAPH_GDN_EXEMPT"
    assert knob in inspect.getsource(fg), "knob missing from fwd_graph"
    assert knob in inspect.getsource(gdn), "knob missing from gated_delta_net"
    assert "os.environ.get" in inspect.getsource(gdn) and \
        "os.environ.get" in inspect.getsource(fg), "both files must read the knob from env"
    fsrc = code(inspect.getsource(gdn.GatedDeltaNet.forward))
    assert "not _capture_forces_eager()" in fsrc, \
        "the fused BC tier must be gated by the forcing predicate in EXECUTABLE code, not a comment"
    rsrc = code(inspect.getsource(fg.ForwardGraphRunner.run))
    assert "enter_capture_window()" in rsrc, "runner must open the capture window"
    assert "finally:" in rsrc and "exit_capture_window()" in rsrc, \
        "runner must close the window on every path out of the attempt"


# ---- pytest-visible wrappers (pytest 9 only collects test_*; the script body above still
# runs standalone). Each wrapper is the same code the standalone run executes.
def test_lever_o_eligibility():
    main()


def test_gdn_capture_exemption_matrix():
    gdn_matrix()


def test_gdn_exemption_sabotage_bites():
    try:
        gdn_matrix("rule")
    except AssertionError as e:
        msg = str(e)
        assert "GDN matrix[rule]" in msg and "knob=True" in msg and "forcing=False" in msg \
            and "got_unsafe=False" in msg and "want_unsafe=True" in msg, msg
        return
    raise AssertionError("sabotage control lost its bite: exempting on the knob alone "
                         "without the module forcing must fail the (knob on / forcing off) leg")


def test_gdn_forcing_plumbing():
    gdn_structure()


if __name__ == "__main__":
    # main() already ran at its guard above; the standalone run continues with the new
    # sections (the test_* wrappers are what pytest collects).
    gdn_matrix()
    print("GDN_EXEMPTION_MATRIX_GREEN (knob-off veto, knob-on+forcing eligible, "
          "knob-on-without-forcing veto, other veto members untouched)")
    _sab = None
    try:
        gdn_matrix("rule")
    except AssertionError as _e:
        _sab = str(_e)
    assert _sab is not None, "sabotage control lost its bite: exempting on the knob alone " \
                             "without the module forcing must fail the (knob on/forcing off) leg"
    print("GDN_EXEMPTION_SABOTAGE_RED", _sab)
    gdn_structure()
    print("GDN_FORCING_PLUMBING_GREEN (forward() consumes the predicate; run() opens/closes "
          "the window; one knob name in both files)")
