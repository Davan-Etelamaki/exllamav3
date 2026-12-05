"""No host sync inside the inkling2 whole-forward capture region (blocker #2).

With the capture-time upload fixed (5004ce2e), the whole-forward CUDA graph next dies on the
eager attention/MoE path of inkling2_loop, which reads device values back to the host while the
graph is recording. A readback is a stream synchronization, and the driver refuses it inside a
capture (cuStreamSynchronize -> CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, 900); fwd_graph.py then
disables the runner for the process and every decode round runs eager.

Fixed here: InklingAttention._gather_global called cache_seqlens.cpu() on the tensor
get_for_device had just uploaded from the generator's pinned staging buffer. The host already
held those lengths, so the readback was a round trip, not a need: _host_lens takes them from the
buffer they were uploaded from - same values, same dtype, no sync - and keeps the readback for
callers that hand the model genuinely device-resident lengths.

No engine import (test_these_witnesses_leave_the_card_alone enforces it): importing exllamav3 AT
ALL initializes CUDA - exllamav3/__init__.py:51 runs _default_allocator_settings() ->
torch.cuda.memory._set_allocator_settings, which creates a context on the card the serving engine
serves from (measured in a local venv: torch.cuda.is_initialized() False before the import, True
after). So these witnesses execute the shipped function bodies, extracted from the source, against
injected collaborators. Nothing here touches CUDA; the fakes report themselves device-resident so
a readback inside the code under test is observable without a device.

test_capture_region_host_sync_inventory freezes the census: every remaining host-readback
construct in the file is allowlisted by scope and construct with its reason, so a new sync cannot
enter the capture region unnoticed and a deferred one stays named.

Run standalone (no pytest, works in the deployed engine venv):
    python tests/graph/test_capture_region_host_syncs.py
"""

from __future__ import annotations

import ast
import collections
import functools
import os
import sys
import tempfile
import textwrap
import types

import torch

try:
    import pytest

    pytestmark = pytest.mark.nogpu
except ImportError:  # the deployed engine venv ships no pytest; the file still runs standalone
    pytestmark = ()

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir, os.pardir))
CAPTURE_REGION = os.path.join(REPO, "exllamav3", "modules", "arch_specific", "inkling2_loop.py")
CONSTANTS = os.path.join(REPO, "exllamav3", "constants.py")

# Card-contact baselines. The full test harness touches the engine and CUDA before any test of
# this file runs: tests/conftest.py:70 calls torch.cuda.is_available() in
# pytest_collection_modifyitems (after test modules are imported) and tests/testlib/env.py:31
# resolves a module with importlib.util.find_spec(name), which imports the PARENT package -
# exllamav3/__init__.py:51 then initializes CUDA. So the state at module import is not what this
# file can be blamed for. _witness snapshots the state the moment this file's tests start
# executing; the guard asserts this file changed neither the CUDA context nor the module set.
_SEEN: list = []


def _witness(fn):
    """Marks a witness and snapshots CUDA-context + engine-module state when this file's tests begin."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if not _SEEN:
            _SEEN.append((torch.cuda.is_initialized(),
                          frozenset(m for m in sys.modules if m.startswith("exllamav3"))))
        return fn(*args, **kwargs)

    return wrapped


# ---------------------------------------------------------------------------
# The census: every host-readback construct in the captured file
# ---------------------------------------------------------------------------

# Attribute calls that move data to the host (or wait on the stream) and bare builtins that
# force a readback when applied to a device tensor. x.float() is a dtype cast and stays on the
# device, so the method arm does not include "float"; float(x) does leave the device.
ATTR_READBACK = {"tolist", "cpu", "item", "numpy", "synchronize", "nonzero"}
NAME_READBACK = {"int", "float", "bool"}

# The census table. Key: dotted scope of the enclosing class.function, value: {construct: count}.
# The reasons decide fix vs defer; the guard test fails in both directions, so the table cannot
# drift from the source.
ALLOWED = {
    # Host-resident sources, not readbacks: params["recurrent_slots"] is a CPU int32 tensor built
    # from Python slot ids (cache/recurrent_util._get_slot_tensor) and params["positions"] /
    # params["cache_seqlens"] are the generator's pinned staging buffers (generator.py:2210-2215).
    # Capture-LEGAL, but their VALUES freeze into the capture - deferred item B.
    "InklingConvs._state_slot": {"tolist": 1},
    "InklingConvs.ring_write": {"tolist": 1, "int": 1},
    # Re-measured against the union's implementation: ring_read (inkling2_loop.py:790-822) is now
    # DEVICE-indexed end to end - ring_geometry supplies idx/kv_valid/cnt on the card, slots.long()
    # stays on the card, and its docstring states "no python scalar reaches an index". The tolist
    # and int this table carried are GONE from the source, so this scope carries no entry: the read
    # crossed to the capture-safe side, which is the direction this fence exists to record.
    # Conditional: a no-op while the source is host-resident, which is what the graph path feeds
    # it (prepare_flash_attn aliases positions to the staged cache_seqlens). A real D2H if a
    # caller hands device-resident positions - deferred item C. The .cpu() this table carried is
    # gone too: the source now returns host_values(...).tolist() (L826-832) precisely because a
    # capture refuses a pageable copy, so only the pinned-host tolist remains censusable.
    "InklingConvs._positions": {"tolist": 1},
    "InklingAttention._attend_one": {"float": 1},        # float("-inf") literal, no readback
    "InklingAttention._gather_global": {"int": 1},       # int: host tensor values (item B)
    "InklingAttention._gather_global._st": {"float": 2}, # INKLING_DEBUG readback (item D)
    # The fixed site's helper: it reads back ONLY when params holds no host-resident twin, i.e.
    # the lengths really are device-resident. That caller (prefill's past_len tensor, the draft
    # verifier) never captures.
    "_host_lens": {"cpu": 1},
    # Deferred item A: router selection is computed ON DEVICE, so the values must cross to the host.
    # They now cross through a pinned snapshot (util.tensor.host_values) rather than a pageable
    # .cpu(), because a capture refuses the pageable copy outright - that refusal was blocker #3
    # (see test_capture_region_host_uploads.py). The copy is legal; the decision is still made in
    # Python from a value the capture cannot have yet, so a replay re-runs the capture round's
    # expert sets. Making that faithful needs the device-side routing tables + a grouped/stacked-
    # weight expert tier (see module docstring of block_sparse_mlp._RoutingGraph for the
    # capture-safe prelude this should reuse) - still deferred, still item A.
    "InklingMoE.forward": {"tolist": 3, "nonzero": 1},   # item A + the device-grouped branch, see below
    "InklingLayer.forward": {"int": 2, "float": 2},      # INKLING_DEBUG print (item D)
    "InklingLayer.forward._s": {"float": 2},             # INKLING_DEBUG readback (item D)
    # -----------------------------------------------------------------------
    # Union census (prep/next-union-20261201). This table was written against the implementation
    # of its own branch; the union's implementation is fork/dsh-stack's, which grew the grouped-MoE
    # tier, the fused FA prefill, the L2-window carve, the attention-graph admission ledger and the
    # capture-geometry helpers. Every entry below cites inkling2_loop.py as read this round.
    # -----------------------------------------------------------------------
    # Import-time environment knobs, evaluated once when the module loads, long before any capture
    # exists, over os.environ strings with no tensor anywhere: _INKLING_DBG bool(...) L26;
    # int(_os.environ.get(...)) L47, L56.
    "": {"int": 2, "bool": 1},
    # Host-resident bookkeeping, no tensor anywhere: the ledger's cap/min_hits are Python ints from
    # its constructor (L170-171), read back from self at L190, L196, L241-243.
    "AttnGraphLedger.__init__": {"int": 2},
    "AttnGraphLedger.admit": {"int": 1},
    "AttnGraphLedger.eligible": {"int": 1},
    "AttnGraphLedger.tally": {"int": 3},
    # Pre-capture geometry: bucket / pool / margin arithmetic over Python ints, where the only
    # card contact is torch.cuda.mem_get_info() - a driver call returning a HOST tuple, so no value
    # crosses. Sites: L1063/1079/1084/1085/1093 (tile rows that fit the budget), L1111/1112/1115
    # (keytile cols), L1136/1137/1140 (biasfuse cols), L1383 (audit shape-class bit widths),
    # L149/150 (extent bucket), L263 (capture key), L276/277 (pool bytes), L297/298 (margin gate).
    "InklingAttention._attend_one_tile": {"int": 5},
    "InklingAttention._attend_keytile_cols": {"int": 3},
    "InklingAttention._attend_biasfuse_cols": {"int": 3},
    "InklingAttention._fa_audit_class": {"int": 2},
    "attn_extent_bucket": {"int": 3},
    "attn_capture_key": {"int": 2},
    "attn_pool_bytes": {"int": 7},
    "attn_vram_margin_ok": {"int": 5},
    # float("-inf") literals - mask constants, no readback (same class as _attend_one above).
    "InklingAttention._attend_one_biasfuse": {"float": 1},  # L1323
    "InklingAttention._attend_one_keytile": {"float": 1},   # L1521
    # Fused FA prefill. L1428 float(self.scaling) hands the binding a Python scalar; L1452 is the
    # once-per-shape-class INKLING-FLASHAUDIT diff, item D's diagnostic family. L1436
    # int(nfin.item()) IS a genuine D2H on every fused round: the kernel's own nonfinite census,
    # read to log it at L1454-1456. NEW item E: a faithful capture needs the kernel to write that
    # census into a pinned host buffer instead of paying an .item() per round - deferred.
    "InklingAttention._attend_one_flashprefill": {"float": 2, "int": 1, "item": 1},
    # L2-window carve: carve is the int the extension already returned on the host (L983) and rows
    # is a Python int argument coerced for the binding (L1006); hot.data_ptr() is a Python-level
    # attribute of the tensor object, not a device read.
    "InklingAttention._l2win_arm": {"bool": 1},
    "InklingAttention._l2win_round": {"int": 1},
    # Ring rows per sequence, iterated over convs._positions - the generator's host-resident
    # staging twin already censused as item C. L1594.
    "InklingAttention._attend_sliding": {"int": 1},
    # Failure path only: after a capture throws, the half-built pool is dropped and the host
    # timeline drains before empty_cache (L1777-1778). A host-side barrier, not a readback.
    "InklingAttention._attn_round": {"synchronize": 1},
    # Grouped-MoE tier. _coop_state and _grouped_ws build a PINNED CPU staging
    # tensor (torch.empty(..., pin_memory = True), L2185-2186) and take .numpy() VIEWS of it
    # (L2187, L2312) - host memory throughout, the copy goes TO the device later (stage.to(device)).
    # Their int()s coerce nn.Module shape attributes (in_features/out_features are Python ints,
    # L2174/2175/2177). _expertx_census fingerprints int(t.data_ptr()) - a Python-level pointer
    # identity, L2422.
    "InklingMoE._coop_state": {"int": 4, "numpy": 1},
    "InklingMoE._grouped_ws": {"numpy": 1},
    "InklingMoE._expertx_census": {"int": 1},
    # InklingMoE.forward, raised from {"tolist": 1}: the original item A site is L2567
    # (host_values(sel_flat, ("inkling2","moe_sel")).tolist() - a pinned HOST snapshot, so the
    # tolist reads host memory). The device-grouped branch (t > 1 and not _capturing(),
    # L2558-2564) adds torch.nonzero(counts) on a DEVICE bincount (L2561) whose result crosses the
    # same pinned snapshot at L2563; the two tolist()s at L2564 therefore read the pinned host copy
    # as well. Item A's deferral is unchanged - the decision is still made in Python from a value
    # the capture cannot have yet.
}


def _inventory(path: str) -> collections.Counter:
    """{(dotted scope, construct): count} for every host-readback construct in a source file"""
    with open(path, encoding = "utf-8") as fh:
        tree = ast.parse(fh.read(), filename = path)
    inv = collections.Counter()

    def visit(node, scope: str):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, f"{scope}.{child.name}" if scope else child.name)
            else:
                if isinstance(child, ast.Call):
                    fn = child.func
                    if isinstance(fn, ast.Attribute) and fn.attr in ATTR_READBACK:
                        inv[(scope, fn.attr)] += 1
                    elif isinstance(fn, ast.Name) and fn.id in NAME_READBACK:
                        inv[(scope, fn.id)] += 1
                visit(child, scope)

    visit(tree, "")
    return inv


def _flatten(table: dict) -> collections.Counter:
    return collections.Counter({(scope, name): n for scope, names in table.items()
                                for name, n in names.items()})


@_witness
def test_detector_fires_on_a_known_readback():
    # Positive control: the scan must find readbacks it is told about, or an empty inventory
    # would certify any file (policy: a zero verdict only means something once the measurement ran).
    src = "\n".join([
        "class InklingProbe:",
        "    def forward(self, x, params):",
        "        sel_cpu = x.tolist()",
        "        n = int(params['n'])",
        "        return x.cpu(), sel_cpu, n",
    ])
    fd, path = tempfile.mkstemp(suffix = ".py")
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as fh:
            fh.write(src)
        inv = _inventory(path)
    finally:
        os.remove(path)
    assert inv == collections.Counter({("InklingProbe.forward", "tolist"): 1,
                                       ("InklingProbe.forward", "int"): 1,
                                       ("InklingProbe.forward", "cpu"): 1}), inv


@_witness
def test_capture_region_host_sync_inventory():
    assert os.path.isfile(CAPTURE_REGION), CAPTURE_REGION
    found = _inventory(CAPTURE_REGION)
    assert found, "inventory scanned nothing; the guard is vacuous"
    extra = found - _flatten(ALLOWED)
    missing = _flatten(ALLOWED) - found
    assert not extra, (
        "host-readback construct in the capture region with no census entry: "
        + ", ".join(f"{scope}.{name} x{n}" for (scope, name), n in sorted(extra.items()))
        + "; either keep the values on the host side they came from or add the site to ALLOWED "
          "with its reason"
    )
    assert not missing, (
        "census entry no longer in the source: "
        + ", ".join(f"{scope}.{name} x{n}" for (scope, name), n in sorted(missing.items()))
        + "; drop it from ALLOWED so the table stays the truth"
    )


# ---------------------------------------------------------------------------
# The code under test, executed without importing the engine
# ---------------------------------------------------------------------------

def _source(path: str) -> str:
    with open(path, encoding = "utf-8") as fh:
        return fh.read()


def _def_segment(src: str, tree: ast.AST, qual: str) -> str:
    """Exact source text of one (possibly class-qualified) def, found by AST node"""
    parts = qual.split(".")
    node = tree
    for part in parts[:-1]:
        node = next((n for n in node.body if isinstance(n, ast.ClassDef) and n.name == part), None)
        assert node is not None, f"no class {part} in {qual}"
    fn = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == parts[-1]), None)
    assert fn is not None, f"no def {qual} in the source; the witness judges nothing"
    seg = ast.get_source_segment(src, fn)
    assert seg, f"could not extract the text of {qual}"
    return seg


def _capture_region_defs() -> dict:
    """_host_lens and InklingAttention._gather_global, exec'd from their shipped source.

    Globals the bodies need are injected: torch, the module's own "import os as _os" alias, and
    PAGE_SIZE read as a literal out of exllamav3/constants.py. The method becomes a plain
    function, so the test passes its self explicitly.
    """
    src = _source(CAPTURE_REGION)
    tree = ast.parse(src, filename = CAPTURE_REGION)
    ns = {"torch": torch, "_os": os}
    const_tree = ast.parse(_source(CONSTANTS), filename = CONSTANTS)
    for node in const_tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(target, "id", None) == "PAGE_SIZE" for target in node.targets):
            ns["PAGE_SIZE"] = ast.literal_eval(node.value)
    assert "PAGE_SIZE" in ns, f"PAGE_SIZE not a literal in {CONSTANTS}"
    for qual in ("_host_lens", "InklingAttention._gather_global"):
        exec(compile(textwrap.dedent(_def_segment(src, tree, qual)), CAPTURE_REGION, "exec"), ns)
    return ns


class _OnDevice(torch.Tensor):
    """A tensor that reports itself device-resident and counts readbacks.

    Storage is host memory - these tests never touch CUDA - but the lookups the library makes
    (.device, .cpu()) hit the subclass overrides, so a sync inside the code under test is
    observable without a device.
    """

    @property
    def device(self):
        return torch.device("cuda")

    def cpu(self, *a, **k):
        self.readbacks = getattr(self, "readbacks", 0) + 1
        return torch.Tensor.cpu(self)


def _on_device(values) -> _OnDevice:
    d = torch.Tensor._make_subclass(_OnDevice, torch.tensor(values, dtype = torch.int32))
    d.readbacks = 0
    return d


@_witness
def test_host_lens_uses_the_staging_source():
    # The fix: when params holds the pinned CPU buffer the device copy was uploaded from, the
    # host lengths come from that buffer and the device copy is never read back.
    ns = _capture_region_defs()
    staged = torch.tensor([1023, 7], dtype = torch.int32)
    dev = _on_device([1023, 7])
    out = ns["_host_lens"]({"cache_seqlens": staged}, dev)
    assert out is staged, "did not take the host source it was handed"
    assert dev.readbacks == 0, (
        f"read the device copy back {dev.readbacks}x; inside a capture that is cuStreamSynchronize"
        " -> CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED"
    )
    assert [int(out[i]) for i in range(out.shape[0])] == [1023, 7]


@_witness
def test_host_lens_still_reads_back_a_device_only_source():
    # The fallback must survive: a caller whose lengths really are device-resident has no host
    # twin to take and gets exactly the values it got before the fix.
    ns = _capture_region_defs()
    dev = _on_device([4095])
    out = ns["_host_lens"]({"cache_seqlens": dev}, dev)
    assert dev.readbacks == 1, "the device-only path stopped reading back; it now freezes silently"
    assert int(out[0]) == 4095


@_witness
def test_host_lens_parity_with_the_old_readback():
    # Semantic parity: for the tensor pair the capture path actually holds (the staging buffer
    # plus the device copy get_for_device uploaded from it), the fixed expression returns exactly
    # what cache_seqlens.cpu() returned.
    ns = _capture_region_defs()
    staged = torch.arange(4, dtype = torch.int32) * 251 + 13
    old = staged.clone().cpu()                  # the expression this replaces
    counted = _on_device(staged.tolist())
    assert torch.equal(ns["_host_lens"]({"cache_seqlens": staged}, counted), old)
    assert counted.readbacks == 0


@_witness
def test_gather_global_reads_nothing_from_the_device():
    """The site itself, run for real: the global-attention gather must not sync, and must still
    gather the same rows it gathered before."""
    ns = _capture_region_defs()
    PAGE_SIZE = ns["PAGE_SIZE"]
    kvh, hd, b, t = 2, 8, 2, 1
    lengths = [3 * PAGE_SIZE + 5, PAGE_SIZE - 3]
    n_pages = sum(-(-l // PAGE_SIZE) for l in lengths) + 2
    k_cache = torch.randn(n_pages, PAGE_SIZE, kvh, hd)
    v_cache = torch.randn(n_pages, PAGE_SIZE, kvh, hd)

    class _Layer:                      # no stage_range attribute -> the paged (fp16-style) branch
        def get_kv(self, cache_seqlens, block_table, sliding_window):
            return k_cache, v_cache

    class _Cache:
        layers = {(0, 0): _Layer()}

    block_table = torch.zeros((b, 4), dtype = torch.int32)
    for row in range(b):
        for p in range(-(-(lengths[row] + t) // PAGE_SIZE)):
            block_table[row, p] = row * 4 + p

    staged = torch.tensor(lengths, dtype = torch.int32)
    params = {"cache_seqlens": staged}
    dev_seqlens = _on_device(lengths)
    kh = torch.randn(b, t, kvh, hd)
    vh = torch.randn(b, t, kvh, hd)
    stub = types.SimpleNamespace(layer_idx = 0)   # _gather_global reads only self.layer_idx

    kk, vv, lens = ns["_gather_global"](
        stub, _Cache(), dev_seqlens, block_table, 0, kh, vh, t, params)

    assert dev_seqlens.readbacks == 0, (
        f"_gather_global read cache_seqlens back to the host {dev_seqlens.readbacks}x; inside a "
        "CUDA graph capture that is cuStreamSynchronize -> CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, "
        "which is what disabled the whole-forward graph for the process"
    )
    assert lens == [l + t for l in lengths], lens
    assert kk.shape == (b, max(lens), kvh, hd) and vv.shape == kk.shape

    # Independent reference: the rows for sequence i are the pages its block-table row addresses,
    # flattened and cut to the window length. forward_attn writes the new K/V into those pages
    # (update_layer_direct) before calling this gather; the stub cache stands in for that with a
    # static pool, so what is checked here is the row counts and the page mapping - the two
    # things the host-side lengths decide.
    for i, ln in enumerate(lens):
        phys = [int(block_table[i, p]) for p in range(-(-ln // PAGE_SIZE))]
        assert torch.equal(kk[i, :ln], k_cache[phys].reshape(-1, kvh, hd)[:ln]), \
            f"gathered K rows differ for sequence {i}"
        assert torch.equal(vv[i, :ln], v_cache[phys].reshape(-1, kvh, hd)[:ln]), \
            f"gathered V rows differ for sequence {i}"
    # Rows past a sequence's window are padding in the (b, maxlen) buffer and must stay zero, so
    # a wrong host length would surface as nonzero junk instead of passing silently.
    assert torch.count_nonzero(kk[1, lens[1]:]) == 0
    assert torch.count_nonzero(vv[1, lens[1]:]) == 0


def test_these_witnesses_leave_the_card_alone():
    """The boundary: these witnesses run on host memory only and never import the
    engine package, so the served card gets nothing from this file."""
    assert _SEEN, "no witness recorded a baseline; this guard judged nothing"
    seen_init, seen_packages = _SEEN[0]
    assert torch.cuda.is_initialized() == seen_init, (
        "a witness in this file changed the CUDA-context state; exllamav3/__init__.py:51 does it "
        "at import, which is why these tests execute extracted source instead of importing"
    )
    loaded = {m for m in sys.modules if m.startswith("exllamav3")}
    assert loaded == seen_packages, (
        f"this file imported the engine ({sorted(loaded - set(seen_packages))}); that creates a "
        "CUDA context on the occupied card"
    )


def _main() -> int:
    import inspect

    # Standalone: pytest normally puts the repo root on sys.path (tests/conftest.py); running this
    # file directly does not. These witnesses need no package import, but keep the path honest for
    # anyone who adds one.
    if REPO not in sys.path:
        sys.path.insert(0, REPO)

    failed = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            if bool(inspect.signature(fn).parameters):
                class _MP:
                    def setattr(self, obj, attr, val):
                        setattr(obj, attr, val)

                fn(_MP())
            else:
                fn()
            print("ok   %s" % name)
        except Exception as exc:  # noqa: BLE001 - standalone runner reports every failure mode
            failed += 1
            print("FAIL %s: %s" % (name, exc))
    print("RAN %d tests, %d failed" % (len([k for k in globals() if k.startswith("test_")]), failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_main())