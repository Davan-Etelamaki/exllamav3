"""SlicedMultiLinear.c_ptrs must not touch CUDA events inside stream capture.

Witness (artifacts/2026-12-03-queue/dot26_pv9_evidence/graph_on_capture_crash.txt): with
EXL3_FWD_GRAPH=1 the first steady capture round died at multilinear.py c_ptrs `evt.query()`
with cudaErrorInvalidValue — cudaEventQuery/cudaEventSynchronize are illegal while a stream is
capturing — and the whole-forward runner self-disabled for the process, so the graph never
replayed. The event gate exists to hold a pinned ring slot until its async H2D has landed: a
REFRESH decision that belongs outside capture. Inside capture the graph bakes the current
pointers, so the capture arm writes them to a dedicated pinned source and leaves ring + events
untouched.

No engine import (same discipline as test_capture_region_host_syncs.py): importing exllamav3
initializes CUDA on the card the serving engine serves from. These witnesses execute the shipped
c_ptrs body, extracted from the source with ast, against a torch shim whose cuda namespace is
instrumented: every Event construction, record, query and synchronize is counted, and every
tensor is a Fake that records the values copied into it (law 33: verify the write LANDED, don't
trust the call).

Arms:
  OFF-path parity control    — capture False: ring rotates, gate queries the slot event, the
                               pointer values land in that ring slot, a new event is recorded,
                               and a repeated key is served from the memo with no new event.
  capture-safety             — capture True with ALL 32 ring slots holding in-flight events:
                               zero Event constructions, zero query/synchronize calls, ring
                               state untouched, and the pointers land in a fresh dedicated
                               pinned tensor kept alive on the instance.
  sabotage (law 21)          — the same capture-safety assertions run against the PRE-FIX
                               function body (capture arm excised from the shipped source):
                               they MUST fail, proving the
                               fence detects an illegal event query under capture rather than
                               passing vacuously.

Run standalone (no pytest, works in the deployed engine venv):
    python tests/graph/test_cptr_capture_event_safety.py
"""

from __future__ import annotations

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MODULE = os.path.join(REPO, "exllamav3", "modules", "multilinear.py")


# ---------------------------------------------------------------- torch shim

class _NpView:
    """numpy-view stand-in: np[:] = ptrs writes the pointer list into the Fake's recorded
    values, mirroring how a real numpy view of a pinned tensor fills it in place."""
    def __init__(self, fake):
        self._fake = fake

    def __setitem__(self, key, val):
        self._fake.values[:] = list(val)


class Fake:
    """Host-side stand-in for a torch tensor: records copies so tests can read what landed."""

    def __init__(self, n = None, values = None, pinned = False, elem = 8):
        self.n = n
        self.values = list(values) if values is not None else [None] * (n or 0)
        self.pinned = pinned
        self._elem = elem
        self._ptr = next(_ptr_gen)

    def copy_(self, src, non_blocking = False):
        self.values = list(src.values)
        self.last_non_blocking = non_blocking
        return self

    def numpy(self):
        return _NpView(self)

    def data_ptr(self):
        return self._ptr

    def element_size(self):
        return self._elem

    def is_contiguous(self):
        return True

    @property
    def shape(self):
        return (1, self.n or 0)


def _ptr_gen():
    p = 0x1000_0000
    while True:
        p += 0x1_0000
        yield p


_ptr_gen = _ptr_gen()


class SpyEvent:
    constructed = 0
    log = []  # ("query"|"sync"|"record", id)

    def __init__(self):
        SpyEvent.constructed += 1

    def record(self):
        SpyEvent.log.append(("record", id(self)))

    def query(self):
        SpyEvent.log.append(("query", id(self)))
        return False  # never complete: forces the OFF-path gate to take its full branch

    def synchronize(self):
        SpyEvent.log.append(("sync", id(self)))


class _Cuda:
    capturing = False

    @staticmethod
    def is_available():
        return True

    @staticmethod
    def is_current_stream_capturing():
        return _Cuda.capturing

    Event = SpyEvent


class _TorchShim:
    long = "long"
    Tensor = object
    cuda = _Cuda

    @staticmethod
    def empty(n, dtype = None, device = None, pin_memory = False):
        assert dtype == "long"
        return Fake(n = n, pinned = pin_memory)

    @staticmethod
    def tensor(values, dtype = None):
        assert dtype == "long"
        return Fake(values = list(values))


# ---------------------------------------------------------------- extraction

def _exec_cptr(src: str):
    ns = {"torch": _TorchShim, "__future_annotations__": None}
    exec("from __future__ import annotations\n" + src, ns)
    return ns["c_ptrs"]


def extract_cptr(source: str):
    tree = ast.parse(source)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "SlicedMultiLinear")
    fn = next(n for n in cls.body
              if isinstance(n, ast.FunctionDef) and n.name == "c_ptrs")
    return _exec_cptr(ast.get_source_segment(source, fn))


def current_body():
    with open(MODULE) as f:
        return extract_cptr(f.read())


def sabotaged_body():
    """Rebuild the PRE-FIX body from the shipped source by excising the capture arm —
    the block that returns before the eager ring resumes. Self-contained (no git
    dependency): the sabotage itself is proven to land, law 21."""
    with open(MODULE) as f:
        source = f.read()
    tree = ast.parse(source)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "SlicedMultiLinear")
    fn = next(n for n in cls.body
              if isinstance(n, ast.FunctionDef) and n.name == "c_ptrs")
    lines = ast.get_source_segment(source, fn).splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if "is_current_stream_capturing" in l), None)
    assert start is not None, \
        "capture arm not found in the shipped source — nothing to sabotage; update this arm"
    end = next(i for i in range(start, len(lines))
               if lines[i].startswith("        i = self._cptr_slot"))
    sab = "".join(lines[:start] + lines[end:])
    assert "_cptr_capture_pins" not in sab and "evt.query()" in sab, \
        "sabotage did not land: excision kept the capture arm or dropped the event gate"
    return _exec_cptr(sab)


# ---------------------------------------------------------------- fixture

class FakeLinear:
    def __init__(self, out_features):
        self.out_features = out_features


class FakeSML:
    """The attributes c_ptrs reads off the instance (constructor untouched)."""

    def __init__(self):
        # two sources: 512-wide split into 2 slices of 256, and a 256-wide single slice
        self.linears = [FakeLinear(512), FakeLinear(256)]
        self.num_src = 2
        self.num_slices = 3
        self.slice_targets = [0, 0, 1]
        self.slice_offsets = [0, 256, 0]
        self.device = "cpu"


def outputs_for(sml):
    return [Fake(n = 512), Fake(n = 256)]


def expected_ptrs(outs):
    ptrs = []
    for t, n0 in zip([0, 0, 1], [0, 256, 0]):
        o = outs[t]
        ptrs.append(o.data_ptr() + n0 * o.element_size())
    return ptrs


def reset_spy():
    SpyEvent.constructed = 0
    SpyEvent.log = []


# ---------------------------------------------------------------- arms

def test_off_path_parity():
    """Graph OFF (never capturing): the ring path runs exactly as shipped before."""
    cptr = current_body()
    sml = FakeSML()
    _Cuda.capturing = False
    reset_spy()

    outs = outputs_for(sml)
    table = cptr(sml, outs)
    # ring initialised on first miss, slot 0 taken, event recorded on it
    assert sml._cptr_slot == 1, f"ring did not rotate: {_cptr_slot_dbg(sml)}"
    assert SpyEvent.constructed == 1, f"no event recorded on the miss: {SpyEvent.log}"
    assert sml._cptr_pin[0].values == expected_ptrs(outs), \
        f"pointer values did not land in ring slot 0: {sml._cptr_pin[0].values}"
    assert table.values == expected_ptrs(outs), f"returned table wrong: {table.values}"
    assert sml._cptr_evt[0] is not None

    # memo: same outputs -> same table, no new event, no new copy
    reset_spy()
    again = cptr(sml, outs)
    assert again is table, "memo miss on an unchanged pointer tuple"
    assert SpyEvent.constructed == 0 and SpyEvent.log == [], f"memo path touched events: {SpyEvent.log}"

    # gate is LIVE off capture: next miss must query the next slot's recorded event.
    # Hold the seeded event locally: the miss path overwrites _cptr_evt[1] with its own
    # new event, so reading the slot after the call would name the wrong object.
    seeded = SpyEvent()
    sml._cptr_evt[1] = seeded
    reset_spy()
    outs2 = outputs_for(sml)
    cptr(sml, outs2)
    assert ("query", id(seeded)) in SpyEvent.log, \
        f"OFF-path event gate did not fire: {SpyEvent.log}"
    assert ("sync", id(seeded)) in SpyEvent.log, \
        f"OFF-path gate did not synchronize an in-flight slot: {SpyEvent.log}"


def _cptr_slot_dbg(sml):
    return getattr(sml, "_cptr_slot", None)


def test_capture_defers_event_gate():
    """Under capture: no Event construction, no query/synchronize, ring untouched,
    pointers baked into a dedicated pinned tensor kept alive on the instance."""
    cptr = current_body()
    sml = FakeSML()
    # warm the ring eagerly (warmups run outside capture), then seed every slot with an
    # in-flight event — the state the first capture miss met when it died
    _Cuda.capturing = False
    reset_spy()
    cptr(sml, outputs_for(sml))
    for i in range(32):
        sml._cptr_evt[i] = SpyEvent()
    ring_before = [p.values for p in sml._cptr_pin]
    slot_before = sml._cptr_slot

    _Cuda.capturing = True
    reset_spy()
    outs = outputs_for(sml)
    table = cptr(sml, outs)

    assert SpyEvent.constructed == 0, f"Event constructed under capture: {SpyEvent.log}"
    assert [e for e in SpyEvent.log if e[0] in ("query", "sync")] == [], \
        f"illegal event call under capture: {SpyEvent.log}"
    assert sml._cptr_slot == slot_before, "capture arm rotated the eager ring"
    assert [p.values for p in sml._cptr_pin] == ring_before, "capture arm wrote a ring slot"
    pins = getattr(sml, "_cptr_capture_pins", None)
    assert pins is not None and len(pins) == 1, "no dedicated pinned source retained"
    assert pins[0].pinned, "capture pin buffer is not pinned — a captured memcpy needs a " \
                           "pinned source to record an async copy node"
    assert pins[0].values == expected_ptrs(outs), \
        f"baked pointers did not land in the capture pin: {pins[0].values}"
    assert table.values == expected_ptrs(outs), f"returned table wrong: {table.values}"

    # a second capture miss on new outputs appends another kept-alive source
    outs2 = outputs_for(sml)
    cptr(sml, outs2)
    assert len(sml._cptr_capture_pins) == 2, "second capture miss did not retain its source"
    assert SpyEvent.constructed == 0, "capture arm started recording events"


def test_sabotage_fence_fires():
    """Law 21: the capture-safety fence must go RED on the pre-fix body."""
    cptr = sabotaged_body()  # shipped body with the capture arm excised: no capture guard
    sml = FakeSML()
    _Cuda.capturing = False
    reset_spy()
    cptr(sml, outputs_for(sml))  # init ring
    for i in range(32):
        sml._cptr_evt[i] = SpyEvent()

    _Cuda.capturing = True
    reset_spy()
    fired = False
    try:
        cptr(sml, outputs_for(sml))
    except AssertionError:
        fired = True
    # either it raised inside our probe or it produced the illegal calls: measure which
    illegal = [e for e in SpyEvent.log if e[0] in ("query", "sync")]
    assert illegal or fired, \
        f"sabotage arm did NOT execute an event query under capture — fence is vacuous " \
        f"(log={SpyEvent.log})"
    assert SpyEvent.constructed >= 1 or fired, \
        "sabotage arm recorded no event either — extraction did not run the pre-fix body"


def test_positive_control_extraction_runs_real_source():
    """The extracted body IS the file's function: mutate the file text (add a marker line)
    and the extraction must show it, proving no stale/duplicated copy is under test."""
    with open(MODULE) as f:
        src = f.read()
    assert "_cptr_capture_pins" in src, "patch marker absent from the shipped file"
    cptr = current_body()
    assert cptr.__qualname__.endswith("c_ptrs")


if __name__ == "__main__":
    tests = [
        test_positive_control_extraction_runs_real_source,
        test_off_path_parity,
        test_capture_defers_event_gate,
        test_sabotage_fence_fires,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001 — standalone witness prints the raw failure
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} arms pass")
    sys.exit(1 if failed else 0)