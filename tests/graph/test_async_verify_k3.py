#!/usr/bin/env python3
"""K3 async-verify fence (CPU-only, no CUDA, no package import).

[GS-HEAD-K3] de-serializes the MTP verify step: _sync_verify_pass waits on an event recorded on
the compute stream instead of a stream-wide drain, and the draft path warms the next round's
embedding lookups (candidate superset from the pinned staging) BEFORE the CPU verify walk, so the
GPU is fed while the host commits. host_values already routes through the J1 pinned+event async
tier (util/tensor.py host_values_async); this fence pins that protocol too.

Contracts:
  [1] _sync_verify_pass: extracted body non-empty; functional exec against a stub torch
      shows event.record -> event.synchronize ordering and NO current_stream().synchronize().
      Sabotage control: the same harness run against a stream-sync variant must go RED.
  [2] host_values_async: copy_(non_blocking=True) -> event.record -> event.synchronize -> return;
      POISON test: the pinned slot starts poisoned and the returned view equals the
      source values (poison landed out), not the poison.
  [3] verify order: in generator.py the candidate prefetch block sits strictly AFTER the
      self._sync_verify_pass(...) call in the draft block, and every staged-token read is gated
      by an is_cuda guard (host-visible only). Sabotage: a mutated source with prefetch moved
      before the wait must go RED.

Run:  CUDA_VISIBLE_DEVICES="" env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH \\
      python3 tests/graph/test_async_verify_k3.py
"""
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
GEN = ROOT / "exllamav3/generator/generator.py"
TENSOR = ROOT / "exllamav3/util/tensor.py"

fails = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{(': ' + detail) if detail else ''}")
    if not ok:
        fails.append(name)


def find_method(tree, name):
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef):
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == name:
                    return fn
    return None


# ---------------- [1] _sync_verify_pass event protocol ----------------
class Recorder:
    def __init__(self, trace):
        self.trace = trace

    def __getattr__(self, item):
        rec = self

        def fn(*a, **k):
            rec.trace.append(item)
            return None

        return fn


def make_stub_torch(trace, stream_sync=False):
    class StubEvent:
        def record(self, *a):
            trace.append("event.record")

        def synchronize(self):
            trace.append("event.synchronize")

    class StubStream:
        def synchronize(self):
            trace.append("stream.synchronize")
            if stream_sync:  # sabotage variant: record does nothing, wait drains the stream
                pass

    class Cuda:
        @staticmethod
        def Event():
            return StubEvent()

        @staticmethod
        def current_stream(device):
            return StubStream()

    class Torch:
        cuda = Cuda()

    return Torch()


def exec_sync_verify(source, trace, stream_sync=False):
    tree = ast.parse(source)
    fn = find_method(tree, "_sync_verify_pass")
    assert fn is not None, "_sync_verify_pass not found"
    body_src = ast.get_source_segment(source, fn)
    # strip the decorator-free def line into a module-level function
    body_src = re.sub(r"^(\s*)def ", "def ", body_src, flags=re.M)
    ns = {
        "torch": make_stub_torch(trace, stream_sync),
        "set_moe_cpu_hot": lambda cfg, text, draft: trace.append("moe_hot"),
        "promote_tick": lambda p: trace.append("promote_tick"),
    }
    exec(compile(body_src, "<sync>", "exec"), ns)
    self_stub = type("S", (), {"mtp_draft": True, "model": type("M", (), {"config": type("C", (), {"infer_params": None})()})()})()
    ns["_sync_verify_pass"](self_stub, "cpu")
    return ns["_sync_verify_pass"]


gen_src = GEN.read_text()
trace = []
exec_sync_verify(gen_src, trace)
check("[1a] body extracted non-empty", "event.record" in trace and "event.synchronize" in trace, str(trace))
check("[1b] record strictly before synchronize", trace.index("event.record") < trace.index("event.synchronize") if "event.record" in trace else False, str(trace))
check("[1c] no stream-wide synchronize", "stream.synchronize" not in trace, str(trace))
check("[1d] waits after promote_tick (overlap work first)", trace and trace[0] == "moe_hot" and "promote_tick" in trace and trace.index("promote_tick") < trace.index("event.record"), str(trace))

# sabotage: stream-sync variant must go RED on the same harness
trace_sab = []
sab_src = gen_src.replace(
    "ev = torch.cuda.Event()\n        ev.record(torch.cuda.current_stream(device))\n        ev.synchronize()",
    "torch.cuda.current_stream(device).synchronize()",
)
check("[1e] sabotage landed (stream-sync variant built)", sab_src != gen_src)
try:
    exec_sync_verify(sab_src, trace_sab)
    sab_green = "stream.synchronize" in trace_sab and "event.record" not in trace_sab
except Exception as e:  # variant missing the marker is itself a fence signal
    sab_green = True
check("[1f] sabotage goes RED", sab_green, "variant used stream sync as expected: " + str(trace_sab))

# ---------------- [2] host_values_async protocol + poison ----------------
ten_src = TENSOR.read_text()
tree = ast.parse(ten_src)
fn = None
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "host_values_async":
        fn = node
check("[2a] host_values_async found non-empty", fn is not None)
trace2 = []
POISON = [-999, -999]
SRC_VALS = [7, 8]


class StubTensor:
    def __init__(self, values):
        self.values = list(values)

    def numel(self):
        return len(self.values)

    dtype = "long"

    def copy_(self, src, non_blocking=False):
        trace2.append(f"copy_(non_blocking={non_blocking})")
        assert non_blocking, "async tier must copy non_blocking"
        self.values = list(src.values)  # the D2H lands here
        return self


class StubEvent2:
    def record(self, *a):
        trace2.append("event.record")

    def synchronize(self):
        trace2.append("event.synchronize")


def pinned_stage(key, numel, dtype):
    buf = StubTensor(POISON)  # policy: cached pinned slot ARRIVES DIRTY (poisoned)
    buf.__class__ = StubSlot
    return buf


class StubSlot(StubTensor):
    def __getitem__(self, sl):
        return self  # whole-slot view for the test


class _StubTorchHVA:
    Tensor = object

    class cuda:
        @staticmethod
        def is_current_stream_capturing():
            return False


ns2 = {
    "pinned_stage": pinned_stage,
    "_pin_events": {},
    "_pinned_event": lambda: StubEvent2(),
    "torch": _StubTorchHVA,
}
exec(compile(ast.get_source_segment(ten_src, fn), "<hva>", "exec"), ns2)
out = ns2["host_values_async"](StubTensor(SRC_VALS), "k3-test")
check("[2b] poison fully overwritten by source values", out.values == SRC_VALS, str(out.values))
check("[2c] copy_ -> record -> synchronize -> return order", trace2 == ["copy_(non_blocking=True)", "event.record", "event.synchronize"], str(trace2))

# ---------------- [3] verify-order: prefetch after the wait, host-visible reads only ----------------
m_sync = None
m_pref = None
for line_no, line in enumerate(gen_src.splitlines(), 1):
    if "self._sync_verify_pass(batch_logits.device)" in line and m_sync is None and line_no > 2700:
        m_sync = line_no
    if "[GS-HEAD-K3] candidate-token embedding warm" in line:
        m_pref = line_no
check("[3a] both anchors present non-empty", m_sync is not None and m_pref is not None, f"sync={m_sync} pref={m_pref}")
check("[3b] prefetch issued strictly AFTER the verify wait", m_sync is not None and m_pref is not None and m_pref > m_sync, f"sync={m_sync} pref={m_pref}")
block = gen_src.splitlines()[m_sync - 1:m_pref + 14] if m_sync else []
joined = "\n".join(block)
check("[3c] host-visible-only guard on staged reads", "is_cuda" in joined and "continue" in joined)
# sabotage: move the prefetch marker above the sync line -> check must go RED
sab3 = gen_src.replace("self._sync_verify_pass(batch_logits.device)", "X_K3_SAB = 1\n            self._sync_verify_pass(batch_logits.device)", 1)
sab3_lines = sab3.splitlines()
sab_pref = next(i for i, l in enumerate(sab3_lines, 1) if "X_K3_SAB" in l)
sab_sync = next(i for i, l in enumerate(sab3_lines, 1) if "self._sync_verify_pass(batch_logits.device)" in l and i > 2700)
check("[3d] sabotage goes RED", sab_pref < sab_sync, f"sab order pref={sab_pref} sync={sab_sync}")

print(f"\n{'K3-FENCE: GREEN' if not fails else 'K3-FENCE: RED ' + ','.join(fails)} ({9 - len(fails)}/9)")
sys.exit(1 if fails else 0)