#!/usr/bin/env python3
"""K2 nested-capture guard fence (CPU-only, no CUDA, no package import).

The BC decode-attention paths (attn.py bc_attn_step, sliding_attn.py bc_swa_step) each own
an internal CUDA graph. Entering them while an OUTER stream capture is in flight (whole-forward
fwd_graph, dflash drafter graph) records a nested capture and the driver aborts the OUTER graph:
"operation not permitted when stream is capturing" — the terminal class that killed lever-O
(evidence/2026-12-02-decode150/WJ1/REPORT.md:93). The fix: both steps decline (return None)
while torch.cuda.is_current_stream_capturing() is true, so the eager fallback — which every
pre-BC deployment already ran inside those captures — takes the round.

Contracts pinned here:
  [1] SOURCE GUARD — both methods contain an is_current_stream_capturing decline as the FIRST
      executable statement (after the docstring). Extracted list must be non-empty.
  [2] FUNCTIONAL — executing the extracted function bodies against a stub torch whose capture
      flag is True returns None WITHOUT touching self (guard is first); with the flag False the
      same call proceeds past the guard (proved by the body reaching a self-attribute access,
      which the stub raises). The flag is the switch: that is the sabotage control.
  [3] NO CAPTURE-UNLAW ADDED — the guard itself calls only is_available/is_current_stream_
      capturing (driver-side queries, capture-legal), never synchronize/.item()/.cpu().

Run:  CUDA_VISIBLE_DEVICES="" env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH \\
      python3 tests/graph/test_bc_capture_nesting.py
"""
import ast
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGETS = [
    (ROOT / "exllamav3/modules/attn.py", "bc_attn_step"),
    (ROOT / "exllamav3/modules/sliding_attn.py", "bc_swa_step"),
]

fails = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{(': ' + detail) if detail else ''}")
    if not ok:
        fails.append(name)


def find_method(path, name):
    tree = ast.parse(path.read_text())
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef):
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == name:
                    return cls.name, fn, path.read_text()
    return None, None, None


# ---- [1] source guard, extracted list must be non-empty ----
extracted = []
for path, name in TARGETS:
    cls, fn, src = find_method(path, name)
    if fn is None:
        check(f"[1] {name} found", False, "method not found")
        continue
    body = fn.body
    stmts = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    ok = bool(stmts) and isinstance(stmts[0], ast.If)
    cond_src = ast.unparse(stmts[0].test) if ok else ""
    guard = "is_current_stream_capturing" in cond_src
    ret_none = (isinstance(stmts[0].body[0], ast.Return)
                and isinstance(stmts[0].body[0].value, ast.Constant)
                and stmts[0].body[0].value.value is None) if ok else False
    extracted.append((f"{cls}.{name}", fn, src, cond_src))
    check(f"[1] {path.name}:{name} first statement is capture-decline",
          ok and guard and ret_none, cond_src[:80])
check("[1] extracted list non-empty (positive control)", len(extracted) == 2,
      f"n={len(extracted)}")

# ---- [2] functional: stub torch decides the path ----
FP16 = object()   # shared sentinel: StubTensor.dtype IS torch.float16, so the body's dtype
                  # decline cannot fake the poison path's "proceeded" verdict

class StubTensor:
    dtype = FP16
    shape = (1, 1, 4)
    def is_contiguous(self): return True

def stub_imports(fn):
    """Replace `from ..x import a, b` with `a = b = <object>` so the extracted body runs
    without the package import chain; the guard and the first real statements stay intact."""
    for node in ast.walk(fn):
        if isinstance(node, ast.ImportFrom):
            names = [a.asname or a.name.split(".")[0] for a in node.names]
            node.__dict__["_stub"] = names
    class T(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if "_stub" in node.__dict__:
                targets = [ast.Name(id=n, ctx=ast.Store()) for n in node.__dict__["_stub"]]
                return ast.Assign(targets=targets, value=ast.Call(
                    func=ast.Name(id="object", ctx=ast.Load()), args=[], keywords=[]))
            return node
    return T().visit(fn)

class Boom:
    def __getattr__(self, k):
        raise AttributeError(f"proceeded-past-guard:{k}")

class BoomFn:
    def __call__(self, *a, **k):
        raise AttributeError("proceeded-past-guard:call")

def run_extracted(raw_fn, capture_flag):
    fn = stub_imports(ast.parse(ast.unparse(raw_fn)).body[0])   # deep copy via source
    mod = ast.Module(body=[fn], type_ignores=[])

    class CudaNS:
        @staticmethod
        def is_available(): return True
        @staticmethod
        def is_current_stream_capturing(): return capture_flag

    class TorchNS:
        cuda = CudaNS
        float16 = FP16

    ns = {"torch": TorchNS}
    import builtins
    for n in dir(builtins):
        ns.setdefault(n, getattr(builtins, n))
    # Seed every module-level name the body reads (get_for_device, _bc_step_extras, split_form,
    # CacheLayer …) with exploding stubs: the FIRST such touch past the guard raises
    # proceeded-past-guard, deterministically proving the flag — not the body — decides.
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            ns.setdefault(node.id, BoomFn())
    for node in ast.walk(fn):   # isinstance(...) needs a type, not a callable
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "isinstance" and len(node.args) > 1 \
                and isinstance(node.args[1], ast.Name):
            ns[node.args[1].id] = type(node.args[1].id, (), {})
    exec(compile(ast.fix_missing_locations(mod), "<extracted>", "exec"), ns)
    func = ns[fn.name]
    try:
        result = func(Boom(), StubTensor(), object(), {}, object(), object())
        return ("returned", result)
    except AttributeError as e:
        if "proceeded-past-guard" in str(e):
            return ("proceeded", str(e))
        raise

for qual, fn, src, _ in extracted:
    r_on = run_extracted(fn, True)
    check(f"[2] {qual}: capture ON -> declines None before touching self",
          r_on == ("returned", None), str(r_on))
    r_off = run_extracted(fn, False)
    check(f"[2] {qual}: capture OFF -> proceeds past guard (poison control)",
          r_off[0] == "proceeded", str(r_off))

# ---- [3] guard body adds no capture-unlaw calls ----
for qual, fn, src, cond_src in extracted:
    first = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))][0]
    text = ast.unparse(first)
    unlawful = [w for w in ("synchronize(", ".item(", ".cpu(", "torch.tensor(") if w in text]
    check(f"[3] {qual}: guard is driver-query only", not unlawful, str(unlawful))

print(f"\nRAN {len(fails) and 'FAIL' or 'PASS'}: {3*2+1+2} checks, {len(fails)} failed")
sys.exit(1 if fails else 0)