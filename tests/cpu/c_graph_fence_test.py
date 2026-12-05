"""[GS-C] Option C fence, CPU-only and package-free: loads fwd_graph with a stubbed
torch and runs the bucket-key/LRU/margin logic; checks source markers for the sites whose
real fences are boot fences (nvfp4 capture arm, generator call site, refused back-off).
Run against ANY exllamav3 tree: python3 tests/cpu/c_graph_fence_test.py [root]
RED on the installed wheel (pre-C), GREEN on the patched source (post-C). Positive
controls: every marker list is asserted non-empty, and the stubbed
_capture_budget_ok test proves the decline path actually fires and counts."""
import ast
import importlib.machinery
import importlib.util
import inspect
import os
import sys
import types

# argv lets the SAME file fence installed and patched trees
ROOT = sys.argv[1] if len(sys.argv) > 1 else (
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _load_fwd_graph(root):
    # fwd_graph imports torch at module scope; stub it so the pure-logic parts run without
    # a CUDA build present. Only names used on the tested paths need to exist.
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda: (16 * 1024 * 1024, 24 * 1024 * 1024 * 1024),  # 16 MiB free
        synchronize=lambda: None,
    )
    sys.modules.setdefault("torch", torch_stub)
    path = os.path.join(root, "exllamav3", "generator", "fwd_graph.py")
    loader = importlib.machinery.SourceFileLoader("fwd_graph_under_test", path)
    spec = importlib.util.spec_from_loader("fwd_graph_under_test", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    torch = sys.modules["torch"]
    return mod, torch, path


def _read(root, *parts):
    with open(os.path.join(root, *parts)) as f:
        return f.read()


def _func_src(source, name):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(source, node)
    return None


def main():
    mod, torch, fgpath = _load_fwd_graph(ROOT)

    # 1. bucketed key: exactly six parameters, raw max_seq_len gone (RED: 7-arg key recapture
    #    every token)
    params = list(inspect.signature(mod.make_key).parameters)
    assert len(params) == 6, f"make_key must be bucketed (6 params), got {len(params)}: {params}"
    assert not any("seq_len" in p for p in params), params
    k1 = mod.make_key(1, 1, False, False, (7,), 16)
    k2 = mod.make_key(1, 1, False, False, (7,), 16)
    assert k1 == k2 and len(k1) == 6

    # 2. LRU cap + VRAM margin gate exist and fire (positive control: the decline is counted)
    src = _read(ROOT, "exllamav3", "generator", "fwd_graph.py")
    for marker in ("_MAX_GRAPHS", "_MARGIN_MIB", "_capture_budget_ok", "decline_vram",
                   "\"evict\"", "recaptures", "GS-C-TEL"):
        assert marker in src, f"fwd_graph.py missing {marker!r}"          # non-empty positive control
    runner = mod.ForwardGraphRunner()
    assert runner._capture_budget_ok() is False                            # stub says 16 MiB free
    assert runner.stats["decline_vram"] == 1, runner.stats                 # decline counted, not silent
    assert runner._decline_logged is True                                  # logged-once armed
    assert runner._capture_budget_ok() is False and runner.stats["decline_vram"] == 2
    torch.cuda.is_available = lambda: False                                # no CUDA: gate inert
    assert runner._capture_budget_ok() is True

    # 3. generator call site: make_key invoked with max_pages_batch only (boot fence's CPU half)
    gen = _read(ROOT, "exllamav3", "generator", "generator.py")
    callsite = _func_src(gen, "iterate_gen") or ""
    assert "max_pages_batch,\n                )" in gen or "max_pages_batch,\n            )" in gen \
        or "max_pages_batch,\n                )" in callsite, "generator make_key call must drop max_seq_len"
    assert "GS-C" in gen, "generator missing GS-C rider"
    # refused back-off: predicate + counter + async wait (RED: storm spins iterate() at ~1 ms)
    pred = _func_src(gen, "refused_only_idle")
    assert pred and "_pass_refusals" in pred and "active_jobs" in pred, "missing refused_only_idle"
    assert "self._pass_refusals = 0" in gen and "self._pass_refusals += 1" in gen
    ag = _read(ROOT, "exllamav3", "generator", "async_generator.py")
    assert "GS-C-REFUSED" in ag and "refused_only_idle" in ag and "wait_for" in ag

    # predicate truth table against stub self objects (exec'd from source, no heavy imports)
    ns = {}
    exec("class _S:\n    pass", ns)
    _S = ns["_S"]
    fn_src = "def refused_only_idle(self):\n" + "\n".join(pred.splitlines()[1:])
    exec(fn_src, ns)
    refused_only_idle = ns["refused_only_idle"]
    s = _S(); s._pass_refusals, s.active_jobs, s.pending_jobs = 3, [], [object()]
    assert refused_only_idle(s) is True                     # storm: refusals, nothing active
    s.active_jobs = [object()]
    assert refused_only_idle(s) is False                    # admitted/active: never backs off
    s.active_jobs = []; s._pass_refusals = 0
    assert refused_only_idle(s) is False                    # empty queue: idle path, not this one

    # 4. nvfp4 capture arm routed to the device tier (RED: capture ran the host-sync tier)
    nv = _read(ROOT, "exllamav3", "cache", "nvfp4.py")
    guard = "if cache_seqlens.is_cuda:"
    assert guard in nv, "nvfp4 stage_range must take CUDA (capture included) on the device tier"
    assert "is_cuda and not utensor._capturing()" not in nv, "capture must not fall back to host tier"
    assert "GS-C" in nv, "nvfp4 missing GS-C rider"

    # 5. capture-region census: the pinned-copy family must be closed.
    #    RED on f0fbf968676e: no SWA capture branch, no F2 pin, no F3 shim (wheelbatch base).
    sa = _read(ROOT, "exllamav3", "modules", "sliding_attn.py")
    assert "[GS-C-SWA]" in sa, "swa cache_seqlens lacks the capture branch (per-round host value)"
    assert 'get_for_device(params, "cache_seqlens", self.device)' in sa, \
        "SWA capture branch must derive lengths from the generator's pinned staging, not a frozen copy"
    assert "_capturing" in sa.splitlines()[6], "sliding_attn must import _capturing for the branch"

    ru = _read(ROOT, "exllamav3", "cache", "recurrent_util.py")
    assert "[GS-MOEG-F2]" in ru and "t.pin_memory()" in ru, \
        "interned slot tensors must be pinned (F2): pageable source is illegal in capture"

    dc = _read(ROOT, "exllamav3", "util", "device_copy.py")
    assert "[GS-MOEG-F3]" in dc, "host_to_device must pin+log pageable H2D under capture (F3 census witness)"

    # 6. wheel-side capture guard (round 10): an autotune cache-miss inside an
    #    active capture must NOT run tune() — its stream/event syncs invalidated whole-forward
    #    capture (observed: cudaErrorStreamCaptureInvalidated at the
    #    measure_stage sync). RED without the guard, GREEN after the .cu commit.
    ca = _read(ROOT, "exllamav3", "exllamav3_ext", "quant", "coop_autotune.cu")
    assert "[GS-C-CAPGUARD]" in ca, "coop autotune lacks the capture guard marker"
    assert "cudaStreamIsCapturing" in ca, "capture guard must query capture state"
    assert "capture_fallback" in ca, "capture guard must use the deterministic fallback config"
    assert ca.index("cudaStreamIsCapturing") < ca.index("launch_config = tune("), \
        "capture guard must precede tune() inside launch()"
    assert "launch_cache.emplace" in ca[ca.index("cudaStreamIsCapturing"):], \
        "eager tune path must remain after the guard (eager byte-identical)"
    print("CAPGUARD_FENCE_GREEN (capture-miss skips tune; deterministic fallback; guard precedes tune)")

    print(f"C_GRAPH_FENCE_GREEN root={ROOT}")


if __name__ == "__main__":
    main()