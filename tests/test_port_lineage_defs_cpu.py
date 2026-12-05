"""CPU fences for definitions that the port carried as references but not bindings.

Every fence runs the real source region extracted from the shipped file (ast or
line anchors), never a lookalike re-implementation; module-boundary helpers
(kernels, caches, the draft model) are stubbed so the region itself executes on CPU
without importing the compiled extension.
"""
import ast
import os
import textwrap
import types

import pytest

pytestmark = pytest.mark.nogpu

torch = pytest.importorskip("torch")

REPO = os.environ.get("EXL3_FENCE_REPO") or \
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(REPO, "exllamav3")


def _read(*rel):
    with open(os.path.join(PKG, *rel), "r", encoding="utf-8") as f:
        return f.read()


def _tree(*rel):
    return ast.parse(_read(*rel))


def _find_func(tree, name, cls=None):
    scopes = [tree]
    if cls is not None:
        scopes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls]
    for sc in scopes:
        for node in ast.walk(sc):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return node
    return None


def _segment(src, node):
    return ast.get_source_segment(src, node)


def _region_lines(src, start_sub, end_sub):
    lines = src.splitlines(keepends=True)
    start = end = None
    for i, ln in enumerate(lines):
        if start is None and start_sub in ln:
            start = i
        elif start is not None and end_sub in ln:
            end = i
            break
    assert start is not None, f"region start anchor missing: {start_sub!r}"
    assert end is not None, f"region end anchor missing: {end_sub!r}"
    return textwrap.dedent("".join(lines[start:end + 1]))


def _first_line(tree, name, cls, want_load):
    """Line number of the first Load (or first assignment, want_load=False) of `name`
    inside the given function scope."""
    fn = _find_func(tree, name, cls)
    assert fn is not None, f"function {name} not found"
    hit = None
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id == want_load:
            if isinstance(node.ctx, ast.Load):
                hit = node.lineno if hit is None else min(hit, node.lineno)
    return fn, hit


# --------------------------------------------------------------------------
# block_sparse_mlp: the eager routing prelude must bind order/token_sorted/
# weight_sorted, and the deterministic-slot block must take the graph's static
# outputs on the graph path instead of recomputing from an eager-only `order`.

def _run_route_region(n_tokens, top_k, sel, weights, route_graph, rg_stub=None):
    src = _read("modules", "block_sparse_mlp.py")
    region = _region_lines(
        src,
        "if not capture_fast and (self.num_local_experts is None or self.num_local_experts > 0):",
        "scratch = torch.empty((max(n_slots, 1), y.shape[1]), dtype = torch.float, device = y.device)",
    )
    ns = {
        "torch": torch,
        "buffered_interleaved_arange": lambda n, k, device=None: torch.arange(n, device=device).repeat_interleave(k),
        "_ROUTE_GRAPH": route_graph,
        "_RoutingGraph": rg_stub,
        "FUSED_DET": True,
        "TEMP_ROWS_GRAPH": 16,
        "host_to_device": lambda t, d: t,
        "capture_fast": False,
    }
    E = 8
    self = types.SimpleNamespace(
        num_local_experts=E, num_experts=E, routing_first=0,
        fused_mode_buffers=types.SimpleNamespace(), fused_rows=64,
        _batch_recon_layer=lambda y: None,
    )
    y = torch.zeros(n_tokens, 4)
    selected_experts = sel
    routing_weights = weights
    ns.update(selected_experts=sel, routing_weights=weights, y=y, self=self)
    exec(compile(region, "block_sparse_mlp_route_region", "exec"), ns)
    return ns


def test_moe_eager_route_region_binds_order():
    n_tokens, top_k = 4, 2
    sel = torch.tensor([[1, 3], [0, 7], [2, 5], [4, 6]], dtype=torch.long)
    w = torch.arange(n_tokens * top_k, dtype=torch.float).reshape(n_tokens, top_k)
    ns = _run_route_region(n_tokens, top_k, sel, w, route_graph=False)
    order = ns["order"]
    flat = sel.reshape(-1)
    assert torch.equal(order, flat.argsort()), "order must group by local expert id"
    assert torch.equal(ns["token_sorted"], torch.arange(n_tokens).repeat_interleave(top_k)[order])
    assert torch.equal(ns["weight_sorted"], w.reshape(-1)[order])
    A = n_tokens * top_k
    assert torch.equal(ns["inv_order"][order], torch.arange(A)), "inv_order must invert order"
    assert ns["n_slots"] == A
    assert ns["scratch"].shape[0] == A


def test_moe_graph_route_region_uses_static_outputs():
    n_tokens, top_k = 4, 2
    sel = torch.tensor([[1, 3], [0, 7], [2, 5], [4, 6]], dtype=torch.long)
    w = torch.arange(n_tokens * top_k, dtype=torch.float).reshape(n_tokens, top_k)
    flat = sel.reshape(-1)
    order = flat.argsort()
    token_sorted = torch.arange(n_tokens).repeat_interleave(top_k)[order]
    weight_sorted = w.reshape(-1)[order]
    expert_count = torch.zeros(9, dtype=torch.long)
    expert_count.scatter_add_(0, flat, torch.ones_like(flat))
    inv_static = torch.empty_like(order).scatter_(0, order, torch.arange(sel.numel()))
    start = torch.cumsum(expert_count, 0) - expert_count
    tables_static = torch.stack([start, start, (expert_count > 0).long()])

    class RG:
        def __init__(self, s, wi, n, k, E, first, device):
            pass

        def run(self, s, wi):
            return flat, token_sorted, weight_sorted, expert_count, inv_static, tables_static

    ns = _run_route_region(n_tokens, top_k, sel, w, route_graph=True, rg_stub=RG)
    assert ns["graph_route"] is True
    assert ns["inv_order"] is inv_static, "graph path must keep the captured static inv_order"
    assert ns["tables"] is tables_static
    assert ns["n_slots"] == sel.numel()
    assert ns["scratch"].shape[0] == sel.numel()


def test_moe_run_fused_call_sites_pass_no_outer_order():
    tree = _tree("modules", "block_sparse_mlp.py")
    fn = _find_func(tree, "forward", cls="BlockSparseMLP")
    assert fn is not None
    calls = [n for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "run_fused"]
    assert calls, "run_fused call sites missing (positive control)"
    for c in calls:
        assert not any(isinstance(a, ast.Name) and a.id == "order" for a in c.args), \
            f"run_fused call at line {c.lineno} passes the outer eager-only `order` positionally"


# --------------------------------------------------------------------------
# hyperconnections: _mix's fused branch sizes its static workspaces through a
# ws() closure that must exist in the method scope; _tiled_tables ends at its
# return, and its memoized body takes no workspace argument.

def test_mix_fused_branch_ws_closure_binds():
    src = _read("modules", "hyperconnections.py")
    tree = ast.parse(src)
    fn = _find_func(tree, "_mix", cls="GatedResidual") if _find_func(tree, "_mix", cls="GatedResidual") else _find_func(tree, "_mix")
    assert fn is not None, "_mix not found"
    body = _segment(src, fn)

    calls = []
    ws_calls = []
    ext = types.SimpleNamespace(
        gr_mix=lambda *a: calls.append(a),
    )
    gcache = types.SimpleNamespace(
        get_scratch=lambda dev, numel, dtype, x, rows, static_rows=None: (
            ws_calls.append((numel, dtype, x, rows)) or torch.zeros(numel, dtype=dtype)
        ),
    )

    H, Dh = 4, 8
    M = 3
    self = types.SimpleNamespace(
        hc_mult=H, hidden_size=Dh, FUSED_MAX_R=8, DECODE_FOLD_MAX_R=4,
        rank=0, proj_m=M - 1, use_combine=True, tiled=False,
        w_h=torch.ones(H * Dh), rms_eps=1e-6,
        proj_h=torch.zeros(M, H * Dh), upx_h=torch.zeros(H, Dh // 4, 4, 0),
        _use_fast_mix=lambda params: False,
        _weighted_copy=lambda s3, params: None,
    )
    ns = {
        "torch": torch, "ext": ext, "g_tensor_cache": gcache, "math": __import__("math"),
        "ROCM": False, "_gr_mix_fast_enable": False,
        "hc_flush": lambda params: None, "NoFittingConfig": RuntimeError,
    }
    exec(compile(body, "hyper_mix", "exec"), ns)
    streams = torch.ones(1, 1, H, Dh)
    post, mixed = ns["_mix"](self, streams, cached=False, params=None)
    tags = [c[2] for c in ws_calls]
    assert {"gr_mix_dots", "gr_mix_post", "gr_mix_mixed"} <= set(tags), \
        f"fused branch must size workspaces through the scratch cache, saw {tags}"
    assert calls, "gr_mix must have been invoked"
    dots, post_buf, mixed_buf = calls[0][-3:]
    assert dots.shape == (1, M, H) and post_buf.shape == (1, H) and mixed_buf.shape == (1, Dh)
    assert all(c[3] == 1 for c in ws_calls), "scratch rows must equal the row count R"


def test_tiled_tables_has_no_dead_block_and_no_arg():
    src = _read("modules", "hyperconnections.py")
    tree = ast.parse(src)
    fn = _find_func(tree, "_tiled_tables", cls="GatedResidual") or _find_func(tree, "_tiled_tables")
    assert fn is not None
    # nothing after the final return inside the method body
    last = fn.body[-1]
    assert isinstance(last, ast.Return), \
        f"_tiled_tables must end at its return, found {type(last).__name__} at line {last.lineno}"
    # every call site passes no positional arguments
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and any(
        isinstance(m, ast.FunctionDef) and m.name == "_tiled_tables" for m in n.body))
    for node in ast.walk(cls):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_tiled_tables"):
            assert not node.args, f"call at line {node.lineno} still passes workspace args"


# --------------------------------------------------------------------------
# generator: iterate_draftmodel_mtp_gen must build, chain and return its draft
# window (the loop body referenced draft_cols/draft_emb/block/target_kv state
# that nothing defined), and iterate_gen must bind its per-job fast-sync
# witness names before reading them.

def test_mtp_draft_loop_runs_and_chains():
    src = _read("generator", "generator.py")
    tree = ast.parse(src)
    fn = _find_func(tree, "iterate_draftmodel_mtp_gen", cls="Generator") or _find_func(tree, "iterate_draftmodel_mtp_gen")
    assert fn is not None
    body = _segment(src, fn)

    seen = {"ids": [], "n": 0}

    def sample_from_state(state, params):
        seen["n"] += 1
        return torch.tensor([[100 + seen["n"] - 1]], dtype=torch.long)

    def forward(ids, params):
        seen["ids"].append(int(ids.reshape(-1)[0]))
        return "STATE"

    lmhead = types.SimpleNamespace(prepare_for_device=lambda state, params: state)
    job = types.SimpleNamespace(
        is_prefill_done=lambda: True,
        get_max_seq_len=lambda: 8,
        sequences=[types.SimpleNamespace(kv_position=8)],
        mtp_last_hidden=torch.zeros(1, 4),
        mtp_last_aux=[torch.zeros(1, 2)],
        get_input_ids_list=lambda: [torch.tensor([[5]], dtype=torch.long)],
        time_first_token=0.0,
    )
    self = types.SimpleNamespace(
        _draft_conf_round=None,
        draft_model=types.SimpleNamespace(caps={}, forward=forward, sample_from_state=sample_from_state),
        num_draft_tokens=4,
        active_jobs=[job],
        _draft_block_table=lambda ready, b, mp: torch.zeros((b, mp), dtype=torch.long),
        _staging=lambda name, rows, width=None, dtype=torch.int32: torch.zeros(rows, dtype=dtype),
        draft_input_ids_pinned=torch.zeros(8, 8, dtype=torch.long),
        draft_ids_pinned=torch.zeros(8, 8, dtype=torch.long),
        draft_calibrator=None,
        _draft_sync_conf=lambda: False,
        _sparse_flag=False,
        cache=None,
        draft_cache=None,
        target_recurrent=False,
        model=types.SimpleNamespace(
            modules=[types.SimpleNamespace(device="cpu"), lmhead],
            logit_layer_idx=1,
            caps={},
        ),
    )
    ns = {
        "torch": torch, "time": __import__("time"),
        "cuda_sync_active": lambda: None,
        "to_device": lambda t, d: t, "PAGE_SIZE": 16,
    }
    exec(compile(body, "mtp_gen", "exec"), ns)
    out = ns["iterate_draftmodel_mtp_gen"](self, [], 3)
    assert seen["n"] == 3, "one draft forward per window step"
    assert seen["ids"] == [5, 100, 101], f"steps must chain the previous argmax, saw {seen['ids']}"
    assert self.draft_ids_pinned[0, :3].tolist() == [100, 101, 102]
    assert out.shape[1] >= 3


def test_iterate_gen_binds_sd_fast_before_read():
    tree = _tree("generator", "generator.py")
    fn, load = _first_line(tree, "iterate_gen", "Generator", "sd_fast")
    assert load is not None, "sd_fast is read nowhere in iterate_gen"
    assigns = [n.lineno for n in ast.walk(fn)
               if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "sd_fast" for t in n.targets)]
    assert assigns, "sd_fast is never bound in iterate_gen"
    assert min(assigns) < load, \
        f"sd_fast first assigned at {min(assigns)} but first read at {load}"


# --------------------------------------------------------------------------
# attention_fn: bc_dsa must bind its slot before indexing the ring list;
# dispatch must define the port gate its elif chain reads; dsa_triton must
# import the dispatch helper it calls.

def test_bc_dsa_binds_slot_before_ring_use():
    tree = _tree("modules", "attention_fn", "bc_dsa.py")
    fn, load = _first_line(tree, "__init__", "BCDsa", "slot")
    assert load is not None
    assigns = [n.lineno for n in ast.walk(fn)
               if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "slot" for t in n.targets)]
    assert assigns, "slot is never bound in BCDsa.__init__"
    assert min(assigns) < load, \
        f"slot first assigned at {min(assigns)} but first read at {load}"


def test_dispatch_defines_nvfp4_online_port():
    tree = _tree("modules", "attention_fn", "dispatch.py")
    names = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
             if isinstance(t, ast.Name)]
    assert "_NVFP4_ONLINE_PORT" in names, "port gate constant is defined nowhere in dispatch"


def test_dsa_triton_imports_fast_dispatch():
    src = _read("modules", "attention_fn", "dsa_triton.py")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom) and node.module == "triton_paged"
                and any(a.name == "_fast_dispatch" for a in node.names)):
            break
    else:
        pytest.fail("_fast_dispatch is used but never imported in dsa_triton")


# --------------------------------------------------------------------------
# modules/linear: packed-format names are constructed at runtime but never
# imported; cache/dsa: Config annotation must resolve; vendor/fla: the l2norm
# wrapper must apply a class that exists.

def test_linear_imports_packed_names():
    tree = _tree("modules", "linear.py")
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.update(a.name for a in node.names)
    for name in ("LinearFP16Packed", "PackedSegment", "packed_fmt", "packed_numel", "accumulate_"):
        assert name in imported, f"{name} is referenced but not imported in linear.py"


def test_cache_dsa_config_annotation_resolves():
    tree = _tree("cache", "dsa.py")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("model.config"):
            names.update(a.name for a in node.names)
        if isinstance(node, ast.ImportFrom) and node.module == "typing":
            names.update(a.name for a in node.names)
    assert "Config" in names, "Config annotation is unresolvable (no import, no TYPE_CHECKING guard)"


def test_l2norm_wrapper_applies():
    src = _read("vendor", "fla", "l2norm.py")
    tree = ast.parse(src)
    cls = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "L2NormFunction"), None)
    fn = _find_func(tree, "l2norm")
    assert fn is not None
    assert cls is not None, "L2NormFunction is applied but defined nowhere in l2norm.py"
    ns = {"torch": torch}
    exec(compile("def l2norm_fwd(x, eps=1e-6, output_dtype=None):\n"
                 "    import torch as _t\n"
                 "    y = x / _t.sqrt((_t.sum(x * x, dim=-1, keepdim=True) + eps))\n"
                 "    if output_dtype is not None:\n"
                 "        y = y.to(output_dtype)\n"
                 "    return y, _t.ones(x.shape[:-1])\n", "stub", "exec"), ns)
    exec(compile(_segment(src, cls), "cls", "exec"), ns)
    exec(compile(_segment(src, fn), "fn", "exec"), ns)
    x = torch.randn(3, 6)
    y = ns["l2norm"](x)
    expect = x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)
    assert torch.allclose(y, expect, atol=1e-5)
def test_gated_residual_use_fast_mix_defined():
    """Call sites in GatedResidual._mix reference self._use_fast_mix; the definition was
    dropped by the port lineage and crashed the prod boot (AttributeError, 2026-12-04)."""
    import ast
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "exllamav3" / "modules" / "hyperconnections.py"
    tree = ast.parse(src.read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "GatedResidual")
    names = {f.name for f in cls.body if isinstance(f, ast.FunctionDef)}
    assert "_use_fast_mix" in names, \
        "GatedResidual must define _use_fast_mix (stub-injection above previously masked the gap)"
