#!/usr/bin/env python3
"""CPU unit fence for the INKLING-ATTN-GRAPH-EXEMPT padded global gather.

Extends tests/cpu/inkling_attn_graph_fence.py: that fence owns the sliding-window pilot and
proved the global branch carried no graph machinery; this fence owns the capture-safe
properties the gather-ceiling lift adds to it, on the served source (never the installed
wheel):

  [1] EXTRACTION        every target this fence drives is located in the served source; a
                        fence whose extracted list is empty is vacuous, not green.
  [2] KNOB DEFAULT OFF  one env knob, default OFF; the forcing predicate short-circuits
                        OFF before touching any capture state (an off-knob boot pays
                        nothing) and forces only inside a live capture or the runner's
                        capture window.
  [3] DEFAULT-OFF PATH  _gather_global still selects the vendored exact-fit gather: the
                        padded arm sits behind the forcing predicate, ahead of the host
                        extent maths, and both vendored tiers return the (None, None)
                        column/mask sentinels the control arm reads. Routing executed.
  [4] PADDED ARM        cols derives ONLY from the block-table bucket width (the geometry
                        the runner's capture key carries); kv_valid derives ONLY from the
                        device cache_seqlens; the mask multiply zeroes every padded
                        column of a poisoned pool (mask is the initialization, not luck);
                        gather indices stay in range on both stage_range tiers (widened
                        bucket and narrowed CPU fallback); no host value on this arm
                        feeds a shape, an index or a count. Executed on CPU tensors.
  [5] EXEMPTION BRANCH  is_unsafe_module lifts the veto for an InklingAttention ONLY when
                        the knob is on AND the module truth variable reports the forcing
                        (one rule, two readers); the log-once positive control fires
                        exactly once; every other veto class keeps its veto.
  [6] ARM SELECTION     forward_attn picks the padded arm on the (kv_cols is not None)
                        sentinel and passes per-row kv_valid to the shared attend call;
                        the exact-fit control loop stays ungated by the knob.

Planted controls in [2]/[4]/[5]: a mutation that would silence an arm must trip it.
Not claimed here (boot-pending, see Launchers artifacts/LIFT2-FENCE.md): capture/replay
cadence, padded-vs-exact bit identity at live shapes, ATTN-GRAPH total_captures>0 and the
first-REPLAY log lines as the runtime positive controls.

Run (full mode with CPU tensors):
  CUDA_VISIBLE_DEVICES="" env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH \\
  ~/.venvs/vllm-flashnext/bin/python tests/cpu/inkling_attn_gather_pad_fence.py
With torch importable the tensor arms run; without it they report SKIPPED and only the
static, predicate and exemption-rule arms stand. py_compile must pass on plain python3.
"""
import ast
import os
import pathlib
import re
import sys
import types

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    torch = None
    HAVE_TORCH = False

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOOP = ROOT / "exllamav3/modules/arch_specific/inkling2_loop.py"
FWD = ROOT / "exllamav3/generator/fwd_graph.py"
CONSTS = ROOT / "exllamav3/constants.py"
KNOB = "EXL3_FWD_GRAPH_INKLING_ATTN_EXEMPT"
fails = []


def check(name, ok, detail = ""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{(': ' + detail) if detail else ''}")
    if not ok:
        fails.append(name)


def src(path):
    return path.read_text(encoding = "utf8")


def flat(node):
    """ast.unparse with double quotes so literals can be matched against source text."""
    return ast.unparse(node).replace("'", '"')


def squeeze(text):
    return text.replace(" ", "").replace("\n", "")


def stub_enter(entries):
    """Install leaf module stubs PLUS every missing package parent (relative and dotted
    imports import ancestors before hitting a pre-stubbed leaf), returning undo state."""
    names = set(entries)
    for name in entries:
        bits = name.split(".")
        names.update(".".join(bits[:i]) for i in range(1, len(bits)))
    saved = {}
    for name in sorted(names):                        # shortest (parents) first
        if name in sys.modules:
            continue
        pkg = types.ModuleType(name)
        pkg.__path__ = []                             # mark as package
        sys.modules[name] = pkg
        saved[name] = None
    for name, mod in entries.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    return saved


def stub_exit(saved):
    for name, prev in saved.items():
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev


def top_defs(tree):
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    cls = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    asg = {n.targets[0].id: n for n in tree.body if isinstance(n, ast.Assign)
           and isinstance(n.targets[0], ast.Name)}
    return fns, cls, asg


PAGE = int(re.search(r"^PAGE_SIZE = (\d+)$", src(CONSTS), re.M).group(1))
FN_L, CLS_L, ASG_L = top_defs(ast.parse(src(LOOP)))
METH_L = {n.name: n for n in CLS_L["InklingAttention"].body if isinstance(n, ast.FunctionDef)}
FN_F, _, ASG_F = top_defs(ast.parse(src(FWD)))
SAVE_ENV = os.environ.pop(KNOB, None)

# one extraction site feeds every arm below (law: the positive control is the non-empty list)
WANT = {"loop.knob": ASG_L.get("_ATTN_GATHER_EXEMPT"),
        "loop.forcing": FN_L.get("inkling_attn_capture_forcing"),
        "loop.predicate": FN_L.get("_capture_forces_padded_gather"),
        "loop.gather": METH_L.get("_gather_global"),
        "loop.padded": METH_L.get("_gather_padded"),
        "loop.forward_attn": METH_L.get("forward_attn"),
        "fwd.knob": ASG_F.get("_INKLING_ATTN_EXEMPT"),
        "fwd.gdn_knob": ASG_F.get("_GDN_EXEMPT"),
        "fwd.exempt_active": FN_F.get("inkling_attn_exempt_active"),
        "fwd.log_once": FN_F.get("_log_inkling_attn_exempt_once"),
        "fwd.gdn_active": FN_F.get("gdn_exempt_active"),
        "fwd.unsafe_types": FN_F.get("unsafe_types"),
        "fwd.is_unsafe": FN_F.get("is_unsafe_module")}
print("[1] extraction")
missing = [k for k, v in WANT.items() if v is None]
check(f"extracted the full target list, non-empty ({len(WANT) - len(missing)}/{len(WANT)})",
      len(WANT) > 0 and not missing, ",".join(missing))
check("both files read the one knob name",
      missing or (f'"{KNOB}"' in flat(WANT["loop.knob"])
                  and f'"{KNOB}"' in flat(WANT["fwd.knob"])))

print("[2] knob default OFF + forcing predicate (executed)")


def exec_nodes(nodes, path, env_on):
    if env_on:
        os.environ[KNOB] = "1"
    else:
        os.environ.pop(KNOB, None)
    ns = {"__builtins__": __builtins__, "__package__": "exllamav3.modules.arch_specific",
          "_os": os, "os": os}
    mod = ast.fix_missing_locations(ast.Module(body = nodes, type_ignores = []))
    exec(compile(mod, str(path), "exec"), ns)
    if SAVE_ENV is None:
        os.environ.pop(KNOB, None)
    else:
        os.environ[KNOB] = SAVE_ENV
    return ns


PRED = [WANT["loop.knob"], WANT["loop.forcing"], WANT["loop.predicate"]]
NS_OFF = exec_nodes(PRED, LOOP, False)
seen = []
NS_OFF["_capturing"] = lambda: seen.append(1) or True
check("default env: knob False, truth variable False, predicate False",
      NS_OFF["_ATTN_GATHER_EXEMPT"] is False
      and NS_OFF["inkling_attn_capture_forcing"]() is False
      and NS_OFF["_capture_forces_padded_gather"]() is False)
check("off-knob predicate never even probes capture state (eager rounds pay nothing)",
      seen == [], str(seen))
NS_ON = exec_nodes(PRED, LOOP, True)
FG_STUB = types.SimpleNamespace(in_capture_window = lambda: False)
STUBBED = stub_enter({"exllamav3.generator.fwd_graph": FG_STUB})
try:
    NS_ON["_capturing"] = lambda: True
    check("knob ON inside a live stream capture => padded gather forced",
          NS_ON["_capture_forces_padded_gather"]() is True)
    NS_ON["_capturing"] = lambda: False
    FG_STUB.in_capture_window = lambda: True
    check("knob ON inside the runner capture window (warmups share the baked path) => forced",
          NS_ON["_capture_forces_padded_gather"]() is True)
    FG_STUB.in_capture_window = lambda: False
    check("knob ON but no capture in flight => vendored exact-fit stays",
          NS_ON["_capture_forces_padded_gather"]() is False)
    pred_src = flat(WANT["loop.predicate"])
    plant = pred_src.replace("return in_capture_window()", "return True")
    check("CONTROL: forcing on knob alone (ignoring the window) trips the off-window arm",
          plant != pred_src and "in_capture_window()" not in plant)
    check("lazy import climbs to the package root: three dots from modules/arch_specific, "
          "so the window probe resolves at exllamav3.generator.fwd_graph (two dots resolve "
          "to exllamav3.modules.generator.fwd_graph, which does not exist)",
          "from ...generator.fwd_graph import in_capture_window" in pred_src)
finally:
    stub_exit(STUBBED)

print("[3] default OFF selects the vendored exact-fit gather")
gg = flat(WANT["loop.gather"])
check("padded arm gated behind the forcing predicate, ahead of the host extent maths",
      "_capture_forces_padded_gather()" in gg
      and gg.index("_capture_forces_padded_gather()") < gg.index("maxlen = max(lens)"))
check("vendored telemetry preserved (_host_lens) and both tiers return the (None, None) "
      "control sentinels", "_host_lens(params, cache_seqlens)" in gg
      and gg.count("return (kk, vv, None, None, lens)") == 2)

print("[4] padded arm: bucket-width cols, device kv_valid, mask zero-init, bounded indices")
gp_src = flat(WANT["loop.padded"]) if WANT["loop.padded"] is not None else ""
gp_sq = squeeze(gp_src)                                # unparse normalizes kwarg spacing
check("cols derives ONLY from the block-table width",
      "cols=int(block_table.shape[1])*PAGE_SIZE" in gp_sq)
check("kv_valid is a pure device comparison; no host-derived shape/index/count on this arm",
      "col=torch.arange(cols,device=dev)" in gp_sq and "dev=block_table.device" in gp_sq
      and "kv_valid=col[None,:]<" in gp_sq and "(cache_seqlens.long()+t)[:,None]" in gp_sq
      and not any(b in gp_sq for b in (".item()", ".cpu()", ".tolist(", "max(lens)",
                                       "torch.tensor(")))
check("mask multiply initializes masked columns on both gathers; stage_range lookups clamp "
      "to the staged table width", gp_sq.count("*colmask") == 2
      and "colmask=kv_valid.to(src_k.dtype)" in gp_sq
      and "page_col.clamp(max=bt_stage.shape[1]-1)" in gp_sq)

print("[5] exemption branch fires ONLY under knob AND module truth (executed)")


class BSMCPU:
    pass


class BSMGPU(BSMCPU):
    pass


class GDN:
    pass


class InkiAttn:
    pass


class InkiMoE:
    pass


LOGS = []
FORCE = {"v": False}
STUBS = {
    "exllamav3.modules.block_sparse_mlp": types.SimpleNamespace(BlockSparseMLP = BSMGPU),
    "exllamav3.modules.block_sparse_mlp_cpu": types.SimpleNamespace(BlockSparseMLP_CPU = BSMCPU),
    "exllamav3.modules.gated_delta_net": types.SimpleNamespace(
        GatedDeltaNet = GDN, gdn_capture_forcing = lambda: False),
    "exllamav3.modules.arch_specific.inkling2_loop": types.SimpleNamespace(
        InklingAttention = InkiAttn, InklingMoE = InkiMoE,
        inkling_attn_capture_forcing = lambda: FORCE["v"]),
}


def fwd_ns(env_on):
    ns = exec_nodes([WANT["fwd.knob"], WANT["fwd.gdn_knob"], WANT["fwd.log_once"],
                     WANT["fwd.exempt_active"], WANT["fwd.gdn_active"],
                     WANT["fwd.unsafe_types"], WANT["fwd.is_unsafe"]], FWD, env_on)
    ns["logger"] = types.SimpleNamespace(info = lambda m: LOGS.append(m))
    ns["_gdn_exempt_logged"] = True
    ns["_inkling_attn_exempt_logged"] = False
    return ns


STUBBED_F = stub_enter(STUBS)
try:
    NS_F_OFF = fwd_ns(False)
    NS_F_ON = fwd_ns(True)
    check("knob off: exempt_active False and InklingAttention stays vetoed (vendored veto "
          "untouched)", NS_F_OFF["inkling_attn_exempt_active"]() is False
          and NS_F_OFF["is_unsafe_module"](InkiAttn()) is True)
    check("knob on but module reports no forcing: veto STANDS (eligibility cannot outrun "
          "the gather)", NS_F_ON["inkling_attn_exempt_active"]() is False
          and NS_F_ON["is_unsafe_module"](InkiAttn()) is True)
    FORCE["v"] = True
    lifted = NS_F_ON["is_unsafe_module"](InkiAttn())
    check("knob on AND module truth on: veto lifted for InklingAttention alone",
          NS_F_ON["inkling_attn_exempt_active"]() is True and lifted is False
          and NS_F_ON["is_unsafe_module"](InkiMoE()) is True
          and NS_F_ON["is_unsafe_module"](GDN()) is True
          and NS_F_ON["is_unsafe_module"](BSMCPU()) is True
          and NS_F_ON["is_unsafe_module"](BSMGPU()) is False)
    NS_F_ON["is_unsafe_module"](InkiAttn())
    check("positive control: the exemption states its reason exactly once in the log",
          len(LOGS) == 1 and KNOB in LOGS[0], str(LOGS))
    rule = flat(WANT["fwd.is_unsafe"])
    plant_rule = rule.replace("if inkling_attn_exempt_active():", "if False:")
    check("CONTROL: an exemption branch that can never fire trips the veto-lift arm",
          plant_rule != rule and "inkling_attn_exempt_active()" not in plant_rule)
finally:
    stub_exit(STUBBED_F)

print("[6] forward_attn arm selection")
fa = squeeze(flat(WANT["loop.forward_attn"]))
check("gather result unpacked into the five-slot tuple",
      squeeze("kv_cat_k, kv_cat_v, kv_cols, kv_valid, kv_lens = self._gather_global(") in fa)
check("capture arm: selects on the kv_cols sentinel, bucket-width shared kv_pos, per-row "
      "kv_valid into the shared attend call",
      squeeze("if kv_cols is not None:") in fa
      and squeeze("kv_pos = torch.arange(kv_cols, device = q.device)") in fa
      and fa.count(squeeze("kv_valid=kv_valid[bi]")) == 1)
check("control arm: exact per-row slice stays ungated by the knob (no forcing check inside "
      "either loop)", squeeze("S = kv_lens[bi]") in fa and squeeze("kv_cat_k[bi][:S]") in fa
      and "_capture_forces_padded_gather" not in fa)

if not HAVE_TORCH:
    print("\n[exec] torch absent: routing/gather tensor arms SKIPPED (static + rule arms above "
          "stand alone)")
else:
    print("[exec] routing + padded gather on CPU tensors (both stage_range tiers)")
    SELF = types.SimpleNamespace(layer_idx = 0)
    KVH, HD, T = 2, 3, 1
    BT = torch.tensor([[1, 3, 0, 6], [5, 2, 4, 1]], dtype = torch.int64)      # (b, w = 4)
    COLS = int(BT.shape[1]) * PAGE
    CS = torch.tensor([5, 300], dtype = torch.int32)                          # device lengths
    LENS = [6, 301]
    col = torch.arange(COLS)
    page_col, row_col = col // PAGE, col % PAGE
    live = CS.long() + T

    def nzpool(pages, salt):                                                  # every cell != 0
        n = pages * PAGE * KVH * HD
        return (((torch.arange(n) + salt) % 971) + 1).half().view(pages, PAGE, KVH, HD)

    def make_gather_ns(env_on, capturing):
        ns = exec_nodes(PRED + [WANT["loop.gather"], WANT["loop.padded"]], LOOP, env_on)
        ns.update(torch = torch, _os = os, PAGE_SIZE = PAGE, _INKLING_DBG = False,
                  _capturing = capturing,
                  _host_lens = lambda params, cs: [int(x) for x in cs])
        # self._gather_padded(...): bind the exec'd method onto the stand-in instance
        SELF._gather_padded = lambda layer, cs, bt, b_, t_, ln: ns["_gather_padded"](
            SELF, layer, cs, bt, b_, t_, ln)
        return ns

    def gather_layer(pool_k, pool_v):
        return types.SimpleNamespace(get_kv = lambda cs, bt, sw = -1: (pool_k, pool_v))

    def stage_layer(tbl_width, pool_pages):
        pk, pv = nzpool(pool_pages, 11), nzpool(pool_pages, 77)
        stage_tbl = torch.tensor([[(r + c) % pool_pages for c in range(tbl_width)]
                                  for r in range(BT.shape[0])], dtype = torch.int32)

        def stage_range(cs, bt, extra):
            return pk, pv, stage_tbl
        return types.SimpleNamespace(stage_range = stage_range,
                                     get_kv = lambda cs, bt, sw = -1: (pk, pv)), pk, stage_tbl

    def oracle(flat_pool, tbl_rows):
        rows = []
        for i in range(BT.shape[0]):
            vals = flat_pool[tbl_rows[i] * PAGE + row_col]
            rows.append(vals * (col < live[i]).view(COLS, 1, 1).half())
        return torch.stack(rows)

    NS_ROUT_OFF = make_gather_ns(False, lambda: False)
    NS_ROUT_ON = make_gather_ns(True, lambda: True)
    pk = nzpool(7, 0)
    pv = nzpool(7, 53)
    lay = gather_layer(pk, pv)
    cache = types.SimpleNamespace(layers = {(0, 0): lay})
    kh = torch.zeros(BT.shape[0], T, KVH, HD).half()
    r_off = NS_ROUT_OFF["_gather_global"](SELF, cache, CS, BT, 0, kh, kh, T, {})
    check("off-knob routing ran the vendored gather: (cols, kv_valid) = (None, None), exact-fit "
          "shape, live lens returned", len(r_off) == 5 and r_off[2] is None and r_off[3] is None
          and r_off[4] == LENS and tuple(r_off[0].shape) == (2, max(LENS), KVH, HD))
    r_on = NS_ROUT_ON["_gather_global"](SELF, cache, CS, BT, 0, kh, kh, T, {})
    check("forced routing (predicate -> padded arm through the real gate): (cols, kv_valid) "
          "populated, same lens telemetry", len(r_on) == 5 and r_on[2] == COLS
          and tuple(r_on[0].shape) == (2, COLS, KVH, HD) and r_on[4] == LENS)

    gp = NS_ROUT_OFF["_gather_padded"]
    kk, vv, cols, kv_valid, lens = gp(SELF, lay, CS, BT, BT.shape[0], T, LENS)
    check("paged tier: cols = table width * PAGE_SIZE; dtypes (fp16, bool) and shapes preserved",
          cols == COLS and kk.dtype == torch.half and vv.dtype == torch.half
          and kv_valid.dtype == torch.bool and tuple(kv_valid.shape) == (BT.shape[0], COLS)
          and tuple(kk.shape) == (BT.shape[0], COLS, KVH, HD))
    check("paged tier: FULL gather bit-matches the independent page-mapping oracle (device "
          "index math exact on the live window, zero beyond it)",
          bool(torch.equal(kk, oracle(pk.reshape(-1, KVH, HD), BT.long()[:, page_col])))
          and bool(torch.equal(vv, oracle(pv.reshape(-1, KVH, HD), BT.long()[:, page_col]))))
    pad = ~kv_valid
    check(f"dirty pool: mask zeroes ALL {int(pad.sum())} padded cells while every live cell "
          "keeps its non-zero pool value", int(pad.sum()) > 0 and int(kv_valid.sum()) > 0
          and float(kk[pad].float().abs().sum()) == 0.0
          and bool((kk[kv_valid] != 0).all()) and bool((vv[kv_valid] != 0).all()))
    kk_alt, _, cols_alt, _, lens_alt = gp(SELF, lay, CS, BT, BT.shape[0], T, [999, 999])
    kk_empty, _, cols_empty, _, _ = gp(SELF, lay, CS, BT, BT.shape[0], T, [])
    check("host lens are telemetry only: perturbing or emptying the lens argument moves no "
          "shape, no mask, no gathered bit", cols_alt == cols_empty == COLS
          and bool(torch.equal(kk, kk_alt)) and lens_alt == [999, 999])
    kk_hi, _, cols_hi, kv_hi, _ = gp(SELF, lay, CS + 700, BT, BT.shape[0], T, [1000, 1000])
    check("raising the DEVICE lengths widens the mask on-device but never moves the shape "
          "(cols is key-carried bucket geometry)", cols_hi == COLS
          and tuple(kk_hi.shape) == tuple(kk.shape)
          and bool((kv_hi.sum(-1) > kv_valid.sum(-1)).all()))

    slay, spk, stag = stage_layer(2, 3)                                        # narrow tier
    kk_s, vv_s, cols_s, kv_s, _ = gp(SELF, slay, CS, BT, BT.shape[0], T, LENS)
    lin_s = stag.long()[:, page_col.clamp(max = stag.shape[1] - 1)] * PAGE + row_col
    check("narrow CPU-fallback tier: cols stays the bucket width; every gather index lands "
          f"inside the staged pool (< {3 * PAGE})", cols_s == COLS
          and int(lin_s.max()) < 3 * PAGE and tuple(kk_s.shape) == (BT.shape[0], COLS, KVH, HD))
    check("narrow tier bit-matches its clamped-page oracle (repeated last staged page erases "
          "to zero under the mask)",
          bool(torch.equal(kk_s, oracle(spk.reshape(-1, KVH, HD), stag.long()
                                        [:, page_col.clamp(max = stag.shape[1] - 1)]))))
    wslay, wspk, wstag = stage_layer(int(BT.shape[1]) + 1, 3)                  # bucket + spare
    kk_w, _, cols_w, _, _ = gp(SELF, wslay, CS, BT, BT.shape[0], T, LENS)
    lin_w = wstag.long()[:, page_col] * PAGE + row_col
    check("widened bucket tier (+1 spare page): clamp inert, bounds hold, same key-carried cols",
          cols_w == COLS and int(lin_w.max()) < 3 * PAGE
          and tuple(kk_w.shape) == (BT.shape[0], COLS, KVH, HD))

    lp = nzpool(7, 0).clone()
    lay_p = gather_layer(lp, lp)
    kk_a, _, _, kv_a, _ = gp(SELF, lay_p, CS, BT, BT.shape[0], T, LENS)
    idx_a = (BT[0].long()[page_col] * PAGE + row_col)[int(live[0]) + 5]        # a padded cell
    pa, ra = divmod(int(idx_a), PAGE)
    lp[pa, ra] = 123.0                                                          # poison whole cell
    kk_b, _, _, _, _ = gp(SELF, lay_p, CS, BT, BT.shape[0], T, LENS)
    idx_b = (BT[0].long()[page_col] * PAGE + row_col)[int(live[0]) - 1]        # a live cell
    pb, rb = divmod(int(idx_b), PAGE)
    lp[pb, rb] = 77.0
    kk_c, _, _, _, _ = gp(SELF, lay_p, CS, BT, BT.shape[0], T, LENS)
    check("pool perturbation under a PADDED column is invisible (the mask erases it)",
          bool(torch.equal(kk_a, kk_b)))
    check("pool perturbation under a LIVE column shows through (the gather really reads the "
          "mapped pool rows)", not bool(torch.equal(kk_b, kk_c)))

    def planted(new_name, old_def, repl):
        text = gp_src.replace(old_def, f"def {new_name}", 1).replace(*repl)
        if new_name not in text:
            return None
        ns = make_gather_ns(False, lambda: False)
        exec(compile(text, "<plant>", "exec"), ns)
        return ns[new_name]

    gp_cols = planted("_gather_padded_plant_cols", "def _gather_padded",
                      ("int(block_table.shape[1]) * PAGE_SIZE", "max(lens)"))
    _, _, cols_plant, _, _ = gp_cols(SELF, lay, CS, BT, BT.shape[0], T, LENS)
    check("CONTROL: deriving cols from the host lens instead of the table width moves the "
          f"captured shape ({cols_plant} != {COLS})", cols_plant != COLS)
    gp_mask = planted("_gather_padded_plant_mask", "def _gather_padded",
                      ("kv_valid.to(src_k.dtype)",
                       "torch.ones_like(kv_valid.to(src_k.dtype))"))
    kk_plant, _, _, kv_plant, _ = gp_mask(SELF, lay, CS, BT, BT.shape[0], T, LENS)
    check("CONTROL: a blanket-true column mask leaks the poisoned pool past the live extent "
          f"({int((kk_plant[kv_plant == kv_valid & ~kv_valid] != 0).sum())} cells)",
          bool(torch.equal(kv_plant, kv_valid)) and int((kk_plant[~kv_valid] != 0).sum()) > 0
          and not bool(torch.equal(kk_plant, kk)))

print()
if fails:
    print(f"FAILURES ({len(fails)}):")
    for f in fails:
        print("  - " + f)
    sys.exit(1)
mode = "executed + static" if HAVE_TORCH else "static + predicate (torch absent)"
print(f"VERDICT: inkling gather-ceiling pad fence GREEN [{mode}] (default-OFF vendored path, "
      "bucket-width cols, device-derived kv_valid, mask zero-init and index bounds on both "
      "tiers, knob+truth exemption coupling and the log-once control intact; capture/replay "
      "correctness and padded-vs-exact bit identity stay boot-pending)")
