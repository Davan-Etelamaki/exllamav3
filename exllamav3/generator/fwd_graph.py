"""Shape-keyed CUDA-graph runner for the steady-state decode forward.

Captures self.model.forward for a fixed (rows, ids_width, draft_window, offsets,
embeddings, recurrent) signature. Steady-state rounds (same jobs, no arrivals or
completions) refill the generator's persistent _staging buffers in place and
REPLAY the graph instead of relaunching every layer's kernels; any other round
runs eager. Opt-out: EXL3_FWD_GRAPH=0 (default ON).

Safety contract:
- inputs must be persistent tensors refilled in place (_staging guarantees this);
- replay returns a CLONE of the static output, so results holding views cannot be
  clobbered by the next replay;
- capture happens outside any graph context on a private pool; a capture failure
  disables the runner for the process (logged once), never the round.
"""

import logging
import os
import torch
import traceback
from collections import OrderedDict

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("EXL3_FWD_GRAPH", "1") != "0"
_WARMUPS = int(os.environ.get("EXL3_FWD_WARMUPS", "2"))
_MAX_GRAPHS = int(os.environ.get("EXL3_FWD_GRAPH_MAX_GRAPHS", "8"))
# Budget 64 MB per whole-forward graph and refuse capture below 2× that estimate
# + 32 MiB: a declined capture is always recoverable, an OOM inside capture is not.
_POOL_ESTIMATE_MIB = int(os.environ.get("EXL3_FWD_GRAPH_POOL_ESTIMATE_MIB", "64"))
_MARGIN_MIB = int(os.environ.get("EXL3_FWD_GRAPH_MARGIN_MIB",
                                 str(2 * _POOL_ESTIMATE_MIB + 32)))
DEFAULT_GRAPH_BUCKETS = (8, 32, 64)


def parse_graph_buckets(raw: str | None = None, list_raw: str | None = None) -> tuple[bool, tuple[int, ...]]:
    """Parse EXL3_GRAPH_BUCKETS (default 0/off) and optional EXL3_GRAPH_BUCKET_LIST."""
    if raw is None:
        raw = os.environ.get("EXL3_GRAPH_BUCKETS", "0").strip()
    if raw in ("", "0", "false", "False", "no", "off"):
        return False, ()
    if list_raw is None:
        list_raw = os.environ.get("EXL3_GRAPH_BUCKET_LIST", "").strip()
    is_flag = raw in ("1", "true", "True", "yes", "on")
    spec = list_raw if (is_flag and list_raw) else ("" if is_flag else raw)
    if not spec:
        return True, DEFAULT_GRAPH_BUCKETS
    buckets = tuple(sorted({int(x.strip()) for x in spec.split(",") if x.strip() and int(x.strip()) > 0}))
    return (bool(buckets), buckets or DEFAULT_GRAPH_BUCKETS)


def select_graph_bucket(rows: int, buckets: tuple[int, ...]) -> int | None:
    """Return smallest configured bucket >= rows, or None if rows exceeds all buckets."""
    return min((b for b in buckets if b >= rows), default = None)


_GRAPH_BUCKETS_ENABLED, _GRAPH_BUCKETS = parse_graph_buckets()
# Capture-mode exemption of GatedDeltaNet from the eligibility veto.
# Same env name as the forcing knob in modules/gated_delta_net.py: that module reads it to run
# its torch path inside the capture window below (no nested graph, no host-side slot
# rotation), this file reads it to lift the veto. DEFAULT OFF ("0"): the veto and its log
# lines stay in force until capture/replay is proven on a hybrid boot.
_GDN_EXEMPT = os.environ.get("EXL3_FWD_GRAPH_GDN_EXEMPT", "0") != "0"
# Capture-mode exemption of the InklingAttention global gather from the eligibility veto.
# Same env name as the forcing knob in modules/arch_specific/inkling2_loop.py: that module reads
# it to pad the gather to the block-table bucket ceiling and drive row extents from device
# lengths inside the capture window below, this file reads it to lift the veto. DEFAULT OFF
# ("0"): the veto and its log lines stay in force until capture/replay is proven on a boot with
# global layers. The rule shape follows the GDN opt-in above, with the same inverted default.
_INKLING_ATTN_EXEMPT = os.environ.get("EXL3_FWD_GRAPH_INKLING_ATTN_EXEMPT", "0") != "0"

# Window in which a forward is being warmed and captured (see ForwardGraphRunner.run). The
# forcing predicate in gated_delta_net treats warmups as capture work too: the two warmup
# executions must exercise the SAME path the graph will bake, or a cold triton JIT inside the
# capture pays a host sync and the capture dies. Outside the window every eager decode round
# keeps its normal (fused) path, so the knob costs nothing when no capture is in flight.
_capture_window = 0


def enter_capture_window():
    global _capture_window
    _capture_window += 1


def exit_capture_window():
    global _capture_window
    _capture_window = max(0, _capture_window - 1)


def in_capture_window() -> bool:
    return _capture_window > 0


_gdn_exempt_logged = False


def _log_gdn_exempt_once():
    # Positive control for the exemption: a hybrid boot that becomes eligible must say
    # why, or a zero-capture run is indistinguishable from a vetoed one.
    global _gdn_exempt_logged
    if _gdn_exempt_logged:
        return
    _gdn_exempt_logged = True
    logger.info("[GS] whole-forward graph: GatedDeltaNet exempted from the eligibility veto "
                "(EXL3_FWD_GRAPH_GDN_EXEMPT); GDN runs its torch path inside the capture window "
                "— capture/replay correctness pending a first logged REPLAY")


def gdn_exempt_active() -> bool:
    """True only when the knob is on AND the module itself reports the forcing: eligibility and
    forcing read the same truth variable (gated_delta_net.gdn_capture_forcing), so the veto can
    never lift for a GDN whose fused tier would still nest its own graph."""
    if not _GDN_EXEMPT:
        return False
    from exllamav3.modules.gated_delta_net import gdn_capture_forcing
    return gdn_capture_forcing()


_inkling_attn_exempt_logged = False


def _log_inkling_attn_exempt_once():
    # Positive control for the exemption: a boot that becomes eligible on a global layer must
    # say why, or a zero-capture lane is indistinguishable from a vetoed one.
    global _inkling_attn_exempt_logged
    if _inkling_attn_exempt_logged:
        return
    _inkling_attn_exempt_logged = True
    logger.info("[GS] whole-forward graph: InklingAttention exempted from the eligibility veto "
                "(EXL3_FWD_GRAPH_INKLING_ATTN_EXEMPT); its global gather pads to the bucket "
                "ceiling and drives row extents from device lengths inside the capture window "
                "— capture/replay correctness is boot-pending until a first REPLAY is logged")


def inkling_attn_exempt_active() -> bool:
    """True only when the knob is on AND the module itself reports the forcing: eligibility and
    forcing read the same truth variable (inkling2_loop.inkling_attn_capture_forcing), so the
    veto can never lift for an InklingAttention whose gather still bakes host-derived shapes."""
    if not _INKLING_ATTN_EXEMPT:
        return False
    from exllamav3.modules.arch_specific.inkling2_loop import inkling_attn_capture_forcing
    return inkling_attn_capture_forcing()


def make_key(rows, ids_width, use_offsets, has_draft, state_ids, max_pages_batch):
    """
    Signature a captured round may be replayed for, bucketed on block-table width only.

    The exact-geometry key (with raw max_seq_len) recaptured every token on a growing
    context: replay could never pay back a ~100 ms capture per ~10 ms step.
    The block table is padded to ×16 pages = 4096-token buckets at the call site
    (generator.py _stage_arena path), so max_pages_batch is stable across a whole bucket.
    Dropping raw max_seq_len is sound because no captured extent derives from a per-token
    host value anymore: recurrent positions/cache_seqlens are device tensors the kernels
    read on-device (triton_paged), and NVFP4Cache.stage_range's capture arm runs the
    device-side tier (nvfp4 _wj1_dev_maps), so the only frozen host value left is the
    bucket geometry itself, which is in the key. A context crossing into the next bucket
    is a new key: capture once per 4096 tokens (the RECAPTURE log line counts it).
    """
    return (rows, ids_width, use_offsets, has_draft, state_ids, max_pages_batch)


def unsafe_types():
    """Modules whose forward carries graph-managed internal state, so an outer whole-forward
    capture freezes work the module redoes every round. Lives here (not inline in generator.py)
    so the eligibility rule has one home and one fence.

    - BlockSparseMLP / BlockSparseMLP_CPU: under an outer capture the fused run_bszN tier declines
      its own graph and the eager fallback tiers mix a host sync (expert_count.tolist()) with
      dynamic-shape ops (nonzero) whose replay semantics are unfenced.
    - GatedDeltaNet: histpool launches its own captured graphs and alternates slots on host-side
      logic in gated_delta_net.h that capture would freeze. EXEMPTED under
      EXL3_FWD_GRAPH_GDN_EXEMPT (see gdn_exempt_active): the module then forces its torch path
      inside the capture window, which removes both objections for the captured region.
    - InklingAttention: _gather_global sizes the gathered K/V from HOST-side sequence extents
      (_gather_global -> _host_lens -> lens -> maxlen -> kk = torch.zeros((b, maxlen) + …))
      while the NVFP4 staging pool counts pages from the DEVICE cache_seqlens. The two length
      sources disagree once a round's visible extent exceeds the staged pool, and the mismatch
      surfaces as a tensor-expanded-size error at that zero-fill. Even where a round fits,
      maxlen moves with context, so every decode step is a
      new capture: whole-forward replay cannot pay for this path until the gather is padded to a
      fixed ceiling and driven from device lengths. EXEMPTED under
      EXL3_FWD_GRAPH_INKLING_ATTN_EXEMPT (see inkling_attn_exempt_active): with the knob on the
      global gather pads to the block-table bucket ceiling and reads row extents from device
      lengths inside the capture window, which removes both objections for the captured region.
    - InklingMoE: routed-expert host syncs in the inkling wrapper, carried on BlockSparseMLP's
      measured grounds (not yet separately measured on this pack).
    """
    from exllamav3.modules.arch_specific.inkling2_loop import InklingAttention, InklingMoE
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.block_sparse_mlp_cpu import BlockSparseMLP_CPU
    from exllamav3.modules.gated_delta_net import GatedDeltaNet
    # Decode-tier MoE (rows<=MAX_BSZN=8) runs run_bszN_routed — router + experts
    # in one kernel call on persistent buffers (block_sparse_mlp.py), i.e.
    # already device-routed; the host-list planner runs only on prefill/fallback tiers, which the
    # graph never wraps on this path. Eligibility unlocked; the capture contract's own failure log
    # (disabled_reason + frame) names any site that disagrees, and replay correctness is fenced by
    # acceptance + referee telemetry, never assumed.
    return (BlockSparseMLP_CPU, GatedDeltaNet, InklingAttention, InklingMoE)


def is_unsafe_module(sub):
    # Hierarchy trap: BlockSparseMLP (GPU MoE) is a SUBCLASS of BlockSparseMLP_CPU
    # (MRO: BlockSparseMLP -> BlockSparseMLP_CPU -> Module), so exempting the GPU name in
    # unsafe_types() alone would be a silent no-op: isinstance(sub, BlockSparseMLP_CPU) still
    # matches every serving MoE layer. The GPU subclass is exempted HERE, first: only true
    # CPU-offload instances (the class that owns moe_cpu hosts / pinned-pageable traffic)
    # stay graph-managed.
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    if isinstance(sub, BlockSparseMLP):
        return False
    # Graph-veto exemption, second instance: a GatedDeltaNet is vetoed because it would nest
    # its own captured graphs. With the knob on, the module reports it forces its torch path
    # inside the capture window (gdn_capture_forcing), so the outer capture is safe to record
    # it. Knob off (default) ⇒ this branch never fires and the veto stays in force.
    if gdn_exempt_active():
        from exllamav3.modules.gated_delta_net import GatedDeltaNet
        if isinstance(sub, GatedDeltaNet):
            _log_gdn_exempt_once()
            return False
    # Graph-veto exemption, third instance: an InklingAttention is vetoed because its global
    # gather sizes the zero-fill from per-step host extents. With the knob on, the module
    # reports it pads the gather to the block-table bucket ceiling and reads row extents from
    # device lengths inside the capture window (inkling_attn_capture_forcing), so the outer
    # capture is safe to record it. Knob off (default) ⇒ this branch never fires and the veto
    # stays in force.
    if inkling_attn_exempt_active():
        from exllamav3.modules.arch_specific.inkling2_loop import InklingAttention
        if isinstance(sub, InklingAttention):
            _log_inkling_attn_exempt_once()
            return False
    return isinstance(sub, unsafe_types())


def first_unsafe_module(fwd_modules):
    # Graph-managed state lives INSIDE a TransformerBlock (qwen3_5 hands GatedDeltaNet to
    # TransformerBlock as block.attn, the block registers it, fwd_modules lists the blocks), so a
    # flat isinstance test on the block never sees it. Module.__iter__ (module.py) yields a
    # module plus its registered submodules, so iterating the block reaches the layer. First match
    # short-circuits the walk.
    from exllamav3.modules.module import Module
    return next(
        (sub for m, _, _ in fwd_modules if isinstance(m, Module)
         for sub in m if is_unsafe_module(sub)), None,
    )


class ForwardGraphRunner:
    def __init__(self):
        self.enabled = _ENABLED
        self.graphs = OrderedDict()  # key -> (graph, static_out, static_exports, capture_mark);
                                     # insertion order doubles as the LRU order
        self.descriptors = {}        # bucketed key -> fixed-address device descriptor slots
        self.graph_buckets_enabled = _GRAPH_BUCKETS_ENABLED
        self.graph_buckets = _GRAPH_BUCKETS
        self.disabled_reason = None
        self.stats = {"capture": 0, "replay": 0, "eager": 0, "decline_vram": 0, "evict": 0}
        self.recaptures = {}         # geometry family (key minus bucket) -> captures; >1 = a
                                     # bucket-crossing recapture (named by the RECAPTURE log line)
        self._decline_logged = False

    def _infer_device(self, input_ids: torch.Tensor, params: dict) -> torch.device | None:
        dev_cache = params.get("dev_cache")
        if isinstance(dev_cache, dict):
            for k in dev_cache:
                if isinstance(k, tuple) and len(k) == 2 and isinstance(k[1], torch.device) and k[1].type == "cuda":
                    return k[1]
        if input_ids.is_cuda:
            return input_ids.device
        for name in ("cache_seqlens", "block_table", "positions", "position_ids"):
            t = params.get(name)
            if isinstance(t, torch.Tensor) and t.is_cuda:
                return t.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return None

    def _prepare_bucket_call(self, graph_key, rows: int, bucket_rows: int, forward_kwargs: dict, forward_fn):
        """Allocate/update fixed-address device descriptor slots and return padded call kwargs."""
        input_ids = forward_kwargs["input_ids"]
        pk = forward_kwargs["params"]
        src_cs = pk["cache_seqlens"]
        src_bt = pk["block_table"]
        src_pos = pk.get("positions")
        src_pids = pk.get("position_ids")
        dev = self._infer_device(input_ids, pk)
        if dev is None:
            return None

        desc = self.descriptors.get(graph_key)
        bt_cols = max(1, int(src_bt.shape[1]))
        if desc is None or desc["bucket_rows"] != bucket_rows or desc["bt_cols"] != bt_cols or desc["device"] != dev:
            desc = {
                "device": dev,
                "bucket_rows": bucket_rows,
                "bt_cols": bt_cols,
                "active_rows": torch.empty((1,), dtype = torch.int32, device = dev),
                "active_rows_host": torch.empty((1,), dtype = torch.int32, pin_memory = True),
                "cache_seqlens": torch.zeros((bucket_rows,), dtype = torch.int32, device = dev),
                "block_table": torch.zeros((bucket_rows, bt_cols), dtype = torch.int32, device = dev),
                "row_ids": torch.arange(bucket_rows, dtype = torch.int32, device = dev),
                "input_ids": torch.zeros(
                    (bucket_rows, input_ids.shape[1]),
                    dtype = input_ids.dtype,
                    device = input_ids.device,
                    pin_memory = (input_ids.device.type == "cpu" and torch.cuda.is_available()),
                ),
                "positions": (
                    torch.zeros((bucket_rows,) + src_pos.shape[1:], dtype = src_pos.dtype, device = dev)
                    if isinstance(src_pos, torch.Tensor) and src_pos is not src_cs else None
                ),
                "position_ids": (
                    torch.zeros((bucket_rows,) + src_pids.shape[1:], dtype = src_pids.dtype, device = dev)
                    if isinstance(src_pids, torch.Tensor) else None
                ),
            }
            self.descriptors[graph_key] = desc

        desc["active_rows_host"][0] = rows
        desc["active_rows"].copy_(desc["active_rows_host"], non_blocking = True)
        desc["input_ids"][:rows].copy_(input_ids[:rows], non_blocking = True)
        desc["cache_seqlens"][:rows].copy_(src_cs[:rows], non_blocking = True)
        desc["block_table"][:rows, :bt_cols].copy_(src_bt[:rows, :bt_cols], non_blocking = True)
        if rows < bucket_rows:
            pad_n = bucket_rows - rows
            desc["input_ids"][rows:].copy_(input_ids[:1].expand(pad_n, -1), non_blocking = True)
            desc["cache_seqlens"][rows:].copy_(desc["cache_seqlens"][:1].expand(pad_n), non_blocking = True)
            desc["block_table"][rows:, :bt_cols].copy_(desc["block_table"][:1, :bt_cols].expand(pad_n, -1), non_blocking = True)

        if desc["positions"] is not None and isinstance(src_pos, torch.Tensor):
            desc["positions"][:rows].copy_(src_pos[:rows], non_blocking = True)
            if rows < bucket_rows:
                desc["positions"][rows:].copy_(desc["positions"][:1].expand((bucket_rows - rows,) + src_pos.shape[1:]), non_blocking = True)
        if desc["position_ids"] is not None and isinstance(src_pids, torch.Tensor):
            desc["position_ids"][:rows].copy_(src_pids[:rows], non_blocking = True)
            if rows < bucket_rows:
                desc["position_ids"][rows:].copy_(desc["position_ids"][:1].expand((bucket_rows - rows,) + src_pids.shape[1:]), non_blocking = True)

        # Keep CPU-embedding pinned staging coherent when rows < bucket_rows
        if rows < bucket_rows and input_ids.device.type == "cpu":
            model = getattr(forward_fn, "__self__", None)
            mods = getattr(model, "fwd_modules", None) if model is not None else None
            if mods:
                for m, _, _ in mods:
                    ps_map = getattr(m, "_pinned_staging", None)
                    if isinstance(ps_map, dict) and ps_map:
                        src_buf = ps_map.get(((rows, input_ids.shape[1], m.hidden_size), m.out_dtype or torch.float))
                        if src_buf is None:
                            for (shp, _dt), buf in ps_map.items():
                                if len(shp) >= 2 and shp[0] == rows and shp[1] == input_ids.shape[1]:
                                    src_buf = buf
                                    dst_key = ((bucket_rows,) + shp[1:], _dt)
                                    dst_buf = ps_map.get(dst_key)
                                    if dst_buf is not None:
                                        dst_buf[:rows].copy_(src_buf[:rows])
                                        dst_buf[rows:].copy_(src_buf[:1].expand(bucket_rows - rows, *shp[1:]))
                                    break

        bucket_params = dict(pk)
        bucket_params.pop("dev_cache", None)
        bucket_params["cache_seqlens"] = desc["cache_seqlens"]
        bucket_params["block_table"] = desc["block_table"]
        if src_pos is src_cs:
            bucket_params["positions"] = desc["cache_seqlens"]
        elif desc["positions"] is not None:
            bucket_params["positions"] = desc["positions"]
        if desc["position_ids"] is not None:
            bucket_params["position_ids"] = desc["position_ids"]
        bucket_params["_active_rows_dev"] = desc["active_rows"]
        bucket_params["_bucket_row_ids"] = desc["row_ids"]
        bucket_params["_active_rows"] = rows
        bucket_params["_bucket_rows"] = bucket_rows
        return {"input_ids": desc["input_ids"], "params": bucket_params}

    def _capture_budget_ok(self) -> bool:
        # Margin gate before capture: refuse below _MARGIN_MIB of device-free
        # memory (2× the per-graph pool estimate + 32 MiB). A decline is recoverable and
        # re-checked every pass; an OOM inside capture is not. The eager path is untouched.
        if not torch.cuda.is_available():
            return True
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
        except Exception:
            return True
        if free_bytes >= _MARGIN_MIB * 1024 * 1024:
            return True
        self.stats["decline_vram"] += 1
        if not self._decline_logged:
            self._decline_logged = True
            logger.warning(f"[GS-C] whole-forward capture declined: device free "
                           f"{free_bytes // (1024 * 1024)} MiB < margin {_MARGIN_MIB} MiB; "
                           f"rounds run eager, capture re-checks every pass")
        return False

    def run(self, key, forward_kwargs, forward_fn, on_after_warmup = None):
        """key: hashable signature tuple. forward_fn(**forward_kwargs) -> tensor.
        on_after_warmup: called once after the two warmup executions and before
        capture, so callers can undo side effects of warmups (e.g. recurrent advance)."""
        if not self.enabled or self.disabled_reason is not None:
            self.stats["eager"] += 1
            return forward_fn(**forward_kwargs)
        orig_kwargs = forward_kwargs
        orig_pk = orig_kwargs.get("params") if isinstance(orig_kwargs, dict) else None
        active_rows = key[0]
        bucket_rows = active_rows
        bucketed = False
        if (
            self.graph_buckets_enabled
            and isinstance(orig_pk, dict)
            and not orig_pk.get("recurrent_states")
            and isinstance(orig_kwargs.get("input_ids"), torch.Tensor)
            and isinstance(orig_pk.get("cache_seqlens"), torch.Tensor)
            and isinstance(orig_pk.get("block_table"), torch.Tensor)
            and active_rows > 0
        ):
            sel = select_graph_bucket(active_rows, self.graph_buckets)
            if sel is not None:
                bucket_rows = sel
                key = (bucket_rows,) + key[1:]
                prep = self._prepare_bucket_call(key, active_rows, bucket_rows, orig_kwargs, forward_fn)
                if prep is not None:
                    forward_kwargs = prep
                    bucketed = True
        entry = self.graphs.get(key)
        if entry is None:
            if not self._capture_budget_ok():
                self.stats["eager"] += 1
                return forward_fn(**orig_kwargs)
            while len(self.graphs) >= _MAX_GRAPHS:  # LRU cap: one capture pool per bucket is
                evicted_key, _ = self.graphs.popitem(last=False)  # ~tens of MB; an unbounded set of shape
                self.descriptors.pop(evicted_key, None)
                self.stats["evict"] += 1           # keys would leak pools across a long batch
            # Draft-export hygiene: params["export_states"] is the per-round tap
            # list the drafter consumes after this call (generator.py:2182 + 2365-2373; fence at
            # architecture/dflash.py:135 check_tap_count). Vanilla executes exactly one forward
            # per round so the list holds only this step's taps; the warmup executions below
            # append phantom copies and the count fence FATALs every generation on the inflated
            # stack (observed 12 stacked vs 4 declared). Snapshot the mark before
            # warmups and trim phantom taps on every path out of this attempt — the same
            # discipline model_ls.py:434-436 applies to failed load-time forwards.
            pk = forward_kwargs.get("params")
            es = pk.get("export_states") if isinstance(pk, dict) else None
            es_mark = len(es) if isinstance(es, list) else None  # None => the list is
            def _es_live():  # LAZILY created inside the first warmup forward (fresh per-round
                return pk.get("export_states") if isinstance(pk, dict) else None  # params dict)
            def _trim_warmup_taps():  # works for both pre-existing and lazy-born lists
                el = _es_live()
                if isinstance(el, list):
                    if es_mark is None:
                        del el[:]  # every tap in a born-in-warmup list is phantom
                    elif len(el) > es_mark:
                        del el[es_mark:]
            try:
                # GDN-GRAPH-EXEMPT: the window in which modules must run the capture-safe
                # path (gated_delta_net._capture_forces_eager). It covers the warmups as well as
                # the capture: the warmups have to exercise the same kernels the graph bakes, or
                # a cold triton JIT inside the capture pays a host sync and the capture dies.
                enter_capture_window()
                # warmup on side stream (allocator/autotune settle), then capture
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(_WARMUPS):
                        forward_fn(**forward_kwargs)
                torch.cuda.current_stream().wait_stream(s)
                _trim_warmup_taps()  # was: `if isinstance(es, list)...` — blind to
                                     # the lazy-created list, so the trim never ran
                if on_after_warmup is not None:
                    on_after_warmup()
                # get_for_device caches per-device copies in params["dev_cache"]: warmup fills
                # it, and a capture that hits the cache records NO host->device re-upload for
                # the staged tensors, so replays would read the frozen warmup values forever.
                # Drop the cache so the capture records pinned H2D copies from the staging
                # addresses (refilled in place by the generator every round), then drop it
                # again so the post-capture eager run doesn't read pool-resident copies.
                if isinstance(pk, dict):
                    pk.pop("dev_cache", None)  # pk snapshotted pre-warmup ()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, capture_error_mode = "thread_local"):
                    static_out = forward_fn(**forward_kwargs)
                if isinstance(pk, dict):
                    pk.pop("dev_cache", None)
                # taps baked by the capture: replay rewrites THESE buffers, and
                # python-side appends do not re-run under replay, so replays must hand the
                # consumer exactly these references each round.
                static_exports = list(es[es_mark:]) if isinstance(es, list) and es_mark is not None else None
                es_now = _es_live()  # the live list, possibly born during warmup
                if static_exports is None and isinstance(es_now, list):
                    static_exports = list(es_now)  # lazy-born: the whole live list is the captured set
                self.graphs[key] = (g, static_out, static_exports, es_mark)
                self.stats["capture"] += 1
                # recapture tally: >1 per geometry family = bucket crossings
                fam = key[:-1]
                n_fam = self.recaptures.get(fam, 0) + 1
                self.recaptures[fam] = n_fam
                if n_fam > 1:
                    logger.warning(f"[GS-C-TEL] RECAPTURE rows={key[0]} draft={key[3]} "
                                   f"bucket_pages={key[-1]} n={n_fam} (context crossed a 4096-token bucket "
                                   f"or an LRU eviction)")
                # positive control: capture engaged, per key
                logger.warning(f"[GS-MOEG-TEL] captured key rows={key[0]} draft={key[3]} bucket_pages={key[-1]}"
                               f" total_captures={self.stats['capture']}")
                # first post-capture round runs eager so the captured buffers are
                # fully re-populated by the caller before the first replay
                self.stats["eager"] += 1
                out = forward_fn(**forward_kwargs)
                if bucketed and active_rows < bucket_rows and isinstance(out, torch.Tensor):
                    out = out[:active_rows]
                if static_exports is not None and isinstance(es_now, list):
                    trimmed_exports = (
                        [t[:active_rows] if isinstance(t, torch.Tensor) and t.shape[0] == bucket_rows else t
                         for t in static_exports]
                        if (bucketed and active_rows < bucket_rows) else static_exports
                    )
                    if es_mark is None:  # lazy list holds only the captured set
                        es_now[:] = trimmed_exports
                    else:
                        es_now[es_mark:] = trimmed_exports  # consumer sees the captured
                    # identical values, replay-stable references            set, identical values,
                                                           # replay-stable references
                return out
            except Exception as e:  # capture unsafe here: degrade, never break
                self.disabled_reason = f"{type(e).__name__}: {e}"
                # The frame, not only the message: a shape error alone names a symptom with no
                # site, and EXL3_FWD_GRAPH_DEBUG would buy the frame only by aborting every
                # request. Logged once per process because disabled_reason is set before the raise.
                logger.warning(f"Whole-forward CUDA graph disabled for this process: "
                               f"{self.disabled_reason}\n{traceback.format_exc()}")
                if os.environ.get("EXL3_FWD_GRAPH_DEBUG"):
                    raise
                # Assigning disabled_reason before the DEBUG raise is what keeps a failed capture
                # disabling the runner once instead of re-attempting it (two warmups plus a private
                # pool each time) on every round.
                # The warning above keeps the logged-once promise, carrying the frame as well as
                # the message.
                _trim_warmup_taps()  # partial-capture taps (warmup or capture) go back
                # with the attempt, pre-existing or lazy-born list alike
                torch.cuda.synchronize()
                self.stats["eager"] += 1
                return forward_fn(**orig_kwargs)
            finally:
                # GDN graph-exempt: the capture window closes on EVERY path out of this
                # attempt (captured, degraded, raised), so an ordinary eager round after a
                # failed capture is not mistaken for capture work and keeps its fused path.
                exit_capture_window()
        g, static_out, static_exports, cap_mark = entry
        self.graphs.move_to_end(key)  # replay hit refreshes recency: eviction is true LRU,
                                      # not FIFO by insertion (the hot decode bucket must not
                                      # be evicted first when >_MAX_GRAPHS keys are live)
        if self.stats["replay"] == 0:  # positive control: replay path live
            logger.warning(f"[GS-MOEG-TEL] first REPLAY key rows={key[0]} draft={key[3]} — replay path live")
        if static_exports is not None:  # replay does not re-run the export appends:
            pk = orig_pk  # restore this round's tap references (the replay
            if isinstance(pk, dict):           # itself rewrites their buffers in place)
                es = pk.get("export_states")
                trimmed_exports = (
                    [t[:active_rows] if isinstance(t, torch.Tensor) and t.shape[0] == bucket_rows else t
                     for t in static_exports]
                    if (bucketed and active_rows < bucket_rows) else static_exports
                )
                if isinstance(es, list):
                    if cap_mark is None or len(es) < cap_mark:  # fresh/lazy params:
                        es[:] = trimmed_exports                    # the whole live list is replaced
                    else:
                        es[cap_mark:] = trimmed_exports
        g.replay()
        self.stats["replay"] += 1
        return (static_out[:active_rows] if bucketed and active_rows < bucket_rows else static_out).clone()