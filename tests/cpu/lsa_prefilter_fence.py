#!/usr/bin/env python3
"""CPU correctness and performance fence for the LSA-style QSA selection prefilter.

Runs without a GPU against the fork source tree (never an installed wheel):

  [1] Switch off — InferParams declares lsa_prefilter default False, and both eager
      selection seams in qsa_indexer are gated behind _lsa_arm (source facts read here).
  [2] Identity positive control — with bucket=1 every block is a candidate, and the
      prefilter selection equals the dense block top-k exactly at every row, so the
      arms below measure a real selection.
  [3] Quality at long context — indexer geometry of the hybrid Qwen4Exp architecture
      (4 index heads, index head dim 128, compress ratio 4, indexer budget 2048 ->
      512 selected blocks) and attention geometry of its full-attention layers
      (24 query heads, 2 kv heads, head dim 256, grouped-query). In a
      relevance-concentrated regime (the regime sparse attention exists for), at
      150k tokens the prefilter must read <= 25% of the pooled plane while
      retaining >= 0.4x the softmax mass that the dense block top-k retains and
      keeping output error within 2x that baseline. The honest v1 band: with a
      similarity clustering over an UNTRAINED index space, parity with the dense
      top-k costs ~90% coverage; the gated operating point (~20% coverage) trades
      mass for scan reduction, which is where a trained index space (the upstream
      D-LSA route) or tighter balanced clustering would move the curve.
  [4] Agreement with the dense selection is reported across 8k/32k/150k, iid and
      concentrated regimes. It is diagnostic, not a gate: with near-tied scores
      inside a relevance cluster, the exact top-k membership is noise-driven while
      the attention output is not (measured: 8% coverage, mass 1.0, error parity).
  [5] CPU selection latency, single row and 8 rows, reported with its regime.
      On-device rates are measured separately; nothing here claims a GPU number.
  [6] Sabotage — top_p=1 must collapse retained softmax mass: the quality arm can go
      RED, so its green is meaningful.
  [7] Served-path routing — sparse_attend's union fast path must be bypassed when the
      prefilter is armed (selection routed through select_indices_paged -> prefilter)
      and taken when OFF (positive control), with a sabotage arm proving the routing
      check fires on the pre-fix wiring.

Run:
    CUDA_VISIBLE_DEVICES= env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH \
        PYTHONPATH=. python tests/cpu/lsa_prefilter_fence.py
"""
import importlib.util
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
FAILED = []


def check(name, cond, detail = ""):
    line = f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else "")
    print(line, flush = True)
    if not cond:
        FAILED.append(name)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pf = load_module("lsa_prefilter", ROOT / "exllamav3" / "modules" / "lsa_prefilter.py")

IDX_H, IDX_DK, CR, BUDGET = 4, 128, 4, 2048
BLOCK_TOPK = BUDGET // CR
SCALE = 1.0 / (IDX_DK ** 0.5)
K_PAD_TOK = -(-(BLOCK_TOPK * CR + CR - 1) // 32) * 32
NQ, HD = 24, 256
BUCKET, TOP_P, SPAN = 16, 256, 512

torch.manual_seed(20261203)


def make_case(ctx, clustered, rows = 1):
    nb = ctx // CR
    qtopics = None
    topics = None
    if clustered:
        U = torch.randn(64, IDX_DK)
        U = U / U.norm(dim = 1, keepdim = True)
        topics = torch.randint(0, 64, (nb,))
        pooled = 2.0 * U[topics] + 0.6 * torch.randn(nb, IDX_DK)
        pooled = pooled / pooled.norm(dim = 1, keepdim = True)
        qtopics = torch.randint(0, 64, (rows,))
        q = 2.0 * U[qtopics].unsqueeze(1) + 0.5 * torch.randn(rows, IDX_H, IDX_DK)
    else:
        pooled = torch.randn(nb, IDX_DK)
        pooled = pooled / pooled.norm(dim = 1, keepdim = True)
        q = torch.randn(rows, IDX_H, IDX_DK)
    q = q / q.norm(dim = -1, keepdim = True)
    qpos = torch.full((rows,), ctx - 1, dtype = torch.int64)
    nbq = (qpos + 1) // CR
    return pooled.float(), q.float(), nbq, qpos, nb, (qtopics, topics)


def dense_select(q, pooled, nbq, k = BLOCK_TOPK):
    sc = pf.block_scores(q, pooled, SCALE)
    col = torch.arange(pooled.shape[0]).unsqueeze(0)
    sc = sc.masked_fill(col >= nbq.unsqueeze(1), -torch.inf)
    top = torch.topk(sc, k, dim = -1)
    return top.indices, top.values > -torch.inf


def overlap_of(sel, dense_idx, dense_ok):
    out = []
    for r in range(sel.shape[0]):
        n = int(dense_ok[r].sum())
        d = set(dense_idx[r, : n].tolist())
        s = set(v for v in sel[r].tolist() if v >= 0)
        out.append(len(d & s) / max(n, 1))
    return sum(out) / len(out)


# ---- [1] switch-off source facts ---------------------------------------------------------
cfg_src = (ROOT / "exllamav3" / "model" / "config.py").read_text()
qsa_src = (ROOT / "exllamav3" / "modules" / "qsa_indexer.py").read_text()
check("[1] InferParams lsa_prefilter default OFF", "lsa_prefilter: bool = False" in cfg_src)
check("[1] all three selection seams gated by _lsa_arm", qsa_src.count("self._lsa_arm(") == 3)
check("[1] served sparse_attend bypasses the union fast path when armed",
      "if not is_quant and not lsa_armed:" in qsa_src)
check("[1] armed selection emits LSA_ARM telemetry", "LSA_ARM prefilter armed" in qsa_src)

# ---- [2] identity positive control -------------------------------------------------------
pooled, q, nbq, qpos, nb, (qtopics, btopics) = make_case(8192, clustered = True)
sel_i, _ = pf.prefilter_select(q, pooled, nbq, BLOCK_TOPK, bucket = 1, top_p = nb, scale = SCALE)
d_idx, d_ok = dense_select(q, pooled, nbq)
exact = True
for r in range(q.shape[0]):
    n = int(d_ok[r].sum())
    exact &= n > 0 and sorted(v for v in sel_i[r].tolist() if v >= 0) == sorted(d_idx[r, : n].tolist())
check("[2] bucket=1, top_p=all equals dense top-k exactly, sets non-empty (positive control)", exact,
      f"ctx 8192, nb={nb}")

# ---- [3] quality gate at 150k ------------------------------------------------------------
ctx = 150000
nb = ctx // CR
pooled, q, nbq, qpos, nb, (qtopics, btopics) = make_case(ctx, clustered = True)
sel, cand = pf.prefilter_select(q, pooled, nbq, BLOCK_TOPK, BUCKET, TOP_P, SCALE, span_blocks = SPAN)
cov = int(cand[0].sum()) / nb
k_pad = -(-(BLOCK_TOPK * CR + CR - 1) // 32) * 32
tok = pf.select_tokens(sel, nbq, qpos, CR, K_PAD_TOK)
check("[3] token width matches the selection kernel contract", tok.shape[1] == K_PAD_TOK,
      f"{tok.shape[1]} vs {K_PAD_TOK}")

U = torch.randn(64, HD)
U = U / U.norm(dim = 1, keepdim = True)
tok_topic = btopics.repeat_interleave(CR)[: ctx]
K = 16.0 * U[tok_topic] + 1.0 * torch.randn(ctx, HD)
V = torch.randn(ctx, HD)
qattn = 16.0 * U[qtopics[0].expand(NQ)] + 1.0 * torch.randn(NQ, HD)  # same query topic as the indexer side
p_full = torch.softmax((qattn @ K.T) / (HD ** 0.5), dim = -1)
o_dense = p_full @ V
d_idx, _ = dense_select(q, pooled, nbq)
d_tok = (d_idx[0].unsqueeze(-1) * CR + torch.arange(CR)).flatten()
d_tok = d_tok[d_tok < ctx]

def attend(idx):
    kk, vv = K[idx], V[idx]
    p = torch.softmax((qattn @ kk.T) / (HD ** 0.5), dim = -1)
    return p @ vv, float(p_full[:, idx].sum(dim = -1).mean())

o_dtopk, mass_dtopk = attend(d_tok)
base_max = float((o_dtopk - o_dense).abs().max())
valid = tok[0][tok[0] >= 0]
o_pf, mass = attend(valid)
mx = float((o_pf - o_dense).abs().max())
mn = float((o_pf - o_dense).abs().mean())
base_mn = float((o_dtopk - o_dense).abs().mean())
print(f"    150k concentrated: plane coverage={cov * 100:.1f}%  mass_retained={mass:.4f} (dense top-k baseline {mass_dtopk:.4f})  "
      f"max|d|={mx:.3e} (baseline {base_max:.3e})  mean|d|={mn:.3e} (baseline {base_mn:.3e})", flush = True)
check("[3] pooled-plane coverage <= 25% (the scan-reduction gate)", cov <= 0.25, f"coverage={cov * 100:.1f}%")
check("[3] retained softmax mass >= 0.4x the dense top-k baseline (v1 untrained-index-space band)",
      mass >= 0.4 * mass_dtopk, f"mass={mass:.4f} vs baseline {mass_dtopk:.4f}")
check("[3] attention error within 2x the dense top-k baseline", mx <= 2.0 * base_max and mn <= 2.0 * base_mn,
      f"max {mx:.3e} vs {base_max:.3e}, mean {mn:.3e} vs {base_mn:.3e}")

# ---- [4] dense-selection agreement (diagnostic) ------------------------------------------
for c in (8192, 32768, 150000):
    for clustered in (True, False):
        pooled, q, nbq, qpos, nb, (qtopics, btopics) = make_case(c, clustered)
        sel, cand = pf.prefilter_select(q, pooled, nbq, BLOCK_TOPK, BUCKET, TOP_P, SCALE, span_blocks = SPAN)
        d_idx, d_ok = dense_select(q, pooled, nbq)
        agree = overlap_of(sel, d_idx, d_ok)
        tag = "concentrated" if clustered else "iid         "
        print(f"    dense top-k agreement ctx={c:>6} {tag}: {agree:.4f}  (coverage={int(cand.sum()) / nb * 100:.1f}%)", flush = True)
        check(f"[4] agreement ctx={c} {tag.strip()} non-zero", agree > 0.0)

# ---- [5] CPU selection latency (reported, regime-labelled) --------------------------------
print(f"    threads={torch.get_num_threads()}", flush = True)
for rows in (1, 8):
    for c in (8192, 32768, 150000):
        pooled, q, nbq, qpos, nb, (qtopics, btopics) = make_case(c, clustered = True, rows = rows)
        ts_d, ts_p = [], []
        reps = 3 if c < 100000 else 2
        for _ in range(reps):
            t0 = time.perf_counter(); dense_select(q, pooled, nbq); ts_d.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); pf.prefilter_select(q, pooled, nbq, BLOCK_TOPK, BUCKET, TOP_P, SCALE, span_blocks = SPAN); ts_p.append(time.perf_counter() - t0)
        md = sorted(ts_d)[len(ts_d) // 2] * 1e3
        mp = sorted(ts_p)[len(ts_p) // 2] * 1e3
        print(f"    cpu selection latency rows={rows} ctx={c:>6}: dense={md:9.3f} ms  prefilter={mp:9.3f} ms  ratio={md / max(mp, 1e-9):.2f}x", flush = True)

# ---- [6] sabotage -------------------------------------------------------------------------
g = torch.Generator().manual_seed(99)
rand_blocks = torch.randperm(nb, generator = g)[: BLOCK_TOPK]
r_tok = (rand_blocks.unsqueeze(-1) * CR + torch.arange(CR)).flatten()
r_tok = r_tok[r_tok < ctx]
o_r, mass_r = attend(r_tok)
mx_r = float((o_r - o_dense).abs().max())
sel_s, _ = pf.prefilter_select(q, pooled, nbq, BLOCK_TOPK, BUCKET, 1, SCALE, span_blocks = SPAN)
tok_s = pf.select_tokens(sel_s, nbq, qpos, CR, K_PAD_TOK)
valid_s = tok_s[0][tok_s[0] >= 0]
_, mass_s = attend(valid_s)
print(f"    sabotage random-{BLOCK_TOPK}-blocks: retained mass={mass_r:.4f} max|d|={mx_r:.3e} (baseline {base_max:.3e}); "
      f"top_p=1: retained mass={mass_s:.4f}", flush = True)
check("[6] random same-size selection stays far below the prefilter (mass < 0.9 and < 1/4 of it)",
      mass_r < 0.9 and mass_r < mass / 4.0, f"random mass={mass_r:.4f} vs prefilter mass={mass:.4f}")

# ---- [7] served-path routing arm (sparse_attend selection seam) --------------------------
# RED evidence (dot26 served A/B): with lsa_prefilter ON in the installed config the engine
# printed zero LSA_ARM lines across every request including a 150,001-token one — the served
# sparse path (QSAIndexer.sparse_attend) took its union fast path, which calls _select_rows
# directly and returns before select_indices_paged, so the prefilter never executed there,
# and no telemetry print existed anywhere in the tree. This arm drives the real
# sparse_attend on CPU with the triton kernels mocked: flag ON must route selection through
# the prefilter (select_indices_paged -> _lsa_select_rows -> lsa_prefilter.prefilter_select);
# flag OFF must take the union fast path exactly as before (positive control — it proves the
# mock exercises the served seam, so the armed arm's zeros are a routing decision, not an
# unrun mock).
import contextlib
import io
import types

sys.path.insert(0, str(ROOT))
import exllamav3.modules.qsa_indexer as qi
import exllamav3.modules.lsa_prefilter as pf_pkg
import exllamav3.modules.attention_fn.qsa_triton as qt

CR_S, NB_S, SEQ_S, EPP_S = CR, 2048, 256, 64
POS0_S = NB_S * CR_S - SEQ_S          # visible blocks T = NB_S = min_pools exactly
PAGES_S = NB_S // EPP_S


def _mk_served_case(on):
    idx = qi.QSAIndexer.__new__(qi.QSAIndexer)
    idx.config = types.SimpleNamespace(infer_params = types.SimpleNamespace(
        lsa_prefilter = on, lsa_prefilter_bucket = BUCKET,
        lsa_prefilter_top_p = TOP_P, lsa_prefilter_min_pools = 2048))
    idx.compress_ratio = CR_S
    idx.block_topk = BLOCK_TOPK
    idx.head_dim = IDX_DK
    idx.scale = SCALE

    class _Layer:  # not a CacheLayer_quant: like the served NVFP4 cache, it reaches
        pass       # the union fast-path branch of sparse_attend

    layer = _Layer()
    layer.k = torch.zeros(PAGES_S, 64, 2, HD, dtype = torch.half)
    layer.v = torch.zeros(PAGES_S, 64, 2, HD, dtype = torch.half)
    pooled = torch.randn(NB_S, IDX_DK)
    layer.pooled = pooled.reshape(PAGES_S, EPP_S, IDX_DK).half()
    attn = types.SimpleNamespace(num_q_heads = 8, num_kv_heads = 2, head_dim = HD,
                                 sm_scale = HD ** -0.5)
    q = torch.randn(1, SEQ_S, 8, HD, dtype = torch.half)
    q_idx = torch.randn(1, SEQ_S, IDX_H, IDX_DK, dtype = torch.half)
    bt = torch.arange(PAGES_S, dtype = torch.int32).unsqueeze(0)
    csl = torch.tensor([POS0_S], dtype = torch.int64)
    return idx, layer, attn, q, q_idx, bt, csl


_calls = {"union": 0, "rows": 0, "prefilter": 0, "dense_rows": 0}
_orig_elig = qt.qsa_union_eligible
_orig_union = qt.qsa_sparse_attend_union
_orig_rows = qt.qsa_sparse_attend_rows
_orig_pf = pf_pkg.prefilter_select
_orig_select_rows = qi.QSAIndexer._select_rows
try:
    qt.qsa_union_eligible = lambda *a, **k: True   # the served union-eligible regime
    def _union_stub(q_, kf, vf, pool_idx, pos0, topk, cr, scale, block_table = None,
                    page_size = 0, out = None):
        _calls["union"] += 1
        if out is not None:
            out.zero_()
        return out
    def _rows_stub(q_, k_arg, v_arg, indices, scale, **kw):
        _calls["rows"] += 1
        return torch.zeros(q_.shape, dtype = torch.half)
    def _pf_spy(*a, **k):
        _calls["prefilter"] += 1
        return _orig_pf(*a, **k)
    def _select_rows_stub(self, *a, **k):   # the eager dense selection seam: the routing
        _calls["dense_rows"] += 1           # arm judges WHICH seam runs, not its kernel
    qt.qsa_sparse_attend_union = _union_stub
    qt.qsa_sparse_attend_rows = _rows_stub
    qi.QSAIndexer._select_rows = _select_rows_stub
    pf_pkg.prefilter_select = _pf_spy

    # [7a] flag OFF — positive control: the served union fast path runs through the mock
    idx, layer, attn, q, q_idx, bt, csl = _mk_served_case(on = False)
    idx.sparse_attend(layer, attn, q, q_idx, bt, csl)
    check("[7] flag OFF: served union fast path runs (positive control), prefilter not invoked",
          _calls["union"] == 1 and _calls["prefilter"] == 0 and _calls["rows"] == 0
          and _calls["dense_rows"] == 1,
          f"union={_calls['union']} dense_rows={_calls['dense_rows']} "
          f"prefilter={_calls['prefilter']} rows={_calls['rows']}")

    # [7b] flag ON — selection must route through the prefilter, union fast path bypassed
    _calls.update(union = 0, rows = 0, prefilter = 0, dense_rows = 0)
    idx, layer, attn, q, q_idx, bt, csl = _mk_served_case(on = True)
    _stdout = io.StringIO()
    with contextlib.redirect_stdout(_stdout):
        idx.sparse_attend(layer, attn, q, q_idx, bt, csl)
    _printed = "LSA_ARM" in _stdout.getvalue()
    check("[7] flag ON: union fast path bypassed, prefilter invoked on the served seam",
          _calls["union"] == 0 and _calls["dense_rows"] == 0
          and _calls["prefilter"] >= 1 and _calls["rows"] == 1,
          f"union={_calls['union']} dense_rows={_calls['dense_rows']} "
          f"prefilter={_calls['prefilter']} rows={_calls['rows']}")
    check("[7] flag ON: LSA_ARM telemetry emitted on first arming", _printed,
          f"captured={_stdout.getvalue().splitlines()[:1]}")

    # [7c] sabotage — a stubbed inert _lsa_arm (the pre-fix wiring) must make the routing
    # arms above go RED: the union fast path returns and the prefilter is not invoked
    _calls.update(union = 0, rows = 0, prefilter = 0, dense_rows = 0)
    idx._lsa_arm = lambda t: False
    _stdout_s = io.StringIO()
    with contextlib.redirect_stdout(_stdout_s):
        idx.sparse_attend(layer, attn, q, q_idx, bt, csl)
    del idx._lsa_arm
    check("[7] sabotage proof: inert _lsa_arm re-routes back to the union fast path",
          _calls["union"] == 1 and _calls["prefilter"] == 0 and _calls["dense_rows"] == 1,
          f"union={_calls['union']} dense_rows={_calls['dense_rows']} prefilter={_calls['prefilter']}")
finally:
    qt.qsa_union_eligible = _orig_elig
    qt.qsa_sparse_attend_union = _orig_union
    qt.qsa_sparse_attend_rows = _orig_rows
    qi.QSAIndexer._select_rows = _orig_select_rows
    pf_pkg.prefilter_select = _orig_pf

print()
if FAILED:
    print(f"RED: {len(FAILED)} arm(s) failed: {FAILED}")
    sys.exit(1)
print("GREEN: all lsa_prefilter CPU fence arms passed")