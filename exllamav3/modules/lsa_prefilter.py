"""LSA-style two-level prefilter for the QSA block selection (default OFF).

Adapted from Prefrontal-AI "Latent Sparse Attention" (arXiv 2610.42147), implemented
from scratch against this repository's QSA machinery. Their mechanism, verbatim from
the repo README: "LSA clusters keys in a learned latent space, so a query scores
clusters instead of all keys, then reads only the selected long-range keys plus its
sinks and window." The serving granularity is the CLUSTER BLOCK (their docs: "a
cluster block is one window's worth of keys, the unit of the hierarchy"): buckets are
built BY SIMILARITY inside each cluster block, so a bucket's members answer alike to a
query — a positional average does not (measured here: positional buckets retain far
less of the selected set than similarity buckets at equal budget).

Centroid rule (their reference.py:138): bucket centroid = normalized sum of member
index keys. Selection (their read() docstring): "A query scores every bucket ... picks
the top_p best ... and reads their keys best bucket first until top_k keys are held."

Selective application:
  ADOPTED: similarity-clustered level-1 buckets over the EXISTING pooled plane (no new
    learned projections — the trained index_qk_proj already provides the index space);
    centroid bucket scoring; top_p bucket pick; expansion to block top-k only inside
    picked buckets; always-read tail (their open-block/window analogue).
  SKIPPED (v1): learned index projections and the D-LSA distillation training runs
    (their route to tight clusters; without it, quality parity with the dense top-k
    costs ~90% plane coverage — see the fence's trade-off report); Ward merge (greedy
    farthest-point seeds + nearest assignment approximate it at cluster-block scale,
    O(span*K) not O(span*K^2)); bucket shapes / estimated-max bonus (centroid-only
    scoring, measured); the deeper tree hierarchy and beam decoding (level-1 only);
    sinks (the attention kernels apply attention sinks already).
  KEPT AS-IS: the block-score semantics — sum of per-index-head ReLU(q . k) * scale
    (QSAIndexer.block_scores) — at BOTH levels, so bucket and block ranks share one
    total order; the paged plane layout and block_table addressing; the k_pad token
    contract of the selection kernels.

Why this can help: in the QSA sparse regime the attention itself reads only
block_topk*cr tokens per row, so the SELECTION scan (every visible block scored per
row, QSAIndexer._select_rows) is the term that grows with the context. The level-1
pass cuts per-row block scoring by ~nb/(top_p*bucket) and amortizes the bucket build
across the rows of a call. CPU correctness and the coverage/quality trade-off are
pinned by tests/cpu/lsa_prefilter_fence.py; the fused GPU kernel variant (no host
gather) is follow-up work.

CPU/GPU-agnostic pure torch; no ext import, so the CPU fence runs it unbuilt.
"""
import torch


def build_sim_buckets(pooled: torch.Tensor, bucket: int, span_blocks: int = 512):
    """Level-1 similarity buckets inside window-sized spans of the pooled plane.

    pooled: (nb, dk) block vectors (fp16/fp32; unit-normalized here). Returns
    (centroids (B, dk) fp32 — padded rows zero, bucket_id (nb,) int64 global bucket per
    block, valid (B,) bool). B = ceil(nb / span_blocks) * bucket. Greedy farthest-point
    (cosine) seeds, strongest key first, then nearest-centroid assignment — an O(span·K)
    approximation of the paper's per-cluster-block Ward merge.
    """
    nb, dk = pooled.shape
    dev = pooled.device
    x = pooled.float()
    xn = x / x.norm(dim = 1, keepdim = True).clamp_min(1e-30)
    nspans = (nb + span_blocks - 1) // span_blocks
    if nspans == 0:
        return (torch.zeros((0, dk), device = dev), torch.zeros((0,), dtype = torch.int64, device = dev),
                torch.zeros((0,), dtype = torch.bool, device = dev))
    cent = torch.zeros((nspans * bucket, dk), device = dev)
    valid = torch.zeros((nspans * bucket,), dtype = torch.bool, device = dev)
    bid = torch.zeros((nb,), dtype = torch.int64, device = dev)
    for si, s0 in enumerate(range(0, nb, span_blocks)):
        seg = xn[s0 : min(s0 + span_blocks, nb)]
        K = min(bucket, seg.shape[0])
        centers = [seg[int((seg * seg).sum(1).argmax())]]      # strongest key seeds (deterministic)
        minsim = seg @ centers[0]
        for _ in range(K - 1):
            c = seg[int(minsim.argmin())]
            centers.append(c)
            minsim = torch.minimum(minsim, seg @ c)
        C = torch.stack(centers)
        a = (seg @ C.T).argmax(dim = 1)
        base = si * bucket
        cent[base : base + K] = C
        valid[base : base + K] = True
        bid[s0 : s0 + seg.shape[0]] = base + a
    return cent, bid, valid


def bucket_scores(q_idx: torch.Tensor, centroids: torch.Tensor, scale: float) -> torch.Tensor:
    """Score every bucket per query row with the QSA block-score semantics (per-head ReLU sum).

    q_idx: (rows, H, dk) roped indexer queries; centroids: (B, dk). -> (rows, B) fp32.
    Mirrors QSAIndexer.block_scores so both levels rank alike.
    """
    s = torch.einsum("rhd,nd->rhn", q_idx.float(), centroids)
    return torch.relu(s).sum(dim = 1) * scale


def block_scores(q_idx: torch.Tensor, blocks: torch.Tensor, scale: float) -> torch.Tensor:
    """Score a set of pooled blocks per row: (rows, H, dk) x (nblk, dk) -> (rows, nblk) fp32."""
    s = torch.einsum("rhd,nd->rhn", q_idx.float(), blocks.float())
    return torch.relu(s).sum(dim = 1) * scale


def prefilter_select(
    q_idx: torch.Tensor,          # (rows, H, dk) roped indexer queries, one row per query token
    pooled: torch.Tensor,         # (nb, dk) visible pooled block vectors (complete blocks only)
    nbq: torch.Tensor,            # (rows,) int64 complete visible blocks per row (causal bound)
    k_sel: int,                   # block_topk — blocks a row keeps
    bucket: int,
    top_p: int,
    scale: float,
    buckets: tuple | None = None, # optional prebuilt (centroids, bucket_id, valid) — amortize across calls
    dense_block_scores: torch.Tensor | None = None,  # optional (rows, nb) reuse for diagnostics
    span_blocks: int = 512,           # cluster-block granularity of the bucket build (pooled blocks)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-level selection: top_p similarity buckets by centroid score, then top-k blocks
    inside picked buckets. Returns (sel_blocks (rows, k_pad) int64 block ids, -1 padded;
    cand (rows, nb) bool candidate mask — diagnostics). Causality: blocks >= a row's nbq
    are never candidates; the row's open tail is covered by select_tokens' always-read tail."""
    rows = q_idx.shape[0]
    nb = pooled.shape[0]
    dev = q_idx.device
    k_pad = -(-k_sel // 32) * 32
    sel = torch.full((rows, k_pad), -1, dtype = torch.int64, device = dev)
    if buckets is None:
        buckets = build_sim_buckets(pooled, bucket, span_blocks)
    cent, bid, valid = buckets
    B = cent.shape[0]
    if rows == 0 or nb == 0 or B == 0:
        return sel, torch.zeros((rows, nb), dtype = torch.bool, device = dev)
    bs = bucket_scores(q_idx, cent, scale)                       # (rows, B)
    bs = bs.masked_fill(~valid.unsqueeze(0), -torch.inf)
    p = min(top_p, B)
    pick = torch.topk(bs, p, dim = -1).indices                   # (rows, p) best first
    cand = (bid.unsqueeze(0).unsqueeze(0) == pick.unsqueeze(-1)).any(dim = 1)   # (rows, nb)
    blkcol = torch.arange(nb, device = dev)
    cand &= blkcol.unsqueeze(0) < nbq.unsqueeze(1)
    sc = block_scores(q_idx, pooled, scale) if dense_block_scores is None else dense_block_scores
    sc = sc.masked_fill(~cand, -torch.inf)
    k = min(k_sel, nb)
    top = torch.topk(sc, k, dim = -1)
    ok = top.values > -torch.inf
    n = ok.sum(dim = -1)
    pos = torch.arange(k, device = dev).unsqueeze(0)
    sel[:, : k] = torch.where(pos < n.unsqueeze(1), top.indices, torch.full_like(top.indices, -1))
    return sel, cand


def select_tokens(
    sel_blocks: torch.Tensor,     # (rows, k_pad) block ids from prefilter_select or the dense path
    nbq: torch.Tensor,            # (rows,) complete visible blocks
    qpos: torch.Tensor,           # (rows,) absolute query positions
    cr: int,
    k_pad_tok: int,               # output width (QSAIndexer.k_pad())
) -> torch.Tensor:
    """Expand selected blocks to token ids plus each row's tail block, -1 padded, causally
    masked. Same output contract as QSAIndexer._select_rows(expand=True) /
    select_indices_ref: (rows, k_pad_tok) int64 token positions, -1 elsewhere."""
    dev = sel_blocks.device
    crange = torch.arange(cr, device = dev)
    tok = (sel_blocks.unsqueeze(-1) * cr) + crange               # (rows, k_pad, cr)
    ok = (sel_blocks.unsqueeze(-1) >= 0).expand(-1, -1, cr)      # (rows, k_pad, cr)
    tok = tok.flatten(1)
    ok = ok.flatten(1)
    tail = (nbq.unsqueeze(-1) * cr) + crange                     # (rows, cr)
    tok = torch.cat((tok, tail), dim = 1)
    ok = torch.cat((ok, torch.ones_like(tail, dtype = torch.bool)), dim = 1)
    ok &= tok <= qpos.unsqueeze(1)
    out = torch.full((tok.shape[0], k_pad_tok), -1, dtype = torch.int64, device = dev)
    n = min(tok.shape[1], k_pad_tok)
    out[:, : n] = torch.where(ok[:, : n], tok[:, : n], out.new_full((), -1))
    return out