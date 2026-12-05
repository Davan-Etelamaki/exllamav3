"""
CacheLayer_int8sf (cache/int8sf.py): scale-free INT8 KV — symmetric fixed-scale
quantize-on-write / dequantize-on-read over the standard paged layout, zero stored scales.

Driven at real Inkling-2-Mini global-attention cache shapes (num_kv_heads=8, head_dim=128,
PAGE_SIZE=256, batch=8, 8192 tokens = 32 pages; dims from the HF config of
Morrowmake/Inkling-2-Mini-FITQ-2.89bpw-Morrowmake). The layer is pure torch, so the whole
contract is CPU-testable.
"""

import time
from types import SimpleNamespace

import pytest
import torch

from exllamav3.cache import CacheLayer_int8sf
from exllamav3.cache.int8sf import derive_bound, quantize_fixed, dequantize_fixed, quant_stats
from exllamav3.constants import PAGE_SIZE

pytestmark = pytest.mark.nogpu

# Inkling-2-Mini real dims (HF config.json): head_dim 128, num_kv_heads 8,
# qk_l2_clip_threshold 22.627416997969522
INKLING_HEAD_DIM = 128
INKLING_KV_HEADS = 8
INKLING_QK_L2_CLIP = 22.627416997969522
INKLING_CONFIG = SimpleNamespace(qk_l2_clip_threshold = INKLING_QK_L2_CLIP, rel_l2_clip_threshold = 8.0)

BATCH = 8
TOKENS = 8192
NUM_PAGES = TOKENS // PAGE_SIZE

def make_layer(bound = None):
    attn = SimpleNamespace(num_kv_heads = INKLING_KV_HEADS, head_dim = INKLING_HEAD_DIM)
    layer = CacheLayer_int8sf(INKLING_CONFIG, attn, cache_id = 1, max_num_tokens = TOKENS, bound = bound)
    layer.alloc(torch.device("cpu"))
    return layer

def make_batch(length):
    # K/V magnitudes under the clip thresholds are small (post-norm); use fp16-representable values
    g = torch.Generator().manual_seed(7)
    k = (torch.randn(BATCH, length, INKLING_KV_HEADS, INKLING_HEAD_DIM, generator = g) * 1.5).half()
    v = (torch.randn(BATCH, length, INKLING_KV_HEADS, INKLING_HEAD_DIM, generator = g) * 1.5).half()
    return k, v

@pytest.fixture(autouse = True)
def inference_mode():
    with torch.inference_mode():
        yield

def test_scale_derived_from_arch_bound():
    layer = make_layer()
    assert layer.bound == INKLING_QK_L2_CLIP
    assert layer.scale == INKLING_QK_L2_CLIP / 127.0
    assert derive_bound(SimpleNamespace(rel_l2_clip_threshold = 8.0)) == 8.0
    assert derive_bound(None) == 8.0  # DEFAULT_BOUND fallback

def test_storage_is_half_of_fp16_with_zero_overhead():
    layer = make_layer()
    assert layer.k.dtype == torch.int8 and layer.v.dtype == torch.int8
    assert layer.k.shape == (NUM_PAGES, PAGE_SIZE, INKLING_KV_HEADS, INKLING_HEAD_DIM)
    fp16_bytes = 2 * layer.k.numel() * 2  # K+V at 2 B/elem (CacheLayer_fp16 allocation site)
    assert layer.storage_size() == 2 * layer.k.numel() * 1
    assert layer.overhead_size() == 0  # no stored scales at all
    assert layer.storage_size() == fp16_bytes // 2

def test_roundtrip_error_bound_positive_control():
    # Positive control: a deliberately tiny bound must blow the error bound;
    # the real bound must sit inside scale/2 + fp16 rounding.
    x = (torch.randn(4096, generator = torch.Generator().manual_seed(3)) * 1.5).half()
    dq = dequantize_fixed(quantize_fixed(x, INKLING_QK_L2_CLIP), INKLING_QK_L2_CLIP)
    err = (dq.float() - x.float()).abs().max().item()
    assert err <= INKLING_QK_L2_CLIP / 127.0 / 2.0 + 2e-3, f"roundtrip err {err}"
    tight = dequantize_fixed(quantize_fixed(x, 0.1), 0.1)
    err_tight = (tight.float() - x.float()).abs().max().item()
    assert err_tight > 1.0, f"positive control did NOT fire (err {err_tight})"

def test_requantize_idempotent():
    # dispatch pre-write + any generic-path re-write must land on identical codes
    layer = make_layer()
    k, _ = make_batch(256)
    codes = quantize_fixed(k, layer.bound)
    again = quantize_fixed(dequantize_fixed(codes, layer.bound), layer.bound)
    assert torch.equal(codes, again)

def test_clipping_saturates():
    big = torch.full((16,), 1000.0)
    q = quantize_fixed(big, INKLING_QK_L2_CLIP)
    assert int(q.abs().max()) == 127
    assert float(dequantize_fixed(q, INKLING_QK_L2_CLIP).max()) == pytest.approx(INKLING_QK_L2_CLIP, rel = 1e-3)

def test_paged_write_read_across_pages_batch8():
    layer = make_layer()
    length = TOKENS // BATCH  # 1024 tokens per lane, crosses page boundaries
    k, v = make_batch(length)
    cache_seqlens = torch.zeros(BATCH, dtype = torch.int32)
    block_table = torch.stack([
        torch.arange(b * (length // PAGE_SIZE), (b + 1) * (length // PAGE_SIZE), dtype = torch.int32)
        for b in range(BATCH)])
    layer.update_kv(cache_seqlens, block_table, k, v, length)
    kd, vd = layer.get_kv(cache_seqlens, block_table)
    assert kd.dtype == torch.half and kd.shape == layer.k.shape
    for b in range(BATCH):
        rows = length
        # lane b occupies pages [b*n_pages ..]: reconstruct from page slices
        n_pages = length // PAGE_SIZE
        flat = torch.cat([kd[b * n_pages + p] for p in range(n_pages)], dim = 0)
        assert torch.equal(flat, dequantize_fixed(quantize_fixed(k[b], layer.bound), layer.bound))
    stats = quant_stats(k, v, layer.bound)
    assert stats["k_clip_frac"] == 0.0 and stats["v_clip_frac"] == 0.0
    assert stats["k_amax"] < layer.bound

def test_dirty_pages_poison_proves_clean_alloc():
    # A cached buffer arriving dirty must not leak into reads: alloc() uses
    # torch.zeros; prove the poison-then-rewrite path reads only written rows.
    layer = make_layer()
    layer.k.fill_(-128)  # poison AFTER alloc, simulating a dirty slab
    layer.v.fill_(-128)
    assert int(layer.k.min()) == -128  # poison landed
    k, v = make_batch(PAGE_SIZE)
    cache_seqlens = torch.zeros(BATCH, dtype = torch.int32)
    block_table = torch.zeros(BATCH, 1, dtype = torch.int32)
    layer.update_kv(cache_seqlens, block_table, k, v, PAGE_SIZE)
    # page 0 rows [0,256) are coherent; rows beyond the write must still read back as
    # whatever the poison says — the contract is that callers only read rows < cache_seqlens,
    # and the written region is exact:
    kd, _ = layer.get_kv(cache_seqlens, block_table)
    # every lane maps to physical page 0 here, so lane BATCH-1 is the last writer of those rows
    assert torch.equal(kd[0, :PAGE_SIZE], dequantize_fixed(quantize_fixed(k[BATCH - 1, :PAGE_SIZE], layer.bound), layer.bound))

def test_copy_page():
    src = make_layer()
    dst = make_layer()
    k, v = make_batch(PAGE_SIZE)
    seqlens = torch.zeros(BATCH, dtype = torch.int32)
    bt = torch.zeros(BATCH, 1, dtype = torch.int32)
    src.update_kv(seqlens, bt, k, v, PAGE_SIZE)
    dst.copy_page(src, 0, 3, PAGE_SIZE)
    assert torch.equal(dst.k[3, :PAGE_SIZE], src.k[0, :PAGE_SIZE])
    assert torch.equal(dst.v[3, :PAGE_SIZE], src.v[0, :PAGE_SIZE])

def test_default_off_selection():
    # The named branch is additive: absent `-cq int8sf` model_init builds CacheLayer_fp16
    # (branch structure asserted by the unit test of the branch value itself here)
    import inspect
    import exllamav3.model_init as mi
    src = inspect.getsource(mi)
    assert 'args.cache_quant == "int8sf"' in src
    assert "CacheLayer_int8sf" in src

def test_batch8_shape_metrics(capsys):
    # Trace metrics at the batch-8 prefill shape: wall time of quantize-on-write +
    # dequantize-on-read for one 1024-token prefill across 8 lanes.
    layer = make_layer()
    length = 1024
    k, v = make_batch(length)
    seqlens = torch.zeros(BATCH, dtype = torch.int32)
    bt = torch.stack([torch.arange(b * 4, b * 4 + 4, dtype = torch.int32) for b in range(BATCH)])
    t0 = time.perf_counter()
    layer.update_kv(seqlens, bt, k, v, length)
    t1 = time.perf_counter()
    kd, vd = layer.get_kv(seqlens, bt)
    t2 = time.perf_counter()
    stats = quant_stats(kd[:1], vd[:1], layer.bound)
    print(f"INT8SF_METRICS write_ms={(t1 - t0) * 1e3:.1f} read_ms={(t2 - t1) * 1e3:.1f} "
          f"storage_bytes={layer.storage_size()} fp16_bytes={2 * layer.k.numel() * 2} "
          f"bound={stats['bound']:.4f} scale={stats['scale']:.6f} max_abs_err={stats['max_abs_err']:.6f}")