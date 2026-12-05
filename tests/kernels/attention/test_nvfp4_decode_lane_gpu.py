# GPU checks for the NVFP4 decode lane: lane-vs-dequantized-fp16 attention equivalence
# (which exercises the kernel-side arithmetic lattice decoder end-to-end), quant-append
# bit-exactness vs the python reference, and a long-context latency fence with trace
# metrics (positive control: the nvfp4 split kernel must actually be observed). The whole
# module skips on hosts without CUDA; until it passes on a CUDA device the lane ships
# behind _NVFP4_ONLINE_PORT = False.
import math
import types

import pytest
import torch
from pytest import mark

if not torch.cuda.is_available():
    pytest.skip(
        "no CUDA on this host; the CPU lattice-formula and routing checks run in "
        "tests/modules/test_nvfp4_decode_lane_cpu.py",
        allow_module_level = True,
    )

from exllamav3.cache.nvfp4 import (  # noqa: E402
    PAGE_SIZE, CacheLayer_nvfp4, nvfp4_dequantize, nvfp4_quantize,
)
from exllamav3.modules.attention_fn.common import AttnArgs  # noqa: E402
from exllamav3.modules.attention_fn import triton_paged as tp  # noqa: E402


def _fill_cache(k4, v4, ks, vs, rows, kv_heads, dim, seed):
    """Fill the first `rows` physical cache rows with NVFP4 data via the reference
    quantizer (single source of truth for packed bytes + scales). The planes are the
    production rank-4 page layout (pages, PAGE_SIZE, kv_heads, width); flat row
    addressing matches the kernel's phys * PAGE_SIZE + off indexing."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_k = torch.randn(rows, kv_heads, dim, generator=g) * 2.0
    x_v = torch.randn(rows, kv_heads, dim, generator=g) * 2.0
    pk, sk = nvfp4_quantize(x_k.cuda())
    pv, sv = nvfp4_quantize(x_v.cuda())
    k4.view(-1, kv_heads, dim // 2)[:rows].copy_(pk); v4.view(-1, kv_heads, dim // 2)[:rows].copy_(pv)
    ks.view(-1, kv_heads, dim // 16)[:rows].copy_(sk); vs.view(-1, kv_heads, dim // 16)[:rows].copy_(sv)


def _args(q, k4, v4, ks, vs, bt, cs, q_len, kv_heads, dim, causal=True, **over):
    bsz, _, q_heads, _ = q.shape
    f = dict(
        bsz=bsz, q_len=q_len, num_q_heads=q_heads, dim=dim, kv_len=int(cs.max()),
        num_kv_heads=kv_heads, q=q, k=None, v=None, k_cache=k4, v_cache=v4,
        causal=causal, sm_scale=1.0 / math.sqrt(dim), cu_seqlens=None, max_seqlen=None,
        window_size=None, softcap=0.0, block_table=bt, cache_seqlens=cs,
        k_scales=ks, v_scales=vs,
    )
    f.update(over)
    return AttnArgs(**f)


def _dequant_pages(p4, s4, kv_heads, dim):
    """Dequantize every physical page of a rank-4 packed plane into the rank-4 page
    layout the upstream fp16 decode kernel consumes."""
    pages = p4.shape[0]
    rows = pages * PAGE_SIZE
    return nvfp4_dequantize(
        p4.view(1, rows, kv_heads, dim // 2), s4.view(1, rows, kv_heads, dim // 16)
    ).view(pages, PAGE_SIZE, kv_heads, dim)


@mark.parametrize("q_len", [1, 5])
def test_lane_matches_dequantized_fp16_reference(q_len):
    # the lane's output must match running the SAME upstream decode kernel over the
    # dequantized fp16 cache: identical tile values → identical attention up to fp32
    # accumulation noise. The context crosses page boundaries (PAGE_SIZE=64).
    dev = torch.device("cuda")
    bsz, q_heads, kv_heads, dim = 2, 8, 2, 128
    ctx = 600
    g = torch.Generator(device="cpu").manual_seed(11)
    q = (torch.randn(bsz, q_len, q_heads, dim, generator=g) * 0.5).half().to(dev)
    pages = (ctx + q_len + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = bsz * pages   # the block table below gives each sequence its own pages
    k4 = torch.zeros(total_pages, PAGE_SIZE, kv_heads, dim // 2, dtype=torch.uint8, device=dev)
    v4 = torch.zeros(total_pages, PAGE_SIZE, kv_heads, dim // 2, dtype=torch.uint8, device=dev)
    ks = torch.zeros(total_pages, PAGE_SIZE, kv_heads, dim // 16, dtype=torch.float8_e4m3fn, device=dev)
    vs = torch.zeros(total_pages, PAGE_SIZE, kv_heads, dim // 16, dtype=torch.float8_e4m3fn, device=dev)
    _fill_cache(k4, v4, ks, vs, ctx, kv_heads, dim, seed=3)
    bt = torch.arange(bsz * pages, dtype=torch.int32, device=dev).view(bsz, pages)
    cs = torch.full((bsz,), ctx, dtype=torch.int32, device=dev)

    args = _args(q, k4, v4, ks, vs, bt, cs, q_len, kv_heads, dim)
    assert tp.nvfp4_online_supported(args), "lane must accept this eligible call"
    out_lane = tp.fn_nvfp4_paged_decode(args)
    assert out_lane is not None, "lane declined an eligible CUDA call"

    out_ref = tp.paged_attn_triton_decode(
        q = q, k = None, v = None, k_cache = _dequant_pages(k4, ks, kv_heads, dim),
        v_cache = _dequant_pages(v4, vs, kv_heads, dim),
        block_table = bt, cache_seqlens = cs, causal = True,
        softmax_scale = 1.0 / math.sqrt(dim),
    )
    d = (out_lane.float() - out_ref.float()).abs().max().item()
    print(f"lane-vs-fp16-decode maxdiff {d:.2e} at bsz{bsz} q{q_len} ctx{ctx} dim{dim}")
    assert d < 1e-3, f"lane diverges from the dequantized-cache reference: {d}"


def test_lane_append_bitexact_vs_python_reference():
    # the lane's quantize-append (Triton, on-device seqlens) must write the same packed
    # bytes + e4m3 scales as CacheLayer_nvfp4._update_kv_python
    dev = torch.device("cuda")
    bsz, q_len, kv_heads, dim = 2, 3, 2, 128
    attn = types.SimpleNamespace(num_kv_heads=kv_heads, head_dim=dim)
    layer = CacheLayer_nvfp4(None, attn, 0, PAGE_SIZE * 8 * bsz)   # each sequence gets its own 8 pages
    layer.alloc(dev)
    g = torch.Generator(device="cpu").manual_seed(5)
    cs = torch.tensor([70, 1], dtype=torch.int32, device=dev)
    pages = layer.k.shape[0] // bsz
    bt = torch.arange(bsz * pages, dtype=torch.int32, device=dev).view(bsz, pages)
    k = torch.randn(bsz, q_len, kv_heads, dim, generator=g).half().to(dev)
    v = torch.randn(bsz, q_len, kv_heads, dim, generator=g).half().to(dev)

    layer._update_kv_python(cs.clone(), bt, k, v, q_len)
    rk, rv, rks, rvs = layer.k.clone(), layer.v.clone(), layer.ks.clone(), layer.vs.clone()
    layer.k.zero_(); layer.v.zero_(); layer.ks.zero_(); layer.vs.zero_()   # poison before the lane writes

    q = (torch.randn(bsz, q_len, 4, dim, generator=g) * 0.3).half().to(dev)
    args = _args(q, layer.k, layer.v, layer.ks, layer.vs, bt, cs, q_len, kv_heads, dim, k=k, v=v)
    out = tp.fn_nvfp4_paged_decode(args)
    assert out is not None and out.shape == q.shape
    assert torch.equal(layer.k, rk), "lane quant-append packed K bytes != python reference"
    assert torch.equal(layer.ks, rks), "lane quant-append K scales != python reference"
    assert torch.equal(layer.v, rv) and torch.equal(layer.vs, rvs)
    # positive control: the reference rows are not all-zero, so equality cannot pass vacuously
    assert not torch.equal(torch.zeros_like(rk), rk)


def test_long_context_latency_fence_and_trace_metrics():
    # Standalone measurement (device named in the printed line). Shape: an 8 q heads /
    # 2 kv heads / head_dim 256 attention config, ctx 16384, bsz 1, q_len 1
    # decode. Fence: lane attention time <= 2.5x the fp16-cache decode reference — it
    # catches regressions, parity is not claimed (the q-length crossover behind
    # _NVFP4_ONLINE_MAX_Q is fenced by the prefill benchmarks). Trace metrics: the nvfp4
    # split kernel must be OBSERVED.
    dev = torch.device("cuda")
    bsz, q_len, q_heads, kv_heads, dim, ctx = 1, 1, 8, 2, 256, 16384
    pages = (ctx + PAGE_SIZE - 1) // PAGE_SIZE
    k4 = torch.zeros(pages, PAGE_SIZE, kv_heads, dim // 2, dtype=torch.uint8, device=dev)
    v4 = torch.zeros(pages, PAGE_SIZE, kv_heads, dim // 2, dtype=torch.uint8, device=dev)
    ks = torch.zeros(pages, PAGE_SIZE, kv_heads, dim // 16, dtype=torch.float8_e4m3fn, device=dev)
    vs = torch.zeros(pages, PAGE_SIZE, kv_heads, dim // 16, dtype=torch.float8_e4m3fn, device=dev)
    _fill_cache(k4, v4, ks, vs, ctx, kv_heads, dim, seed=17)
    bt = torch.arange(pages, dtype=torch.int32, device=dev).view(bsz, pages)
    cs = torch.full((bsz,), ctx, dtype=torch.int32, device=dev)
    g = torch.Generator(device="cpu").manual_seed(1)
    q = (torch.randn(bsz, q_len, q_heads, dim, generator=g) * 0.5).half().to(dev)
    args = _args(q, k4, v4, ks, vs, bt, cs, q_len, kv_heads, dim)

    def bench(fn, iters=30):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1000.0)
        times.sort()
        return times[len(times) // 2]

    lane_med = bench(lambda: tp.fn_nvfp4_paged_decode(args))
    assert tp.nvfp4_lane_stats()["served"] > 0, "lane counter did not move — the probe did not land"

    fp16_med = bench(lambda: tp.paged_attn_triton_decode(
        q = q, k = None, v = None, k_cache = _dequant_pages(k4, ks, kv_heads, dim),
        v_cache = _dequant_pages(v4, vs, kv_heads, dim),
        block_table = bt, cache_seqlens = cs, causal = True,
        softmax_scale = 1.0 / math.sqrt(dim)))

    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        tp.fn_nvfp4_paged_decode(args)
        torch.cuda.synchronize()
    nvfp4_seen = [e.key for e in prof.key_averages() if "nvfp4" in e.key.lower() and e.device_time_total > 0]
    assert nvfp4_seen, f"nvfp4 split kernel not observed in trace: {[e.key for e in prof.key_averages()]}"
    nvfp4_us = sum(e.device_time_total for e in prof.key_averages() if "nvfp4" in e.key.lower() and e.device_time_total > 0)
    print(f"[{torch.cuda.get_device_name(0)} standalone] ctx16k q1 bsz1 8/2x256: lane median {lane_med:.1f}us "
          f"vs fp16-cache {fp16_med:.1f}us ratio {lane_med / fp16_med:.2f}; nvfp4 kernels traced {nvfp4_seen}, "
          f"nvfp4 device time {nvfp4_us:.0f}us")
    assert lane_med <= 2.5 * fp16_med, f"lane {lane_med:.1f}us exceeds 2.5x fp16 reference {fp16_med:.1f}us"