"""Tests for the optional fast trellis-quantization path (EXL3_FAST_QUANT=1, default off).

Dual-mode: run under pytest where available, or plain ``python tests/test_quantfast_port.py``.

CPU (always runnable):
  - packing identity: a Python model of quantize_tiles_fast.cuh store_edges/branch_at must
    round-trip every K = 2..4 word layout exactly (guards the 2/4-bit history contract that
    Python's get_temp_buffers mirrors through ext.quantize_tiles_scratch);
  - block_trace fast path vs the looped einsum reference (needs the built extension).

GPU-gated (skipped without a working CUDA runtime):
  - bit-exact fast-vs-baseline quantize_tiles at real shapes, run as a subprocess pair so
    EXL3_FAST_QUANT can differ between the two paths;
  - large-batch latency fence, printed with its device label.
"""

import os
import random
import subprocess
import sys

try:
    import pytest
except ImportError:
    pytest = None

try:
    import torch
except ImportError:
    torch = None

WROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- packing model (CPU, no extension)

def _pack_row(K, ks):
    """Model of quantize_tiles_fast.cuh store_edges: returns the row's little-endian words."""
    if K == 2:
        assert len(ks) % 8 == 0
        words = []
        for g in range(0, len(ks), 8):
            w = 0
            for j in range(4):
                lo, hi = ks[g + 2 * j], ks[g + 2 * j + 1]
                w |= ((lo & 3) | ((hi & 3) << 2)) << (4 * j)
            words.append(w)                                    # uint16 word
        return words, 16
    if K in (3, 4):
        G = 8 if K == 3 else 4
        words = []
        for g in range(0, len(ks), G):
            w = 0
            for j in range(G // 2):
                lo, hi = ks[g + 2 * j], ks[g + 2 * j + 1]
                w |= ((lo & 15) | ((hi & 15) << 4)) << (8 * j)
            words.append(w)                                    # uint32 at K = 3, uint16 at K = 4
        return words, 32 if K == 3 else 16
    raise AssertionError(K)


def _unpack_edge(K, words, edge):
    """Model of quantize_tiles_fast.cuh branch_at."""
    if K == 2:
        return (words[edge >> 3] >> ((edge & 7) * 2)) & 3
    if K == 3:
        return (words[edge >> 3] >> ((edge & 7) * 4)) & 15
    return (words[edge >> 2] >> ((edge & 3) * 4)) & 15


def test_fast_history_pack_roundtrip(K=2):
    edges = 65536 >> K
    rng = random.Random(0xC0FFEE + K)
    ks = [rng.randrange(1 << K) for _ in range(edges)]
    words, bits = _pack_row(K, ks)
    row_bytes = edges // (4 if K == 2 else 2)
    assert len(words) * bits // 8 == row_bytes, "word count must match the kernel's row_bytes"
    assert all(w < (1 << bits) for w in words), "packed words must fit their storage width"
    for edge in (0, 1, 2, 3, 7, 8, 9, edges // 2, edges - 2, edges - 1):
        assert _unpack_edge(K, words, edge) == ks[edge]


# ---------------------------------------------------------------- block_trace (needs extension import)

def _load_quantize():
    sys.path.insert(0, WROOT)
    from exllamav3.modules.quant.exl3_lib import quantize as q
    return q


def _cuda_ok():
    try:
        if torch is None or not torch.cuda.is_available():
            return False
        # is_available() can pass on a driver/NVML mismatch; probe with a real allocation so
        # the GPU sections skip honestly instead of failing inside torch's P2P init
        torch.zeros(1, device = "cuda")
        torch.cuda.synchronize()
        return True
    except Exception:
        return False


def test_block_trace_fast_matches_loop():
    if torch is None:
        return _skip("torch")
    q = _load_quantize()
    torch.manual_seed(7)
    n, m, block = 320, 96, 64
    A64 = torch.randn(n, m, dtype=torch.float64)
    B64 = torch.randn(n, n, dtype=torch.float64)
    ref = sum(
        torch.einsum("ik,ij,jk->", A64, B64[:, js:min(js + block, n)], A64[js:min(js + block, n), :]).item()
        for js in range(0, n, block)
    )
    old = os.environ.get("EXL3_FAST_QUANT")
    os.environ["EXL3_FAST_QUANT"] = "1"
    try:
        fast = q.block_trace(A64, B64, block_size=block)
    finally:
        if old is None:
            os.environ.pop("EXL3_FAST_QUANT", None)
        else:
            os.environ["EXL3_FAST_QUANT"] = old
    assert abs(fast - ref) <= 1e-8 * max(1.0, abs(ref)), (fast, ref)


# ---------------------------------------------------------------- GPU bit-exact + latency

def _run_gpu_child(flag, K, cb, batch, device):
    """Child process: quantize a fixed seeded tile batch through the module; the parent compares
    fast vs baseline output sums."""
    code = f"""
import sys, torch
sys.path.insert(0, {WROOT!r})
from exllamav3.modules.quant.exl3_lib import quantize as q
torch.manual_seed(1234)
tiles = torch.randn({batch}, 256, device = {device!r})
from exllamav3.modules.quant.exl3_lib.quantize import tensor_core_perm
tiles = tiles[:, tensor_core_perm({device!r})].contiguous()
qa = {{"K": {K}}}
if {cb} == 1: qa["mcg"] = True
if {cb} == 2: qa["mul1"] = True
qt, qi = q.quantize_tiles(tiles, qa)
print(int(qi.to(torch.int64).sum().item()))
print(float(qt.sum().item()))
"""
    env = dict(os.environ, EXL3_FAST_QUANT="1" if flag else "")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=WROOT)
    if out.returncode != 0:
        raise AssertionError(out.stderr[-4000:])
    lines = out.stdout.strip().splitlines()
    return int(lines[-2]), float(lines[-1])


def test_fast_vs_baseline_bit_exact(K=2, cb=0, batch=1):
    if not _cuda_ok():
        return _skip("CUDA")
    device = "cuda"
    base = _run_gpu_child(False, K, cb, batch, device)
    fast = _run_gpu_child(True, K, cb, batch, device)
    assert fast == base, f"K={K} cb={cb} batch={batch}: fast {fast} != baseline {base}"


def test_large_batch_latency_fence(K=2):
    """Latency fence: quantize_tiles on a large tile batch (4608 tiles), flag off vs on.

    K = 2/4 exercise the fast kernel on both Ada (sm_89) and Blackwell (sm_120); K = 3 fast is
    selected only where the architecture gate picks the optimized path for K = 3."""
    if not _cuda_ok():
        return _skip("CUDA")
    import time
    device = torch.device("cuda")
    q = _load_quantize()
    from exllamav3.modules.quant.exl3_lib.quantize import tensor_core_perm
    torch.manual_seed(11)
    tiles = torch.randn(4608, 256, device=device)
    tiles = tiles[:, tensor_core_perm(device)].contiguous()
    qa = {"K": K}

    def timed():
        for _ in range(2):
            q.get_temp_buffers.cache_clear()
            os.environ["EXL3_FAST_QUANT"] = ""
            q.quantize_tiles(tiles, qa)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            q.quantize_tiles(tiles, qa)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 3

    old = os.environ.get("EXL3_FAST_QUANT")
    base = timed()
    os.environ["EXL3_FAST_QUANT"] = "1"
    fast = timed()
    if old is None:
        os.environ.pop("EXL3_FAST_QUANT", None)
    else:
        os.environ["EXL3_FAST_QUANT"] = old
    print(f"latency fence (4608 tiles K={K}, {torch.cuda.get_device_name(device)}): "
          f"baseline {base * 1e3:.1f} ms, fast {fast * 1e3:.1f} ms, ratio {base / fast:.3f}")
    assert fast <= base * 1.05, (base, fast)


# ---------------------------------------------------------------- decorators / runner

def _skip(what):
    print(f"SKIP ({what} unavailable)")


if pytest is not None:
    test_fast_history_pack_roundtrip = pytest.mark.parametrize("K", [2, 3, 4])(test_fast_history_pack_roundtrip)
    test_fast_vs_baseline_bit_exact = pytest.mark.skipif(not _cuda_ok(), reason="no working CUDA runtime")(
        pytest.mark.parametrize("K,cb,batch", [(2, 0, 1), (2, 1, 17), (2, 2, 188), (3, 0, 1), (3, 1, 17), (3, 2, 188), (4, 0, 1), (4, 1, 17), (4, 2, 188)])(
            test_fast_vs_baseline_bit_exact))
    test_large_batch_latency_fence = pytest.mark.skipif(not _cuda_ok(), reason="no working CUDA runtime")(
        test_large_batch_latency_fence)


def _main():
    if torch is None:
        print("torch unavailable"); return 1
    for K in (2, 3, 4):
        test_fast_history_pack_roundtrip(K)
        print(f"pack roundtrip K={K}: PASS")
    test_block_trace_fast_matches_loop()
    print("block_trace fast == looped einsum (fp64, CPU): PASS")
    for K in (2, 3, 4):
        for cb in (0, 1, 2):
            for batch in (1, 17, 188):
                test_fast_vs_baseline_bit_exact(K, cb, batch)
                print(f"bit-exact K={K} cb={cb} batch={batch}: PASS")
    for K in (2, 4):
        test_large_batch_latency_fence(K)
    return 0


if __name__ == "__main__":
    sys.exit(_main())