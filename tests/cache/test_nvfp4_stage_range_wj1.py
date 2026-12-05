# GS-HEAD-J1 test — WJ1 (wheel-J candidate) decode-path host-sync removal.
#
# Proves CPU-side equivalence of the WJ1 reformulation of CacheLayer_nvfp4.stage_range against
# the f491b6f1 reference implementation:
#   * the arm-A device-side page arithmetic (_wj1_dev_maps) equals the wheel-I Python
#     comprehension + per-seq arange loop on a boundary/random page-grid sweep;
#   * the eager device tier wires pool + arithmetic + kernel args correctly (grid =
#     (bsz, block_table width + 1, 8), pool slices handed to the kernel) with _fast_dispatch
#     mocked — the in-kernel masking of spare rows itself is lane-boot-validated, see
#     evidence/2026-12-02-decode150/WJ1/REPORT.md STEP 3;
#   * the graph-capture arm and CPU fallback are the wheel-I code verbatim (pool untouched);
#   * the cached pool zero-initialises on (re)allocation and its poison is swept by regrowth
#     (policy positive control), and reuses the same buffer across calls (the win);
#   * util.tensor.host_values async tier: pinned slot + event semantics without a CUDA device.
#
# Positive controls: poisoned pool must show the poison before the sweep asserts and the
# grid dictionary must be non-empty (laws 5, 21).
#
# Run standalone (no pytest, no CUDA):
#   CUDA_VISIBLE_DEVICES="" python3 tests/cache/test_nvfp4_stage_range_wj1.py
# or under pytest:  CUDA_VISIBLE_DEVICES="" python -m pytest tests/cache/test_nvfp4_stage_range_wj1.py -x -q

import inspect
import os
import random
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

try:
    import pytest
    pytestmark = pytest.mark.nogpu
except ImportError:      # direct execution under a venv without pytest (house pattern,
    pytest = None        # tests/graph/test_capture_region_host_syncs.py)
    pytestmark = ()

from exllamav3.cache import nvfp4
from exllamav3.cache.nvfp4 import CacheLayer_nvfp4, _wj1_dev_maps, _stage_pool, _stage_pools
from exllamav3.constants import PAGE_SIZE
from exllamav3.util import tensor as utensor


# ----------------------------------------------------------------------------- wheel-I reference

def _old_maps(lens, extra, width):
    # f491b6f1 stage_range arithmetic: per-seq page counts (floor + clamp >= 1) and the
    # remapped block_table rows built from a cumulative slot walk, zero-padded.
    nblocks = [max(1, (int(l) + extra + PAGE_SIZE - 1) // PAGE_SIZE) for l in lens]
    table = []
    slot = 0
    for nb in nblocks:
        row = list(range(slot, slot + nb)) + [0] * (width - nb)
        table.append(row)
        slot += nb
    return nblocks, table, sum(nblocks), max(nblocks)


def _old_stage_range(layer, cache_seqlens, block_table, extra):
    # The wheel-I body verbatim (host lens -> python maps -> fresh empties -> python dequant
    # loop; CPU caches never reach the triton branch).
    from exllamav3.cache.nvfp4 import nvfp4_dequantize
    bsz = block_table.shape[0]
    host_lens = cache_seqlens
    nblocks, _, _, _ = _old_maps(host_lens.tolist(), extra, block_table.shape[1])
    h, half_d = layer.shape4[2], layer.shape4[3]
    total = sum(nblocks)
    ks = torch.empty((total, PAGE_SIZE, h, half_d * 2), dtype = torch.float16)
    vs = torch.empty_like(ks)
    bt_stage = torch.zeros((bsz, max(nblocks)), dtype = torch.int32)
    slot = 0
    for b in range(bsz):
        nb = nblocks[b]
        bt_stage[b, :nb] = torch.arange(slot, slot + nb, dtype = torch.int32)
        phys = block_table[b, :nb].long()
        ks[slot:slot + nb] = nvfp4_dequantize(layer.k[phys].int(), layer.ks[phys].half())
        vs[slot:slot + nb] = nvfp4_dequantize(layer.v[phys].int(), layer.vs[phys].half())
        slot += nb
    return ks, vs, bt_stage


# ------------------------------------------------------------------------------- grid fixtures

def _grids():
    # Page-boundary sweep + explicit degenerate cases + seeded randoms. Values are effective
    # sequence lengths; negatives included (pre-existing clamp-to-1 semantics of wheel-I).
    vals = sorted({0, 1, 2, PAGE_SIZE - 1, PAGE_SIZE, PAGE_SIZE + 1, 2 * PAGE_SIZE - 1,
                   2 * PAGE_SIZE, 2 * PAGE_SIZE + 1, 3 * PAGE_SIZE + 7, 513, 4095, 4096,
                   8191, -1})
    extras = [0, 1, 5, PAGE_SIZE - 1, PAGE_SIZE]
    rng = random.Random(20261202)
    grids = []
    for lv in vals:
        for extra in extras:
            grids.append(([lv], extra, 8))
    for lv in vals:
        for rv in vals:
            grids.append(([lv, rv], 3, 16))
    for _ in range(200):
        bsz = rng.choice([1, 2, 3, 5])
        grids.append(([rng.randint(-1, 6000) for _ in range(bsz)],
                      rng.randint(0, PAGE_SIZE), max(bsz, rng.choice([4, 8, 24]))))
    # explicit eviction/shrink-regrow sequences
    grids.append(([4096, 1, 2048], 0, 32))
    grids.append(([2048, 1, 4096], 0, 32))
    return grids


def test_grid_nonempty():
    assert len(_grids()) > 240, "grid dictionary collapsed — fence would pass vacuously"  # policy


# -------------------------------------------------------------------------- device-tier arithmetic

def test_dev_maps_equivalence():
    # _wj1_dev_maps must produce exactly the wheel-I page counts and slot remap, same clamp
    # semantics (negative and zero lengths -> 1 block), for int32 and int64 inputs alike.
    n_checked = 0
    for lens, extra, width in _grids():
        for dt in (torch.int32, torch.int64):
            cs = torch.tensor(lens, dtype = dt)
            nb, bt = _wj1_dev_maps(cs, extra, width)
            old_nb, old_table, _, _ = _old_maps(lens, extra, width)
            assert nb.dtype == torch.int32 and bt.dtype == torch.int32
            assert nb.tolist() == old_nb, (lens, extra)
            assert bt.tolist() == [row[:width] for row in old_table], (lens, extra)
            n_checked += 1
    assert n_checked > 480


# ------------------------------------------------------------------------ eager device tier (emulated)

class DevLikeCS(torch.Tensor):
    # A CPU-backed tensor that reports a CUDA device/storage, so stage_range's device tier
    # runs its routing and arithmetic here; the triton launch itself is mocked below.
    @property
    def is_cuda(self):
        return True

class DevLikeTensor(torch.Tensor):
    # Same for host_values: reports CUDA while its storage is host memory (copy_ completes
    # in place, so the pinned-slot semantics are observable without a CUDA context).
    @property
    def device(self):
        return torch.device("cuda", 0)


def _cpu_layer(pages, H = 2, D = 64):
    # Lightweight CacheLayer_nvfp4 without a config/attention (house style of
    # tests/cache/test_nvfp4_quant_append.py): uint8 packed codes + fp8 scales on CPU.
    lay = CacheLayer_nvfp4.__new__(CacheLayer_nvfp4)
    lay.shape4 = (pages, PAGE_SIZE, H, D // 2)
    lay.shape_s = (pages, PAGE_SIZE, H, D // 16)
    lay.device = torch.device("cpu")
    gen = torch.Generator().manual_seed(20261203)
    lay.k = torch.randint(0, 256, (pages, PAGE_SIZE, H, D // 2), dtype = torch.uint8, generator = gen)
    lay.v = torch.randint(0, 256, (pages, PAGE_SIZE, H, D // 2), dtype = torch.uint8, generator = gen)
    lay.ks = torch.rand((pages, PAGE_SIZE, H, D // 16), generator = gen).mul(0.2).to(torch.float8_e4m3fn)
    lay.vs = torch.rand((pages, PAGE_SIZE, H, D // 16), generator = gen).mul(0.2).to(torch.float8_e4m3fn)
    return lay


def test_device_tier_wiring(monkeypatch):
    # Route stage_range down the eager device tier on CPU storage with the triton launch
    # mocked: proves grid, pool plumbing and block_table arithmetic exactly as dispatched.
    launches = []
    import exllamav3.modules.attention_fn.triton_paged as tp
    def fake_fast_dispatch(kernel, grid, args, kwargs):
        launches.append((kernel.__name__, grid, args, kwargs))
    monkeypatch.setattr(tp, "_fast_dispatch", fake_fast_dispatch)
    monkeypatch.setattr(utensor, "_capturing", lambda: False)
    _stage_pools.clear()
    lay = _cpu_layer(96)
    cs = torch.tensor([300, 1800, 0, 1], dtype = torch.int32).as_subclass(DevLikeCS)
    bt = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7],
                       [8, 9, 10, 11, 12, 13, 14, 15],
                       [16, 17, 18, 19, 20, 21, 22, 23],
                       [24, 25, 26, 27, 28, 29, 30, 31]], dtype = torch.int64)
    extra = 3
    ks, vs, bt_stage = lay.stage_range(cs, bt, extra)
    assert len(launches) == 1
    name, grid, args, kwargs = launches[0]
    assert name == "_nvfp4_bulk_dequant_kernel"
    assert grid == (4, 9, 8)                          # (bsz, block_table width + 1, SPLITS)
    assert args[0] is lay.k and args[6] is bt and args[7] is cs and args[8] == extra
    cap, pool_k, pool_v = _stage_pools[(str(lay.k.device), lay.shape4[2], lay.shape4[3])]
    assert cap == 36 and ks.data_ptr() == pool_k.data_ptr() and ks.shape[0] == 36
    assert vs.data_ptr() == pool_v.data_ptr()
    _, old_table, _, _ = _old_maps(cs.tolist(), extra, bt.shape[1] + 1)
    assert bt_stage.tolist() == old_table
    assert torch.equal(ks, torch.zeros_like(ks))      # fresh pool zero-initialised
    # second call reuses the pool bytes (the perf win), third grows and re-zeroes it
    ptr_a = pool_k.data_ptr()
    lay.stage_range(cs, bt, extra)
    _, pool_k2, _ = _stage_pools[(str(lay.k.device), lay.shape4[2], lay.shape4[3])]
    assert pool_k2.data_ptr() == ptr_a and len(launches) == 2
    big = torch.tensor([8000, 4000], dtype = torch.int32).as_subclass(DevLikeCS)
    bt_big = torch.arange(64, dtype = torch.int64).reshape(2, 32)
    lay.stage_range(big, bt_big, 0)
    cap2, pool_k3, _ = _stage_pools[(str(lay.k.device), lay.shape4[2], lay.shape4[3])]
    assert cap2 == 72 and pool_k3.data_ptr() != ptr_a   # 66 > 36 -> geometric doubling to 72
    assert torch.equal(pool_k3[:72], torch.zeros_like(pool_k3))  # reallocated clean


def test_stage_range_cpu_fallback_matches_wheel_I():
    # Non-CUDA inputs take the wheel-I code verbatim; compare full triples (values and the
    # remapped table) against the extracted reference on randomized grids.
    rng = random.Random(20261204)
    checked = 0
    for trial in range(40):
        bsz = rng.choice([1, 2, 3])
        lay = _cpu_layer(48, H = 2, D = 64)
        lens = [rng.randint(1, 7 * PAGE_SIZE) for _ in range(bsz)]
        cs = torch.tensor(lens, dtype = torch.int32)
        bt = torch.arange(8, dtype = torch.int64).unsqueeze(0).repeat(bsz, 1)
        extra = rng.randint(0, 5)
        ks1, vs1, bt1 = _old_stage_range(lay, cs, bt, extra)
        ks2, vs2, bt2 = lay.stage_range(cs, bt, extra)
        assert ks1.shape == ks2.shape and torch.equal(ks1, ks2), trial
        assert torch.equal(vs1, vs2) and torch.equal(bt1, bt2), trial
        checked += 1
    assert checked == 40


def test_capture_arm_off_the_pool(monkeypatch):
    # With capture flagged, the wheel-I capture code runs: pinned-slot host_values, fresh
    # allocations, and the cached pool is never touched (shape/allocation stay capture-time).
    _stage_pools.clear()
    monkeypatch.setattr(utensor, "_capturing", lambda: True)
    monkeypatch.setattr(utensor, "_pinned_empty",
                        lambda numel, dtype: torch.empty((numel,), dtype = dtype))
    lay = _cpu_layer(48)
    cs = torch.tensor([300, 1800], dtype = torch.int32).as_subclass(DevLikeCS)
    bt = torch.arange(16, dtype = torch.int64).reshape(2, 8)
    ks, vs, bt_stage = lay.stage_range(cs, bt, 1)
    assert _stage_pools == {}
    old_nb, old_table, total, _ = _old_maps(cs.tolist(), 1, 8)
    assert ks.shape == (total, PAGE_SIZE, 2, 64)
    assert bt_stage[:, :max(old_nb)].numel() == 2 * max(old_nb)
    for b, row in enumerate(old_table):
        assert bt_stage[b, :old_nb[b]].tolist() == row[:old_nb[b]]


# ----------------------------------------------------------------------------------- pool policy

def test_pool_poison_and_reuse():
    key = (str(torch.device("cpu")), 2, 32)
    _stage_pools.pop(key, None)
    ks_a, vs_a = _stage_pool(4, 2, 32, torch.device("cpu"))
    assert torch.equal(ks_a, torch.zeros_like(ks_a)), "fresh pool arrived dirty"
    ks_a[:] = float("nan")                            # poison the cached buffer
    assert bool(torch.isnan(ks_a).any()), "poison did not land"
    ks_b, _ = _stage_pool(4, 2, 32, torch.device("cpu"))
    assert ks_b.data_ptr() == ks_a.data_ptr()         # same bytes handed back (stale is by design:
    assert bool(torch.isnan(ks_b).any())              # every referenced slot is written before read)
    ks_c, _ = _stage_pool(10, 2, 32, torch.device("cpu"))
    assert ks_c.data_ptr() != ks_a.data_ptr()         # regrew -> freshly zero-initialised
    assert torch.equal(ks_c, torch.zeros_like(ks_c))


# -------------------------------------------------------------------------- host_values async tier

def test_host_values_async_tier(monkeypatch):
    # Seams identical to tests/graph/test_capture_region_host_uploads.py: stand the pinned
    # allocator in with host memory and the CUDA event with a counted fake, so the tier's
    # semantics (slot reuse, event completion, values-ready-on-return) run without a device.
    monkeypatch.setattr(utensor, "_pinned_empty",
                        lambda numel, dtype: torch.empty((numel,), dtype = dtype))
    syncs = []
    class FakeEvent:
        def record(self):
            self.recorded = True
        def synchronize(self):
            assert getattr(self, "recorded", False)
            syncs.append(1)
    monkeypatch.setattr(utensor, "_pinned_event", lambda: FakeEvent())
    monkeypatch.setattr(utensor, "_capturing", lambda: False)
    utensor._pin_stages.clear()
    utensor._pin_events.clear()
    try:
        # host contract preserved: a host tensor is returned untouched (no slot, no event)
        plain = torch.tensor([1, 2, 3], dtype = torch.int32)
        assert utensor.host_values(plain, ("wj1-test", "host")) is plain
        assert syncs == []
        # eager device tier: pinned slot + event completion
        t = torch.tensor([3, 1, 4, 1, 5], dtype = torch.int32).as_subclass(DevLikeTensor)
        v = utensor.host_values(t, ("wj1-test", "lens"))
        assert torch.equal(v, t.as_subclass(torch.Tensor)) and syncs == [1]
        t2 = torch.tensor([9, 9, 9, 9, 9], dtype = torch.int32).as_subclass(DevLikeTensor)
        v2 = utensor.host_values(t2, ("wj1-test", "lens"))
        assert v2.data_ptr() == v.data_ptr()               # same slot, reused
        assert torch.equal(v2, t2.as_subclass(torch.Tensor))  # stale values fully overwritten
        assert syncs == [1, 1]                             # every eager call completes via exactly one event
        # capture arm: records through pinned staging, takes no event and completes nothing
        # (on real hardware the copy is deferred and the slot keeps its previous contents —
        # unverifiable without a CUDA context; the no-event / no-sync halves are what this
        # this CPU suite CAN prove, which is the branch's whole host-visible contract)
        ev_before = len(utensor._pin_events)                 # eager calls left their cached events
        monkeypatch.setattr(utensor, "_capturing", lambda: True)
        v3 = utensor.host_values(torch.tensor([7, 7], dtype = torch.int32).as_subclass(DevLikeTensor),
                                 ("wj1-test", "experts"))
        assert syncs == [1, 1]                                 # no synchronize on the capture arm
        assert len(utensor._pin_events) == ev_before         # no event even allocated
        assert torch.equal(v3, torch.tensor([7, 7], dtype = torch.int32))
    finally:
        utensor._pin_stages.clear()
        utensor._pin_events.clear()


# ---------------------------------------------------------------------------- standalone runner

def _main():
    # Standalone runner (house pattern of tests/graph/test_capture_region_host_syncs.py), with
    # a RESTORING monkeypatch shim: tests patch utensor seams and triton dispatch, and the
    # alphabetic run order must not leak a patched flag between tests.
    if REPO not in sys.path:
        sys.path.insert(0, REPO)

    class _MP:
        def __init__(self):
            self.saved = []
        def setattr(self, obj, attr, val):
            self.saved.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, val)
        def undo(self):
            for obj, attr, val in reversed(self.saved):
                setattr(obj, attr, val)
            self.saved.clear()

    failed = 0
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    assert tests, "no tests collected"           # policy
    for name, fn in tests:
        mp = _MP()
        try:
            if inspect.signature(fn).parameters:
                fn(mp)
            else:
                fn()
            print("ok   %s" % name)
        except Exception as exc:  # noqa: BLE001 - standalone runner reports every failure mode
            failed += 1
            print("FAIL %s: %s" % (name, exc))
        finally:
            mp.undo()
            utensor._pin_stages.clear()
            utensor._pin_events.clear()
            _stage_pools.clear()
    print("RAN %d tests, %d failed" % (len(tests), failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_main())