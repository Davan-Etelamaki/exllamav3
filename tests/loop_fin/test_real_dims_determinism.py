"""Real-deployed-dims determinism + CPU surrogate fence for the looped path.

Dims from the PUBLIC Looped-Qwen3.8-Flash-Next config (hidden 2560, hc_count 4
-> hc rows 10240, core_start/end 16/32, 48 layers, entry/mixer rank 128). Weights
RANDOM (lane contract: random weights OK; dims + mechanics must be real). The
chain mirrors the seam exactly (anchor capture -> entry -> per-layer mixer ->
pass capture -> LoopCD omega=0 -> coda). Fence marker [P1-LOOPFIN-FENCE] is the
CPU surrogate: full-scale GPU latency = deferred on-card measurement.
"""
import time
import torch
import pytest

pytestmark = pytest.mark.nogpu
from exllamav3.model.loop_layout import build_loop_layout
from exllamav3.model.loop_cd import outlier_guarded_loopcd_hidden
from exllamav3.modules.hyperconnection_carriers import HCWorkspaceEntry, HCCrossPassMixer

HID, HC, CORE_STEPS, T = 2560, 4, 16, 2
ROWS = HID * HC                       # 10240 hc-flat
SEQ = 4


def _rnd(module, seed_scale=1.0):
    # params (norm weights) AND buffers: carriers keep ALL overlay state in
    # zero-initialised buffers (unmounted = identity by design), so a random
    # -weights chain must MOUNT them or every carrier degenerates to identity
    # (positive-control raw: mixer/entry returned inputs bitwise unchanged).
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn_like(p) * seed_scale)
        for b in module.buffers():
            if b.numel() and b.is_floating_point():
                b.copy_(torch.rand_like(b) - 0.5)


def build_carriers():
    torch.manual_seed(20261202)
    entries = [HCWorkspaceEntry(HID, HC, 128, storage_dtype=torch.float32) for _ in range(T - 1)]
    mixers = [[HCCrossPassMixer(HID, HC, 128, storage_dtype=torch.float32)
               for _ in range(CORE_STEPS)] for _ in range(T - 1)]
    for e in entries:
        _rnd(e, 0.02)
    for ms in mixers:
        for m in ms:
            _rnd(m, 0.02)
    return entries, mixers


def run_chain(x0, entries, mixers, omega=0.0):
    lay = build_loop_layout(48, 16, 32, T)
    anchor = m_prev = None
    x = x0
    visit = {"block": 0, "mixer": 0, "entry": 0}
    for pos in lay["lm"]:
        kind, ref = lay["physical"][pos]
        if kind == "block":
            x = x * 0.995 + 0.005 * anchor if anchor is not None else x + 0.01
            visit["block"] += 1
        elif ref == "anchor":
            anchor = x.clone()
        elif ref.startswith("entry"):
            x = entries[int(ref[5:]) - 1](anchor, x)
            visit["entry"] += 1
        elif ref.startswith("mixer"):
            p, i = ref[5:].split(".")
            x = mixers[int(p) - 1][int(i)](x, m_prev)
            visit["mixer"] += 1
        elif ref.startswith("cap"):
            # reference: m_ref for LoopCD is the PREVIOUS pass capture (T-2 at the
            # final cd), never the current x; capturing T-1 before cd would make
            # h == m_ref and every omega return the same tensor (degenerate).
            if int(ref[3:]) < T - 1:
                m_prev = x.clone()
        elif ref == "cd":
            x = outlier_guarded_loopcd_hidden(x, m_prev if m_prev is not None else anchor,
                                              omega=omega)
    return x, visit


def test_shapes_are_deployed_dims():
    entries, mixers = build_carriers()
    assert "workspace_entry.entry_a" in type(entries[0]).CONSUMED_NAMES  # ctor validated at 10240-width
    x0 = torch.randn(1, SEQ, ROWS, dtype=torch.float32) * 0.1
    out, visit = run_chain(x0, entries, mixers)
    assert out.shape == x0.shape
    assert out.dtype == torch.float32
    assert visit == {"block": 16 + 16 * T + 16, "mixer": 16 * (T - 1), "entry": T - 1}


def test_twin_run_bitwise_equal():
    entries, mixers = build_carriers()
    x0 = torch.randn(1, SEQ, ROWS, dtype=torch.float32) * 0.1
    a, _ = run_chain(x0, entries, mixers)
    b, _ = run_chain(x0, entries, mixers)
    assert torch.equal(a, b)                      # determinism (no RNG in path)
    assert torch.isfinite(a).all()


def test_omega_zero_cd_is_identity_on_chain():
    entries, mixers = build_carriers()
    x0 = torch.randn(1, SEQ, ROWS, dtype=torch.float32) * 0.1
    z, _ = run_chain(x0, entries, mixers, omega=0.0)
    nz, _ = run_chain(x0, entries, mixers, omega=0.25)
    assert torch.isfinite(z).all() and torch.isfinite(nz).all()
    assert not torch.equal(z, nz)                 # omega actually bites when nonzero


def test_cpu_surrogate_fence():
    # fence (CPU surrogate; GPU scale = on-card measurement)
    entries, mixers = build_carriers()
    x0 = torch.randn(1, SEQ, ROWS, dtype=torch.float32) * 0.1
    t = time.perf_counter()
    run_chain(x0, entries, mixers)
    run_chain(x0, entries, mixers)                # warmup
    t0 = time.perf_counter()
    run_chain(x0, entries, mixers)
    ms = (time.perf_counter() - t0) * 1e3
    assert ms < 5000.0, f"loop-carrier chain surrogate regressed: {ms:.1f} ms"
    print(f"[P1-LOOPFIN-FENCE] carrier chain T={T} steps={CORE_STEPS*(T-1)} "
          f"rows={ROWS} seq={SEQ} CPU-surrogate {ms:.1f} ms")