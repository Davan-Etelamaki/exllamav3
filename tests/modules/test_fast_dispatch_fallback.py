"""CPU fence for _fast_dispatch: ordinary-dispatch fallback when the gate is off,
and a non-raising permanent fallback when triton internals drift (tuple arity).
No CUDA / no real triton kernel launch."""
import types
import exllamav3.modules.attention_fn.triton_paged as tp


class _Fn:
    def __init__(self, caches=None):
        self.debug = False
        self.device_caches = caches if caches is not None else {}
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **consts):
            self.calls.append((grid, args, consts))
            return "ordinary"
        return launch


def _reset(monkeypatch, enabled):
    monkeypatch.setattr(tp, "_FAST_DISPATCH", enabled)
    monkeypatch.setattr(tp, "_FAST_DISPATCH_LOGGED", False)


def test_gate_off_uses_ordinary_dispatch(monkeypatch):
    _reset(monkeypatch, False)
    fn = _Fn()
    out = tp._fast_dispatch(fn, (1, 1, 1), (1, 2), {"x": 3})
    assert out == "ordinary"
    assert fn.calls == [((1, 1, 1), (1, 2), {"x": 3})]


def test_internal_drift_falls_back_without_raising(monkeypatch):
    _reset(monkeypatch, True)
    driver = types.SimpleNamespace(active=types.SimpleNamespace(
        get_current_device=lambda: 0, get_current_stream=lambda d: None))
    monkeypatch.setattr(tp, "_TRITON_DRIVER", driver)
    monkeypatch.setattr(tp, "_TRITON_KNOBS", types.SimpleNamespace())
    monkeypatch.setattr(tp, "_COMPUTE_CACHE_KEY", lambda *a: None)
    # device_caches entry with the WRONG arity (simulates a Triton upgrade): unpack must
    # raise internally, be caught, and degrade to ordinary dispatch — not propagate.
    fn = _Fn(caches={0: (1, 2, 3)})
    out = tp._fast_dispatch(fn, (1,), (5,), {})
    assert out == "ordinary"
    assert fn.calls, "must have fallen back to ordinary dispatch"
    assert tp._FAST_DISPATCH is False, "drift disables the fast path permanently"
