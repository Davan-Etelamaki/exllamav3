"""Lag-tolerance fence for SlidingAttention.plan_state_rows (CPU-only).

Pins the MTP recurrent-desync fix (refs #573 / #605-608 class): when the cloned
target cache_seqlens handed to a DFlash-family ring update runs AHEAD of the draft
recurrent state (a rewind or a fresh-state replay gap left the state lagging),
the boundary must degrade, not abort:

  (a) lag <= PAGE_SIZE      -> plan entry None (row skipped, like a length-0 row),
                               NOT an AssertionError;
  (b) lag >  PAGE_SIZE      -> still raises the same AssertionError (deep geometry
                               desync is a real bug and must stay loud);
  (c) positive control      -> the normal in-window path returns the
                               (slot, pos0, cache_pos, n, shift) tuple unchanged,
                               proving the fence below never fired and the
                               extraction actually executed the method (laws 5, 21).

RED on the unpatched tip: (a) raises AssertionError. GREEN on the patched source.

The method is exec'd from the CURRENT file text with PAGE_SIZE injected, so the
fence judges the tree being tested without importing exllamav3 (importing it
initializes CUDA / the compiled ext; the GPU serves the engine).

Run:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python3 tests/cpu/test_plan_state_rows_lag.py
  # or: CUDA_VISIBLE_DEVICES="" python3 -m pytest tests/cpu/test_plan_state_rows_lag.py -q
"""
import ast
import os
import sys
import types

try:  # pytest exists in CI, not in every venv; bare runs must not need it
    import pytest
    pytestmark = [pytest.mark.nogpu]  # tests/conftest.py skips unmarked tests without a GPU
except ImportError:
    pytestmark = []

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "exllamav3", "modules", "sliding_attn.py")

PAGE = 32  # test-local PAGE_SIZE injected into the extracted method's namespace


def _extract_plan_state_rows():
    """Return a callable of SlidingAttention.plan_state_rows as written in SRC."""
    with open(SRC, encoding="utf8") as f:
        tree = ast.parse(f.read(), filename=SRC)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SlidingAttention")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "plan_state_rows")
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"PAGE_SIZE": PAGE}
    exec(compile(mod, SRC, "exec"), ns)
    f_ = ns["plan_state_rows"]
    assert f_ is not None, "extraction produced no function (fence would be inert)"  # policy
    return f_


def _rs(slot, position, window_beg):
    return types.SimpleNamespace(slot=slot, position=position, window_beg=window_beg)


def _self():
    return types.SimpleNamespace(kv_state_size=256)


def _call(plan_state_rows, rs, pos0, n=4):
    return plan_state_rows(_self(), [rs], [pos0], [n], n)


def test_a_lag_within_page_degrades_to_none():
    """Draft state lags the cloned position by <= one page -> row skipped, no raise."""
    f_ = _extract_plan_state_rows()
    rs = _rs(slot=0, position=100, window_beg=96)
    plan = _call(f_, rs, pos0=100 + PAGE - 1)  # worst lag inside tolerance
    assert plan == [None], f"expected degraded [None], got {plan!r}"


def test_b_deep_lag_still_raises():
    """Lag beyond one page is a real geometry bug: the same AssertionError must fire."""
    f_ = _extract_plan_state_rows()
    rs = _rs(slot=0, position=100, window_beg=96)
    try:
        _call(f_, rs, pos0=100 + PAGE + 1)
    except AssertionError as e:
        assert "outside the state's window" in str(e), f"wrong message: {e}"
        return
    raise AssertionError("deep lag did NOT raise (fence disarmed)")


def test_c_positive_control_normal_path_unchanged():
    """In-window row: exact tuple geometry, untouched by the fix."""
    f_ = _extract_plan_state_rows()
    rs = _rs(slot=3, position=128, window_beg=96)
    plan = _call(f_, rs, pos0=100, n=4)
    assert plan == [(3, 100, 100 - 96, 4, 0)], f"normal path changed: {plan!r}"


def test_d_falsy_and_backward_cases():
    """n<=0 -> None (existing); pos0 < window_beg -> raise (backward desync untouched)."""
    f_ = _extract_plan_state_rows()
    rs = _rs(slot=0, position=128, window_beg=96)
    assert _call(f_, rs, pos0=100, n=0) == [None]
    try:
        _call(f_, rs, pos0=95)  # behind window_beg: forward-tolerance must not swallow it
        raise AssertionError("backward desync did NOT raise")
    except AssertionError as e:
        assert "outside the state's window" in str(e), f"wrong message: {e}"


if __name__ == "__main__":
    fails = []
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok   {name}")
            except AssertionError as e:
                print(f"  FAIL {name}: {e}")
                fails.append(name)
    print(("RED " if fails else "GREEN ") + f"{len(fails)} failures")
    sys.exit(1 if fails else 0)