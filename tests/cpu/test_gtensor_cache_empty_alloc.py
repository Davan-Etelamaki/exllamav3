"""
CPU-only regression fence for the GTensorCache allocator hook.

GTensorCache routes every tensor it creates (get(), get_scratch()) through
_empty(). A missing allocator hook aborts model load with
AttributeError: 'GTensorCache' object has no attribute '_empty'; these tests
exercise all three call sites without a GPU.

They also pin the semantics the hook must keep: cache entries are allocated
with InferenceMode disabled, so a buffer created inside an inference pass
(model load's autosplit probe runs under torch.inference_mode()) is a normal
tensor and stays writable after the pass; see
tests/modules/test_tensor_cache_inference.py. A bare torch.empty inside the
pass still fails the last test here, so green means a correct allocator, not
a stub.

tensor.py and its single import (device_copy) are loaded through a synthetic
package so the fence covers the pure-Python allocator contract without the
compiled extension.
"""
import importlib.util
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.nogpu

REPO = pathlib.Path(__file__).resolve().parents[2]
UTIL = REPO / "exllamav3" / "util"


def _load_tensor_module():
    pkg = types.ModuleType("exl_util_probe")
    pkg.__path__ = [str(UTIL)]
    sys.modules["exl_util_probe"] = pkg
    mods = {}
    for name in ("device_copy", "tensor"):
        spec = importlib.util.spec_from_file_location(f"exl_util_probe.{name}", UTIL / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"exl_util_probe.{name}"] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods["tensor"]


ut = _load_tensor_module()
CPU = torch.device("cpu")


def test_get_allocates_and_caches_on_cpu():
    c = ut.GTensorCache()
    v1 = c.get(CPU, (64,), torch.float, "fence_empty_get")
    assert v1.shape == (64,) and v1.dtype == torch.float and v1.device.type == "cpu"
    v2 = c.get(CPU, (64,), torch.float, "fence_empty_get")
    assert v2 is v1, "cache path must reuse the kept entry"
    v1.fill_(3.5)  # consumers write entries in place
    assert float(v1[0]) == 3.5


def test_get_scratch_above_static_rows_allocates_on_cpu():
    c = ut.GTensorCache()
    # rows above the static threshold take the non-cached allocator path
    s = c.get_scratch(CPU, 100, torch.float, "fence_empty_scratch", rows = c.SCRATCH_STATIC_ROWS + 1)
    assert s.numel() == 100
    s.fill_(1.0)
    assert float(s[0]) == 1.0


def test_get_bucketed_allocates_on_cpu():
    c = ut.GTensorCache()
    b = c.get_bucketed(CPU, 100, torch.float, "fence_empty_bucket")
    assert b.numel() == 100
    b2 = c.get_bucketed(CPU, 100, torch.float, "fence_empty_bucket")
    assert b2 is b


def test_entries_are_normal_tensors_inside_inference_mode():
    c = ut.GTensorCache()
    with torch.inference_mode():
        v = c.get(CPU, (32,), torch.float, "fence_empty_inf")
    assert not torch.is_inference(v), "cache kept an inference tensor"
    v.zero_()  # must not raise outside the pass