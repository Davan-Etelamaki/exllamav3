"""CPU-only suite for the carrier-module tests (same regime as tests/loop_parity).

Imports the new engine modules (exllamav3/modules/hyperconnection_carriers.py,
exllamav3/modules/loop_lora.py, exllamav3/model/loop_overlay.py) without
executing exllamav3/__init__, which imports the whole library and reaches the
compiled CUDA extension that cannot build while every device is hidden:
tests/_cpu_isolation.py binds the package hierarchy to the source tree as
lazy facades, so the real submodule files load through the ordinary finder
while no __init__ runs, and suites collected after this one still see the
re-exported package surface. The vendored Strata oracle comes from the
loop_parity package (pure torch).
"""
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO, _TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _cpu_isolation  # noqa: E402

_cpu_isolation.install()

import pytest  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "nogpu: CPU-only test")


@pytest.fixture(scope="session")
def overlay_dir() -> str:
    d = os.environ.get(
        "EXL3_X3_OVERLAY_DIR", "")
    if not os.path.isfile(os.path.join(d, "alesha_ckpt_final.safetensors")):
        pytest.skip(f"X3 overlay absent: {d}")
    return d


@pytest.fixture(scope="session")
def alesha_config(overlay_dir) -> dict:
    import json
    with open(os.path.join(overlay_dir, "alesha_ckpt_final.json")) as f:
        return json.load(f)["loop_config"]


def load_overlay_names(path: str):
    """(name -> shape) straight from the safetensors header — no tensor bodies."""
    from safetensors import safe_open
    out = {}
    with safe_open(path, framework="pt") as f:
        for n in f.keys():
            out[n] = tuple(f.get_slice(n).get_shape())
    return out


def load_overlay_tensors(path: str, names) -> dict:
    from safetensors.torch import safe_open as so
    import torch
    out = {}
    with so(path, framework="pt") as f:
        for n in names:
            out[n] = f.get_tensor(n).float()
    return out