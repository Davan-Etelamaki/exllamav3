"""CPU-only lane.

The session-wide _isolated_expert_profiles fixture in tests/conftest.py imports
exllamav3.modules.block_sparse_mlp_cpu and exllamav3.modules.sparse_head; their
import chains reach the compiled CUDA extension, which cannot be built while
every device is hidden (CUDA_VISIBLE_DEVICES=""). These parity tests import
only torch and the vendored Strata oracle, never the rest of exllamav3, so the
shared helper keeps the package importable for other suites collected in the
same process without executing any package __init__ up front: see
tests/_cpu_isolation.py.
"""
import os
import sys

_TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _cpu_isolation  # noqa: E402

_cpu_isolation.install()
