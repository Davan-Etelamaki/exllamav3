"""CPU-fence isolation for the CPU-only test lanes: stub exllamav3.ext before any
exllamav3 import so ext.py's import-time JIT build (183 CUDA files) is skipped on
machines without a visible device. Loaded via -p before test collection; the suite-wide
tests/conftest.py stays upstream's. GPU lanes import the real compiled ext: never stub
when a device is visible. This replaces no upstream logic - the modules' real Python
logic still imports and runs; only the unused compiled-kernel handle is replaced."""
import sys
import types
from unittest.mock import MagicMock

import torch

if not torch.cuda.is_available() and "exllamav3.ext" not in sys.modules:
    _stub = types.ModuleType("exllamav3.ext")
    _ext = MagicMock(name="exllamav3_ext_cpu_stub")
    # Import-time calls that unpack/arithmetize the result need real shapes:
    # moe_cpu_host.MoeCpuTuning does `order, n_phys = ext.exl3_moe_cpu_core_order()`.
    _ext.exl3_moe_cpu_core_order.return_value = (list(range(16)), 8)
    _ext.exl3_gemv_int8_max_k.return_value = 0
    _ext.exl3_moe_max_concurrency.return_value = 1
    _stub.exllamav3_ext = _ext
    sys.modules["exllamav3.ext"] = _stub
