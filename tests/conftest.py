"""CPU-fence isolation: these tests exercise pure-Python routing/dispatch math with
the Triton/CUDA kernels monkeypatched, so the compiled exllamav3_ext is never called.
Stub it before any exllamav3 import to skip ext.py's import-time JIT build (which would
otherwise recompile 183 CUDA files). This does NOT mask defects in the code under test:
the modules' real Python logic still imports and runs; only the unused compiled-kernel
handle is replaced."""
import sys
import types
from unittest.mock import MagicMock

# Only stub on CPU-only runs (CUDA_VISIBLE_DEVICES="" / no device). GPU test lanes
# (dot26) must import the real compiled ext, so never stub when a device is visible.
import torch
_cuda_visible = torch.cuda.is_available()

if not _cuda_visible and "exllamav3.ext" not in sys.modules:
    _stub = types.ModuleType("exllamav3.ext")
    _ext = MagicMock(name="exllamav3_ext_cpu_stub")
    # Import-time calls that unpack/arithmetize the result need real shapes:
    # moe_cpu_host.MoeCpuTuning does `order, n_phys = ext.exl3_moe_cpu_core_order()`.
    _ext.exl3_moe_cpu_core_order.return_value = (list(range(16)), 8)
    _ext.exl3_gemv_int8_max_k.return_value = 0
    _ext.exl3_moe_max_concurrency.return_value = 1
    _stub.exllamav3_ext = _ext
    sys.modules["exllamav3.ext"] = _stub
