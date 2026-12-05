# Fence for boot #7: the merged Generator must carry the upstream pinned-arena staging
# subsystem its decode path calls (_stage_arena/_arena_views/_upload_arena + init state).
# The merge kept the _upload_arena call and the arena-padded table width but dropped the
# defs and bindings → AttributeError: 'Generator' object has no attribute '_upload_arena'.
# Redefine EXL3_GEN_TARGET to judge a different generator.py (e.g. an installed dist).
import ast
import os

import pytest
import torch

pytestmark = pytest.mark.nogpu

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GEN_PATH = os.environ.get(
    "EXL3_GEN_TARGET",
    os.path.join(REPO, "exllamav3", "generator", "generator.py"),
)


def _tree() -> ast.Module:
    with open(GEN_PATH, encoding="utf-8") as f:
        return ast.parse(f.read(), GEN_PATH)


def _cls_body():
    for node in _tree().body:
        if isinstance(node, ast.ClassDef):
            return node
    raise AssertionError("no class found — fence is stale")


def test_arena_methods_defined():
    defs = {n.name for n in _cls_body().body if isinstance(n, ast.FunctionDef)}
    missing = {"_stage_arena", "_arena_views", "_upload_arena"} - defs
    assert not missing, f"Generator lost arena staging defs {missing} (boot #7 merge skew)"


def test_init_and_teardown_bind_arena_state():
    src = open(GEN_PATH, encoding="utf-8").read()
    assert "self.stage_arenas = {}" in src, "stage_arenas never initialized (AttributeError awaits _stage_arena)"
    assert "self.stage_devices = None" in src, "stage_devices never initialized (AttributeError awaits _upload_arena)"
    # positive control: both bindings exist and teardown drops arenas
    assert src.count("self.stage_arenas = {}") >= 2, "teardown does not release stage_arenas"


def test_callsite_binds_arena_before_upload():
    src = open(GEN_PATH, encoding="utf-8").read()
    fn = next(n for n in ast.walk(_tree())
              if isinstance(n, ast.FunctionDef) and "self._upload_arena(" in ast.get_source_segment(src, n))
    seg = ast.get_source_segment(src, fn)
    assert "arena = self._stage_arena(" in seg, "uploading function never binds arena"
    assert seg.index("arena = self._stage_arena(") < seg.index("self._upload_arena(arena,"), \
        "arena bound after the upload call"
    assert 'self._staging("block_index"' not in seg, \
        "uploading function still on the old _staging path while upload expects arena views"


def test_arena_views_layout():
    from exllamav3.generator.generator import Generator
    rows, width = 3, 8
    t = torch.arange(rows * width + 2 * rows, dtype=torch.int32)
    bi, cs, pos = Generator._arena_views(t, rows, width, True)
    assert bi.shape == (rows, width) and cs.shape == (rows,) and pos.shape == (rows,)
    assert torch.equal(bi.flatten()[:4], t[:4]), "views do not alias the arena storage"
    bi2, _, pos2 = Generator._arena_views(t[: rows * width + rows], rows, width, False)
    assert pos2 is None and bi2.shape == (rows, width)


def test_upload_declines_on_tp_host_only():
    # CPU-safe arm: loaded_tp => stage_devices=[] => host tables stay host-side, params untouched
    import types
    from exllamav3.generator.generator import Generator
    self = types.SimpleNamespace(stage_devices=None, model=types.SimpleNamespace(loaded_tp=True,
                                                                                 get_cache_layers=lambda: []))
    params = {"pinned_staging": True}
    Generator._upload_arena(self, (None, (None, None, None), {}), 1, 8, False, params)
    assert self.stage_devices == [] and "dev_cache" not in params