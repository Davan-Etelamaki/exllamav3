# Fence for boot #6: NVFP4 cache layers must never hand their packed uint8 pages to the
# fp16-only general Triton backends. The online-dequant lanes are a pending port (decline
# stub in triton_paged), so dispatch must keep the online branch closed behind
# _NVFP4_ONLINE_PORT and route nvfp4 through the staging path (fp16 pool). Redefine
# EXL3_DISPATCH_TARGET to judge a different dispatch.py (e.g. an installed dist).
import ast
import os
import types

import pytest
import torch
from pytest import mark

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DISPATCH_PATH = os.environ.get(
    "EXL3_DISPATCH_TARGET",
    os.path.join(REPO, "exllamav3", "modules", "attention_fn", "dispatch.py"),
)

pytestmark = mark.nogpu


def _tree() -> ast.Module:
    with open(DISPATCH_PATH, encoding="utf-8") as f:
        return ast.parse(f.read(), DISPATCH_PATH)


def _names(node) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _bool_cond(flag: str, needle: str):
    """BoolOp test that mentions BOTH a CacheLayer_nvfp4 isinstance leg (needle) and flag."""
    for node in ast.walk(_tree()):
        if isinstance(node, ast.BoolOp):
            flat = ast.dump(node)
            if needle in flat and f"'{flag}'" in flat:
                yield node


def _cache_if(needle: str):
    for node in ast.walk(_tree()):
        if isinstance(node, ast.If) and needle in ast.dump(node.test):
            return node
    return None


def test_nvfp4_online_port_flag_exists_false():
    flag = next((s for s in _tree().body
                 if isinstance(s, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "_NVFP4_ONLINE_PORT" for t in s.targets)), None)
    assert flag is not None, "dispatch.py lost the _NVFP4_ONLINE_PORT gate (boot #6 regressed)"
    assert isinstance(flag.value, ast.Constant) and flag.value.value is False, \
        "_NVFP4_ONLINE_PORT must be False until the nvfp4 kernels are ported onto the upstream rewrite"


def test_nvfp4_online_branch_is_gated_by_the_flag():
    # positive control: the online branch itself must still exist (found by its q_len ceiling),
    # otherwise the gated-branch assertion below could pass vacuously on a deleted branch
    online = next(_bool_cond("_NVFP4_ONLINE_MAX_Q", "_NVFP4_ONLINE_MAX_Q"), None)
    assert online is not None, "nvfp4 online fast branch not found in dispatch — fence is stale"
    gated = next(_bool_cond("_NVFP4_ONLINE_PORT", "_NVFP4_ONLINE_MAX_Q"), None)
    assert gated is not None, "nvfp4 online branch is NOT gated by _NVFP4_ONLINE_PORT (boot #6: packed pages reach fp16 kernels)"


def test_staging_path_marks_nvfp4_generic():
    src = open(DISPATCH_PATH, encoding="utf-8").read()
    tree = _tree()
    assigns = [s for s in ast.walk(tree) if isinstance(s, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "nvfp4_generic" for t in s.targets)]
    assert any(isinstance(s.value, ast.Constant) and s.value.value is True for s in assigns), \
        "no nvfp4_generic = True staging assignment — nvfp4 falls through with no dequantized pool"
    assert "not nvfp4_generic" in src, "post-dispatch cache write-back no longer skips the nvfp4 staging path"


def test_nvfp4_decode_lane_declines_until_port():
    from exllamav3.modules.attention_fn.triton_paged import fn_nvfp4_paged_decode
    args = types.SimpleNamespace(
        is_varlen=lambda: False, has_kv_cache=lambda: True, q_len=1, dim=128,
        q=torch.zeros(1, 1, 1, 128, dtype=torch.float16),
        k_cache=torch.zeros(1, 1, 1, 64, dtype=torch.uint8), v_cache=None,
        k_scales=None, non_causal_spans=None,
    )
    assert fn_nvfp4_paged_decode(args) is None, "the pending-port lane must decline, not claim packed pages"


@mark.parametrize("point", ["decode"])
def test_dispatch_feeds_backends_fp16_pool_only(point):
    # behavior: a q_len=1 (online-band) call over an NVFP4 layer must present an fp16
    # (dequantized) k_cache to whichever candidate pool it dispatches over, never uint8.
    from exllamav3.cache.nvfp4 import CacheLayer_nvfp4, PAGE_SIZE
    from exllamav3.modules.attention_fn import dispatch as dispatch_mod

    attn = types.SimpleNamespace(num_kv_heads=2, head_dim=128)
    layer = CacheLayer_nvfp4(None, attn, 0, PAGE_SIZE * 4)
    layer.alloc(torch.device("cpu"))

    seen = []

    def rec(args):
        seen.append(args.k_cache.dtype if args.k_cache is not None else None)
        return None

    saved = (dispatch_mod._fns_fp8, dispatch_mod.attn_fns)
    try:
        dispatch_mod._fns_fp8 = [rec]
        dispatch_mod.attn_fns = [rec]
        q = torch.randn(1, 1, 4, 128, dtype=torch.float16)
        k = torch.randn(1, 1, 2, 128, dtype=torch.float16)
        v = torch.randn(1, 1, 2, 128, dtype=torch.float16)
        try:
            dispatch_mod.attn_dispatch(
                q=q, k=k, v=v, cache=layer, cache_idx=0, causal=True,
                block_table=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
                cache_seqlens=torch.tensor([5], dtype=torch.int32),
            )
        except ValueError as exc:
            if "No matching attention function" not in str(exc):
                raise
    finally:
        dispatch_mod._fns_fp8, dispatch_mod.attn_fns = saved

    assert seen, "no candidate ever saw the call — probe did not land"
    bad = [d for d in seen if d is not torch.float16]
    assert not bad, f"backend received packed {bad[0]} k_cache instead of the fp16 staging pool (boot #6)"