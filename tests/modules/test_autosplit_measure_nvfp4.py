"""CPU/meta repro for the NVFP4 boot crash in Attention.autosplit_extra_measure.

The loader's measuring window selects the cache layout via the broad `quant` flag
(CacheLayer_quant OR CacheLayer_nvfp4 OR CacheLayer_fp8), but qk/qv/sk/sv exist only
on the int-quant layer. On the NVFP4 boot path (CacheLayer_qsa_nvfp4) the read of
layer.qk raises AttributeError ("did you mean: 'k'?"). These tests exercise the real
cache classes on the meta device — zero weight bytes, no CUDA, no model load.
"""
import os
import types
import pytest
import torch

os.environ.setdefault("EXL3_AUTOSPLIT_WORSTCASE", "1")

from exllamav3.modules.attn import Attention
from exllamav3.cache.qsa import (
    CacheLayer_qsa, CacheLayer_qsa_quant, CacheLayer_qsa_nvfp4, CacheLayer_qsa_fp8,
)
from exllamav3.cache.nvfp4 import CacheLayer_nvfp4

META = torch.device("meta")
MAX_TOKENS = 4096
CHUNK = 8


def _fake_attention(with_indexer=True):
    idx = types.SimpleNamespace(
        head_dim=128, compress_ratio=4, sparse_threshold=lambda: 0,
    ) if with_indexer else None
    return types.SimpleNamespace(
        head_dim=256, num_kv_heads=2, qsa_indexer=idx,
    )


def _fake_self(attn, layer):
    calls = []
    s = types.SimpleNamespace()
    s.device = META
    s.layer_idx = 3
    s.qsa_indexer = attn.qsa_indexer
    s.head_dim = attn.head_dim
    s.num_q_heads = 8
    s.hidden_size = 2560
    s.bc_attn = {}
    s.forward = lambda x, p: calls.append(p)
    s._autosplit_layer = lambda params: Attention._autosplit_layer(s, params)
    s._calls = calls
    return s


def _alloc(layer):
    layer.alloc(META)
    return layer


def _measure(layer, with_indexer=True):
    attn = _fake_attention(with_indexer)
    s = _fake_self(attn, layer)
    params = {"cache": layer, "batch_shape": (1, CHUNK)}
    Attention.autosplit_extra_measure(s, params)
    return s


def test_qsa_nvfp4_measure_reaches_forward():
    """BOOT CRASH REPRO: NVFP4 QSA layer must be measured through its packed k/v arm."""
    attn = _fake_attention()
    layer = _alloc(CacheLayer_qsa_nvfp4(types.SimpleNamespace(), attn, 0, MAX_TOKENS))
    s = _measure(layer)
    assert len(s._calls) == 1, "measure must reach the synthetic forward once"


def test_qsa_fp8_measure_reaches_forward():
    attn = _fake_attention()
    layer = _alloc(CacheLayer_qsa_fp8(types.SimpleNamespace(), attn, 0, MAX_TOKENS))
    s = _measure(layer)
    assert len(s._calls) == 1


def test_qsa_quant_measure_still_uses_int_arm():
    """Positive control: the int-quant path (qk/qv/sk/sv) must keep working."""
    attn = _fake_attention()
    layer = _alloc(CacheLayer_qsa_quant(types.SimpleNamespace(), attn, 0, MAX_TOKENS,
                                        k_bits=4, v_bits=4))
    s = _measure(layer)
    assert len(s._calls) == 1


def test_qsa_fp16_measure_still_works():
    """Positive control: the fp16 path must keep working."""
    attn = _fake_attention()
    layer = _alloc(CacheLayer_qsa(types.SimpleNamespace(), attn, 0, MAX_TOKENS))
    s = _measure(layer)
    assert len(s._calls) == 1


def test_plain_nvfp4_no_indexer_measure_safe():
    """Non-QSA NVFP4 layer: the staging branch must not read int-quant token_dim."""
    attn = _fake_attention(with_indexer=False)
    layer = _alloc(CacheLayer_nvfp4(types.SimpleNamespace(), attn, 0, MAX_TOKENS))
    s = _measure(layer, with_indexer=False)
    assert len(s._calls) == 0  # returns early: no indexer, no QSA planes
