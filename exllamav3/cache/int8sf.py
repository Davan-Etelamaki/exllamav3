from __future__ import annotations
from typing_extensions import override
import torch
from ..constants import PAGE_SIZE
from .cache import CacheLayer
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..modules import Attention
    from ..model import Config
import numpy as np

# Scale-free INT8 KV cache.
#
# Background and references (concept attribution; all code here is original):
# - TensorFold (github.com/ashhart/TensorFold) documents an int8 KV path with a scale stored
#   per position and K/V head ("XPU_KV_INT8", docs/xpu/README.md), and an fp8 KV path that
#   stores e4m3 values with one scale per row (docs/optimization-ledger.md). Both keep
#   per-row scale metadata alongside the quantized values.
# - Models such as Inkling-2-Mini (huggingface.co/Morrowmake/Inkling-2-Mini-FITQ-2.89bpw-
#   Morrowmake) declare attention K/V magnitude bounds in their config
#   ("qk_l2_clip_threshold", "rel_l2_clip_threshold"), i.e. the architecture caps how large
#   cached K/V elements can grow.
#
# When the architecture bounds K/V magnitudes, no per-row scale needs to be stored: one fixed
# constant scale "bound / 127" describes the whole cache and is carried as host-side metadata
# only. Storage is then exactly 1 byte per element (half of fp16), with zero scale overhead,
# versus 1.015625 B/elem for per-head-scaled int8 and 1.5 B/elem for group-quantized int8.
#
# Mechanics: quantize-on-write (symmetric fixed-scale round-to-nearest into int8 pages) and
# dequantize-on-read (int8 * scale -> fp16). The layout mirrors the fp16 cache layer exactly,
# so page tables, per-instance cache banks and the disk/cpu tiers are unchanged.
# Selected only via "--cache_quant int8sf" (or layer_type=CacheLayer_int8sf); the default
# cache layer remains CacheLayer_fp16.

DEFAULT_BOUND = 8.0  # fallback element-wise magnitude bound when the config carries no clip threshold

def derive_bound(config: "Config | None") -> float:
    # Architecture-declared bound on attention K/V element magnitudes. Inkling-2-Mini states
    # qk_l2_clip_threshold (an L2 clip on the K head vector); its per-element magnitude cannot
    # exceed the L2 bound, so using the smaller declared clip as the element bound is conservative.
    for attr in ("qk_l2_clip_threshold", "rel_l2_clip_threshold"):
        v = getattr(config, attr, None) if config is not None else None
        if v is not None:
            return float(v)
    return DEFAULT_BOUND

def quantize_fixed(x: torch.Tensor, bound: float) -> torch.Tensor:
    # Symmetric fixed-scale int8: q = clamp(round(x * 127 / bound), -127, 127). No stored scale,
    # no per-group amax pass — one constant scale for the whole cache (host-side metadata only).
    scale = bound / 127.0
    return torch.clamp(torch.round(x.to(torch.float32) * (127.0 / bound)), -127.0, 127.0).to(torch.int8)

def dequantize_fixed(q: torch.Tensor, bound: float) -> torch.Tensor:
    scale = bound / 127.0
    return (q.to(torch.float32) * scale).to(torch.half)

class CacheLayer_int8sf(CacheLayer):
    """KV cache stored as scale-free symmetric INT8 (1 byte/element, zero stored scales).

    Paged layout mirrors CacheLayer_fp16/CacheLayer_fp8 exactly — (pages, PAGE_SIZE,
    num_kv_heads, head_dim) — so page tables, per-instance cache banks (looped models) and the
    disk/cpu tiers are unchanged; only the element dtype and the write/read math differ.
    """

    def __init__(
        self,
        config: "Config | None",
        attention: "Attention | None",
        cache_id: int,
        max_num_tokens: int,
        bound: float | None = None,
        **kwargs,   # accept k_bits/v_bits/compand_a for Cache(**layer_kwargs) compatibility
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."

        self.shape = (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE, attention.num_kv_heads, attention.head_dim)
            if attention else None
        )
        self.bound = float(bound) if bound is not None else derive_bound(config)
        assert self.bound > 0.0, "int8sf cache bound must be positive"
        self.scale = self.bound / 127.0
        # Disk-cache fingerprint fields read these by name (generator/disk_cache.py); this layer
        # is a full-8-bit scheme with no group scales.
        self.k_bits = 8
        self.v_bits = 8
        self.k = None
        self.v = None
        self.device = None

    @override
    def alloc(self, device: torch.device):
        self.device = device
        # torch.zeros: pages arrive clean; a dirty slab cannot leak stale codes into unwritten rows
        self.k = torch.zeros(self.shape, dtype = torch.int8, device = device) if self.shape else None
        self.v = torch.zeros(self.shape, dtype = torch.int8, device = device) if self.shape else None

    @override
    def free(self):
        self.device = None
        self.k = None
        self.v = None

    @override
    def get_qkv(self):
        # Not a packed-int quant layer; the int8sf path is selected by layer type in the
        # attention dispatch, not through the qc-direct interface
        return None

    def get_paged(self) -> tuple:
        """Raw paged int8 tensors (for diagnostics and a future int8-native attention kernel)."""
        return self.k, self.v

    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1) -> tuple:
        # Dequantize-on-read: generic backends and direct module callers (inkling2_loop.py,
        # shared_kv_attn.py) see coherent fp16 pages with the same shape semantics as
        # CacheLayer_fp16.get_kv (full pages; validity is bounded by cache_seqlens upstream).
        if self.k is None:
            return None, None
        return dequantize_fixed(self.k, self.bound), dequantize_fixed(self.v, self.bound)

    def _write_rows(self, dst: torch.Tensor, src: torch.Tensor, cache_seqlens: torch.Tensor,
                    block_table: torch.Tensor, length: int):
        # Quantize-on-write into the paged int8 cache at positions cache_seqlens..+length
        bsz = src.shape[0]
        for b in range(bsz):
            pos = int(cache_seqlens[b])
            rows = torch.arange(pos, pos + length, device = src.device)
            page_idx = rows // PAGE_SIZE
            page_off = rows - page_idx * PAGE_SIZE
            phys = block_table[b].index_select(0, page_idx)
            dst[phys, page_off] = quantize_fixed(src[b, : length], self.bound)

    @override
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        self._write_rows(self.k, k, cache_seqlens, block_table, length)
        self._write_rows(self.v, v, cache_seqlens, block_table, length)

    @override
    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        self.update_kv(cache_seqlens, block_table, k, v, length)

    @override
    def copy_page(self, source: "CacheLayer_int8sf", from_page: int, to_page: int, num_tokens: int):
        assert self.shape == source.shape
        self.k[to_page, :num_tokens, :, :].copy_(source.k[from_page, :num_tokens, :, :], non_blocking = True)
        self.v[to_page, :num_tokens, :, :].copy_(source.v[from_page, :num_tokens, :, :], non_blocking = True)

    @override
    def get_tensors(self):
        return [self.k, self.v]

    @override
    def storage_size(self):
        return 2 * np.prod(self.shape) * 1

    @override
    def overhead_size(self):
        return 0  # the fixed scale is host-side metadata, not per-token storage

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_int8sf,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "bound": self.bound
            }
        }

def quant_stats(k: torch.Tensor, v: torch.Tensor, bound: float) -> dict:
    # Runtime diagnostics for the fixed bound: clip_frac > 0 means the bound is too tight for
    # the observed K/V and effective resolution degrades (values saturate at ±bound).
    out = {}
    for name, t in (("k", k), ("v", v)):
        tf = t.to(torch.float32)
        amax = float(tf.abs().max()) if tf.numel() else 0.0
        out[f"{name}_amax"] = amax
        out[f"{name}_clip_frac"] = float((tf.abs() > bound).to(torch.float32).mean()) if tf.numel() else 0.0
        out[f"{name}_rms"] = float(tf.pow(2).mean().sqrt()) if tf.numel() else 0.0
    out["bound"] = float(bound)
    out["scale"] = float(bound) / 127.0
    out["max_abs_err"] = out["scale"] / 2.0  # quantization step half, pre-fp16 rounding
    return out