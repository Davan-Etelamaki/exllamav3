from __future__ import annotations
import torch
from . import Linear

class MultiLinear:
    def __init__(
        self,
        device: torch.Device,
        linears: list[Linear],
        allow_bias: bool = False,
    ):
        self.device = device
        self.linears = linears
        self.num_linears = len(linears)

        assert all(l.quant_type == "exl3" for l in linears)
        # The mgemm kernels never apply biases; callers setting allow_bias handle them
        # separately (BC_BlockSparseMLP bias kernels)
        assert allow_bias or all(l.inner.bias is None for l in linears)
        assert all(not l.softcap for l in linears)
        assert all(l.post_scale == 1.0 for l in linears)

        self.in_features = linears[0].in_features
        self.out_features = linears[0].out_features
        self.K = linears[0].inner.K
        assert all(l.in_features == self.in_features for l in linears)
        assert all(l.out_features == self.out_features for l in linears)

        # Mixed-bitrate expert bundles (SAGE-style packs grade each expert separately). A uniform
        # bundle keeps Ks = None and the compile-time-K kernel instance; a mixed one carries the
        # per-expert rates in half-bit units (2 * bits + half, see bits_k.cuh) so the runtime-K
        # instance can resolve each expert's width inside the kernel
        rates = [l.inner.K for l in linears]
        self.mixed_K = len(set(rates)) > 1
        if self.mixed_K:
            k2 = [
                2 * int(r) + (1 if float(r) - int(r) == 0.5 else 0)
                for r in rates
            ]
            assert all(1 <= r * 2 <= 16 and (float(r) - int(r)) in (0.0, 0.5) for r in rates), \
                f"MultiLinear: unsupported expert bitrates {sorted(set(rates))}"
            if any((r * 2) % 2 for r in rates):
                assert linears[0].inner.mul1, \
                    "MultiLinear: half-integer expert bitrates require the mul1 codebook"
            self.Ks = torch.tensor(k2, dtype = torch.int32, device = device)
        else:
            self.Ks = None

        self.ptrs_suh = torch.tensor([l.inner.suh.data_ptr() for l in linears], dtype = torch.long, device = device)
        self.ptrs_svh = torch.tensor([l.inner.svh.data_ptr() for l in linears], dtype = torch.long, device = device)
        self.ptrs_trellis = torch.tensor([l.inner.trellis.data_ptr() for l in linears], dtype = torch.long, device = device)

        self.mcg = linears[0].inner.mcg
        assert all(l.inner.mcg == self.mcg for l in linears[1:])
        self.mul1 = linears[0].inner.mul1
        assert all(l.inner.mul1 == self.mul1 for l in linears[1:])

    def q_cb(self):
        return self.mcg, self.mul1

    def unload(self):
        pass


class SlicedMultiLinear:
    """
    Bundle of linears that share an input but differ in width (Q/K/V, optionally a full gate),
    cut into equal-width column slices and run as ONE exl3_mgemm in sliced mode. The kernel
    schedules every slice as its own concurrent z-group, so a wide Q can't leave the K/V groups
    idle the way per-matrix scheduling does, and the input transform runs once per source.

    Slice pointers index the trellis / svh at the slice's first column; the kernel gets the
    source's full width as the row stride and writes each slice in place into the source's
    output. c_ptrs() builds the per-slice output pointer table for a set of output tensors.

    Narrow linears on the same terms (extra) ride along without a say in the slice width: cut at
    the same width, with a last slice of what is left.
    """

    def __init__(
        self,
        device: torch.Device,
        linears: list[Linear],
        min_width: int = 256,
        extra: list[Linear] | None = None,
    ):
        import math
        self.device = device
        num_main = len(linears)
        linears = linears + (extra or [])
        self.linears = linears
        self.num_src = len(linears)

        assert all(l.quant_type == "exl3" for l in linears)
        assert all(l.inner.bias is None for l in linears), "SlicedMultiLinear: biases unsupported"
        assert all(not l.softcap for l in linears)
        assert all(l.post_scale == 1.0 for l in linears)

        self.in_features = linears[0].in_features
        self.K = linears[0].inner.K
        assert all(l.inner.K == self.K for l in linears)
        assert all(l.in_features == self.in_features for l in linears)
        self.mcg = linears[0].inner.mcg
        assert all(l.inner.mcg == self.mcg for l in linears[1:])
        self.mul1 = linears[0].inner.mul1
        assert all(l.inner.mul1 == self.mul1 for l in linears[1:])

        # Equal slice width: the gcd of the widths, which has to be a whole number of 128-column
        # blocks and not so narrow that a slice can't fill its group
        widths = [l.out_features for l in linears]
        self.width = math.gcd(*widths[:num_main])
        if self.width % 128 != 0 or self.width < min_width or any(w % 128 != 0 for w in widths):
            raise ValueError(f"SlicedMultiLinear: unsuitable slice width {self.width} for widths {widths}")

        trellis_ptrs, svh_ptrs, targets, offsets, strides, srcs, slice_widths = [], [], [], [], [], [], []
        for i, l in enumerate(linears):
            trellis = l.inner.trellis     # (K_in / 16, N / 16, 16 * bits) int16
            assert trellis.dim() == 3 and trellis.shape[-1] == 16 * self.K and trellis.dtype == torch.int16
            assert trellis.is_contiguous() and l.inner.svh.is_contiguous()
            for n0 in range(0, l.out_features, self.width):
                trellis_ptrs.append(trellis.data_ptr() + (n0 // 16) * trellis.shape[-1] * trellis.element_size())
                svh_ptrs.append(l.inner.svh.data_ptr() + n0 * l.inner.svh.element_size())
                targets.append(i)
                offsets.append(n0)
                strides.append(l.out_features)
                srcs.append(i)
                slice_widths.append(min(self.width, l.out_features - n0))
        self.num_slices = len(targets)
        self.slice_targets = targets
        self.slice_offsets = offsets

        self.ptrs_trellis = torch.tensor(trellis_ptrs, dtype = torch.long, device = device)
        self.ptrs_svh = torch.tensor(svh_ptrs, dtype = torch.long, device = device)
        self.ptrs_suh = torch.tensor([l.inner.suh.data_ptr() for l in linears], dtype = torch.long, device = device)
        self.size_n_list = torch.tensor(slice_widths, dtype = torch.int32, device = device)
        # Slices of unequal width: a width dividing them all, which exl3_mgemm needs to pick its column tile
        self.n_div = 0 if min(slice_widths) == self.width else math.gcd(*slice_widths)
        self.n_stride_list = torch.tensor(strides, dtype = torch.int32, device = device)
        self.had_src_list = torch.tensor(srcs, dtype = torch.int32, device = device)
        # CPU descriptor for the C++ graph builders: target, column offset, width, row stride, source
        self.meta = torch.tensor([targets, offsets, slice_widths, strides, srcs], dtype = torch.int32)

    def c_ptrs(self, outputs: list[torch.Tensor]) -> torch.Tensor:
        """Per-slice output pointers: outputs[i] is linear i's contiguous (rows, out_features) output"""
        assert len(outputs) == self.num_src
        # [GS] memoize on the pointer tuple: the caching allocator reuses the same blocks
        # for same-size decode allocations, so the table rarely changes; rebuilding it was a
        # pageable (sync) H2D per call, hot in live py-spy. Table is read-only downstream.
        key = tuple(o.data_ptr() for o in outputs) + tuple(o.shape[-1] for o in outputs)
        last = getattr(self, "_cptr_last", None)
        if last is not None and last[0] == key:
            return last[1]
        ptrs = []
        for t, n0 in zip(self.slice_targets, self.slice_offsets):
            o = outputs[t]
            assert o.is_contiguous() and o.shape[-1] == self.linears[t].out_features
            ptrs.append(o.data_ptr() + n0 * o.element_size())
        # Miss path: pinned staging ring + async copy replaces the pageable-sync H2D that
        # a live py-spy profile showed holding 5.8% of decode samples -- the memo
        # misses nearly every token because output blocks churn. The GPU table is a FRESH
        # tensor per miss (callers like attn.prealloc_qkv_cptrs_1 hold tables across steps;
        # a rotating GPU buffer would corrupt them). Pinned-slot reuse is gated on a
        # recorded event so a slot is never rewritten while its copy is in flight.
        if getattr(self, "_cptr_pin", None) is None:
            self._cptr_pin = [torch.empty(self.num_slices, dtype = torch.long, pin_memory = True)
                              for _ in range(32)]
            self._cptr_evt = [None] * 32
            # numpy views of the pinned slots: filling via np[:] = ptrs writes the pointer
            # list straight into pinned memory, avoiding a per-miss torch.tensor host alloc.
            self._cptr_np = [t.numpy() for t in self._cptr_pin]
            self._cptr_slot = 0
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            # Capture arm: cudaEventQuery/cudaEventSynchronize are illegal inside stream capture
            # (witness: first steady capture round died at evt.query() here with
            # cudaErrorInvalidValue and the runner self-disabled process-wide). The event gate
            # exists to hold a ring slot until its async H2D has landed — a REFRESH decision that
            # belongs outside capture. Inside capture the graph bakes the CURRENT pointers, so
            # write them to a dedicated pinned source (never ring reuse: an in-flight ring copy
            # cannot be waited on here), leave the ring + events untouched, and keep the pinned
            # tensor alive on the instance — the captured memcpy node reads this host address on
            # every replay, and its contents stay the pointers baked at capture.
            pins = getattr(self, "_cptr_capture_pins", None)
            if pins is None:
                pins = self._cptr_capture_pins = []
            pin = torch.empty(self.num_slices, dtype = torch.long, pin_memory = True)
            pin.copy_(torch.tensor(ptrs, dtype = torch.long))
            pins.append(pin)
            out = torch.empty(self.num_slices, dtype = torch.long, device = self.device)
            out.copy_(pin, non_blocking = True)
            self._cptr_last = (key, out)
            return out
        i = self._cptr_slot
        self._cptr_slot = (i + 1) % 32
        evt = self._cptr_evt[i]
        if evt is not None and not evt.query():
            evt.synchronize()
        self._cptr_np[i][:] = ptrs
        out = torch.empty(self.num_slices, dtype = torch.long, device = self.device)
        out.copy_(self._cptr_pin[i], non_blocking = True)
        evt = torch.cuda.Event()
        evt.record()
        self._cptr_evt[i] = evt
        self._cptr_last = (key, out)
        return out

    def q_cb(self):
        return self.mcg, self.mul1

    def unload(self):
        pass
