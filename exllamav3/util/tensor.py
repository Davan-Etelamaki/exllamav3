from __future__ import annotations
import torch
from .device_copy import host_to_device, to_device
from contextlib import nullcontext

_device_ctx_cache = {}


def device_ctx(device):
    """Reusable `with` object for launching on DEVICE.

    Constructing torch.cuda.device(dev) per call is too expensive for hot paths that enter it
    per layer per step. The decision (already-current => nullcontext, else a reusable
    torch.cuda.device object) is cached per device for the process lifetime: the current
    device does not change after engine boot.
    """
    ctx = _device_ctx_cache.get(device)
    if ctx is None:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        ctx = nullcontext() if idx == torch.cuda.current_device() else torch.cuda.device(device)
        _device_ctx_cache[device] = ctx
    return ctx


class SeqTensor:

    PAGE_SIZE = 256

    tensor: torch.Tensor | None
    seq_dim: int
    seq_len: int
    seq_cap: int

    def __init__(
        self,
        shape: tuple,
        dtype: torch.dtype,
        seq_dim: int,
        device: torch.device = "cpu",
        init_cap: int = -1
    ):
        if seq_dim < 0: seq_dim = len(shape) + seq_dim
        self.seq_dim = seq_dim
        self.seq_len = 0
        if init_cap == -1:
            init_cap = self.PAGE_SIZE
        else:
            init_cap = (init_cap // self.PAGE_SIZE + 1) * self.PAGE_SIZE
        shape = list(shape)
        shape[seq_dim] = self.seq_cap = init_cap
        shape = tuple(shape)
        # Lazily allocate inner Tensor object to avoid committing too much virtual memory, which can crash the
        # process on Windows
        # self.tensor = torch.empty(shape, dtype = dtype, device = device)
        self.init_shape = shape
        self.dtype = dtype
        self.device = device
        self.tensor = None

    def __len__(self):
        return self.seq_len

    def __bool__(self):
        return self.seq_len > 0

    def _ensure_init(self):
        if self.tensor is None:
            self.tensor = torch.empty(self.init_shape, dtype = self.dtype, device = self.device)

    @staticmethod
    def from_tensor(tensor: torch.Tensor, seq_dim: int):
        s = SeqTensor(tensor.shape, tensor.dtype, seq_dim, tensor.device, init_cap = tensor.shape[seq_dim])
        s.append(tensor)
        return s

    def clone(self, drop: int | None = None):
        if drop and drop <= self.seq_len:
            return SeqTensor.from_tensor(self.torch_slice(None, self.seq_len - drop), self.seq_dim)
        else:
            return SeqTensor.from_tensor(self.torch(), self.seq_dim)

    def clear(self):
        self.seq_len = 0

    def set(self, new_data: SeqTensor | torch.tensor | None = None):
        self.clear()
        self.append(new_data)

    def append(self, new_data: SeqTensor | torch.tensor | None):
        self._ensure_init()
        if new_data is None: return
        if isinstance(new_data, SeqTensor):
            new_data = new_data.torch()
        new_len = new_data.shape[self.seq_dim]
        end_pos = self.seq_len + new_len
        if end_pos >= self.seq_cap:
            new_cap = (end_pos // self.PAGE_SIZE + 1) * self.PAGE_SIZE
            grow_shape = list(new_data.shape)
            grow_shape[self.seq_dim] = new_cap - self.seq_cap
            grow_shape = tuple(grow_shape)
            grow_tensor = torch.empty(grow_shape, dtype = self.tensor.dtype, device = self.tensor.device)
            self.tensor = torch.cat((self.tensor, grow_tensor), dim = self.seq_dim)
            self.seq_cap = new_cap
        s = self.tensor.narrow(self.seq_dim, self.seq_len, end_pos - self.seq_len)
        s.copy_(new_data)
        self.seq_len += new_len

    def truncate(self, new_len: int):
        assert new_len <= self.seq_len
        self.seq_len = new_len

    def torch(self):
        self._ensure_init()
        s = self.tensor.narrow(self.seq_dim, 0, self.seq_len)
        return s

    def slice(self, a: int | None, b: int | None):
        return SeqTensor.from_tensor(self.torch_slice(a, b), self.seq_dim)

    def torch_slice(self, a: int | None, b: int | None):
        self._ensure_init()
        if a is None and b is None:
            return self.torch()
        elif b is None:
            s = self.tensor.narrow(self.seq_dim, a, self.seq_len - a)
        elif a is None:
            s = self.tensor.narrow(self.seq_dim, 0, b)
        else:
            s = self.tensor.narrow(self.seq_dim, a, b - a)
        return s


no_default = object()

_CUDA_AVAILABLE: bool | None = None

def _capturing() -> bool:
    """True while the current stream is capturing a CUDA graph.

    Graph-captured work allocates from the graph's private memory pool, and that memory dies with
    the graph. Any cache that keeps such a tensor alive hands out storage that no longer exists -
    an illegal device write at a fixed address (Xid 31 FAULT_PDE ACCESS_TYPE_VIRT_WRITE), the
    sticky error surfacing later on the next tensor destruction. Every cache below therefore
    refuses to store a capture-time tensor.

    The availability bit is memoised: torch re-queries NVML on some paths, this check runs on
    hot per-expert-group calls, and availability cannot change mid-process — a device
    disappearing after CUDA init faults the context rather than flipping the bit back to False.
    """
    global _CUDA_AVAILABLE
    if _CUDA_AVAILABLE is None:
        _CUDA_AVAILABLE = torch.cuda.is_available()
    return _CUDA_AVAILABLE and torch.cuda.is_current_stream_capturing()


def get_for_device(
    input_dict: dict,
    key: str | int,
    device: torch.device,
    default = no_default,
) -> torch.Tensor | None:
    """
    Read a tensor from a dict and ensure it is available on the specified device. Caches access per device and may
    break if the tensor is updated after being accessed in this way. Intended for tensors that are read-only for the
    lifetime of the dict, such as RoPE coefficients during a single forward pass.
    """
    # A CUDA graph capture allocates from the graph's private memory pool, and that memory dies
    # with the graph. A cache entry populated during a capture therefore outlives its own storage
    # and keeps being handed to later callers as a dangling tensor - an illegal device access
    # with a sticky error. Never store a capture-time copy in a cache: the capture gets a fresh
    # copy each time, callers outside a capture cache exactly as before.
    if _capturing():
        if key not in input_dict:
            return default if default is not no_default else None
        v_cap = input_dict[key]
        if v_cap is None:
            return None
        # A capture records work; it may not wait for it. A blocking copy here calls
        # cuStreamSynchronize, which the driver refuses with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
        # (900), invalidating the whole capture. Upload the way the eager branch below does for
        # host sources: an async, stream-ordered copy that the graph records. Its source is the
        # generator's persistent pinned staging buffer (pin_memory=True), refilled in place each
        # round, so the graph re-reads current values at a stable address on every replay.
        if v_cap.device.type == "cpu" and torch.device(device).type != "cpu":
            return host_to_device(v_cap, device)
        return to_device(v_cap, device, non_blocking = True)

    if key not in input_dict and default is not no_default:
        return default

    v = input_dict[key]
    if v is None:
        return None

    cache = input_dict.get("dev_cache")
    if cache is None:
        cache = {}
        input_dict["dev_cache"] = cache

    # Key by tensor identity so the same tensor under two params keys (e.g. positions aliasing
    # cache_seqlens) uploads only once per device. The cache entry keeps the source tensor
    # alive so its id cannot be recycled within the lifetime of the dict
    cache_key = (id(v), device)
    hit = cache.get(cache_key)
    if hit is not None:
        return hit[1]

    # Tensors marked _static_dev_cache = True are never mutated in place and keep persistent
    # per-device copies (stored on the tensor itself) across forward passes
    if getattr(v, "_static_dev_cache", False):
        scache = v.__dict__.get("_static_dev_copies")
        if scache is None:
            scache = {}
            v._static_dev_copies = scache
        dv = scache.get(device)
        if dv is None:
            dv = to_device(v, device)
            scache[device] = dv
    else:
        # Host sources upload asynchronously: the copy is stream-ordered ahead of the kernels that
        # consume it, so the host never stalls, and a blocking copy here would wait out everything
        # queued on the device, a chunk still on its way from the device before it included.
        # Callers that reuse pinned staging buffers must not refill them until a sync point (the
        # generator syncs every iteration when collecting sampled tokens)
        if v.device.type == "cpu" and torch.device(device).type != "cpu":
            dv = host_to_device(v, device)
        else:
            dv = to_device(v, device)
    cache[cache_key] = (v, dv)
    return dv


# ---------------------------------------------------------------------------------------------
# Pinned staging: the host<->device copies a CUDA graph capture accepts
# ---------------------------------------------------------------------------------------------

_pin_stages: dict = {}
_PIN_STAGE_MIN = 64


def _pinned_empty(numel: int, dtype: torch.dtype) -> torch.Tensor:
    """Allocate one pinned host buffer. Isolated in a function so a machine without a usable CUDA
    context (tests/graph/) can stand in for the allocator instead of dropping the claim."""
    with torch.inference_mode(False):
        return torch.empty((numel,), dtype = dtype, pin_memory = True)


def pinned_stage(key, numel: int, dtype: torch.dtype) -> torch.Tensor:
    """Reusable pinned host buffer for `key`, at least `numel` elements.

    The same contract as Generator._staging and Embedding._pinned_staging: the address is stable
    for the life of the process, so a graph that recorded a copy involving this buffer re-reads
    current values on every replay. First use is always an eager round (fwd_graph.py runs two
    warmups before it captures), so the pinned allocation itself never happens inside a capture.
    """
    buf = _pin_stages.get(key)
    if buf is None or buf.numel() < numel or buf.dtype != dtype:
        # Cap is well above any real key count (one per call site and per expert group of one MoE
        # forward) so the dict never clears while a capture is recording, which would mean
        # cudaHostAlloc inside the capture. Entries are small: MIN slots, decode-sized payloads.
        if len(_pin_stages) > 512:
            _pin_stages.clear()
        buf = _pinned_empty(max(numel, _PIN_STAGE_MIN), dtype)
        _pin_stages[key] = buf
    return buf


_pin_events: dict = {}


def _pinned_event():
    """Allocate one CUDA event. Isolated in a function so a machine without a usable CUDA
    context (tests/) can stand in for the event instead of dropping the claim."""
    return torch.cuda.Event()


def host_values_async(t: torch.Tensor, key) -> torch.Tensor:
    # Async pinned tier: complete a non_blocking D2H copy into the reusable pinned slot with a
    # cached event instead of a blocking pageable .cpu(), so host reads don't drain the decode
    # stream through the pageable bounce path on every attention layer.
    """Device tensor -> host-readable values, waited on with an event rather than a stream-wide
    pageable sync. The slot is only ever handed to the host, never to a queued device consumer,
    and this call returns only after the event that follows the copy has fired, so refilling the
    slot on the next call cannot race the in-flight copy. Caller reads the values immediately."""
    view = pinned_stage(key, t.numel(), t.dtype)[:t.numel()]
    view.copy_(t, non_blocking = True)
    ev = _pin_events.get(key)
    if ev is None:
        # Same bounded-registry discipline as _pin_stages: keys are static call sites.
        if len(_pin_events) > 512:
            _pin_events.clear()
        ev = _pinned_event()
        _pin_events[key] = ev
    ev.record()
    ev.synchronize()
    return view


def host_values(t: torch.Tensor, key) -> torch.Tensor:
    """Values of a 1-D tensor, readable on the host, without a pageable copy.

    Outside a capture this is the async pinned tier (host_values_async), or, for a tensor already
    on the host, the tensor itself that the call site did before, so the caller reads exactly the
    values it read before. Inside a capture the values go into a pinned slot with a non-blocking
    copy: a pageable destination raises there ("Cannot copy between CPU and CUDA tensors during
    CUDA graph capture unless the CPU tensor is pinned") and a blocking copy would synchronize the
    recording stream. A capture therefore reads the slot's previous contents - the value is frozen
    for every replay. That is inherent, not a shortcut: a captured region cannot branch on a value
    it has not produced yet, so making the routing decision on the device is the durable fix for
    choosing experts inside a graph.
    """
    if t.device.type == "cpu":
        return t
    if _capturing():
        view = pinned_stage(key, t.numel(), t.dtype)[:t.numel()]
        view.copy_(t, non_blocking = True)
        return view
    return host_values_async(t, key)


def stage_host(values, device, key, dtype: torch.dtype = torch.long) -> torch.Tensor:
    """Host values onto DEVICE, replacing `torch.tensor(values, device = ...)` at call sites that
    can run inside a capture.

    That factory builds a PAGEABLE host temporary and copies it up, which is the copy the driver
    refuses while a stream is capturing. Outside a capture the behaviour is unchanged: a fresh
    temporary, uploaded non-blocking (CUDA stages a non-blocking copy from pageable memory before
    the call returns, so the temporary may die immediately - see device_copy.host_to_device).
    While capturing, the values are written into the pinned slot for `key` and the upload reads
    that address, which is stable and re-readable across replays.
    """
    if isinstance(values, torch.Tensor):
        source = values if values.dtype == dtype else values.to(dtype)
        numel = source.numel()
    else:
        source = torch.tensor(list(values), dtype = dtype)   # host->host: never a CUDA operand
        numel = source.numel()
    if not _capturing():
        return host_to_device(source, device)
    view = pinned_stage(key, numel, dtype)[:numel]
    view.copy_(source.reshape(-1))
    return host_to_device(view, device)


buffered_aranges = {}
def buffered_arange(r: int, device: torch.device):
    if r not in buffered_aranges:
        buffered_aranges[r] = torch.arange(r)
    return get_for_device(buffered_aranges, r, device)

def buffered_interleaved_arange(r: int, k: int, device: torch.device):
    if (r, k) not in buffered_aranges:
        buffered_aranges[(r, k)] = torch.arange(r).repeat_interleave(k)
    return get_for_device(buffered_aranges, (r, k), device)


def to2(
    x: torch.Tensor,
    dtype1: torch.dtype | None,
    dtype2: torch.dtype | None = None
):
    if dtype1 is not None:
        x = x.to(dtype1)
    elif dtype2 is not None:
        x = x.to(dtype2)
    return x


def save_tensor_image(
    t: torch.Tensor,
    path: str,
):
    import matplotlib.cm as cm
    from PIL import Image

    t = t.detach().to("cpu", copy = True).float()

    k = 3
    _, sigma = t.mean(), t.std()
    lo, hi = -k * sigma, k * sigma
    t.clamp_(lo, hi)
    t -= lo
    t /= (hi - lo + 1e-8)

    rgba = cm.get_cmap("berlin")(t.numpy())
    rgb8 = (rgba[..., :3] * 255).astype("uint8")
    im = Image.fromarray(rgb8)
    im.save(path)


class GTensorCache:
    """
    Kept per-device tensors shared between modules, for SMALL decode-class buffers: a decode step is often CPU-bound,
    and reusing a buffer skips torch.empty. Anything sized by a prefill chunk or the context belongs to torch's
    caching allocator instead (which shares memory between modules just as well, and gives it back): a kept entry
    pins its VRAM for the life of the process. get_scratch() applies that rule for workspaces whose size follows a
    runtime row count.
    """

    # Row count up to which get_scratch() keeps a workspace (decode, MTP verify, small batches)
    SCRATCH_STATIC_ROWS = 32

    def __init__(self):
        self.cache = {}
        self._slice_cache = {}
        self.gen = 0

    def _empty(self, shape, dtype, device) -> torch.Tensor:
        """
        Allocate one tensor for this cache. Every tensor the cache hands out is created here, so the
        allocator contract lives in one place: allocation runs with InferenceMode disabled. Model load
        probes (e.g. the autosplit dummy forward) run inside torch.inference_mode(), and an inference
        tensor kept as a cache entry raises on the first in-place write outside the pass. Outside a
        pass the flag is a no-op, so eager and graph-capture allocation behave as a plain torch.empty;
        capture-time callers get a fresh tensor that is never entered into the cache (see get()).
        """
        with torch.inference_mode(False):
            return torch.empty(shape, dtype = dtype, device = device)

    def make_key(self, device, shape, dtype, x):
        # Tuple key instead of an f-string: building the key string per call measured hot in
        # profiling; hashing a tuple skips the string build and keeps injectivity unchanged.
        return (torch.device(device), tuple(shape), dtype, x)

    def get(self, device, shape, dtype, x = ""):
        # Never keep a capture-time allocation: it lives in the graph's private pool, so the entry
        # would outlive its own storage and be handed to later eager callers (see _capturing)
        if _capturing():
            return self._empty(shape, dtype, device)
        key = self.make_key(device, shape, dtype, x)
        if key not in self.cache:
            refc, v = (0, self._empty(shape, dtype, device))
        else:
            refc, v = self.cache[key]
        self.cache[key] = (refc + 1, v)
        return v

    def get_bucketed(self, device, numel, dtype, x = ""):
        """Flat backing rounded up to the next power of two, sliced to numel. For workspaces
        whose size is parameterized by a runtime shape (batch size, query length, split
        count): nearby sizes share one kept entry instead of ratcheting a new allocation per
        distinct size, and the total kept per tag is bounded by 2x the largest use."""
        nb = 1 << max(numel - 1, 0).bit_length()
        if numel == nb:
            return self.get(device, (nb,), dtype, x)
        # Memoise the sliced view too: slicing per call would build a fresh tensor every time.
        key = (torch.device(device), nb, dtype, x, numel)
        sl = self._slice_cache.get(key)
        if sl is None:
            sl = self.get(device, (nb,), dtype, x)[:numel]
            self._slice_cache[key] = sl
        return sl

    def get_scratch(self, device, numel, dtype, x, rows: int, static_rows: int | None = None):
        """Flat workspace of numel elements for one call processing `rows` rows. Decode-class calls (rows up to
        static_rows, default SCRATCH_STATIC_ROWS) take a kept bucketed backing (get_bucketed); larger calls allocate
        through the caching allocator, rounded up to a power of two so the freed block is reused across chunk sizes
        and context lengths instead of one segment being cached per size. Must not be used for buffers a CUDA graph
        captures (those have to stay static at any size)"""
        if rows <= (self.SCRATCH_STATIC_ROWS if static_rows is None else static_rows):
            return self.get_bucketed(device, numel, dtype, x)
        nb = 1 << max(numel - 1, 0).bit_length()
        return self._empty((nb,), dtype, device)[:numel]

    # def drop(self, device, shape, dtype, x = ""):
    #     key = self.make_key(device, shape, dtype, x)
    #     refc, v = self.cache[key]
    #     if refc == 1:
    #         del self.cache[key]
    #     else:
    #         self.cache[key] = (refc - 1, v)

    def drop_all(self):
        self.cache.clear()
        self.gen += 1

g_tensor_cache = GTensorCache()
