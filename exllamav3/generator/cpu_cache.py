from __future__ import annotations
import heapq
import logging
import os
import threading
import time
import numpy as np
import torch
from collections import deque
from ..constants import PAGE_SIZE
from ..ext import exllamav3_ext as ext
from ..util.pinned_arena import PinnedArena

# Promotion flag bank: one cache line per slot, as in the CPU MoE handoff's flag words (moe_handoff.h). The
# reader publishes the slot's promotion sequence in it once the slab holds the page, and a restore that was
# ordered while the read was still running waits on it as a stream memory operation. 32-bit cells because
# CUDA's cuStreamWaitValue32 compares them cyclically, which is exact across a wrap.
FLAG_LINE = 64
FLAG_CELLS = FLAG_LINE // 4

logger = logging.getLogger(__name__)


def _xpool_reclaim_enabled() -> bool:
    return os.environ.get("EXL3_XPOOL_RECLAIM", "0") != "0"


def _dual_stream_dma_enabled() -> bool:
    return os.environ.get("EXL3_DUAL_STREAM_DMA", "0") != "0"


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


class CPUPageCache:
    """
    Second-tier page cache in pinned system memory.

    Stores complete, hashed K/V pages evicted from the GPU page cache, keyed by the same chained page hash the
    PageTable uses. Each entry occupies one fixed-size slot holding the concatenated per-layer cache state of one
    page across all attached caches (main and draft cache, so restored pages remain valid for speculative
    decoding). Pages are pushed when PageTable.evict repurposes them and restored during allocation whenever a
    missing page hash is found here, replacing a prefill pass over the page with one host-to-device copy per
    layer tensor.

    All transfers are enqueued on each cache tensor's current stream. Pushes are therefore ordered before
    anything that could overwrite the dying page, restores are ordered before any kernel that could read the
    restored page, and slot recycling is race-free because a given byte range of a slot only ever moves over the
    stream of its fixed segment device.

    Eviction mirrors the GPU tier's policy: orphaned chains first, then whole trees, least recently used root
    first, pruned tail-first. A chain whose parent page is still live in the GPU page table counts as rooted.
    The order is consumed as a snapshot and rebuilt after at most max(64, max_slots/8) evictions, so recency
    updates between rebuilds are approximated.

    With a disk tier attached (DiskPageCache) every stored page is also queued for writing from its slot, and
    pages found on disk are promoted into a slot (asynchronously by the enqueue-time prefetch, synchronously by
    promote()) and then restored as any other entry. A promotion still in flight is consumed in stream order:
    the reader publishes the slot's sequence number in a device-addressable flag line when its bytes have
    landed, and fetch() puts a wait for that line on the current stream before the host-to-device copies, so
    the request thread keeps walking instead of sitting on the promotion's Event. The flag line has to be
    page-locked memory for the stream to be able to wait on it at all; where it is not, and on a slot with a part
    in the tensor-parallel ranks (which lands on a rank-side worker queue this process can only poll through
    marker files), fetch() falls back to waiting on the Event. A slot with a write or a read in flight is
    passed over by eviction.
    """

    def __init__(
        self,
        caches: list,
        max_size: int,
    ):
        """
        :param caches:
            List of Cache objects whose paged layers make up one page image, i.e. [cache] or
            [cache, draft_cache]. The model must be loaded (cache tensors allocated). Each cache names its
            own model, which is what the dispatch follows: in tensor-parallel mode the cache is sharded
            across worker processes and the main process holds no tensors to copy from, so this object keeps
            only the slot table and the eviction policy and every transfer is dispatched per rank. A slot
            index means the same page image on every rank, and the budget counts whole pages across all of
            them

        :param max_size:
            Capacity in bytes of pinned system memory, committed and locked up front as one arena (per rank
            in tensor-parallel mode), so the budget is what the tier occupies and a host that cannot hold it
            fails here rather than during generation
        """

        # A draft cache belongs to the draft model, with its own workers and its own view of which cache ids
        # exist, so caches are grouped by owning model and each group is dispatched separately. Grouping is by
        # identity rather than by id() so that a model whose object is recreated is never conflated with the
        # old one.
        tp_groups = {}
        local_caches = []
        for cache in caches:
            cache_model = getattr(cache, "model", None)
            if cache_model is not None and cache_model.loaded_tp:
                group = tp_groups.setdefault(id(cache_model), (cache_model, []))
                group[1].append(id(cache))
            else:
                local_caches.append(cache)

        self.tp_groups = list(tp_groups.values())
        self.tp = bool(self.tp_groups)

        # The two are not exclusive: a model can be TP while its MTP draft model, being one layer, is not, in
        # which case a slot has a local slab for the draft cache and per-rank buffers for the main one. Both
        # halves are keyed by the same slot index, so a page is stored and restored as one image either way.
        #
        # Segment table: one entry per paged local cache tensor. Every cache tensor is page-major, so one page
        # is the contiguous slice tensor[page_index]. TP caches have no entry here, since their tensors live in
        # the workers and the ranks hold the host buffers themselves.
        self.segments = []
        offset = 0
        for cache in local_caches:
            for layer in cache.layers.values():
                for t in layer.get_tensors():
                    if t is None:
                        continue
                    assert t.device.type == "cuda", \
                        "Cannot build CPU page cache tier before the model (and its cache tensors) are loaded."
                    page_shape = tuple(t.shape[1:])
                    nbytes = t[0].numel() * t.element_size()
                    self.segments.append((t, offset, page_shape, t.dtype))
                    offset = _align(offset + nbytes, 256)

        # Size of this process's half of a slot, which is what a slab has to hold
        self.slab_size = _align(offset, 4096) if self.segments else 0

        tp_bytes = 0
        for cache_model, cache_ids in self.tp_groups:
            tp_bytes += cache_model.tp_cpu_cache_init(cache_ids)
        assert offset or tp_bytes, "No paged cache layers to attach CPU page cache tier to."

        # A whole page image, across every rank and this process, which is what the budget is spent in
        self.slot_size = _align(offset + tp_bytes, 4096)
        self.max_slots = int(max_size) // self.slot_size
        assert self.max_slots >= 2, \
            f"CPU page cache of {max_size} bytes is smaller than two pages ({self.slot_size} bytes per page)."

        for cache_model, cache_ids in self.tp_groups:
            cache_model.tp_cpu_cache_init(cache_ids, self.max_slots)

        self.pagetable = None
        self.disk_tier = None
        self._devices = sorted({t.device for t, _, _, _ in self.segments}, key = str)

        # phash -> {slot, prev_hash, access_serial, tokens, pending (Event of a promotion in flight, else
        # None), failed (a promotion that found no readable file)}
        self.entries = {}
        self.slot_views = []
        self.free_slots = deque()
        # slot -> events recorded after the last stream copies into or out of its slab. Slab bytes otherwise only
        # move on the segment devices' streams, which orders them; a disk promotion writes the slab from a host
        # thread and has to wait for these first
        self.slot_events = {}
        # Slots whose page image is confirmed flushed to disk (XPool reclaim candidates)
        self.disk_synced: set[int] = set()
        self._disk_sync_lock = threading.Lock()
        # Per-device dedicated high-priority DMA streams and sync events for pinned->GPU restores
        self._dma_streams: dict[int, torch.cuda.Stream] = {}
        self._dma_pre_events: dict[int, torch.cuda.Event] = {}
        self._dma_post_events: dict[int, torch.cuda.Event] = {}
        # Slots handed out so far. In TP mode this is the only record the main process keeps of them, since the
        # buffers themselves belong to the ranks
        self.num_slots = 0

        # Eviction order snapshot
        self._order = deque()
        self._order_pops = 0
        self._order_rebuild = max(64, self.max_slots // 8)

        self.metrics = {
            "pushes": 0,        # pages copied to the tier on GPU eviction
            "dedup_hits": 0,    # pushes skipped because the page was already stored
            "restores": 0,      # pages copied back into the GPU cache at allocation
            "evictions": 0,     # tier entries dropped to make room
            "promotions": 0,    # pages brought in from the disk tier
            "promotion_failures": 0,
            "gated_restores": 0,    # restores ordered onto the stream over a promotion still reading
            "restore_waits": 0,     # of those, the ones settle_restores still had to wait for
        }
        # Telemetry state: the counter snapshot and the wall clock of the last emitted line
        self._rs_last = dict(self.metrics)
        self._rs_ts = 0.0

        # This process's half of every slot: slot i is the slab_size bytes at i * slab_size. Each rank holds
        # the same for its own shard, so there is nothing to allocate here for a cache that is entirely TP.
        self.arena = None
        if self.segments:
            self.arena = PinnedArena(self.max_slots * self.slab_size, "CPU page cache")

        # Promotion flags: one line per slot, then one line for the wait's abort cell. Written by the reader
        # thread when the page's bytes are in the slab, read by the stream the restore was ordered onto. A
        # slot with a part in the ranks is not gated: that part lands on a rank-side worker queue whose
        # completion this process learns about from marker files, which no stream here can wait on.
        self.promo_flags = None
        self.flag_words = None
        self.flags_dev_ptr = 0
        self.abort_dev_ptr = 0
        self.gate_ok = False
        self._promo_seq = 0
        self._gated = []   # (phash, entry, apply) of restores ordered while their promotion was reading
        if self.segments and not self.tp:
            self.promo_flags = PinnedArena((self.max_slots + 1) * FLAG_LINE, "CPU page cache promotion flags",
                                           mapped = True)
            self.flag_words = np.frombuffer(self.promo_flags.map, dtype = np.uint32)
            self.gate_ok = self.promo_flags.pinned
            if self.gate_ok:
                try:
                    # The host pointer is not a device pointer under WDDM, so take the alias the driver
                    # hands out for the registered region, as the CPU MoE handoff does for its flags
                    self.flags_dev_ptr = ext.cuda_host_get_device_pointer(self.promo_flags.ptr)
                    self.abort_dev_ptr = self.flags_dev_ptr + self.max_slots * FLAG_LINE
                except Exception:
                    self.gate_ok = False


    def attach(self, pagetable):
        self.pagetable = pagetable
        if self.disk_tier is not None:
            self.disk_tier.attach(pagetable)


    def attach_disk(self, disk_tier):
        self.disk_tier = disk_tier
        disk_tier.attach(self.pagetable)


    def slab_view(self, slot: int) -> torch.Tensor | None:
        """This process's slab of a slot as a flat uint8 tensor (pinned); None when every cache is
        tensor-parallel and the slabs live in the ranks"""
        if self.arena is None:
            return None
        base = slot * self.slab_size
        return self.arena.tensor[base : base + self.slab_size]


    def _busy(self, phash: bytes, e: dict) -> bool:
        """A slot whose contents are still being read from disk or written to it must not be recycled"""
        pending = e.get("pending")
        if pending is not None and not pending.is_set():
            return True
        return self.disk_tier is not None and phash in self.disk_tier.pending_pages


    def __contains__(self, phash: bytes):
        return phash in self.entries


    def __len__(self):
        return len(self.entries)


    def _make_views(self, slot: int):
        base = slot * self.slab_size
        views = []
        for t, offset, page_shape, dtype in self.segments:
            nbytes = t[0].numel() * t.element_size()
            views.append(self.arena.tensor[base + offset : base + offset + nbytes].view(dtype).view(page_shape))
        return views


    def _new_slot(self, protect: set | None):
        """
        Index of a slot to write into: a recycled one, a fresh one while the budget allows, or the eviction
        candidate. The index is the whole identity of a slot: it is the position of the slot's slab in this
        process's arena and in every rank's.
        """

        if self.free_slots:
            return self.free_slots.popleft()
        if self.num_slots >= self.max_slots:
            return self._evict_one(protect)

        if self.segments:
            self.slot_views.append(self._make_views(self.num_slots))

        self.num_slots += 1
        return self.num_slots - 1


    def mark_disk_synced(self, phash: bytes):
        """Mark the slot holding phash as flushed to disk."""
        with self._disk_sync_lock:
            e = self.entries.get(phash)
            if e is not None:
                e["disk_synced"] = True
                self.disk_synced.add(e["slot"])

    def unmark_disk_synced(self, phash: bytes):
        """Clear disk-synced state for phash when dropped from the disk tier."""
        with self._disk_sync_lock:
            e = self.entries.get(phash)
            if e is not None:
                e["disk_synced"] = False
                self.disk_synced.discard(e["slot"])

    def _get_dma_stream(self, dev: torch.device):
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        s = self._dma_streams.get(idx)
        if s is None:
            s = torch.cuda.Stream(device = dev, priority = -1)
            self._dma_streams[idx] = s
            self._dma_pre_events[idx] = torch.cuda.Event()
            self._dma_post_events[idx] = torch.cuda.Event()
        return s, self._dma_pre_events[idx], self._dma_post_events[idx]

    def _reclaim_disk_synced(self, protect: set | None) -> int | None:
        if not self._order or self._order_pops >= self._order_rebuild:
            self._build_order()
        with self._disk_sync_lock:
            has_synced = bool(self.disk_synced)
        if not has_synced:
            return None
        for h in self._order:
            if protect and h in protect:
                continue
            e = self.entries.get(h)
            if e is None or self._busy(h, e):
                continue
            with self._disk_sync_lock:
                if e.get("disk_synced") and e["slot"] in self.disk_synced:
                    e = self.entries.pop(h, None)
                    if e is not None:
                        self.disk_synced.discard(e["slot"])
                        self._order_pops += 1
                        self.metrics["evictions"] += 1
                        return e["slot"]
        return None

    def _evict_one(self, protect: set | None):
        assert self.entries, "CPU page cache has no entries to evict (logic error)"
        if _xpool_reclaim_enabled():
            reclaimed = self._reclaim_disk_synced(protect)
            if reclaimed is not None:
                return reclaimed
        # Entries claimed by the allocation in progress (a restore protects every page of the chain it is
        # bringing back, hundreds of pages on a long prompt) are passed over and requeued; they are only
        # taken once every entry has been deferred, i.e. everything is protected. A deferral does not count
        # as an order pop. Pops are consumed entries only, so one call walks past the whole protected run in
        # a single pass and reaches the first unprotected candidate
        deferred = 0
        while True:
            if not self._order or self._order_pops >= self._order_rebuild:
                self._build_order()
                deferred = 0
            h = self._order.popleft()
            e = self.entries.get(h)
            if e is not None and ((protect and h in protect) or self._busy(h, e)) and deferred < len(self.entries):
                self._order.append(h)
                deferred += 1
                continue
            self._order_pops += 1
            with self._disk_sync_lock:
                e = self.entries.pop(h, None)
                if e is not None:
                    self.disk_synced.discard(e["slot"])
            if e is not None:
                if self._busy(h, e):
                    # Everything is busy or protected and this slot's bytes are still in use: wait the
                    # transfer out rather than hand out a slot something is reading or writing
                    pending = e.get("pending")
                    if pending is not None:
                        pending.wait()
                    if self.disk_tier is not None and h in self.disk_tier.pending_pages:
                        self.disk_tier.flush()
                self.metrics["evictions"] += 1
                return e["slot"]


    def _build_order(self):
        """
        Snapshot of the eviction order over current entries; see class docstring.
        """
        entries = self.entries
        children = {h: [] for h in entries}
        roots = []
        orphan_roots = []
        pt = self.pagetable
        for h, e in entries.items():
            ph = e["prev_hash"]
            if ph is not None and ph in children:
                children[ph].append(h)
            elif ph is None or (pt is not None and pt.get_live_page(ph) is not None):
                roots.append(h)
            else:
                orphan_roots.append(h)

        order = []
        def prune(root):
            remaining = {}
            heap = []
            stack = [root]
            while stack:
                h = stack.pop()
                n = len(children[h])
                remaining[h] = n
                if n == 0:
                    e = entries[h]
                    heapq.heappush(heap, (e["access_serial"], e["slot"], h))
                stack.extend(children[h])
            while heap:
                _, _, h = heapq.heappop(heap)
                order.append(h)
                ph = entries[h]["prev_hash"]
                if ph is not None and ph in remaining:
                    remaining[ph] -= 1
                    if remaining[ph] == 0:
                        e = entries[ph]
                        heapq.heappush(heap, (e["access_serial"], e["slot"], ph))

        serial = lambda h: entries[h]["access_serial"]
        for root in sorted(orphan_roots, key = serial):
            prune(root)
        for root in sorted(roots, key = serial):
            prune(root)

        self._order = deque(order)
        self._order_pops = 0


    def store(self, page, serial: int, protect: set | None = None, persist: bool = True):
        """
        Copy a dying page's cache state into the tier (device-to-host, async on the current stream). Duplicate
        hashes only refresh the entry's recency. With persist = False the page only enters this tier: a caller
        that must not evict a resident disk entry (the idle flush at its budget) keeps the RAM copy but
        leaves the write-through alone.
        """
        e = self.entries.get(page.phash)
        if e is not None:
            e["access_serial"] = serial
            self.metrics["dedup_hits"] += 1
            return
        slot = self._new_slot(protect)
        with self._disk_sync_lock:
            self.disk_synced.discard(slot)
        for v, (t, _, _, _) in zip(self.slot_views[slot] if self.segments else (), self.segments):
            v.copy_(t[page.page_index], non_blocking = True)
        if self.tp:
            # Each rank copies its own shard of the page
            for m, ids in self.tp_groups:
                m.tp_cpu_cache_store(ids, slot, page.page_index)
        tokens = page.sequence.clone()
        already_on_disk = self.disk_tier is not None and self.disk_tier.has_page(page.phash)
        with self._disk_sync_lock:
            self.entries[page.phash] = {
                "slot": slot,
                "prev_hash": page.prev_hash,
                "access_serial": serial,
                "tokens": tokens,
                "pending": None,
                "disk_synced": already_on_disk,
            }
            if already_on_disk:
                self.disk_synced.add(slot)
        self.metrics["pushes"] += 1
        if self.disk_tier is not None and persist:
            events = self._copy_events()
            self.slot_events[slot] = events
            # Write-through: the writer waits for the copies above before it reads the slab
            self.disk_tier.write_page(page.phash, page.prev_hash, tokens, slot, events, page.persistable)


    def _copy_events(self) -> list:
        """Events recorded on the current stream of every device a slot's segments come from"""
        events = []
        for dev in self._devices:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
            events.append(ev)
        return events


    def begin_promote(self, phash: bytes, serial: int, protect: set | None = None) -> dict | None:
        """
        Start bringing a page from the disk tier into a slot: the entry exists from here on (so the hash is
        found by `in` and by the chain walks) with its promotion event pending until the read completes;
        fetch() orders the consuming stream behind that completion instead of waiting on it. Returns the
        entry, or None if the page is not on disk.
        """
        e = self.entries.get(phash)
        if e is not None:
            return e
        disk = self.disk_tier
        if disk is None or not disk.has_page(phash):
            return None
        slot = self._new_slot(protect)
        with self._disk_sync_lock:
            self.disk_synced.discard(slot)
        self._promo_seq = (self._promo_seq + 1) & 0xFFFFFFFF
        e = {
            "slot": slot,
            "prev_hash": disk.page_prev_hash(phash),
            "access_serial": serial,
            "tokens": None,
            "pending": threading.Event(),
            "failed": False,
            "from_disk": True,
            "disk_synced": False,
            # Sequence the reader publishes in the slot's flag line when the bytes have landed, and the set
            # of devices whose current stream already waits on it. The line is per slot but only one
            # promotion occupies it at a time (a busy slot is passed over by eviction), so a rising sequence
            # cannot be confused with an older one.
            "seq": self._promo_seq,
            "gated": set(),
        }
        self.entries[phash] = e

        def done(tokens):
            if tokens is None:
                e["failed"] = True
            else:
                e["tokens"] = tokens
                with self._disk_sync_lock:
                    if self.entries.get(phash) is e:
                        e["disk_synced"] = True
                        self.disk_synced.add(slot)
            # Publish the bytes, then the flag that releases the waits on them. A failed read publishes too:
            # whatever the reader left in the slab is then copied to the pages that were gated on it, and
            # settle_restores leaves those pages to prefill instead of counting them as cached.
            if self.gate_ok:
                self.flag_words[slot * FLAG_CELLS] = e["seq"]
            e["pending"].set()

        # The slot's previous tenant may still have copies in flight on the streams (a restore of it enqueued
        # by an earlier allocation, or its own store); the reader waits for them before writing the slab
        disk.submit_promotion(phash, slot, done, self.slot_events.pop(slot, []))
        self.metrics["promotions"] += 1
        return e


    def promote(self, phash: bytes, serial: int, protect: set | None = None) -> dict | None:
        """Bring a page from the disk tier into a slot and wait for it; None if it is not on disk or the file
        turned out unreadable. The synchronous form of a promotion: an allocation that would rather keep
        walking calls begin_promote and lets fetch() order the restore onto the stream."""
        e = self.begin_promote(phash, serial, protect)
        if e is None:
            return None
        if e["pending"] is not None:
            e["pending"].wait()
        if e.get("failed"):
            self._drop_failed(phash, e)
            return None
        return e


    def _drop_failed(self, phash: bytes, e: dict):
        with self._disk_sync_lock:
            if self.entries.get(phash) is e:
                del self.entries[phash]
                self.disk_synced.discard(e["slot"])
                self.free_slots.append(e["slot"])
        self.metrics["promotion_failures"] += 1


    def fetch(self, phash: bytes, page_index: int, serial: int, apply = None) -> dict | None:
        """
        Copy a stored page back into the GPU cache at page_index (host-to-device, async on the current stream).
        The entry remains in the tier; the restored copy may well be evicted again before this one goes stale.
        Returns the entry so the caller can restore page metadata (token IDs), or None when the entry was a
        promotion from disk that failed (the page is then left to prefill).

        A promotion still reading is not waited for: the copies go onto the stream behind a wait on the
        slot's promotion flag, which is what makes them read the slab only after the reader has finished
        writing it. Nothing on that stream runs before them, so the walk keeps issuing the rest of the
        allocation while the disk is still busy. Such a restore has no page metadata yet (the token ids come
        with the read), so `apply` is not run here but queued for settle_restores(), which the allocation walk
        calls at its end. Without `apply`, the caller attaches the metadata itself and the gated restore is
        simply ordered onto the stream.
        """
        e = self.entries[phash]
        pending = e.get("pending")
        if pending is not None and not pending.is_set():
            if not self.gate_ok:
                # No device-addressable flag line to order the copies behind (pageable host memory), or a
                # slot whose completion is decided in the ranks: wait for the read here
                pending.wait()
                if e.get("failed"):
                    self._drop_failed(phash, e)
                    return None
            else:
                e["access_serial"] = serial
                self._gate_stream(e)
                self._issue_restore(e, page_index)
                self.metrics["gated_restores"] += 1
                if apply is not None:
                    self._gated.append((phash, e, apply))
                return e
        elif pending is not None and e.get("failed"):
            self._drop_failed(phash, e)
            return None
        e["access_serial"] = serial
        if self.disk_tier is not None:
            # The slot served the page instead of the disk: tell the disk tier, whose own recency the read
            # paths are the only other thing that moves
            self.disk_tier.note_hit(phash)
        self._issue_restore(e, page_index)
        if apply is not None:
            apply(e)
        return e


    def _issue_restore(self, e: dict, page_index: int):
        """Enqueue one slot's slab onto the cache page, then record the stream events the slot's next tenant
        has to wait for before it writes the slab again"""
        if self.segments:
            views = self.slot_views[e["slot"]]
            if _dual_stream_dma_enabled():
                by_dev: dict[int, list] = {}
                for v, (t, _, _, _) in zip(views, self.segments):
                    d = t.device
                    idx = d.index if d.index is not None else 0
                    by_dev.setdefault(idx, []).append((v, t))
                for idx, pairs in by_dev.items():
                    dev = pairs[0][1].device
                    with torch.cuda.device(dev):
                        if torch.cuda.is_current_stream_capturing():
                            for v, t in pairs:
                                t[page_index].copy_(v, non_blocking = True)
                        else:
                            comp_stream = torch.cuda.current_stream(dev)
                            dma_stream, pre_ev, post_ev = self._get_dma_stream(dev)
                            pre_ev.record(comp_stream)
                            dma_stream.wait_event(pre_ev)
                            with torch.cuda.stream(dma_stream):
                                for v, t in pairs:
                                    t[page_index].copy_(v, non_blocking = True)
                            post_ev.record(dma_stream)
                            comp_stream.wait_event(post_ev)
            else:
                for v, (t, _, _, _) in zip(views, self.segments):
                    t[page_index].copy_(v, non_blocking = True)
        for m, ids in self.tp_groups:
            m.tp_cpu_cache_fetch(ids, e["slot"], page_index)
        if self.disk_tier is not None:
            self.slot_events[e["slot"]] = self._copy_events()
        self.metrics["restores"] += 1


    def _gate_stream(self, e: dict):
        """
        Order the current stream of every device the slot's segments sit on behind the promotion's flag line.
        This is the same stream memory operation the CPU MoE handoff waits on, with its spin-kernel fallback
        inside the call: no host synchronization, no query, nothing that a stream capture could trip over.
        Issued once per device per promotion, because everything the walk submits later on that stream is
        already behind the first one.
        """
        line = e["slot"] * FLAG_LINE
        seq = e["seq"]
        for dev in self._devices:
            if dev.index in e["gated"]:
                continue
            with torch.cuda.device(dev):
                ext.exl3_moe_flag_wait(self.flags_dev_ptr + line, seq, self.abort_dev_ptr)
            e["gated"].add(dev.index)


    def _log_restore_stats(self):
        """
        [CACHE] witness: whether a restore was gated onto the stream or parked the request thread is a
        claim about two counters, and a silent metric is unfalsifiable. Emits only when a counter moved, on a
        60 s wall-clock floor: a per-walk divisor would tie the line's rate to engine
        speed and hand back part of every win.
        """
        m = self.metrics
        if m == self._rs_last:
            return
        now = time.monotonic()
        if now - self._rs_ts < 60.0:
            return
        self._rs_ts = now
        self._rs_last = dict(m)
        logger.info("[CACHE] restorestats {}".format({k: m[k] for k in (
            "gated_restores", "restore_waits", "promotions", "promotion_failures", "restores", "evictions")}))


    def settle_restores(self):
        """
        Run the metadata step of the restores that fetch() ordered onto the stream while their promotion was
        still reading, and drop the entries whose file turned out unreadable (only the checksum over the
        whole image can tell that, which is why the walk could not know it earlier). Call this once at the
        end of an allocation walk, before its pages are counted as cached: it is the one point where waiting
        for a read is still honest, and it costs only the tail of a read that had the whole walk to overlap.
        A page whose promotion failed keeps kv_position 0, so prefill writes it as if the tier had missed.
        """
        self._log_restore_stats()
        if not self._gated:
            return
        for phash, e, apply in self._gated:
            pending = e.get("pending")
            if pending is not None and not pending.is_set():
                self.metrics["restore_waits"] += 1
                pending.wait()
            if e.get("failed"):
                self._drop_failed(phash, e)
            else:
                apply(e)
        self._gated.clear()

    def close(self):
        """
        Drop the cache tensor references and return the pinned memory to the OS. Optional: the same happens
        when the tier is garbage collected, this just makes it deterministic.
        """
        self.slot_views = []
        if self.arena is not None:
            self.arena.close()
            self.arena = None
        if self.promo_flags is not None:
            # Release any stream still waiting on a promotion this tier is dropping, so the unregister
            # sync below cannot be left waiting on a read nobody will finish
            for e in self.entries.values():
                pending = e.get("pending")
                if pending is not None and not pending.is_set():
                    self.flag_words[e["slot"] * FLAG_CELLS] = e["seq"]
            self.flag_words = None
            self.promo_flags.close()
            self.promo_flags = None
        self.gate_ok = False
        self._gated.clear()
        self.segments = []
        with self._disk_sync_lock:
            self.entries = {}
            self.disk_synced.clear()
        self.free_slots.clear()
        self.slot_events = {}
        self._dma_streams.clear()
        self._dma_pre_events.clear()
        self._dma_post_events.clear()
        self.num_slots = 0
        self.pagetable = None
        self.disk_tier = None
