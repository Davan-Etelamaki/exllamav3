"""
End-of-prefill rolling checkpoint must not run the stash copy on the serving thread.

Static trace (2026-12-04): Job.update_rolling_checkpoint called pipeline_flush() and then
recurrent_state.stash() inline, so at the prefill→decode boundary the per-layer GPU→host
checkpoint copies (multi-MiB at long contexts) serialized on the thread that serves tokens,
and the premature drain also pushed other jobs' checkpoint stashes onto
RecurrentCache._insert's synchronous branch. With a prefill pipeline available the rolling
stash must ride the existing deferral — PrefillPipeline.stash, the same call _insert uses
while the pipeline is busy — and drain at the pre-decode flush in Generator.iterate. With
no pipeline the synchronous path must remain byte-identical (toggle-off equivalence).

The deferred stash must also be settled before anything reads its buffers or returns them
to the host pool: RecurrentCache.recycle, drop/commit paths, and the rewind restore.

CPU-only: the pipeline, cache and recurrent state are fakes; no CUDA path is exercised.
"""

import pytest

from exllamav3.generator.job import Job
from exllamav3.cache.recurrent import RecurrentCache

pytestmark = pytest.mark.nogpu

PAGE = 256
BLOB = b"recurrent-state-bytes-at-boundary"


class FakeSeq:
    def __init__(self, kv_position):
        self.kv_position = kv_position
        self.allocated_pages = []


class FakeState:
    """Stands in for PairedState: stash() is the synchronous serving-thread copy"""

    def __init__(self, position):
        self.position = position
        self.checkpoint_size = len(BLOB)
        self.sync_calls = 0

    def worker_side_copy(self):
        # What PrefillPipeline.stash's per-stage steps eventually run on a route worker
        return {"position": self.position, "checkpoint_size": self.checkpoint_size,
                "target": {"buf": BLOB}}

    def stash(self):
        self.sync_calls += 1
        return self.worker_side_copy()


class FakeGenerator:
    def __init__(self, pipeline, cache):
        self.pipeline = pipeline
        self.recurrent_cache = cache
        self.rolling_checkpoint = True


class StubJob(Job):
    """Job without __init__: only the attributes the rolling-checkpoint methods touch"""

    def __init__(self, generator, state, kv_position):
        self.generator = generator
        self.recurrent_state = state
        self.sequences = [FakeSeq(kv_position)]
        self.rolling_stash = None
        self.last_recurrent_checkpoint_pos = 0

    def is_prefill_done(self):
        return True

    def rolls_checkpoint(self):
        return True

    def page_anchor(self, position):
        return f"anchor-{position}".encode()


class FakePipeline:
    """Mirrors PrefillPipeline's stash/flush contract: stash returns a skeleton whose fills
    run when the item drains (flush); busy reports items still in flight"""

    def __init__(self):
        self.busy = False
        self.issued = False
        self.stash_calls = 0
        self.pending_stashes = set()
        self.failed_stashes = set()
        self.log = []
        self._fills = []

    def stash(self, state, owner):
        self.stash_calls += 1
        self.log.append("stash")
        stashed = {"position": state.position, "checkpoint_size": state.checkpoint_size,
                   "target": {"buf": None}}  # contents arrive on the worker, not the caller
        self.pending_stashes.add(id(stashed))
        self.issued = True
        def fill():
            filled = state.worker_side_copy()
            stashed["target"]["buf"] = filled["target"]["buf"]
            stashed["position"] = filled["position"]
            self.pending_stashes.discard(id(stashed))
        self._fills.append(fill)
        return stashed

    def flush(self):
        self.log.append("flush")
        fills, self._fills = self._fills, []
        for f in fills:
            f()
        self.issued = False


class FakeCache:
    """Stands in for RecurrentCache for the job-side bookkeeping; the REAL RecurrentCache
    methods are exercised separately where settle matters"""

    def __init__(self, pipeline = None):
        self.pipeline = pipeline
        self.max_size = 1 << 40
        self.log = []

    def recycle(self, stashed):
        if self.pipeline is not None:
            self.pipeline._settle(stashed)
        self.log.append("recycle")

    def adopt(self, key, stashed):
        self.log.append(("adopt", key))

    def put(self, key, state, owner = None):
        self.log.append(("put", key))


def make_job(pipeline):
    state = FakeState(position = PAGE * 4)  # 1024 tokens prefilled, on a page boundary
    cache = FakeCache(pipeline = pipeline)
    gen = FakeGenerator(pipeline, cache)
    return StubJob(gen, state, PAGE * 4), state, cache


def test_boundary_defers_when_pipeline_present():
    """The sabotage target: with a pipeline available, no synchronous stash on the caller"""
    pipeline = FakePipeline()
    pipeline.busy = False  # the trace's condition: pipeline NOT busy at the boundary
    job, state, _ = make_job(pipeline)
    job.update_rolling_checkpoint()
    assert state.sync_calls == 0, "sync serving-thread stash ran despite a pipeline"
    assert pipeline.stash_calls == 1
    assert job.rolling_stash is not None
    # position pinned to the boundary, not the at-issue lag of the state
    assert job.rolling_stash["position"] == PAGE * 4
    assert id(job.rolling_stash) in pipeline.pending_stashes
    # buffers not yet filled at issue — the copy is the worker's, drained before decode
    assert job.rolling_stash["target"]["buf"] is None


def test_drain_produces_same_bytes_as_sync_path():
    """Equivalence: the deferred stash, once settled, matches what the sync path records"""
    pipeline = FakePipeline()
    job, state, _ = make_job(pipeline)
    job.update_rolling_checkpoint()
    pipeline.flush()  # the pre-decode flush in Generator.iterate
    deferred = job.rolling_stash
    reference = state.stash()  # sync path result on the same underlying tensors
    assert deferred["target"]["buf"] == reference["target"]["buf"]
    assert deferred["position"] == reference["position"]
    assert deferred["checkpoint_size"] == reference["checkpoint_size"]


def test_pipeline_none_keeps_sync_path():
    """Toggle-off equivalence: no pipeline means the old flush+stash, unchanged"""
    job, state, _ = make_job(pipeline = None)
    job.update_rolling_checkpoint()
    assert state.sync_calls == 1
    assert job.rolling_stash is not None and job.rolling_stash["target"]["buf"] == BLOB


def test_drop_settles_before_recycle(monkeypatch):
    """A still-filling rolling stash must drain before its buffers return to the pool"""
    import exllamav3.cache.recurrent as rec
    pipeline = FakePipeline()
    cache = RecurrentCache.__new__(RecurrentCache)
    cache.pipeline = pipeline
    cache.model = type("M", (), {"loaded_tp": False})()
    gave = []
    monkeypatch.setattr(rec.host_pool, "give", lambda obj: gave.append(obj))
    job = StubJob(FakeGenerator(pipeline, cache), FakeState(PAGE * 4), PAGE * 4)
    job.update_rolling_checkpoint()
    job.drop_rolling_checkpoint()
    assert pipeline.log == ["stash", "flush", ], pipeline.log  # flush before the pool handback
    assert gave and gave[0] is not None
    assert gave[0]["target"]["buf"] == BLOB, "recycled while still filling"
    assert job.rolling_stash is None


def test_failed_deferred_rolling_stash_is_recycled_not_adopted():
    """An aborted pipeline item holds partial buffers: pool, not checkpoint"""
    pipeline = FakePipeline()
    cache = FakeCache(pipeline = None)
    job = StubJob(FakeGenerator(pipeline, cache), FakeState(PAGE * 4), PAGE * 4)
    job.update_rolling_checkpoint()
    rolling = job.rolling_stash
    job.recurrent_state = None  # the ending job releases its state before committing
    pipeline.pending_stashes.discard(id(rolling))
    pipeline.failed_stashes.add(id(rolling))  # simulate the item walking aborted
    job.commit_recurrent_checkpoint()
    assert ("adopt", job.page_anchor(PAGE * 4)) not in cache.log
    assert "recycle" in cache.log
    assert id(rolling) not in pipeline.failed_stashes
    assert job.rolling_stash is None


def test_commit_adopts_settled_rolling_stash():
    """The normal end-of-job path: the pre-commit flush settles it, then it is filed"""
    pipeline = FakePipeline()
    cache = FakeCache()
    job = StubJob(FakeGenerator(pipeline, cache), FakeState(PAGE * 4), PAGE * 4)
    job.update_rolling_checkpoint()
    job.recurrent_state = None  # the ending job releases its state before committing
    job.commit_recurrent_checkpoint()  # its own pipeline_flush drains first
    assert ("adopt", job.page_anchor(PAGE * 4)) in cache.log
    assert job.rolling_stash is None


def test_find_recurrent_stash_settles_before_restore():
    """The rewind restore reads buffers: find must drain a pending rolling stash first"""
    pipeline = FakePipeline()
    job, _, _ = make_job(pipeline)
    job.update_rolling_checkpoint()
    stashed = job.find_recurrent_stash(PAGE * 4)
    assert stashed is job.rolling_stash or stashed is None
    assert "flush" in pipeline.log, "restore path read a still-filling stash without draining"
