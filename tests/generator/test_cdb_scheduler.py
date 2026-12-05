"""Fence for the continuous-depth-batching scheduler core: exllamav3/cdb.

The model, priority rule and roofline follow arXiv:2608.09444v2 (§4.1, §4.3,
§5, App. B; quoted in the module docstrings). This suite checks our
implementation against those algorithms on CPU only.

CPU-only by construction: the package is loaded from its files under a
synthetic parent package, so this suite runs on an interpreter with neither
torch nor a GPU, and no package __init__ of the engine is executed.

Arms (a fence that has not been seen to fire is not trusted):
    test_sabotage_* load a poisoned copy of the source into a second synthetic
    package and assert that the corresponding behavioural check FAILS, proving
    the checks are armed on the real source, not vacuously green. The poison
    is asserted to have landed (the replaced text must have been found).
Positive control: every zero-expectation pairs a nonzero twin (core batches
ran, trace is non-empty, exit queue is non-empty).

Environment override used by check_cdb_scheduler.sh arms:
    EXL3_CDB_DIR   exllamav3/cdb directory to fence (default: the tree's)
"""
import importlib
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.nogpu

REPO_DIR = Path(__file__).resolve().parents[2]
CDB_DIR = Path(os.environ.get("EXL3_CDB_DIR") or REPO_DIR / "exllamav3" / "cdb")

if not (CDB_DIR / "scheduler.py").is_file():
    pytest.exit(f"cdb package not found: {CDB_DIR}", returncode=1)

# Keep the fenced source tree bytecode-free: poisoned copies must compile from
# their own sources, and the suite must not leave __pycache__ in the repo.
sys.dont_write_bytecode = True


def load_package(pkg_name: str, cdb_dir: Path) -> types.ModuleType:
    """Import the cdb files under a synthetic parent so intra-package
    relative imports resolve without executing exllamav3/__init__ (torch)."""
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(cdb_dir)]
    sys.modules[pkg_name] = pkg
    for name in ("queues", "roofline", "interfaces", "scheduler"):
        importlib.import_module(f"{pkg_name}.{name}")
    return sys.modules[pkg_name]


CDB = load_package("cdb_under_test", CDB_DIR)

CdbQueues = CDB.queues.CdbQueues
CdbScheduler = CDB.scheduler.CdbScheduler
SchedulerConfig = CDB.scheduler.SchedulerConfig
Stage = CDB.scheduler.Stage
LoopItem = CDB.queues.LoopItem
PromptItem = CDB.queues.PromptItem
recurrent_step_latency = CDB.roofline.recurrent_step_latency
saturation_batch = CDB.roofline.saturation_batch
step_latency_at_context = CDB.roofline.step_latency_at_context
decode_speedup_bound = CDB.roofline.decode_speedup_bound
e2e_speedup = CDB.roofline.e2e_speedup
refill_helps = CDB.roofline.refill_helps


class JobSpec:
    def __init__(self, job_id, max_new):
        self.job_id = job_id
        self.max_new_tokens = max_new
        self.emitted = 0


class FakeExecutor:
    """Deterministic stub: prelude/core pass items through; coda samples the
    next token (finished after max_new)."""

    def __init__(self, jobs):
        self.core_calls = []
        self.coda_sizes = []
        self._jobs = {j.job_id: j for j in jobs}

    def first_token_after_prefill(self, item):
        if item.max_new_tokens <= 0:
            return None
        return LoopItem(job_id=item.job_id)

    def prelude(self, items):
        return [LoopItem(job_id=i.job_id) for i in items]

    def core(self, items):
        self.core_calls.append(len(items))
        return items

    def coda(self, items):
        self.coda_sizes.append(len(items))
        out = []
        for i in items:
            j = self._jobs[i.job_id]
            j.emitted += 1
            if j.emitted >= j.max_new_tokens:
                i.finished = True
            else:
                out.append(i)
        return out


def _refill_run(cdb=CDB):
    """Refill run: 8 jobs x 4 tokens, every row exits at its 2nd core step."""
    cfg = cdb.scheduler.SchedulerConfig(max_seqs=8, min_free_slots=1,
                                        min_coda_batch=1, r_max=3, lookahead=True)
    q = cdb.queues.CdbQueues()
    jobs = [JobSpec(i, 4) for i in range(8)]
    for js in jobs:
        q.admit_prompt(cdb.queues.PromptItem(js.job_id, prompt_tokens=4,
                                             max_new_tokens=js.max_new_tokens))
    ex = FakeExecutor(jobs)
    sch = cdb.scheduler.CdbScheduler(cfg, q)
    core_batches = []
    for _ in range(40):
        if q.pending_total() == 0:
            break
        stage = sch.choose_stage()
        if stage is cdb.scheduler.Stage.CORE:
            b = q.take_recurrence_batch(cfg.max_seqs)
            exits = [i.depth + 1 >= 2 for i in b]
            sch.apply_gate(b, exits, step=0)
            core_batches.append(len(b))
            sch.last_stage = cdb.scheduler.Stage.CORE
            sch.trace.append(("core", len(q.q_r), len(q.q_c), len(q.q_pre)))
        else:
            sch.tick(ex)
    return q, sch, core_batches


_poison_seq = 0


def _poisoned_copy(old: str, new: str) -> types.ModuleType:
    """Copy the cdb sources to a temp dir, apply one exact string substitution
    (asserting it landed), import under a distinct synthetic package."""
    global _poison_seq
    _poison_seq += 1
    work = Path(tempfile.mkdtemp(prefix="cdb-poison-"))
    dst = work / "cdb"
    shutil.copytree(CDB_DIR, dst, ignore=shutil.ignore_patterns("__pycache__"))
    src = dst / "scheduler.py"
    text = src.read_text()
    assert old in text, f"poison target not found: {old!r}"
    src.write_text(text.replace(old, new, 1))
    pkg = load_package(f"cdb_poisoned_{_poison_seq}", dst)
    shutil.rmtree(work, ignore_errors=True)
    return pkg


# -- roofline (formulas verbatim from the paper; code ours) -------------------

def test_recurrent_step_latency_additive():
    t = recurrent_step_latency(delta=5.4e-3, gamma=1e-4, alpha_kv=2e-6, n_b=64, n_c=64 * 512)
    assert abs(t - (5.4e-3 + 64e-4 + 2e-6 * 64 * 512)) < 1e-12


def test_saturation_batch_falls_with_context():
    b128 = saturation_batch(5.4e-3, 1e-4, 2e-6, 128)
    b8192 = saturation_batch(5.4e-3, 1e-4, 2e-6, 8192)
    assert b128 > b8192 > 0


def test_eq4_matches_general_form():
    a = step_latency_at_context(5.4e-3, 1e-4, 2e-6, 64, 512)
    b = recurrent_step_latency(5.4e-3, 1e-4, 2e-6, 64, 64 * 512)
    assert abs(a - b) < 1e-15


def test_eq1_fully_looped_equals_ratio():
    assert abs(decode_speedup_bound(0.0, 1.0, 16, 4) - 4.0) < 1e-12


def test_eq1_boundary_cost_lowers_bound():
    assert decode_speedup_bound(0.5, 1.0, 16, 4) < decode_speedup_bound(0.0, 1.0, 16, 4)


def test_eq2_within_decode_bound():
    assert 1.0 < e2e_speedup(4.0, 0.5) <= 4.0


def test_refill_regime_flag():
    assert refill_helps(5.4e-3, 1e-4, 2e-6, 512, batch=1)
    assert not refill_helps(5.4e-3, 1e-4, 2e-6, 512,
                            batch=int(saturation_batch(5.4e-3, 1e-4, 2e-6, 128)) + 10)


# -- scheduler: refill keeps the recurrent batch topped up --------------------

def test_work_drains():
    q, _, _ = _refill_run()
    assert q.pending_total() == 0


def test_positive_control_cores_ran():
    _, _, core_batches = _refill_run()
    assert len(core_batches) > 0


def test_first_core_batch_full():
    _, _, core_batches = _refill_run()
    assert core_batches[0] == 8


def test_refill_tops_batch_back_up():
    _, _, core_batches = _refill_run()
    # A pure-shrink no-refill run leaves batches strictly decreasing to zero;
    # refill re-arms Q_R via coda+prelude, so a later core batch stays large.
    assert max(core_batches[1:]) >= 6


def test_trace_records_every_tick():
    _, sch, _ = _refill_run()
    assert len(sch.trace) > 0
    for row in sch.trace:
        assert len(row) == 4
        assert row[0] in {s.value for s in Stage}


# -- lookahead gate defers exit by one step (r -> r+2) -------------------------

def test_lookahead_row_stays_one_more_step():
    q = CdbQueues()
    it = LoopItem(job_id=99)
    q.q_r.append(it)
    sch = CdbScheduler(SchedulerConfig(min_coda_batch=1, r_max=8, lookahead=True), q)
    b = q.take_recurrence_batch(1)               # batch is taken before the gate applies
    sch.apply_gate(b, [True], step=0)            # gate fires at step 0
    assert it in q.q_r and it.exit_planned and not q.q_c


def test_lookahead_exit_applied_at_r_plus_2():
    q = CdbQueues()
    it = LoopItem(job_id=99)
    q.q_r.append(it)
    sch = CdbScheduler(SchedulerConfig(min_coda_batch=1, r_max=8, lookahead=True), q)
    sch.apply_gate(q.take_recurrence_batch(1), [True], step=0)
    sch.apply_gate(q.take_recurrence_batch(1), [False], step=1)
    assert q.q_c and q.q_c[0] is it


# -- no-refill mode: cohort drains, one batched coda ---------------------------

def test_no_refill_drains():
    q = CdbQueues()
    jobs = [JobSpec(200 + i, 1) for i in range(4)]
    for js in jobs:
        q.admit_prompt(PromptItem(js.job_id, prompt_tokens=1, max_new_tokens=1))
    sch = CdbScheduler(SchedulerConfig(max_seqs=4, min_free_slots=0, r_max=3), q)
    ex = FakeExecutor(jobs)
    sch.run_no_refill(ex)
    assert q.pending_total() == 0
    assert ex.coda_sizes == [4]                   # single batched coda of the full cohort


# -- sabotage arms: prove the fence fires --------------------------------------

def test_sabotage_coda_priority_threshold():
    """Poison: coda takes priority only above K (strict >) instead of at K.
    With min_coda_batch=1 and exactly 1 exit queued, choose_stage must NOT
    pick CODA — the armed check fails on the poisoned copy."""
    poisoned = _poisoned_copy("if len(self.q.q_c) >= cfg.min_coda_batch:",
                              "if len(self.q.q_c) > cfg.min_coda_batch:")
    q = poisoned.queues.CdbQueues()
    q.q_c.append(poisoned.queues.LoopItem(job_id=1))
    q.q_r.append(poisoned.queues.LoopItem(job_id=2))
    sch = poisoned.scheduler.CdbScheduler(
        poisoned.scheduler.SchedulerConfig(min_coda_batch=1), q)
    with pytest.raises(AssertionError):
        assert sch.choose_stage() is poisoned.scheduler.Stage.CODA
    # positive control: the real module picks CODA in the same state
    real = CdbScheduler(SchedulerConfig(min_coda_batch=1), _same_state())
    assert real.choose_stage() is Stage.CODA


def _same_state():
    q = CdbQueues()
    q.q_c.append(LoopItem(job_id=1))
    q.q_r.append(LoopItem(job_id=2))
    return q


def test_sabotage_lookahead_deferral():
    """Poison: apply the exit verdict immediately (r+1) instead of at r+2.
    The deferral check must fail on the poisoned copy."""
    poisoned = _poisoned_copy("if item.exit_planned or forced:",
                              "if will_exit or item.exit_planned or forced:")
    q = poisoned.queues.CdbQueues()
    it = poisoned.queues.LoopItem(job_id=99)
    q.q_r.append(it)
    sch = poisoned.scheduler.CdbScheduler(
        poisoned.scheduler.SchedulerConfig(min_coda_batch=1, r_max=8, lookahead=True), q)
    sch.apply_gate(q.take_recurrence_batch(1), [True], step=0)
    with pytest.raises(AssertionError):
        assert not q.q_c                        # real code keeps the row one step longer
    # positive control: the real module exits into q_c only at r+2
    q2 = CdbQueues()
    it2 = LoopItem(job_id=99)
    q2.q_r.append(it2)
    CdbScheduler(SchedulerConfig(min_coda_batch=1, r_max=8, lookahead=True), q2).apply_gate(
        q2.take_recurrence_batch(1), [True], step=0)
    assert q2.q_c == [] and it2 in q2.q_r and it2.exit_planned


def test_sabotage_prelude_after_coda():
    """Poison: drop the prelude-after-coda rule from choose_stage's gate.
    The rule-1 check must fail on the poisoned copy."""
    poisoned = _poisoned_copy(
        "if self.q.q_dec and self.last_stage in (Stage.PREFILL, Stage.CODA, None):",
        "if self.q.q_dec and self.last_stage in (Stage.PREFILL, None):")
    q = poisoned.queues.CdbQueues()
    q.q_dec.append(poisoned.queues.LoopItem(job_id=1))
    sch = poisoned.scheduler.CdbScheduler(poisoned.scheduler.SchedulerConfig(), q)
    sch.last_stage = poisoned.scheduler.Stage.CODA
    with pytest.raises(AssertionError):
        assert sch.choose_stage() is poisoned.scheduler.Stage.PRELUDE
    # positive control: the real module returns PRELUDE after CODA
    q2 = CdbQueues()
    q2.q_dec.append(LoopItem(job_id=1))
    sch2 = CdbScheduler(SchedulerConfig(), q2)
    sch2.last_stage = Stage.CODA
    assert sch2.choose_stage() is Stage.PRELUDE