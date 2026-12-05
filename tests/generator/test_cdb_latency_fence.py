"""Latency fence for the CDB scheduler core (default-off module).

Two arms:

1. Host-side tick budget (runs here, CPU): the scheduler's per-tick decision
   cost must stay far below any device step, so the scheduler can never be
   the bottleneck when it is wired in. Measured on the pure-Python core with
   a 64-row working set; the bound is a generous multiple of the measured
   median, not a tuned target.

2. Device-side step-latency parity (stub): the full fence compares
   stage-batched decode latency against the plain decode round at served
   batch/context on a GPU engine boot, uniform-depth parity required
   (a lossy stage split must not merge). It is skipped when no CUDA device
   is visible — a CPU-only checkout cannot run it, and skipping is a
   visible state, not a pass.
"""
import os
import statistics
import time
from pathlib import Path

import pytest

from test_cdb_scheduler import (CdbQueues, CdbScheduler, SchedulerConfig,
                                LoopItem, PromptItem, FakeExecutor, JobSpec,
                                Stage)

pytestmark = pytest.mark.nogpu


def _busy_workload():
    cfg = SchedulerConfig(max_seqs=64, min_free_slots=1, min_coda_batch=1, r_max=3)
    q = CdbQueues()
    jobs = [JobSpec(i, 8) for i in range(64)]
    for js in jobs:
        q.admit_prompt(PromptItem(js.job_id, prompt_tokens=16, max_new_tokens=js.max_new_tokens))
    return cfg, q, FakeExecutor(jobs)


def test_host_tick_budget():
    """Median scheduler tick must stay under 0.5 ms with 64 rows in flight
    (CPU-only, host process; regime: single core, no device)."""
    cfg, q, ex = _busy_workload()
    sch = CdbScheduler(cfg, q)
    durations_us = []
    for _ in range(2000):
        if q.pending_total() == 0:
            cfg, q, ex = _busy_workload()
            sch = CdbScheduler(cfg, q)
        t0 = time.perf_counter_ns()
        stage = sch.tick(ex, gate_exit=None)
        durations_us.append((time.perf_counter_ns() - t0) / 1000.0)
        if stage is Stage.CORE and q.q_r:
            pass  # gate defaults to no exits; rows drain via r_max forcing
    assert len(durations_us) >= 1000            # positive control: ticks measured
    med = statistics.median(durations_us)
    assert med < 500.0, f"median tick {med:.1f} us exceeds 500 us budget"


def test_device_step_latency_parity_stub():
    """Device-side fence arm: requires a CUDA engine boot; skipped on CPU."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        pytest.skip("no CUDA device visible")
    try:
        import torch  # noqa: F401
        have_cuda = torch.cuda.is_available()
    except Exception:
        have_cuda = False
    if not have_cuda:
        pytest.skip("device latency parity needs a GPU engine boot; CPU-only run")
    # On a device-capable boot, compare stage-batched step latency against the
    # plain decode round at matched (batch, context); uniform depth must be at
    # parity. The concrete comparison lands with the executor integration.
    pytest.skip("executor integration pending; parity comparison wires up with it")