#!/usr/bin/env python3
"""CPU fence for generator/draft_cell_telemetry.py (loaded by path; the module
imports only logging/os/time, so no exllamav3 package import happens).

Checks the bucketing arithmetic that keeps cells on the forward-graph's
4096-token block-table step, the bucket edges (ctx 4095/4096/4097, rows
1/2/4/8 plus the values between them), per-cell aggregation totals, boundary
clamps, the emitted line shape the pricing gate parses, the drain cadence,
the opt-in gate, and a dirty-start guard: a recorder poisoned with stale
cells must emit a clean window after reset.

Run standalone:
    CUDA_VISIBLE_DEVICES="" python3 tests/cpu/draft_cell_stats_fence.py
Exit 0 with every case ok; exit 1 on any FAIL. Also collects under pytest.

Every zero-emitting case names its positive control: the emitted-line case
asserts the captured list is non-empty and matching, and the poison case
asserts the junk landed before asserting the reset cleared it.
"""
import importlib.util
import logging
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
MOD = ROOT / "exllamav3" / "generator" / "draft_cell_telemetry.py"

_spec = importlib.util.spec_from_file_location("draft_cell_telemetry_under_test", MOD)
dct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dct)

LINE_RE = re.compile(
    r"^\[GS-DCELL-TEL\] rows=\d+ ctx=\d+ W=\d+ rounds=\d+ prop=\d+ acc=\d+ "
    r"rate=\d+\.\d{3}(?: lane=\S+)?$")

fails = []


def check(name, ok, detail=""):
    print(("  ok   " if ok else "  FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        fails.append(name)


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def emit_lines(fn):
    """Run fn with a handler on the module logger; return the emitted lines."""
    cap = _Capture()
    dct.logger.addHandler(cap)
    try:
        fn()
    finally:
        dct.logger.removeHandler(cap)
    return cap.lines


def test_ctx_bucket_edges():
    want = {0: 0, -5: 0, 1: 1, 4095: 1, 4096: 1, 4097: 2, 8192: 2, 8193: 3}
    bad = {n: (dct.ctx_bucket(n), want[n]) for n in want
           if dct.ctx_bucket(n) != want[n]}
    check("ctx bucket edges (4095/4096/4097)", not bad, str(bad))


def test_rows_bucket_ladder():
    want = {-3: 1, 0: 1, 1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 6: 8, 8: 8,
            9: 16, 17: 32, 33: 64, 65: 64, 1000: 64}
    bad = {n: (dct.rows_bucket(n), want[n]) for n in want
           if dct.rows_bucket(n) != want[n]}
    check("rows bucket ladder + clamp", not bad, str(bad))


def test_aggregation_totals():
    rec = dct.Rec()
    rec.record(4095, 1, 4, 3)    # cell A
    rec.record(4096, 1, 4, 4)    # cell A again: same ctx bucket, rows, width
    rec.record(4097, 2, 4, 1)    # cell B: crossed into ctx bucket 2
    rec.record(100, 3, 8, 8)     # cell C: rows 3 -> rung 4
    got = rec.snapshot()
    want = {(1, 1, 4): [2, 8, 7], (2, 2, 4): [1, 4, 1], (4, 1, 8): [1, 8, 8]}
    check("per-cell rounds/prop/acc totals", got == want,
          "" if got == want else f"{got} != {want}")


def test_boundary_clamps():
    rec = dct.Rec()
    rec.record(100, 1, -1, 0)            # no-draft round: skipped entirely
    rec.record(100, 1, 4, 9)             # accepted above width clamps to width
    rec.record(100, 1, 4, -3)            # negative accepted clamps to 0
    got = rec.snapshot()
    ok = got == {(1, 1, 4): [2, 8, 4]} and rec.recorded == 2
    check("width/accepted clamps at the boundary", ok, "" if ok else str(got))


def test_poison_starts_clean():
    rec = dct.Rec()
    rec.record(100, 1, 4, 2)
    rec.cells[(99, 99, 99)] = [777, 777, 777]  # arrive with a stale cell
    rec.recorded = 555
    poison_landed = (99, 99, 99) in rec.cells and rec.recorded == 555
    check("poison landed before reset", poison_landed)
    rec.reset()
    clean = rec.cells == {} and rec.recorded == 0
    check("reset empties cells and counters", clean, str(rec.snapshot()))
    rec.record(100, 1, 4, 3)
    lines = emit_lines(rec.flush)
    ok = (len(lines) == 1 and "rows=1 ctx=1 W=4 rounds=1 prop=4 acc=3" in lines[0])
    check("window after reset carries only observed rounds", ok, str(lines))


def test_emitted_line_shape():
    rec = dct.Rec()
    rec.record(4097, 2, 4, 1)
    rec.record(4097, 2, 4, 0)
    lines = emit_lines(rec.flush)
    ok = len(lines) > 0 and all(LINE_RE.match(x) for x in lines)
    check("emitted lines match the gate's parse regex", ok, str(lines))
    if lines:
        print("  sample " + lines[0])


def test_lane_attribution():
    rec = dct.Rec()
    rec.record(100, 1, 4, 3, lane = 2)
    rec.record(100, 1, 4, 2)
    lines = emit_lines(rec.flush)
    lane_lines = [x for x in lines if " lane=" in x]
    nolane_lines = [x for x in lines if " lane=" not in x]
    ok = (len(lines) == 2 and len(lane_lines) == 1 and len(nolane_lines) == 1
          and lane_lines[0].endswith(" lane=2")
          and "rows=1 ctx=1 W=4 rounds=1 prop=4 acc=3 rate=0.750 lane=2" in lane_lines[0]
          and all(LINE_RE.match(x) for x in lines))
    check("lane folds into the cell key and parses at the line tail", ok, str(lines))
    check("lane-less line still parses alongside lane lines (positive control)",
          len(nolane_lines) == 1 and "rate=0.500" in nolane_lines[0]
          and LINE_RE.match(nolane_lines[0]) is not None, str(lines))
    sab = "[GS-DCELL-TEL] rows=1 ctx=1 W=4 rounds=1 prop=4 acc=3 rate=0.750 lane=2 extra"
    check("malformed line tail is rejected by the parse regex",
          LINE_RE.match(sab) is None, sab)


def test_flush_empties_window():
    rec = dct.Rec()
    rec.record(100, 1, 4, 2)
    emit_lines(rec.flush)
    check("flush leaves an empty window", rec.cells == {} and rec.recorded == 0,
          str(rec.snapshot()))


def test_cadence_auto_drain():
    rounds0, secs0 = dct.FLUSH_ROUNDS, dct.MIN_SECONDS
    try:
        dct.FLUSH_ROUNDS, dct.MIN_SECONDS = 4, 0.0
        rec = dct.Rec()
        lines = emit_lines(lambda: [rec.record(100, 1, 4, 3) for _ in range(4)])
        ok = (rec.cells == {} and rec.recorded == 0
              and any("rounds=4 prop=16 acc=12" in x for x in lines))
        check("cadence drains at FLUSH_ROUNDS with floor met", ok, str(lines))
    finally:
        dct.FLUSH_ROUNDS, dct.MIN_SECONDS = rounds0, secs0


def test_new_rec_gate():
    on0 = dct.ON
    try:
        dct.ON = False
        off = dct.new_rec()
        dct.ON = True
        on = dct.new_rec()
        ok = off is None and isinstance(on, dct.Rec)
        check("gate: off -> None, on -> recorder", ok, f"{off!r}/{type(on).__name__}")
    finally:
        dct.ON = on0


CASES = [test_ctx_bucket_edges, test_rows_bucket_ladder, test_aggregation_totals,
         test_boundary_clamps, test_poison_starts_clean, test_emitted_line_shape,
         test_lane_attribution, test_flush_empties_window, test_cadence_auto_drain,
         test_new_rec_gate]


def test_all():
    for case in CASES:
        case()
    check("case list non-empty", len(CASES) >= 9)
    if fails:
        raise AssertionError(f"{len(fails)} failing case(s): {fails}")


if __name__ == "__main__":
    for case in CASES:
        case()
    if fails:
        print(f"RESULT: FAIL ({len(fails)}): {fails}")
        raise SystemExit(1)
    print(f"RESULT: PASS {len(CASES)} cases, module {MOD}")
