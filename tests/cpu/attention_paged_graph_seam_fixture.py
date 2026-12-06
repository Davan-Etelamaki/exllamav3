"""CPU fixture for the paged-decode graph seam in modules/attn.py: drives the pure gate and the
shared ledger through every branch, no CUDA and no model load. Positive-control discipline: the
exercise list is asserted non-empty before any verdict is read, so an empty suite cannot pass.

Run: CUDA_VISIBLE_DEVICES="" python tests/cpu/attention_paged_graph_seam_fixture.py
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from exllamav3.modules.attn import pg_decline, pg_pages_bucket
from exllamav3.modules.arch_specific.inkling2_loop import AttnGraphLedger

OK_ARGS = dict(flag_on = True, inner = False, bsz = 1, seqlen = 1, cached = True,
               split_cache = False, tp_reduce = False, qsa = False, sim_kvq = False,
               non_causal_spans = False, varlen = False, positions_on_device = True,
               tuple_input = False, fp16_contiguous = True)

CASES = [
    ("pass", {}, None),
    ("flag-off", dict(flag_on = False), None),
    ("inner-round", dict(inner = True), None),
    ("split-inputs", dict(tuple_input = True), "split-inputs"),
    ("input-form", dict(fp16_contiguous = False), "input-form"),
    ("multi-token", dict(seqlen = 4), "multi-token"),
    ("batched", dict(bsz = 2), "batched"),
    ("uncached", dict(cached = False), "uncached"),
    ("split-cache", dict(split_cache = True), "split-cache"),
    ("tp", dict(tp_reduce = True), "tp"),
    ("qsa", dict(qsa = True), "qsa"),
    ("sim-kvq", dict(sim_kvq = True), "sim-kvq"),
    ("non-causal-spans", dict(non_causal_spans = True), "non-causal-spans"),
    ("varlen", dict(varlen = True), "varlen"),
    ("host-position", dict(positions_on_device = False), "host-position"),
]

failures = []

assert CASES, "case list must not be empty (positive control)"

for name, override, want in CASES:
    got = pg_decline(**{**OK_ARGS, **override})
    if got != want:
        failures.append(f"gate {name}: expected {want!r}, got {got!r}")

BOUNDS = [(1, 1), (256, 1), (257, 2), (512, 2), (513, 4), (4096, 16), (5000, 32)]
assert BOUNDS, "bound list must not be empty (positive control)"
for tokens, want in BOUNDS:
    got = pg_pages_bucket(tokens)
    if got != want:
        failures.append(f"pages_bucket({tokens}): expected {want}, got {got}")

led = AttnGraphLedger(cap = 1, min_hits = 3)
key = (1, 0xABCD)
assert led.hit(key) is None, "cold key must miss"
for _ in range(2):
    led.note(key)
assert not led.eligible(key), "young key must fail the frequency filter"
led.note(key)
assert led.eligible(key), "key at min_hits must become eligible (positive control)"
slot = {"stats": {"capture": 1, "replay": 0, "eager": 1}}
assert led.admit(key, slot) is None, "first admit must not evict"
assert led.hit(key) is slot, "resident key must hit its slot"
assert led.refuse("vram-margin") is None and led.declines["vram-margin"] == 1, \
    "decline accounting must count tokens"
key2 = (2, 0xABCD)
led.note(key2)
evicted = led.admit(key2, {"stats": {"capture": 1, "replay": 0, "eager": 0}})
assert evicted == key, f"cap=1 admit must evict the LRU key, got {evicted!r}"
tal = led.tally()
assert tal["resident"] == 1 and tal["evictions"] == 1 and tal["captures"] == 2, \
    f"tally lost the folded capture across eviction: {tal}"

print(f"attention_paged_graph_seam_fixture: {len(CASES) + len(BOUNDS)} gate/bound cases "
      f"+ ledger admission: {'FAIL' if failures else 'PASS'}")
for line in failures:
    print("  FAIL:", line)
sys.exit(1 if failures else 0)
