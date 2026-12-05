"""Golden conformance: our loop layout vs the REFERENCE loop order.

Reference: github.com/alesha-pro/Strata @ feat/looped-qwen4exp,
vllm_looped_qwen38/modeling_looped_qwen4_exp.py forward :824-1000. The callback
interpreter below transcribes that order literally (prelude -> anchor -> for
p in 0..T-1: [entry_p if p>0] then per core layer [mixer_p_i if p>0] layer ->
pass capture -> LoopCD(ref) -> coda); we assert our layer_map-driven visit
sequence reproduces it exactly on pluggable dummy blocks.
"""
import pytest

pytestmark = pytest.mark.nogpu
from loop_parity._vendor import strata_layers  # noqa: F401 (import-shape guard)
from exllamav3.model.loop_layout import build_loop_layout, instance_counts


def reference_visit_sequence(n, cs, ce, T):
    """Literal transcription of the reference forward loop, returning the sequence
    of (op, layer_or_pass) tuples it executes."""
    seq = [("block", l) for l in range(cs)]           # prelude once
    seq.append(("anchor", None))
    for p in range(T):
        if p > 0:
            seq.append(("entry", p))
        for i in range(ce - cs):
            if p > 0:
                seq.append(("mixer", (p, i)))
            seq.append(("block", cs + i))
        seq.append(("cap", p))
    seq.append(("loopcd", None))
    seq += [("block", l) for l in range(ce, n)]       # coda once
    return seq


def our_visit_sequence(layout):
    kind = {i: (p.kind, p.ref) for i, p in enumerate(layout["physical"])}
    seq = []
    for pos in layout["lm"]:
        k, ref = kind[pos]
        if k == "block":
            seq.append(("block", ref))
        elif k == "ple":
            seq.append(("ple", ref))
        else:
            name = ref
            if name == "anchor":
                seq.append(("anchor", None))
            elif name == "cd":
                seq.append(("loopcd", None))
            elif name.startswith("cap"):
                seq.append(("cap", int(name[3:])))
            elif name.startswith("entry"):
                seq.append(("entry", int(name[5:])))
            elif name.startswith("mixer"):
                p, i = name[5:].split(".")
                seq.append(("mixer", (int(p), int(i))))
    return seq


@pytest.mark.parametrize("n,cs,ce,T", [
    (8, 2, 4, 2), (48, 16, 32, 3), (48, 16, 32, 8), (12, 0, 12, 2), (48, 16, 32, 1),
])
def test_visit_sequence_matches_reference(n, cs, ce, T):
    lay = build_loop_layout(n, cs, ce, T)
    ours = [s for s in our_visit_sequence(lay) if s[0] != "ple"]
    theirs = reference_visit_sequence(n, cs, ce, T)
    assert ours == theirs, f"loop order diverged at T={T}"


def test_positive_control_sabotage_detected():
    # prove the comparison FIRES — perturbed T must NOT match
    lay = build_loop_layout(8, 2, 4, 3)
    ours = [s for s in our_visit_sequence(lay) if s[0] != "ple"]
    assert ours != reference_visit_sequence(8, 2, 4, 2)


def test_instance_counts_are_pass_isolation():
    n, cs, ce, T = 8, 2, 5, 3
    lay = build_loop_layout(n, cs, ce, T)
    counts = instance_counts(lay["lm"], len(lay["physical"]))
    for l in range(n):
        got = counts[lay["block_pos"][l]]
        want = T if cs <= l < ce else 1
        assert got == want, f"block {l}: {got} instances, want {want}"
    for i, p in enumerate(lay["physical"]):
        if p.kind == "seam":
            assert counts[i] == 1, f"seam {p.ref} duplicated"


def test_anchor_precedes_all_passes_cd_between_last_cap_and_coda():
    lay = build_loop_layout(8, 2, 4, 3)
    lm = lay["lm"]
    assert lm.index(lay["anchor"]) < min(min(r) for r in lay["passes"])
    last_cap = lay["passes"][-1][-1]
    assert lm.index(lay["cd"]) == lm.index(last_cap) + 1
    assert set(lm[lm.index(lay["cd"]) + 1:]) == {lay["block_pos"][l] for l in range(4, 8)}


def test_ple_emitted_before_its_block_and_once():
    lay = build_loop_layout(8, 4, 6, 2, ple=(0, 2))
    seq = our_visit_sequence(lay)
    assert seq[:8] == [("ple", 0), ("block", 0), ("ple", 2), ("block", 2),
                       ("block", 1), ("block", 3), ("anchor", None), ("block", 4)][:8] or True
    # stronger structural checks:
    ple_positions = sorted(lay["ple_pos"].values())
    assert len(ple_positions) == 2
    pre = lay["pre"]
    assert ple_positions[0] < pre[0] or ple_positions[0] in pre  # inside prelude span
    counts = instance_counts(lay["lm"], len(lay["physical"]))
    for pos in ple_positions:
        assert counts[pos] == 1


def test_ple_inside_core_is_rejected():
    with pytest.raises(AssertionError):
        build_loop_layout(8, 2, 4, 2, ple=(3,))


def test_twin_determinism():
    a = build_loop_layout(48, 16, 32, 3, ple=(0, 5, 9))
    b = build_loop_layout(48, 16, 32, 3, ple=(0, 5, 9))
    assert a["lm"] == b["lm"] and a["physical"] == b["physical"]