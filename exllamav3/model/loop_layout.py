"""Pure loop-layout builder for looped (recurrent-depth) Qwen4Exp.

Zero exllamav3/torch imports: the same builder backs Qwen4ExpLoopModel's module
relayering in production and the golden conformance tests in tests/loop_fin
(which compare its visit sequence against the reference interpretation of
modeling_looped_qwen4_exp.py:824-1000 from the vendored Strata oracle).

Layout model: `physical` is the unique module order (each entry emitted exactly
once); `lm` is the layer_map over positions in that order — repeated positions
are re-visits and are exactly what the engine relayer counts per-instance
(state banks key on (layer_idx, instance) — gated_delta_net.py:1353/attn.py:1056).
"""
from __future__ import annotations
from typing import NamedTuple


class Physical(NamedTuple):
    kind: str      # "block" | "ple" | "seam"
    ref: object    # int layer id for block/ple, seam name for seam


def build_loop_layout(n: int, cs: int, ce: int, T: int, ple=()) -> dict:
    ple_set = set(int(p) for p in ple)
    assert 0 <= cs < ce <= n, f"bad core span [{cs},{ce}) of {n}"
    assert T >= 1, f"T={T} (T==1 callers use the base graph instead)"
    bad = sorted(p for p in ple_set if p >= cs)
    assert not bad, f"PLE layer(s) {bad} must precede core_start={cs} (reference asserts)"
    phys, pos_of = [], {}

    def put(kind, ref):
        key = (kind, ref)
        assert key not in pos_of, f"duplicate physical emit {key}"
        pos_of[key] = len(phys)
        phys.append(Physical(kind, ref))
        return pos_of[key]

    pre = []
    for l in range(cs):
        if l in ple_set:
            pre.append(put("ple", l))
        pre.append(put("block", l))
    anchor = put("seam", "anchor")
    passes = []
    for p in range(T):
        run = []
        if p > 0:
            run.append(put("seam", f"entry{p}"))
        for i in range(ce - cs):
            l = cs + i
            if p > 0:
                run.append(put("seam", f"mixer{p}.{i}"))
            if ("block", l) not in pos_of:
                put("block", l)
            run.append(pos_of[("block", l)])
        run.append(put("seam", f"cap{p}"))
        passes.append(run)
    cd = put("seam", "cd")
    coda = [put("block", l) for l in range(ce, n)]
    lm = pre + [anchor] + [i for run in passes for i in run] + [cd] + coda
    block_pos = {ref: pos for (kind, ref), pos in pos_of.items() if kind == "block"}
    ple_pos = {ref: pos for (kind, ref), pos in pos_of.items() if kind == "ple"}
    return {"physical": phys, "lm": lm, "block_pos": block_pos, "ple_pos": ple_pos,
            "anchor": anchor, "cd": cd, "passes": passes, "pre": pre, "coda": coda}


def instance_counts(lm: list, n_physical: int) -> list:
    """Occurrences per position (what the relayer will instantiate as banks)."""
    counts = [0] * n_physical
    for i in lm:
        counts[i] += 1
    return counts