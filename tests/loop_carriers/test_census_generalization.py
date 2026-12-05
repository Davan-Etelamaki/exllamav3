"""Structure-classified overlay census: BOTH producer grammars GREEN, unknowns RAISE.

Fixtures are census JSONs committed under fixtures/ (name->{shape,dtype}, no
weights): the X3 alesha pair (relative grammar, 863 names / 70,222,976 F32
params) and sliderforthewin/Looped-Qwen4-35B-A3B ckpt_best (absolute sparse
grammar, 730 names / 26,133,120 F32 params, HF header Range-fetch, sha256
ba5ee7d8…). Provenance lives in each fixture's _meta. Unlike test_census.py
(this stays env-free so the fence runs on a bare checkout), the old test
continues to cross-check the REAL safetensors file when EXL3_X3_OVERLAY_DIR
is set.
"""
import json
import os

import pytest
import torch

from exllamav3.model.loop_overlay import (
    FAMILY_CODA_LORA, FAMILY_CORE_LORA, FAMILY_DFLASH, FAMILY_ENTRY,
    FAMILY_MIXER, FAMILY_PERPASS, OVERLAY_CENSUS_COUNTS, OverlayLayout,
    UnknownOverlayTensorError, _fold_prefix, carrier_consumed_names,
    census_overlay, classify_tensor, stage_carriers)

pytestmark = pytest.mark.nogpu

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def _load(name):
    with open(os.path.join(FIX, name), encoding="utf8") as f:
        return json.load(f)


X3 = _load("x3_alesha_tensors.json")
Q4 = _load("q4_35b_ckpt_best_tensors.json")
Q4_CFG = Q4["_meta"]["loop_config"]
Q4_NHL = 36                                    # model depth of the SAGE base
LAYOUT = OverlayLayout.from_producer(Q4_CFG, Q4_NHL)


def _entries(doc):
    return [(n, tuple(v["shape"])) for n, v in doc["tensors"].items()]


# ------------------------------ GREEN: legacy ------------------------------

def test_x3_fixture_reproduces_the_hard_coded_census():
    cen = census_overlay(_entries(X3))                      # layout=None path
    assert cen.total == 863 == X3["_meta"]["num_tensors"]
    assert cen.params == 70_222_976 == X3["_meta"]["num_parameters"]
    assert cen.by_family and cen.accounted == cen.total
    for fam, n in OVERLAY_CENSUS_COUNTS.items():            # positive control
        assert cen.by_family.get(fam, 0) == n, fam
    assert set(cen.classified_only_names) == {n for n in X3["tensors"]
                                              if n.startswith("dflash")}


def test_relative_grammar_never_deviates_when_a_layout_is_present():
    lay = LAYOUT
    for n in X3["tensors"]:
        assert classify_tensor(n) == classify_tensor(n, layout=lay), n


# ------------------------------ GREEN: absolute ----------------------------

Q4_EXPECT = {FAMILY_ENTRY: 10, FAMILY_MIXER: 36, FAMILY_CORE_LORA: 280,
             FAMILY_PERPASS: 280, FAMILY_CODA_LORA: 124}


def test_q4_35b_census_counts_and_params():
    cen = census_overlay(_entries(Q4), layout=LAYOUT)
    assert cen.total == 730 == Q4["_meta"]["num_tensors"]
    assert cen.params == 26_133_120 == Q4["_meta"]["num_parameters"]
    assert cen.accounted == cen.total
    assert not (set(cen.consumed_names) & set(cen.classified_only_names))
    for fam, n in Q4_EXPECT.items():
        assert cen.by_family[fam] == n, fam
    assert cen.by_family.get(FAMILY_DFLASH, 0) == 0         # no dflash tensors
    assert cen.params_by_family[FAMILY_ENTRY] == 3_407_872  # spot-check families


def test_absolute_positions_and_fold_prefixes():
    ct = classify_tensor("layers.12.mlp.gate.lora_proj.pass_delta", layout=LAYOUT)
    assert (ct.family, ct.role, ct.position, ct.abs_layer) == \
        (FAMILY_PERPASS, "pass_delta", ("core", 0), 12)
    assert _fold_prefix(ct) == "layers.12.mlp.gate.lora_proj"
    ct = classify_tensor("layers.31.self_attn.q_proj.lora_a", layout=LAYOUT)
    assert (ct.family, ct.position) == (FAMILY_CODA_LORA, ("coda", 3))
    assert _fold_prefix(ct) == "layers.31.self_attn.q_proj"
    ct = classify_tensor("cross_pass_mixers.15.norm", layout=LAYOUT)
    assert (ct.family, ct.role, ct.position) == (FAMILY_MIXER, "norm", ("core", 3))


# ------------------------------ RED: poisons -------------------------------

ABS_POISONS = (
    "layers.36.mlp.shared_expert.up_proj.lora_a",   # beyond coda_end
    "layers.5.self_attn.q_proj.lora_a",             # prelude, outside both spans
    "cross_pass_mixers.16.mix_a",                   # mixer off loop_config's set
    "layers.12.mlp.gate.lora_proj.zzz",             # unknown role
    "cross_pass_mixers.15.unknown_leaf",            # unknown mixer leaf
    "workspace_entry.norm_z",                       # unknown entry leaf name
    "core_steps.0.layer.mlp.gate.lora_proj.lora_z", # legacy shape corrupted
)


@pytest.mark.parametrize("name", ABS_POISONS)
def test_poisons_raise_under_the_layout(name):
    with pytest.raises(UnknownOverlayTensorError):
        classify_tensor(name, layout=LAYOUT)


@pytest.mark.parametrize("name", ("layers.12.mlp.gate.lora_proj.lora_a",
                                  "cross_pass_mixers.15.gamma"))
def test_absolute_names_never_leak_into_the_legacy_grammar(name):
    with pytest.raises(UnknownOverlayTensorError):
        classify_tensor(name)                     # layout=None must reject


def test_layout_derivation_fences_bad_loop_config():
    with pytest.raises(ValueError):
        OverlayLayout.from_producer({"core_start": 12, "core_end": 28,
                                     "mixer_layers": [40]}, Q4_NHL)
    with pytest.raises(ValueError):
        OverlayLayout.from_producer({"core_start": 40, "core_end": 28}, Q4_NHL)


# --------------------- carriers: aliasing + sparse staging ------------------

CARRIER_NAMES = {n for n in Q4["tensors"]
                 if n.startswith("workspace_entry.")
                 or n.startswith("cross_pass_mixers.")}


def test_carrier_consumed_names_are_raw_producer_spellings():
    names = carrier_consumed_names(Q4_CFG["core_end"] - Q4_CFG["core_start"],
                                   3, layout=LAYOUT)
    assert names == CARRIER_NAMES            # 46 exact names, no guessing
    assert len(names) == 46


def test_carrier_consumed_names_legacy_is_byte_identical():
    from exllamav3.modules.hyperconnection_carriers import (
        HCWorkspaceEntry, HCCrossPassMixer)
    legacy = set(HCWorkspaceEntry.CONSUMED_NAMES)
    for step in range(16):
        legacy |= HCCrossPassMixer.consumed_names(step)
    assert carrier_consumed_names(16, 3) == legacy


def test_stage_carriers_sparse_via_aliases_cpu():
    tens = {n: torch.zeros(*(v["shape"] if isinstance(v, dict) else v[1]),
                           dtype=torch.float32)
            for n, v in Q4["tensors"].items() if n in CARRIER_NAMES}
    entries, mixers = stage_carriers(
        tens, hidden_size=Q4_CFG["hidden_size"], hc_mult=Q4_CFG["hc_count"],
        entry_rank=Q4_CFG["entry_rank"], mixer_rank=Q4_CFG["mixer_rank"],
        core_steps=Q4_CFG["core_end"] - Q4_CFG["core_start"], T=3, layout=LAYOUT)
    assert len(entries) == 2 and len(mixers) == 2
    steps = {L - Q4_CFG["core_start"] for L in Q4_CFG["mixer_layers"]}
    for ms in mixers:
        assert len(ms) == 16
        assert {i for i, m in enumerate(ms) if m is not None} == steps
    e = entries[0]
    assert tuple(e.entry_a_t.shape) == (Q4_CFG["hc_count"] * Q4_CFG["hidden_size"] * 2,
                                        Q4_CFG["entry_rank"])
    mx = mixers[0][Q4_CFG["mixer_layers"][0] - Q4_CFG["core_start"]]
    assert tuple(mx.mix_a_t.shape) == (Q4_CFG["hc_count"] * Q4_CFG["hidden_size"],
                                       Q4_CFG["mixer_rank"])


def test_stage_carriers_fail_closed_when_a_declared_mixer_goes_missing():
    tens = {n: torch.zeros(*(v["shape"] if isinstance(v, dict) else v[1]),
                           dtype=torch.float32)
            for n, v in Q4["tensors"].items() if n in CARRIER_NAMES}
    del tens["cross_pass_mixers.15.norm.weight" if "cross_pass_mixers.15.norm.weight" in tens
             else "cross_pass_mixers.15.norm"]
    with pytest.raises(KeyError):
        stage_carriers(tens, hidden_size=Q4_CFG["hidden_size"],
                       hc_mult=Q4_CFG["hc_count"], entry_rank=Q4_CFG["entry_rank"],
                       mixer_rank=Q4_CFG["mixer_rank"], core_steps=16, T=2,
                       layout=LAYOUT)
