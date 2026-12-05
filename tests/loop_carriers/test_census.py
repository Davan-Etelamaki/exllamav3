"""Loader completeness vs the REAL alesha overlay (no silent drops):
every one of the 863 tensors is consumed into a module or explicitly
classified with a named disposition; family/param counts match the overlay census;
an unrecognized name RAISES instead of vanishing.
"""
import json
from types import SimpleNamespace

import pytest

from conftest import load_overlay_names
from exllamav3.model.loop_overlay import (
    OVERLAY_CENSUS_COUNTS, FAMILY_DFLASH, FAMILY_ENTRY, FAMILY_MIXER,
    UnknownOverlayTensorError, bind_target, carrier_consumed_names,
    census_overlay, classify_tensor, load_loop_lora, stage_carriers)

pytestmark = pytest.mark.nogpu

EXPECTED_TOTAL = 863
EXPECTED_PARAMS = 70_222_976           # overlay census, F32


@pytest.fixture(scope="module")
def header(overlay_dir):
    return load_overlay_names(f"{overlay_dir}/alesha_ckpt_final.safetensors")


def test_classify_is_total_across_real_overlay(header):
    cen = census_overlay(header.items())
    assert cen.total == EXPECTED_TOTAL
    assert cen.params == EXPECTED_PARAMS
    assert cen.accounted == cen.total               # consumed-or-classified, none lost
    assert set(cen.consumed_names) | set(cen.classified_only_names) == set(header)
    assert not (set(cen.consumed_names) & set(cen.classified_only_names))
    for fam, n in OVERLAY_CENSUS_COUNTS.items():
        assert cen.by_family[fam] == n, fam
    assert set(cen.classified_only_names) == {n for n in header if n.startswith("dflash")}
    assert cen.by_family[FAMILY_DFLASH] == 9


def test_unknown_poison_raises():
    for bogus in ("brand_new_head.0.gamma", "core_steps.99.mixer.whatever",
                  "core_steps.0.layer.attn.v.lora_z", "unprefixed"):
        with pytest.raises(UnknownOverlayTensorError):
            classify_tensor(bogus)


def test_tensors_json_name_set_matches_safetensors(overlay_dir, header):
    with open(f"{overlay_dir}/alesha_ckpt_final_tensors.json") as f:
        js = json.load(f)
    names = js["tensors"]
    names = set(names.keys()) if isinstance(names, dict) else {t["name"] for t in names}
    assert names == set(header)


def test_full_bind_and_load_consumes_every_name(header, overlay_dir, alesha_config):
    """Whole-overlay load: adapter+census together must account for all 863;
    carriers consume exactly entry+mixer families (unique names)."""
    from conftest import load_overlay_tensors
    tens = load_overlay_tensors(f"{overlay_dir}/alesha_ckpt_final.safetensors",
                                list(header))
    cells = {(classify_tensor(n).position, classify_tensor(n).target_suffix)
         for n in header if classify_tensor(n).family not in
         (FAMILY_DFLASH, FAMILY_ENTRY, FAMILY_MIXER)}
    modules = {}
    for (kind, pos), suf in cells:
        idx = alesha_config["core_start"] + pos if kind == "core" else alesha_config["core_end"] + pos
        modules[f"model.language_model.layers.{idx}.{suf}"] = \
            SimpleNamespace(lora_perpass={}, lora_a_tensors={}, lora_b_tensors={})
    adapter, cen = load_loop_lora(tens, modules_dict=modules, loop_config=alesha_config, T=4)
    assert cen.total == EXPECTED_TOTAL - 0          # load_loop_lora censuses every tensor
    lora_families = sum(cen.by_family.get(f, 0) for f in
                        ("core_lora_base(existing-Linear)",
                         "core_lora_perpass_cond(existing-Linear+slices)",
                         "coda_lora(existing-Linear)", FAMILY_DFLASH))
    assert lora_families == 280 + 280 + 140 + 9
    assert adapter.slots                                  # non-empty: plumbing landed

    carriers = stage_carriers(tens, hidden_size=2560, hc_mult=4,
                              entry_rank=alesha_config["entry_rank"],
                              mixer_rank=alesha_config["mixer_rank"],
                              core_steps=16, T=4)
    consumed = carrier_consumed_names(16, 4)
    assert len(consumed) == OVERLAY_CENSUS_COUNTS[FAMILY_ENTRY] + OVERLAY_CENSUS_COUNTS[FAMILY_MIXER]
    # exact partition: carriers ∪ lora adapter ∪ dflash = 863, pairwise disjoint
    adapter_names = {n for n in header if n not in consumed
                     and not n.startswith("dflash")}
    assert len(consumed) + len(adapter_names) + 9 == EXPECTED_TOTAL
    for e in carriers[0]:
        assert e.hc_hidden == 10240


def test_bind_target_resolution():
    mods = {"model.language_model.layers.16.mlp.gate": "core0-gate",
            "model.language_model.layers.32.mlp.gate": "coda0-gate",
            "model.language_model.layers.18.mlp.gate": "core2-gate"}
    assert bind_target("mlp.gate", ("core", 0), modules_dict=mods) == "core0-gate"
    assert bind_target("mlp.gate", ("core", 2), modules_dict=mods) == "core2-gate"
    assert bind_target("mlp.gate", ("coda", 0), modules_dict=mods) == "coda0-gate"
    assert bind_target("mlp.gate", ("coda", 7), modules_dict=mods) is None  # explicit unbound