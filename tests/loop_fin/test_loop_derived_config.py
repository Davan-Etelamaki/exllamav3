"""Derived-config route + sparse-mount wiring for the Looped-Qwen4-35B-A3B sidecar.

Producer: huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B ships
ckpt_best.safetensors + ckpt_best.json only — the BASE SAGE config.json carries
NO loop_config and names the STOCK arch. Config.from_directory must therefore
derive the augmented dict (looped arch string + loop_config injected from the
sidecar json) before class dispatch, and the seam must accept that derived
view (derived_config kwarg) plus thread the resulting OverlayLayout into
census/staging/attach: sparse declared mixers DISABLE their seam, while the
X3 dense lane keeps its fail-closed unmounted raise. Synthetic SAGE-shaped
dims reuse tests/loop_fin/test_loop_arch_route.py's published ckpt_best.json
loop_config (core 12..28, trained T=3, max_passes 8, mixer_layers [15,19,23,27]).
"""
import json
import pytest

pytestmark = pytest.mark.nogpu
import torch
from exllamav3.model.config import Config
from exllamav3.architecture.qwen4_exp_loop import (
    Qwen4MoeLoopConfig, derive_looped_config, sidecar_json, LoopSeamModule,
)

LOOP = {
    "core_start": 12, "core_end": 28, "num_passes": 3, "max_passes": 8,
    "max_trained_passes": 3, "hc_count": 4, "hidden_size": 2048,
    "entry_rank": 128, "mixer_rank": 128, "mixer_layers": [15, 19, 23, 27],
    "lora_rank": 16, "lora_alpha": 32.0, "coda_lora_rank": 16,
    "coda_lora_layers": 8, "gate_lora_rank": 16, "coda_gate_lora_rank": 0,
    "per_pass_conditioning": True, "s_hat_mode": "rms_match",
    "mixer_source": "core_exit", "loop_cd_omega": 0.0, "loop_cd_ref": "first",
    "loop_cd_rms_match": True, "delta_rms_match": True, "anchor_dropout": 0.2,
}

STOCK_FLAT = {
    "architectures": ["Qwen4MoeForCausalLM"],
    "model_type": "qwen4_moe",
    "vocab_size": 151936, "hidden_size": 2048, "intermediate_size": 7680,
    "num_hidden_layers": 40, "num_attention_heads": 32, "num_key_value_heads": 2,
    "head_dim": 128, "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
    "hidden_act": "silu", "norm_topk_prob": True, "tie_word_embeddings": False,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
    "linear_value_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "num_experts": 256, "num_experts_per_tok": 8,
    "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640,
    "hc_count": 4, "ple_layer_ids": [3], "ple_embed_dim": 2048,
    "ngram_size": 3, "heads_per_ngram": 8, "eos_token_id": 151645,
    "mtp_num_hidden_layers": 0, "mtp_use_dedicated_embeddings": False,
}


def clone(d):
    return json.loads(json.dumps(d))


def mk_dir(tmp_path, cfg, name="model"):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    return str(d)


def mk_overlay(tmp_path, loop=LOOP, stem="ckpt_best", both=False):
    """Converted-directory-shaped overlay: shard + producer json (optionally
    BOTH ckpt_final.json and ckpt_best.json to test the preference order)."""
    d = tmp_path / ("overlay" if not both else "overlay_both")
    d.mkdir(exist_ok=True)
    (d / f"{stem}.safetensors").write_bytes(b"\x00\x00\x00\x00\x00\x00\x00\x00")
    if both:
        (d / "ckpt_final.json").write_text(json.dumps({"loop_config": clone(loop)}))
    (d / f"{stem}.json").write_text(json.dumps({"loop_config": clone(loop)}))
    return str(d)


CLEAN = ("EXL3_LOOPED_QWEN", "EXL3_LOOPED_QWEN_PASSES", "EXL3_LOOPED_QWEN_OVERLAY")


def clean_env(monkeypatch):
    for k in CLEAN:
        monkeypatch.delenv(k, raising=False)


def armed(monkeypatch, overlay, passes=3):
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    monkeypatch.setenv("EXL3_LOOPED_QWEN_PASSES", str(passes))
    monkeypatch.setenv("EXL3_LOOPED_QWEN_OVERLAY", overlay)


def test_sidecar_json_rules(tmp_path):
    ov_best = mk_overlay(tmp_path)
    assert sidecar_json(ov_best).endswith("ckpt_best.json")
    ov_both = mk_overlay(tmp_path, both=True)
    assert sidecar_json(ov_both).endswith("ckpt_final.json")     # X3 preference kept
    single = tmp_path / "single"
    single.mkdir()
    (single / "ckpt_best.safetensors").write_bytes(b"\x00")
    (single / "ckpt_best.json").write_text("{}")
    assert sidecar_json(str(single / "ckpt_best.safetensors")).endswith("ckpt_best.json")
    lone = single / "ckpt_q.safetensors"
    lone.write_bytes(b"\x00")
    assert sidecar_json(str(lone)).endswith("ckpt_final.json")   # legacy fallback


def test_derive_flat_injects_and_swaps(monkeypatch, tmp_path):
    clean_env(monkeypatch)
    armed(monkeypatch, mk_overlay(tmp_path))
    stock = clone(STOCK_FLAT)
    derived = derive_looped_config("unused", stock)
    assert derived["architectures"] == ["LoopedQwen4MoeForCausalLM"]
    assert derived["loop_config"] == LOOP
    assert "loop_config" not in stock          # input dict never mutated
    assert derived is not stock


def test_derive_nested_routes_into_text_config(monkeypatch, tmp_path):
    clean_env(monkeypatch)
    armed(monkeypatch, mk_overlay(tmp_path))
    text = {k: v for k, v in STOCK_FLAT.items() if k != "architectures"}
    nested = {"architectures": ["Qwen4MoeForConditionalGeneration"],
              "model_type": "qwen4_moe", "tie_word_embeddings": False,
              "text_config": text}
    derived = derive_looped_config("unused", nested)
    assert derived["architectures"] == ["LoopedQwen4MoeForConditionalGeneration"]
    assert derived["text_config"]["loop_config"] == LOOP
    assert "loop_config" not in derived        # injected where read_cfg traverses


def test_derive_noop_arms(monkeypatch, tmp_path):
    clean_env(monkeypatch)
    armed(monkeypatch, mk_overlay(tmp_path))
    x3 = clone(STOCK_FLAT)
    x3["architectures"] = ["LoopedQwen4MoeForCausalLM"]
    x3["loop_config"] = clone(LOOP)
    assert derive_looped_config("unused", x3) is None          # X3: self-describing
    assert derive_looped_config("unused", {"architectures": ["LlamaForCausalLM"]}) is None


@pytest.mark.parametrize("poison", ["exp_arch", "no_overlay", "no_json", "json_without_loop"])
def test_derive_poison_fires(monkeypatch, tmp_path, poison):
    clean_env(monkeypatch)
    ov = mk_overlay(tmp_path)
    cfg = {"architectures": ["Qwen4ExpForConditionalGeneration"]}
    if poison == "no_overlay":
        monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
        monkeypatch.delenv("EXL3_LOOPED_QWEN_OVERLAY", raising=False)
        with pytest.raises(ValueError):
            derive_looped_config("unused", clone(STOCK_FLAT))
    elif poison == "no_json":
        empty = tmp_path / "empty_ov"
        empty.mkdir()
        armed(monkeypatch, str(empty / "ckpt_best.safetensors"))
        (empty / "ckpt_best.safetensors").write_bytes(b"\x00")
        with pytest.raises(FileNotFoundError):
            derive_looped_config("unused", clone(STOCK_FLAT))
    elif poison == "json_without_loop":
        bare = tmp_path / "bare_ov"
        bare.mkdir()
        (bare / "ckpt_best.json").write_text('{"other": 1}')
        armed(monkeypatch, str(bare / "ckpt_best.json"))
        with pytest.raises(ValueError):
            derive_looped_config("unused", clone(STOCK_FLAT))
    else:  # loop-family arch with no loop_config and no derived mapping
        armed(monkeypatch, ov)
        with pytest.raises(ValueError):
            derive_looped_config("unused", cfg)


def test_from_directory_derives_and_dispatches(monkeypatch, tmp_path):
    clean_env(monkeypatch)
    armed(monkeypatch, mk_overlay(tmp_path))
    d = mk_dir(tmp_path, STOCK_FLAT)
    cfg = Config.from_directory(d)
    assert isinstance(cfg, Qwen4MoeLoopConfig)
    assert cfg.arch_string == "LoopedQwen4MoeForCausalLM"
    assert cfg.loop_cfg == LOOP
    assert cfg.loop_core_start == 12 and cfg.loop_core_end == 28
    assert cfg.loop_enabled is True and cfg.loop_passes == 3


def test_from_directory_toggle_off_stays_plain(monkeypatch, tmp_path):
    clean_env(monkeypatch)
    d = mk_dir(tmp_path / "off", STOCK_FLAT)
    cfg = Config.from_directory(d)
    assert type(cfg).__name__ == "Qwen4MoeConfig"          # untouched dispatch
    assert not getattr(cfg, "loop_enabled", False)


def test_x3_self_describing_config_never_enters_derive(monkeypatch, tmp_path):
    clean_env(monkeypatch)
    armed(monkeypatch, mk_overlay(tmp_path))
    x3 = clone(STOCK_FLAT)
    x3["architectures"] = ["LoopedQwen4MoeForCausalLM"]
    x3["loop_config"] = clone(LOOP)
    d = mk_dir(tmp_path / "x3", x3)
    cfg = Config.from_directory(d)                          # direct dispatch, env OFF semantics
    assert isinstance(cfg, Qwen4MoeLoopConfig)
    assert cfg.loop_enabled is True                         # armed env + self-described cfg


def test_disabled_mixer_seam_identity_and_failclosed():
    m = LoopSeamModule("loop.mixer.probe", "mixer")
    x = torch.arange(8.0)
    with pytest.raises(RuntimeError):                       # unmounted stays fail-closed (X3 lane)
        m.forward(x, {})
    m.disable()                                             # explicit sparse opt-out
    assert torch.equal(m.forward(x, {}), x)


def test_seam_derived_config_kwarg_and_whitelist_poison(monkeypatch, tmp_path):
    clean_env(monkeypatch)
    armed(monkeypatch, mk_overlay(tmp_path))
    d = mk_dir(tmp_path / "kw", STOCK_FLAT)
    derived = derive_looped_config(d, clone(STOCK_FLAT))
    c = Qwen4MoeLoopConfig(d, derived_config=derived)
    assert c.arch_string == "LoopedQwen4MoeForCausalLM"
    assert c.loop_enabled is True
    assert c.config_dict["loop_config"] == LOOP
    bad = clone(derived)
    bad["architectures"] = ["NotLoopedForCausalLM"]
    with pytest.raises(AssertionError):
        Qwen4MoeLoopConfig(d, derived_config=bad)
