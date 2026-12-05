"""Arch-route tests for the Looped Qwen4-35B-A3B (qwen4_moe) members.

Synthetic SAGE-shaped flat config (40-layer qwen4_moe, hc_count 4, hidden 2048,
PLE at L2) carrying loop_config matching the published sidecar ckpt_best.json
(huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B: core 12..28, T=3 trained,
max_passes 8, ranks 128, omega 0.0/ref "first"). Proves: the new arch strings
dispatch, the seam parses through the Qwen4Moe bases, whitelist refusals work
BOTH directions, and the Exp members keep their exact pre-existing contract.
"""
import json
import os
import pytest

pytestmark = pytest.mark.nogpu
from exllamav3.architecture.qwen4_exp_loop import (
    Qwen4ExpLoopConfig, Qwen4MoeLoopConfig, Qwen4MoeLoopCGConfig,
    Qwen4MoeLoopModel, Qwen4MoeLoopCGModel,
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

FLAT_CFG = {
    "architectures": ["LoopedQwen4MoeForCausalLM"],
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
    "loop_config": dict(LOOP),
}


def write_cfg(tmp_path, **top_over) -> str:
    cfg = json.loads(json.dumps(FLAT_CFG))
    cfg.update(top_over)
    d = tmp_path / "model"
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    return str(d)


def nested_cfg(tmp_path) -> str:
    flat = json.loads(json.dumps(FLAT_CFG))
    loop = flat.pop("loop_config")
    text = {k: v for k, v in flat.items() if k != "architectures"}
    text["loop_config"] = loop
    cfg = {"architectures": ["LoopedQwen4MoeForConditionalGeneration"],
           "model_type": "qwen4_moe", "text_config": text,
           "tie_word_embeddings": False}
    d = tmp_path / "modelcg"
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    return str(d)


def clean_env(monkeypatch):
    for k in ("EXL3_LOOPED_QWEN", "EXL3_LOOPED_QWEN_PASSES", "EXL3_LOOPED_QWEN_OVERLAY"):
        monkeypatch.delenv(k, raising=False)


def test_dispatch_registered():
    from exllamav3.architecture.architectures import ARCHITECTURES
    for arch, model in (("LoopedQwen4MoeForCausalLM", Qwen4MoeLoopModel),
                        ("LoopedQwen4MoeForConditionalGeneration", Qwen4MoeLoopCGModel)):
        assert arch in ARCHITECTURES, arch
        assert ARCHITECTURES[arch]["model_class"] is model
        assert ARCHITECTURES[arch]["config_class"].arch_string == arch
    # Exp entries intact
    for arch in ("LoopedQwen4ExpForCausalLM", "LoopedQwen4ExpForConditionalGeneration"):
        assert arch in ARCHITECTURES, arch


def test_moe_seam_parses_sage_shaped_config(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    c = Qwen4MoeLoopConfig(write_cfg(tmp_path))
    assert c.arch_string == "LoopedQwen4MoeForCausalLM"
    assert (c.loop_core_start, c.loop_core_end) == (12, 28)
    assert c.loop_passes == 3 and c.loop_passes_train == 3      # env 0 -> checkpoint value
    assert c.loop_max_passes == 8 and c.hc_mult == 4 and c.hidden_size == 2048
    assert c.loop_enabled is True
    assert c.loop_cd_omega == 0.0 and c.loop_cd_ref == "first"
    assert c.loop_cfg["mixer_layers"] == [15, 19, 23, 27]       # carried for the census/staging
    assert type(c).base_model_class().__name__ == "Qwen4MoeModel"


def test_moe_seam_default_off(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    c = Qwen4MoeLoopConfig(write_cfg(tmp_path))
    assert c.loop_enabled is False


def test_moe_passes_clamp(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    monkeypatch.setenv("EXL3_LOOPED_QWEN_PASSES", "9")          # > max_passes 8
    with pytest.raises(ValueError):
        Qwen4MoeLoopConfig(write_cfg(tmp_path))


def test_cross_family_refusal(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    with pytest.raises(Exception):      # Moe seam must not swallow an Exp arch
        Qwen4MoeLoopConfig(write_cfg(tmp_path, architectures=["LoopedQwen4ExpForCausalLM"]))
    with pytest.raises(Exception):      # Exp seam must not swallow a Moe arch (existing whitelist intact)
        Qwen4ExpLoopConfig(write_cfg(tmp_path))


def test_moe_wrong_arch_rejected(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    with pytest.raises(Exception):
        Qwen4MoeLoopConfig(write_cfg(tmp_path, architectures=["Qwen4MoeForCausalLM"]))


def test_moe_ple_inside_core_rejected(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    d = write_cfg(tmp_path)
    cfg = json.loads(open(os.path.join(d, "config.json")).read())
    cfg["ple_layer_ids"] = [3, 20]      # 1-based 20 -> layer 19, inside core 12..28
    open(os.path.join(d, "config.json"), "w").write(json.dumps(cfg))
    with pytest.raises(AssertionError):
        Qwen4MoeLoopConfig(d)


def test_moe_cg_nested_loop_config(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    c = Qwen4MoeLoopCGConfig(nested_cfg(tmp_path))
    assert c.arch_string == "LoopedQwen4MoeForConditionalGeneration"
    assert (c.loop_core_start, c.loop_core_end, c.loop_passes) == (12, 28, 3)
    assert c.loop_enabled is True
