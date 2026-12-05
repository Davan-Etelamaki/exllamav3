"""Toggle-contract tests: EXL3_LOOPED_QWEN plumbing at the CONFIG level,
default-off equivalence included (defaults are the interface).

Synthetic model dir carrying the PUBLIC Looped-Qwen3.8-Flash-Next loop_config
(core 16..32, T=2 trained / max 8, gated_workspace, rank 128, omega 0.0)."""
import json
import os
import pytest

pytestmark = pytest.mark.nogpu
from exllamav3.architecture.qwen4_exp_loop import (
    Qwen4ExpLoopConfig, Qwen4ExpLoopCGConfig,
)

CFG = {
    "architectures": ["LoopedQwen4ExpForCausalLM"],
    "model_type": "qwen4_exp",
    "vocab_size": 151936, "hidden_size": 2560, "intermediate_size": 6400,
    "num_hidden_layers": 48, "num_attention_heads": 20, "num_key_value_heads": 4,
    "head_dim": 128, "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "text_config": {
        "hidden_size": 2560, "num_hidden_layers": 48, "num_attention_heads": 20,
        "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 9728,
        "hidden_act": "silu", "rms_norm_eps": 1e-6, "tie_word_embeddings": False,
        "norm_topk_prob": True, "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_num_key_heads": 16, "linear_num_value_heads": 16,
        "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 1600,
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
        "hidden_size": 2560, "num_hidden_layers": 48,
        "hc_count": 4, "indexer_n_heads": 16, "indexer_head_dim": 128,
        "indexer_budget": 2048, "ple_embed_dim": 512, "ngram_size": 3,
        "heads_per_ngram": 4, "eos_token_id": 151645, "ple_layer_ids": [1, 5, 9],
        "loop_config": {
            "core_start": 16, "core_end": 32, "num_passes": 2, "max_passes": 8,
            "mode": "gated_workspace", "mixer_rank": 128, "entry_rank": 128,
            "lora_rank": 16, "lora_alpha": 32, "loop_cd_omega": 0.0,
            "loop_cd_ref": "prev", "loop_cd_rms_match": True,
        },
    },
    "vision_config": {"depth": 27, "hidden_size": 1152, "out_hidden_size": 2560,
                      "num_heads": 16, "intermediate_size": 4304, "patch_size": 16,
                      "spatial_merge_size": 2, "num_position_embeddings": 2304},
}


def write_cfg(tmp_path, **top_over) -> str:
    cfg = json.loads(json.dumps(CFG))
    cfg.update(top_over)
    d = tmp_path / "model"
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    return str(d)


def clean_env(monkeypatch):
    for k in ("EXL3_LOOPED_QWEN", "EXL3_LOOPED_QWEN_PASSES", "EXL3_LOOPED_QWEN_OVERLAY"):
        monkeypatch.delenv(k, raising=False)


def test_default_off_is_current_behaviour(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    c = Qwen4ExpLoopConfig(write_cfg(tmp_path))
    assert c.looped_qwen == 0 and c.loop_passes > 0      # knob exists, off by default
    assert c.loop_enabled is False                        # passthrough (ref T<=1 analogue)
    assert c.layer_map is None                            # no relayer spliced in


def test_toggle_on_engines_the_core_span(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    c = Qwen4ExpLoopConfig(write_cfg(tmp_path))
    assert c.loop_enabled is True
    assert (c.loop_core_start, c.loop_core_end) == (16, 32)
    assert c.loop_passes == 2 and c.loop_mode == "gated_workspace"
    assert c.loop_cd_omega == 0.0 and c.loop_cd_ref == "prev"
    assert c.layer_map is None                            # seam builder owns the map


def test_passes_override_and_clamp_raise(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    monkeypatch.setenv("EXL3_LOOPED_QWEN_PASSES", "5")
    assert Qwen4ExpLoopConfig(write_cfg(tmp_path)).loop_passes == 5
    monkeypatch.setenv("EXL3_LOOPED_QWEN_PASSES", "9")    # > max_passes 8
    with pytest.raises(Exception):
        Qwen4ExpLoopConfig(write_cfg(tmp_path))


def test_overlay_env_defaults_empty_and_knobs_are_ints(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    monkeypatch.setenv("EXL3_LOOPED_QWEN_PASSES", "3")
    c = Qwen4ExpLoopConfig(write_cfg(tmp_path))
    assert c.looped_qwen_overlay == "" and c.loop_passes == 3


def test_cg_variant_accepts_conditional_generation_arch(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    c = Qwen4ExpLoopCGConfig(write_cfg(tmp_path, architectures=["LoopedQwen4ExpForConditionalGeneration"]))
    assert c.arch_string == "LoopedQwen4ExpForConditionalGeneration"
    assert c.loop_enabled is True


def test_wrong_arch_is_rejected(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    with pytest.raises(Exception):
        Qwen4ExpLoopConfig(write_cfg(tmp_path, architectures=["LlamaForCausalLM"]))


def test_ple_inside_core_rejected(tmp_path, monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("EXL3_LOOPED_QWEN", "1")
    d = write_cfg(tmp_path)
    cfg = json.loads(open(os.path.join(d, "config.json")).read())
    cfg["text_config"]["ple_layer_ids"] = [1, 20]         # 20 is 1-based layer 19, inside 16..32
    open(os.path.join(d, "config.json"), "w").write(json.dumps(cfg))
    with pytest.raises(AssertionError):
        Qwen4ExpLoopConfig(d)