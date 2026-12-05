from __future__ import annotations
from typing_extensions import override
import torch
from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import (
    RMSNorm,
    Embedding,
    TransformerBlock,
    Attention,
    SlidingAttention,
    SWATailState,
    BlockSparseMLP,
    Linear,
    CausalConv,
    HeadClip,
    RelativeBias,
    AttnResidual,
    ExpandBlockStates,
    MessageGate,
)
from ..modules.attn import prepare_for_attn
from ..cache.recurrent_util import prepare_for_recurrence
from .inkling2_vision import Inkling2VisionModel, read_inkling2_vision_config
from .inkling2_loop_mtp import Inkling2DraftModel, read_inkling2_mtp_config

# Inkling 2 (looped). Reference: transformers models/inkling2 (base) and models/inkling2_loop.
#
# - No rotary embedding: a relative position bias on the nearest keys and a sink logit, both projected from the
#   query's hidden state (RelativeBias, Attention.sink_proj); clipped queries and keys, RMS-normed values, a
#   sigmoid gate on the attention output; short causal convolutions on the key and value projections and on
#   both sublayer outputs (CausalConv)
# - Block attention residuals instead of a residual stream (AttnResidual)
# - A range of layers runs several passes. The passes share weights but nothing else: every pass has its own
#   keys, values and conv tails, which is what layer instances give (config.layer_map, set here), and a later
#   pass reads the one before through per-position messages (AttnResidual gates)
# - MoE with a softcapped SwiGLU; the release stores the experts as NVFP4 / MXFP8 batch tensors
# - Image embeddings (Inkling2VisionModel) replace token embeddings after the embedding norm
# - The release's draft head (Inkling2DraftModel, the "mtp" component) reads the running state at a few layer
#   executions and the output of the final norm


class Inkling2LoopConfig(Config):
    arch_string = "Inkling2LoopForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            {"text": Inkling2LoopModel, "vision": Inkling2VisionModel, "mtp": Inkling2DraftModel},
            **kwargs
        )
        # Component packs carry the readout in a head/ subdirectory with its own .safetensors
        # files; the same mount the text config kept. Flat packs that ship the head in the
        # root shards see no head/ dir and are untouched.
        head_dir = os.path.join(directory, "head")
        if os.path.isdir(head_dir):
            self.stc.add_tensor_files(head_dir)
        p = "text_config->"

        # Attention params
        self.hidden_size = self.read_cfg(int, p + "hidden_size", no_default)
        self.head_dim = self.read_cfg(int, p + "head_dim", no_default)
        self.num_q_heads = self.read_cfg(int, p + "num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, p + "num_key_value_heads", self.num_q_heads)
        self.swa_head_dim = self.read_cfg(int, p + "swa_head_dim", self.head_dim)
        self.swa_num_q_heads = self.read_cfg(int, p + "swa_num_attention_heads", self.num_q_heads)
        self.swa_num_kv_heads = self.read_cfg(int, p + "swa_num_key_value_heads", self.num_kv_heads)
        self.assert_cfg(bool, p + "q_bias", False, True)
        self.assert_cfg(bool, p + "o_bias", False, True)

        # Sliding-window layers. The window holds sliding_window keys including the query, and the relative
        # bias of those layers spans exactly the window
        self.local_layer_ids = set(self.read_cfg(list, p + "local_layer_ids", no_default))
        self.sliding_window = self.read_cfg(int, p + "sliding_window_size", no_default)

        # Relative position bias, clips and position scaling
        self.d_rel = self.read_cfg(int, p + "d_rel", no_default)
        self.rel_extent = self.read_cfg(int, p + "rel_extent", no_default)
        self.qk_l2_clip_threshold = self.read_cfg(float, p + "qk_l2_clip_threshold", no_default)
        self.rel_l2_clip_threshold = self.read_cfg(float, p + "rel_l2_clip_threshold", no_default)
        self.log_scaling_n_floor = self.read_cfg(int, p + "log_scaling_n_floor", no_default)
        self.log_scaling_alpha = self.read_cfg(float, p + "log_scaling_alpha", no_default)
        self.assert_cfg(bool, p + "use_value_norm_no_gamma", True, True)

        # Short convolutions
        self.sconv_kernel_size = self.read_cfg(int, p + "sconv_kernel_size", no_default)

        # Block attention residuals
        self.layers_per_block = self.read_cfg(int, p + "n_layers_per_attn_res_block", no_default)
        self.assert_cfg(bool, p + "attn_res_normalize_values", True, True)

        # MLP params
        self.intermediate_size = self.read_cfg(int, p + "intermediate_size", no_default)
        self.num_experts = self.read_cfg(int, p + "n_routed_experts", no_default)
        self.num_experts_per_tok = self.read_cfg(int, p + "num_experts_per_tok", no_default)
        self.assert_cfg(int, p + "n_shared_experts", 0, True)
        self.mlp_gate_softcap = self.read_cfg(float, p + "mlp_gate_softcap", no_default)
        self.mlp_up_softcap = self.read_cfg(float, p + "mlp_up_softcap", no_default)
        self.route_scale = self.read_cfg(float, p + "route_scale", no_default)

        # Norms
        self.rms_norm_eps = self.read_cfg(float, p + "rms_norm_eps", no_default)

        # Layers and the loop: layers [loop_start, loop_end) run loop_passes times. A variable pass count
        # (an exit gate) has no reference implementation
        self.num_hidden_layers = self.read_cfg(int, p + "num_hidden_layers", no_default)
        self.loop_start = self.read_cfg(int, p + "loop_config->core_start", 0)
        self.loop_end = self.read_cfg(int, p + "loop_config->core_end", 0)
        self.loop_passes = self.read_cfg(int, p + "loop_config->num_passes", 1)
        self.loop_gate_rank = self.read_cfg(int, p + "loop_config->gate_rank", 0)
        self.assert_cfg(bool, p + "loop_config->is_varloop", False, True)
        bs = self.layers_per_block
        assert self.num_hidden_layers % bs == 0 and self.loop_start % bs == 0 and self.loop_end % bs == 0, \
            "Inkling2Loop: layer count and loop range must align with the attention-residual blocks"

        # Output
        self.final_logit_softcapping = self.read_cfg(float, p + "final_logit_softcapping", 0.0)
        self.unpadded_vocab_size = self.read_cfg(int, p + "unpadded_vocab_size", self.vocab_size)

        # Vision tower, present when the directory carries its tensors
        self.vision = read_inkling2_vision_config(self)
        if self.vision is None:
            del self.model_classes["vision"]

        # Draft head, present when the directory carries its tensors
        visits = self.loop_layer_map() or list(range(self.num_hidden_layers))
        self.mtp = read_inkling2_mtp_config(self, visits)
        if self.mtp is None:
            del self.model_classes["mtp"]
        else:
            # (where the generator looks for a block drafter's block)
            self.block_size = self.mtp.block_size

    def loop_layer_map(self) -> list[int] | None:
        if self.loop_passes <= 1 or self.loop_end <= self.loop_start:
            return None
        loop = list(range(self.loop_start, self.loop_end))
        return list(range(self.loop_start)) + loop * self.loop_passes + list(range(self.loop_end, self.num_hidden_layers))

    def default_max_position_embeddings(self):
        # The looped Inkling carrier serves a 1M-token context; the base Config
        # default (8192) would truncate it when config.json omits the key.
        return 1048576


class Inkling2LoopModel(Model):
    config_class = Inkling2LoopConfig

    def __init__(
        self,
        config: Inkling2LoopConfig,
        key_prefix: str = "model.llm",
        swa_full: bool = False,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        self.swa_full = swa_full
        c = config
        dim = c.hidden_size
        bs = c.layers_per_block
        max_blocks = c.num_hidden_layers // bs
        looped = c.loop_layer_map() is not None

        # The loop is a layer map: the passes are instances of the looped layers
        assert not c.layer_map_str and c.layer_map in (None, c.loop_layer_map()), \
            "Inkling2Loop: the layer map is fixed by the model's loop configuration"
        c.layer_map = c.loop_layer_map()

        self.modules += [
            Embedding(
                config = config,
                key = f"{key_prefix}.embed",
                vocab_size = c.vocab_size,
                hidden_size = dim,
            ),
            RMSNorm(
                config = config,
                key = f"{key_prefix}.embed_norm",
                rms_norm_eps = c.rms_norm_eps,
                out_dtype = torch.float,
                # Image embeddings come from the tower as they enter the layers
                skip_mm_embeddings = True,
            ),
            ExpandBlockStates(
                config = config,
                key = f"{key_prefix}.attn_res.expand",
                max_blocks = max_blocks,
            ),
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(c.num_hidden_layers):
            lk = f"{key_prefix}.layers.{idx}"
            swa = idx in c.local_layer_ids
            head_dim = c.swa_head_dim if swa else c.head_dim
            num_q_heads = c.swa_num_q_heads if swa else c.num_q_heads
            num_kv_heads = c.swa_num_kv_heads if swa else c.num_kv_heads
            in_loop = looped and c.loop_start <= idx < c.loop_end

            # The full-attention layers scale queries and relative states with the position past a floor
            log_scale = dict(log_alpha = c.log_scaling_alpha, log_floor = c.log_scaling_n_floor) if not swa else {}

            def conv(key: str, channels: int, dynamic: bool = False):
                return CausalConv(
                    config = config,
                    key = key,
                    layer_idx = idx,
                    channels = channels,
                    kernel_size = c.sconv_kernel_size,
                    dynamic = dynamic,
                    dyn_features = dim,
                    num_heads = num_kv_heads,
                )

            # Convolutions: key and value projections (taps conditioned on the input in the full-attention
            # layers) and both sublayer outputs. Their tails are the layer's recurrent state
            k_conv = conv(f"{lk}.attn.k_sconv", num_kv_heads * head_dim, dynamic = not swa)
            v_conv = conv(f"{lk}.attn.v_sconv", num_kv_heads * head_dim, dynamic = not swa)
            attn_conv = conv(f"{lk}.attn_sconv", dim)
            mlp_conv = conv(f"{lk}.mlp_sconv", dim)

            def proj(name: str, in_features: int, out_features: int, role: str, out_dtype = torch.half):
                # Query, key and value inputs differ (three mixes in the full-attention layers, three message
                # gates on a later loop pass), so each role keeps its own Hessian
                return Linear(
                    config = config,
                    key = f"{lk}.attn.{name}",
                    in_features = in_features,
                    out_features = out_features,
                    qmap = f"block.attn.{role}",
                    out_dtype = out_dtype,
                    select_hq_bits = 2,
                    qgroup = f"{lk}.attn.{role}",
                    trim_padded_out = True,
                )

            attn_args = dict(
                config = config,
                key = f"{lk}.attn",
                layer_idx = idx,
                hidden_size = dim,
                head_dim = head_dim,
                num_q_heads = num_q_heads,
                num_kv_heads = num_kv_heads,
                rope_settings = None,
                sm_scale = None,
                q_proj = proj("wq_du", dim, num_q_heads * head_dim, "q"),
                k_proj = proj("wk_dv", dim, num_kv_heads * head_dim, "k"),
                v_proj = proj("wv_dv", dim, num_kv_heads * head_dim, "v"),
                o_proj = proj("wo_ud", num_q_heads * head_dim, dim, "o", out_dtype = torch.float),
                g_proj = proj("gate_attn", dim, num_q_heads * head_dim, "q"),
                full_gate = True,
                q_norm = HeadClip(
                    config = config,
                    key = f"{lk}.attn.q_l2_clip",
                    threshold = c.qk_l2_clip_threshold,
                    scaled = True,
                    **log_scale,
                ),
                k_norm = HeadClip(
                    config = config,
                    key = f"{lk}.attn.k_l2_clip",
                    threshold = c.qk_l2_clip_threshold,
                ),
                v_norm = RMSNorm(
                    config = config,
                    key = f"{lk}.attn.v_norm",
                    rms_norm_eps = c.rms_norm_eps,
                    unweighted = True,
                ),
                k_conv = k_conv,
                v_conv = v_conv,
                rel_bias = RelativeBias(
                    config = config,
                    key = f"{lk}.attn",
                    hidden_size = dim,
                    num_heads = num_q_heads,
                    d_rel = c.d_rel,
                    extent = c.sliding_window if swa else c.rel_extent,
                    clip = HeadClip(
                        config = config,
                        key = f"{lk}.attn.rel_l2_clip",
                        threshold = c.rel_l2_clip_threshold,
                        scaled = True,
                        **log_scale,
                    ),
                    key_proj = "wr_du",
                    key_bank = "rel_logits_proj.proj",
                    qmap = "block.attn.q",
                    select_hq_bits = 2,
                ),
                sink_proj = Linear(
                    config = config,
                    key = f"{lk}.attn.attn_sink_proj",
                    in_features = dim,
                    out_features = num_q_heads,
                    out_dtype = torch.half,
                    pad_to = 1,
                ),
                conv_tails = [k_conv, v_conv, attn_conv, mlp_conv],
                # The kernels' left window keeps window + 1 keys including the query, the reference mask
                # keeps sliding_window including the query
                sliding_window = c.sliding_window - 1 if swa else -1,
                out_dtype = torch.float,
            )
            attn = SlidingAttention(**attn_args) if swa and not swa_full else Attention(**attn_args)

            def norm(name: str):
                return RMSNorm(config = config, key = f"{lk}.{name}", rms_norm_eps = c.rms_norm_eps)

            def gate(name: str):
                return MessageGate(
                    config = config,
                    key = f"{lk}.controllers.{name}",
                    hidden_size = dim,
                    rank = c.loop_gate_rank,
                    rms_norm_eps = c.rms_norm_eps,
                )

            # Message queries of loop layer j: rows 2j, 2j + 1 of two tensors, (query, mlp) and (key, value)
            j = idx - c.loop_start
            mq = f"{key_prefix}.middle_cycle_cross_pass_queries"
            mq_kv = f"{key_prefix}.middle_cycle_cross_pass_kv_queries"

            # Block states valid at each site: one per block entered so far. The first layer of a block pushes
            # the running state at its attention site, after mixing
            attn_site = AttnResidual(
                config = config,
                key = f"{lk}.attn_res.attn",
                hidden_size = dim,
                max_blocks = max_blocks,
                num_blocks = (idx + bs - 1) // bs,
                queries = f"{key_prefix}.attn_res.attn_queries.{idx - 1}" if idx > 0 else None,
                norms = [norm("attn_norm")] if swa else [norm(f"{r}_input_norm") for r in "qkv"],
                gates = [gate("attn"), gate("k"), gate("v")] if in_loop else None,
                message_queries = [(mq, 2 * j), (mq_kv, 2 * j), (mq_kv, 2 * j + 1)] if in_loop else None,
                conv = attn_conv,
                push_block = idx % bs == 0,
                loop_entry = in_loop and idx == c.loop_start,
                loop_entry_block = c.loop_start // bs,
                loop_num_blocks = (c.loop_end - c.loop_start) // bs,
            )
            mlp_site = AttnResidual(
                config = config,
                key = f"{lk}.attn_res.mlp",
                hidden_size = dim,
                max_blocks = max_blocks,
                num_blocks = idx // bs + 1,
                queries = f"{key_prefix}.attn_res.mlp_queries.{idx}",
                norms = [norm("mlp_norm")],
                gates = [gate("mlp")] if in_loop else None,
                message_queries = [(mq, 2 * j + 1)] if in_loop else None,
                conv = mlp_conv,
            )

            self.modules += [
                TransformerBlock(
                    config = config,
                    key = lk,
                    layer_idx = idx,
                    attn_hc = attn_site,
                    attn = attn,
                    mlp_hc = mlp_site,
                    mlp = BlockSparseMLP(
                        config = config,
                        key = f"{lk}.mlp",
                        hidden_size = dim,
                        intermediate_size = c.intermediate_size,
                        num_experts = c.num_experts,
                        num_experts_per_tok = c.num_experts_per_tok,
                        key_up = "experts.{expert_idx}.up_proj",
                        key_gate = "experts.{expert_idx}.gate_proj",
                        key_down = "experts.{expert_idx}.down_proj",
                        key_gate_up_split = "experts.w13_weight",
                        key_down_split = "experts.w2_weight",
                        gate_up_interleaved = True,
                        key_routing_gate = "gate",
                        key_e_score_bias = "gate.bias",
                        router_type = "dots",
                        routed_scaling_factor = c.route_scale,
                        activation_fn = "swiglu_softcap",
                        act_limit = c.mlp_gate_softcap,
                        act_limit2 = c.mlp_up_softcap,
                        qmap = "block.mlp",
                        interm_dtype = torch.half,
                        out_dtype = torch.float,
                    ),
                )
            ]

        self.modules += [
            AttnResidual(
                config = config,
                key = f"{key_prefix}.attn_res.output",
                hidden_size = dim,
                max_blocks = max_blocks,
                num_blocks = max_blocks,
                queries = f"{key_prefix}.attn_res.output_query",
            ),
        ]

        # Every layer's conv tails have to advance during a prefill too, the last block's MLP output included:
        # the prefill runs through the final collapse, so that no block takes the attention-only exit
        self.last_kv_module_idx = len(self.modules) - 1

        self.modules += [
            RMSNorm(
                config = config,
                key = f"{key_prefix}.norm",
                rms_norm_eps = c.rms_norm_eps,
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = f"{key_prefix}.unembed",
                qbits_key = "head_bits",
                in_features = dim,
                out_features = c.vocab_size,
                qmap = "block",
                softcap = c.final_logit_softcapping,
                caps = {"logits_output": True}
            )
        ]

        self.logit_layer_idx = len(self.modules) - 1

        # Activate all experts during H capture pass in quantization
        self.calibration_all_experts = True

        # The conv tails make every layer recurrent, whether or not the sliding-window layers keep rings
        self.caps.update({
            "recurrent_states": True,
            "default_recurrent_checkpoint_interval": 2048,
            # Conversion: the residual stack is several hidden states wide; half precision between modules is
            # finer than the reference's own bf16 hidden states. Errors are measured on the running state
            "calibration_state_dtype": torch.half,
            "calibration_state_slot": 0,
        })
        self.recurrent_state_cls = SWATailState


    @override
    def conversion_schedule(self):
        # The looped layers quantize on their last pass, against the Hessians of every pass
        c = self.config
        if c.loop_layer_map() is None:
            return super().conversion_schedule()
        first = self.first_block_idx
        loop = range(first + c.loop_start, first + c.loop_end)
        steps = [(i, 0, "full") for i in range(loop.start)]
        for p in range(c.loop_passes):
            steps += [(i, p, "full" if p == c.loop_passes - 1 else "capture") for i in loop]
        steps += [(i, 0, "full") for i in range(loop.stop, len(self.modules))]
        return steps


    @staticmethod
    @override
    def get_additional_compiled_tensors(config: Inkling2LoopConfig) -> dict:
        # Tensors outside every module's key prefix: the attention-residual and message queries
        stc = config.stc
        t = stc.list_tensors(prefix = "model.llm.attn_res")
        t.update(stc.list_tensors(prefix = "model.llm.middle_cycle_cross_pass_queries"))
        t.update(stc.list_tensors(prefix = "model.llm.middle_cycle_cross_pass_kv_queries"))
        return t


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        prepare_for_recurrence(input_ids, params, self)
        input_ids = prepare_for_attn(input_ids, params)
        return input_ids


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = ""
        if system_prompt:
            p += f"<|message_system|><|content_text|>{system_prompt}<|end_message|>"
        p += f"<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        p += f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        return p


# ── Text-only Inkling2Loop variant (KEY_FLOW relayering path) ─────────────────
# Registered under its own arch string so the official
# Inkling2LoopForConditionalGeneration maps to the implementation above,
# while the (layer_idx, instance)-addressed loop path stays available for config override.
"""
Inkling 2 Mini (Inkling2Loop) architecture.

Relayering drives the loop: with loop_config core 6..18 x 3 passes the layer map becomes
"0..5,6..17,6..17,6..17,18..23", so the engine runs the 12 core layers three times and
addresses each pass's KV/conv state by (layer_idx, instance). The intra-forward loop state
(block-state bank, pre-loop snapshot, cross-pass message sources) rides params[KEY_FLOW],
initialized by prepare_inputs and read/written by InklingLayer. Text-only: the vision
tower and the MTP drafter are not registered.
"""
import json
import os
import torch

from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import RMSNorm, Embedding, Linear
from ..modules.attn import prepare_for_attn
from ..modules.short_conv import ShortConvState
from ..cache.recurrent_util import prepare_for_recurrence
from ..modules.arch_specific.inkling2_loop import (
    InklingLayer, InklingOutputRead, KEY_FLOW,
)


class Inkling2LoopTextConfig(Config):
    arch_string = "Inkling2LoopTextModel"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        with open(os.path.join(directory, "config.json"), encoding = "utf8") as f:
            peek = json.load(f)
        tc = peek.get("text_config", peek)
        lc = tc["loop_config"]
        core_start = int(lc["core_start"])
        core_end = int(lc["core_end"])
        num_passes = int(lc["num_passes"])
        num_passes = int(os.environ.get("INKLING_PASSES", num_passes))
        num_layers = int(tc["num_hidden_layers"])
        assert not lc["is_varloop"], "Inkling: variable-depth loop is not supported"
        assert num_passes >= 1 and 0 < core_start < core_end <= num_layers, \
            f"Inkling: bad loop_config {lc}"
        layer_map = ",".join(
            ([f"0..{core_start - 1}"] if core_start > 0 else []) +
            [f"{core_start}..{core_end - 1}"] * num_passes +
            ([f"{core_end}..{num_layers - 1}"] if core_end < num_layers else [])
        )

        # This architecture derives its own layer_map from loop_config; a caller-supplied
        # layer_map (e.g. one forwarded by the serving stack) is overridden, not collided with.
        kwargs.pop("layer_map", None)
        kwargs.pop("config_key", None)
        from .inkling2_mtp import Inkling2MTPModel
        super().__init__(
            directory,
            {"text": Inkling2LoopTextModel, "mtp": Inkling2MTPModel},
            layer_map = layer_map,
            config_key = "text_config",
            **kwargs,
        )
        # MTP drafter component: config.json carries its dial set at top level and the pack
        # ships mtp.safetensors next to the model shards (root key namespace, no prefix).
        # A pack without the file serves text-only, like other optional components are
        # popped when their tensors are absent.
        self.mtp_config = peek.get("mtp_config")
        if not os.path.isfile(os.path.join(directory, "mtp.safetensors")) or not self.mtp_config:
            self.model_classes.pop("mtp", None)

        # The readout lives in a head/ subdirectory with its own .safetensors files
        head_dir = os.path.join(directory, "head")
        if os.path.isdir(head_dir):
            self.stc.add_tensor_files(head_dir)

        # Attention dims (identical for sliding and full: swa_* mirror the top-level dials)
        self.hidden_size = self.read_cfg(int, "hidden_size", no_default)
        self.head_dim = self.read_cfg(int, "head_dim", None) or \
            self.hidden_size // self.read_cfg(int, "num_attention_heads", no_default)
        self.num_q_heads = self.read_cfg(int, "num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "num_key_value_heads", self.num_q_heads)
        assert self.read_cfg(int, "swa_head_dim", self.head_dim) == self.head_dim, \
            "Inkling: sliding and full attention must share head_dim"
        assert self.read_cfg(int, "swa_num_attention_heads", self.num_q_heads) == self.num_q_heads
        assert self.read_cfg(int, "swa_num_key_value_heads", self.num_kv_heads) == self.num_kv_heads

        self.num_hidden_layers = self.read_cfg(int, "num_hidden_layers", no_default)
        self.rms_norm_eps = self.read_cfg(float, "rms_norm_eps", no_default)
        self.assert_cfg(bool, "o_bias", False)
        self.assert_cfg(bool, "q_bias", False)

        # Sliding set is the complement of global layers; local_layer_ids lists the sliding ones
        local_layer_ids = self.read_cfg(list, "local_layer_ids", no_default)
        self.local_layer_ids = [int(i) for i in local_layer_ids]
        assert len(self.local_layer_ids) <= self.num_hidden_layers
        self.sliding_layer_ids = set(self.local_layer_ids)

        # Loop core
        self.loop_start = core_start
        self.loop_end = core_end
        self.loop_passes = num_passes
        self.loop_gate_rank = int(lc["gate_rank"])
        self.n_layers_per_block = self.read_cfg(int, "n_layers_per_attn_res_block", no_default)
        self.num_pre_loop_blocks = core_start // self.n_layers_per_block

        # Relative-position attention
        self.sliding_window = self.read_cfg(int, ["sliding_window_size", "sliding_window"], no_default)
        self.conv_kernel_size = self.read_cfg(int, ["sconv_kernel_size", "conv_kernel_size"], no_default)
        self.rel_extent = self.read_cfg(int, "rel_extent", no_default)
        self.d_rel = self.read_cfg(int, "d_rel", no_default)
        self.qk_l2_clip_threshold = self.read_cfg(float, "qk_l2_clip_threshold", no_default)
        self.rel_l2_clip_threshold = self.read_cfg(float, "rel_l2_clip_threshold", no_default)
        self.log_scaling_alpha = self.read_cfg(float, "log_scaling_alpha", no_default)
        self.log_scaling_n_floor = self.read_cfg(int, "log_scaling_n_floor", no_default)
        self.assert_cfg(bool, "use_value_norm_no_gamma", True)
        self.assert_cfg(bool, "attn_res_normalize_values", True)

        # MoE
        self.intermediate_size = self.read_cfg(int, "intermediate_size", no_default)
        self.num_experts = self.read_cfg(int, ["n_routed_experts", "num_local_experts"], no_default)
        self.num_experts_per_tok = self.read_cfg(int, "num_experts_per_tok", no_default)
        self.assert_cfg(int, "n_shared_experts", 0)
        self.route_scale = self.read_cfg(float, ["route_scale", "routed_scaling_factor"], no_default)
        self.mlp_gate_softcap = self.read_cfg(float, "mlp_gate_softcap", no_default)
        self.mlp_up_softcap = self.read_cfg(float, "mlp_up_softcap", no_default)

        # Readout
        self.final_logit_softcapping = self.read_cfg(float, "final_logit_softcapping", 0.0)

        # No rotary embeddings anywhere in this model
        self.rope_settings = None
        self.max_position_embeddings = self.read_cfg(
            int, ["model_max_length", "max_position_embeddings"], self.default_max_position_embeddings()
        )

    def is_sliding(self, layer_idx: int) -> bool:
        return layer_idx in self.sliding_layer_ids

    def default_max_position_embeddings(self):
        return 1048576


class Inkling2LoopTextModel(Model):
    config_class = Inkling2LoopTextConfig

    def __init__(
        self,
        config: Inkling2LoopConfig,
        key_prefix: str = "model.llm",
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        p = f"{key_prefix}."

        self.modules += [
            Embedding(
                config = config,
                key = p + "embed",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
            ),
            RMSNorm(
                config = config,
                key = p + "embed_norm",
                rms_norm_eps = config.rms_norm_eps,
            ),
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            is_loop = config.loop_start <= idx < config.loop_end
            self.modules += [
                InklingLayer(
                    config = config,
                    key_prefix = p,
                    layer_idx = idx,
                    hidden_size = config.hidden_size,
                    head_dim = config.head_dim,
                    num_q_heads = config.num_q_heads,
                    num_kv_heads = config.num_kv_heads,
                    sliding = config.is_sliding(idx),
                    sliding_window = config.sliding_window,
                    is_loop = is_loop,
                    loop_j = idx - config.loop_start,
                    loop_start = config.loop_start,
                    loop_end = config.loop_end,
                    num_pre_loop_blocks = config.num_pre_loop_blocks,
                    gate_rank = config.loop_gate_rank,
                    intermediate_size = config.intermediate_size,
                    num_experts = config.num_experts,
                    num_experts_per_tok = config.num_experts_per_tok,
                    route_scale = config.route_scale,
                    gate_softcap = config.mlp_gate_softcap,
                    up_softcap = config.mlp_up_softcap,
                    rms_norm_eps = config.rms_norm_eps,
                    rel_extent = config.rel_extent,
                    d_rel = config.d_rel,
                    qk_threshold = config.qk_l2_clip_threshold,
                    rel_threshold = config.rel_l2_clip_threshold,
                    log_alpha = config.log_scaling_alpha,
                    log_floor = config.log_scaling_n_floor,
                    conv_kernel_size = config.conv_kernel_size,
                    n_layers_per_block = config.n_layers_per_block,
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        self.modules += [
            InklingOutputRead(
                config = config,
                key = p + "attn_res.output_query",
                hidden_size = config.hidden_size,
                num_queries = 1,
                eps = config.rms_norm_eps,
            ),
            RMSNorm(
                config = config,
                key = p + "norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = p + "unembed",
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                softcap = config.final_logit_softcapping,
                caps = {"logits_output": True},
            ),
        ]

        self.logit_layer_idx = len(self.modules) - 1

        self.caps.update({
            "recurrent_states": True,
            "default_recurrent_checkpoint_interval": 2048,
        })
        self.recurrent_state_cls = ShortConvState

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        prepare_for_recurrence(input_ids, params, self)
        input_ids = prepare_for_attn(input_ids, params)
        params[KEY_FLOW] = {
            "bank": [],
            "pre_bank": None,
            "pre_hidden": None,
            "prev_bank": None,
            "prev_hidden": None,
        }
        return input_ids
