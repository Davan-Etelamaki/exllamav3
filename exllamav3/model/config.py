from __future__ import annotations
from abc import ABC
import os, json
import torch
from ..util.backend import INT8_GEMV_MODE
from dataclasses import dataclass
from ..util.rope import RopeSettings, RopeStyle
from ..loader import SafetensorsCollection
from ..util.file import read_dict, no_value, no_default
import uuid

@dataclass
class InferParams:
    """
    Runtime inference parameters. Configure before loading model/modules
    """

    # Conversion only: keep block-scaled fp4/fp8 checkpoint linears packed as stored and dequantize to fp16 per
    # use (LinearFP16Packed), so a layer of hundreds of fp4 experts costs a quarter of its fp16 footprint
    packed_fp16_source: bool = False

    # Avoid reconstruct path during GEMM. Forces use of low-bsz GEMM/GEMV kernels. Also disables MGEMM path
    no_reconstruct: bool = False

    # Bitrate threshold for enabling MGEMM
    mgemm_K_threshold: int = 0

    # Width threshold for enabling MGEMM regardless of bitrate
    mgemm_n_threshold: int = 0

    # Routed-decode tier for block-sparse MoE (Inkling2Loop): a decode-shaped batch goes
    # through the fused exl3_moe_coop launches (device routing, zero host syncs) instead of
    # the per-expert python dispatch. True is the served default; False is the control arm
    # of the fence-3 A/B — one build, both arms, this field the only difference
    # (exllamav3/exllamav3_ext/moe_group/README.md). Checked per forward call, so both arms
    # run in one process without a reload
    moe_coop_decode: bool = True

    # Piecewise CUDA-graph capture of the sliding-window attention body at decode (Inkling 2):
    # the ring read + per-row attend loop replays from a graph captured per (shared decode
    # bucket, padded KV extent, recurrent-pool identity) on static input buffers; the append and
    # the projections stay eager. False (default) is the control arm — the eager python loop,
    # bit-identical to the served path — and the switch the pilot's A/B turns on, the same seam
    # moe_coop_decode is for the coop tier (exllamav3/exllamav3_ext/moe_group/README.md). Checked
    # per call, so both arms run in one process without a reload; capture must still succeed on
    # the card before True means anything (tests/cpu/inkling_attn_graph_fence.py pins the seams)
    inkling_attn_graph: bool = False

    # Resident captured graphs per sliding attention layer while inkling_attn_graph is on. Each
    # graph keeps its private pool alive between rounds (the padded K/V assembly and the fp32
    # relative-bias temporaries never return to the allocator): 3·rows·cols·kv_heads·head_dim·2 B
    # + 2·heads·rows·cols·4 B — on the served geometry (kv_heads 8, head_dim 128, heads 24) that is
    # ≈6.5 MB at rows=1/cols=1024, ≈26 MB at rows=1/cols=4096 and ≈210 MB at rows=8/cols=4096, and
    # the 4090 has ONE virtual address space for every layer's pools. Default 1 because that is
    # what the served card affords — measured under system load (wheel 1.6.7-068309adb59db): the engine holds 23.47/23.59 GiB with ~13 MiB free, cap=4 across ~20 sliding
    # layers reserved ~2.1 GiB of pools (~27 MB per graph, matching the estimate), and the capture
    # forward's own 20 MiB fp32 allocation died mid-capture. One graph per layer still captures
    # captures the shape that matters (the hot single-row bucket at the served context), and it is
    # the only shape that can pay for its pool. Admission is frequency-filtered (below),
    # LRU-evicted at this cap, and gated by a pre-capture VRAM margin of 2x this estimate
    # (InklingAttention._sliding_capture): a card with no room logs a vram-margin refusal instead
    # of fighting an OOM. 0 disables capture even with the switch on.
    inkling_attn_graph_max_graphs: int = 1

    # Requests a (rows bucket, context bucket, pool identity) key must accumulate since boot
    # before it qualifies for capture. Decode accrues one request per step per sliding layer, so
    # 32 is a fraction of a second on a live engine, while a one-off joined batch or a single
    # context crossing never parks a pool. Re-admission after an eviction is immediate: the
    # counter never resets.
    inkling_attn_graph_min_hits: int = 32

    # Key-tiled online-softmax prefill attention (Inkling 2): _attend_one splits the KEY axis as
    # well as the query axis and folds the running max/sum with a per-chunk fp32 K cast, so no
    # (h, S, S) fp32 scores/bias plane is ever materialised — the sink seeds the online-softmax
    # init (m = sink, l = 1, acc = 0) instead of the (S+1) concat, contributing one denominator
    # term and nothing to the numerator (exact, not approximate). False (default) is the control
    # arm — the current query-tiled body, bit-identical to the served path — and the switch the
    # A/B turns on, the same checked-per-call seam inkling_attn_graph is. Rescaling reorders the
    # exp summation, so True is numerically-equivalent (<=1e-4 abs), NOT bit-identical; the
    # per-chunk K cast keeps the stack's chunked-cast peak (tests/kernels/attention/
    # test_keytile_online_softmax_fence.py pins the equivalence, the byte bound, and the rescale)
    inkling_attn_keytile: bool = False

    # Fused score+bias+mask+softmax epilogue of _attend_one (Inkling 2 global attention). Two
    # full-width fp32 planes disappear: the (h, tt, S) RELATIVE BIAS — only a rel_extent-wide band
    # is ever non-zero, because the served path zeroes everything the dist < rel_extent mask
    # rejects, so the band is now gathered per (query tile, key block) at the point of consumption
    # and scatter-added into the scores — and the (h, tt, S) SCORES plane, bounded to
    # (kvh, grp*tt, cols) by the key block, with mask/exp/max/sum applied IN PLACE on it (no -inf
    # copy, no (S+1) sink concat, no softmax output plane, no fp16 weight copy). Softmax is the
    # sink-seeded online form; the PV accumulation stays fp32 until after /l, because the
    # un-normalised partial overflows fp16 (65504) at ~63k keys (fixed for the keytile arm by
    # 4cb7529a). False (default) is the served body, byte-identical; True is numerically equivalent
    # (<=1e-4 abs), NOT bit-identical — rescaling reorders the exp summation. Checked per call at
    # both attend seams, so both arms run in one process without a reload.
    # tests/cpu/inkling_attn_biasfuse_fence.py pins the equivalence, the band identity, the op/byte
    # census and the fp16-PV regression.
    inkling_attn_biasfuse: bool = False

    # Persisting-L2 window over the decode row span (Inkling 2): carve a slice of the GPU's L2 with
    # cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize) — once per device, at context creation —
    # and steer one CUDA stream's accesses inside a computed VA range onto that slice with
    # cudaStreamSetAttribute(accessPolicyWindow): hitProp=Persisting for the rows a decode step
    # revisits (q/k/v/o projections, its norm/router/PLE rows and the relative-bias band, sized from
    # the served h/kvh/d/rel_extent, never a remembered constant) and missProp=Streaming, which is
    # evict-first, for everything else — so the ~32 MB of routed-expert weight reads per decode token
    # stream through L2 instead of evicting the rows that stay hot. Split by reuse class, as the
    # same-card Xolotl comparator does; the experts ride the default stream and lose by omission.
    # The window is a hint, so a card or an address that cannot honour it is refused with an
    # INKLING-L2WIN DECLINED line and the round runs with ordinary L2 behaviour — never a crash.
    # False (default) is the served path byte-for-byte: the policy stays unarmed, so neither CUDA
    # call is issued and no attribute is even queried. Arm per layer at load, apply per decode round
    # on whatever stream the attention runs on (torch owns stream creation; the current stream is the
    # handle). tests/cpu/inkling_l2win_fence.py executes the CUDA translation unit against a
    # recording shim: it pins the call order, the carve clamp, the shape-derived window length and
    # both refusal paths. The throughput claim is on-card pending.
    inkling_attn_l2win: bool = False

    # sm_89 flash-prefill attention kernel for Inkling 2 global attention: one hand-written kernel
    # streams K/V tiles through shared memory (cp.async, 2 pipeline stages when the SM affords them)
    # and keeps the whole softmax inside tensor-core accumulators, folding the rel_extent-wide
    # relative-bias band INSIDE its key-tile loop — so the (h, rows, S) fp32 bias plane the shipped
    # fuse eliminated stays eliminated — and seeding the online softmax from the sink, exactly as
    # inkling_attn_biasfuse does. P V accumulates in fp16 only within one key tile (FA_BN = 32 keys,
    # named FA_PV_FP16_KEYS in fa_prefill.cuh) and is then
    # promoted to the fp32 output partial, which is the bound that keeps the fp16-PV overflow
    # (65504 at ~63k keys, fixed by 4cb7529a) out of the arm. Tile sizes, stage count and shared
    # memory are derived from the served shapes and the device's own limits, never a remembered card
    # figure, and any budget the derivation cannot honour prints INKLING-FLASHDECLINE and lets the
    # fused path serve the round — refuse, never crash. False (default) is the served path
    # byte-for-byte: the seam never resolves the arm, so no query, no allocation and no kernel.
    # True is numerically equivalent, NOT bit-identical (reordered accumulation, fp16 P), and is
    # gated at runtime by a once-per-layer bounded-diff audit against the fused path
    # (INKLING-FLASHAUDIT). tests/cpu/inkling_fa_prefill_fence.py compiles and RUNS the production
    # kernel, launcher and tensor layer against a CPU shim: it pins the derivation, the refusals and
    # the band-fold numerics, and says plainly that on-card rate is pending.
    inkling_attn_flashprefill: bool = False

    # Routed-expert WEIGHT RESIDENCE ledger for the Inkling 2 MoE block: True makes
    # InklingMoE.forward census, every _MOE_EXPERTX_RECENSUS forwards, which device each routed
    # expert's weight tensors (trellis/suh/svh) live on and whether their addresses moved without
    # unload, and log INKLING-MOE-EXPERTX every _MOE_EXPERTX_LOG_EVERY forwards. It exists to size
    # the thing a routed-expert prefetch would have to hide: if the routed weights are already on
    # the compute device from load onwards, no page-in/HtoD/cache-fetch per selection exists and
    # the overlap is zero by construction (the 2026-11-27 read found exactly that: the expert
    # Linears load onto the device in InklingMoE.load, the coop tier references them by pinned
    # device pointer, the engine's page tiers carry K/V pages not weights, and the only
    # host-resident weight mode — pin_linears — is gated to the vision component, while the CPU
    # expert offload lives in modules/block_sparse_mlp_cpu.py, which this arch does not use).
    # False (default) is the served path: the ledger is never touched, so the block stays
    # byte-identical. Checked per call, so both arms run in one process without a reload.
    # tests/cpu/inkling_moe_expertx_fence.py pins the census, the movement counter, the cadence,
    # the sync-free/no-alloc armed path and this default.
    inkling_moe_expert_residency_ledger: bool = False

    # Grouped expert tier for the Inkling 2 MoE in the eager MULTI-TOKEN regime (t > 1, not
    # capturing): gather, gate/up + softcap-swiglu and down for every routed entry run inside
    # two ext launches whose rows come from the device order_all; the combine stays one
    # full-order index_add_ (same per-token sequence as the per-group loop — bit-identical).
    # False (default) keeps today's python dispatch verbatim; t == 1 and capture never take
    # this arm (regime seam). Checked per forward call (exllamav3_ext/moe_group/README.md;
    # fences: tests/cpu/inkling_moe_grouped_fence.py + tests/cpu/moe_fused_dispatch_repro.py)
    inkling_moe_grouped_ext: bool = False

    # LSA-style two-level prefilter for QSA block selection (modules/lsa_prefilter.py).
    # Long-context QSA selection scores EVERY visible pooled block per query row
    # (modules/qsa_indexer.py _select_rows); that scan, not the sparse attention itself,
    # is the term that grows with the context. True inserts a level-1 pass first: blocks
    # group into similarity buckets inside window-sized spans, a row scores the bucket
    # centroids with the SAME per-head ReLU-sum semantics as block_scores, keeps its
    # lsa_prefilter_top_p buckets, and full block scoring runs only inside them. False
    # (default) leaves the selection kernels untouched. Checked per call at the eager
    # selection seams (select_indices / select_indices_paged, batch >= 1), so both arms
    # run in one process; the graph-decode selection path is unaffected until a fused
    # kernel variant lands. lsa_prefilter_min_pools: visible blocks below which the
    # prefilter must not arm (the level-1 pass only pays once its scan saving beats its
    # own cost); lsa_prefilter_bucket: pooled blocks per level-1 bucket;
    # lsa_prefilter_top_p: buckets expanded. Selection quality, pooled-plane coverage
    # and CPU timings are pinned by tests/cpu/lsa_prefilter_fence.py.
    lsa_prefilter: bool = False
    lsa_prefilter_bucket: int = 16
    lsa_prefilter_top_p: int = 256
    lsa_prefilter_min_pools: int = 2048

    def __init__(self):
        # With the int8 GEMV mode (on by default), separate int8 GEMV calls beat the fused MGEMM
        # only when a single matrix is wide enough to fill the GPU on its own (and K is within the
        # int8 gate); narrow same-input pairs stay fused, where batching is what restores
        # utilization. Only pairs the int8 path can take (mul1 codebook) are ever unfused
        # (the int8 mode is off by default on ROCm, see exl3_gemv_int8.cu)
        if INT8_GEMV_MODE > 0:
            self.mgemm_K_threshold = int(os.environ.get("EXL3_MGEMM_K_THRESHOLD", 6))
            self.mgemm_n_threshold = int(os.environ.get("EXL3_MGEMM_N_THRESHOLD", 8192))
        self.mgemm_K_env = "EXL3_MGEMM_K_THRESHOLD" in os.environ
        # Experimental: run the routed experts of the first N block-sparse MoE layers on the CPU
        # (weights in system RAM). Layer-split mode only. Budgets and counters are per component
        # ("text" for the main model; other components, e.g. an MTP head sharing this config, use
        # the draft budget), and each component gets its own worker process so late-loading
        # components never race an already-started worker
        self.moe_cpu_offload = int(os.environ.get("EXL3_MOE_CPU_OFFLOAD", 0))
        self.draft_moe_cpu_offload = 0
        self.moe_cpu_offload_assigned = {}
        # Experimental: per-layer expert split — run the TAIL N routed experts of every
        # eligible block-sparse MoE layer on the CPU worker instead of whole layers, so the
        # CPU GEMMs overlap each layer's own GPU expert compute. Per component like the whole-layer
        # budgets, and a component takes one or the other: a draft component sharing this config
        # stays on the GPU unless it is given a split of its own, sized for its own expert count.
        # Layer-split mode only; requires mul1-codebook experts
        self.moe_cpu_split = int(os.environ.get("EXL3_MOE_CPU_SPLIT", 0))
        self.draft_moe_cpu_split = 0
        # Pinned expert arena for the CPU worker: the worker's expert weights live in
        # shared chunks the parent maps and page-locks, so streamed prefill DMAs expert blocks
        # straight out of the arena and the per-layer split can promote experts into spare GPU
        # slots on the fly (see moe_cpu_host.MoeCpuTuning). EXL3_MOE_PINNED_ARENA is the default
        self.moe_cpu_pinned_arena = os.environ.get("EXL3_MOE_PINNED_ARENA", "0") != "0"
        self.moe_cpu_component = "text"
        # Worker thread count per component; None defers to EXL3_MOE_CPU_THREADS, then MoeCpuTuning
        # (see moe_cpu_host.MoeCpuTuning)
        self.moe_cpu_threads = None
        self.draft_moe_cpu_threads = None
        # Store the vision component's linear-layer weights (fp16 weight or EXL3 trellis) in
        # pinned host memory instead of VRAM, computing straight from a zero-copy device alias.
        # Set before loading the vision component
        self.vision_pinned = os.environ.get("EXL3_VISION_PINNED", "0") != "0"
        # Stream an n-gram embedding table (PLE models, e.g. Qwen3.8-Flash-Next) from disk with
        # per-forward row gathers instead of loading the whole table into system RAM (tens of
        # GB). Set before loading the model
        self.ngram_stream_from_disk = os.environ.get("EXL3_NGRAM_STREAM", "1") != "0"
        # Hold the n-gram table in RAM (implies ngram_stream_from_disk = False) and mlock() it there, so the kernel
        # can neither swap it out nor reclaim it (a swapped row costs a page-in inside the forward). Linux; needs
        # RLIMIT_MEMLOCK to cover the table or CAP_IPC_LOCK. Set before loading the model
        self.ngram_lock = os.environ.get("EXL3_NGRAM_LOCK", "0") != "0"
        # Stream the token embedding table from disk with per-forward row gathers instead of
        # holding it in system RAM. Works for quantized and unquantized tables. Set before
        # loading the model
        self.embed_stream_from_disk = os.environ.get("EXL3_EMBED_STREAM", "0") != "0"
        # Looped (recurrent-depth) Qwen3.8-Flash-Next master toggle. Default OFF keeps every
        # boot on the current single-pass path (defaults are the interface). EXL3_LOOPED_QWEN=1
        # arms the loop; EXL3_LOOPED_QWEN_PASSES overrides the checkpoint's trained num_passes
        # (0 = use the checkpoint value); EXL3_LOOPED_QWEN_OVERLAY points at the FP32
        # ckpt_final.safetensors sidecar, OUTSIDE the pack directory (the loader collects every
        # .safetensors inside the model dir). Set before loading the model
        self.looped_qwen = int(os.environ.get("EXL3_LOOPED_QWEN", "0"))
        self.looped_qwen_passes = int(os.environ.get("EXL3_LOOPED_QWEN_PASSES", "0"))
        self.looped_qwen_overlay = os.environ.get("EXL3_LOOPED_QWEN_OVERLAY", "")

    def use_mgemm(self, K: int, out_features: int, mul1: bool = False, device = None) -> bool:
        # Unfusing only pays when the separate GEMV calls can actually take the int8 path, which
        # requires the mul1 codebook; other tensors always keep the fused MGEMM
        if not mul1:
            return True
        # Fuse when K is at/above the bitrate threshold (int8 GEMV can't take those anyway) or the
        # matrices are too narrow for separate GEMV calls to fill the GPU. The default threshold
        # follows the int8 kernel's per-arch K cap (Hopper takes K = 6 as well, issue #242), unless
        # EXL3_MGEMM_K_THRESHOLD pins it explicitly
        K_thr = self.mgemm_K_threshold
        if K_thr and not self.mgemm_K_env and device is not None:
            import torch
            device = torch.device(device)
            if device.type == "cuda" and device.index is not None:
                from ..ext import exllamav3_ext as ext
                K_thr = ext.exl3_gemv_int8_max_k(device.index) + 1
        return K >= K_thr or (self.mgemm_n_threshold > 0 and out_features < self.mgemm_n_threshold)


class NullConfig:
    def __init__(self):
        self.infer_params = InferParams()


class Config(ABC):
    arch_string = None
    load_isq: bool

    def __init__(
        self,
        directory: str,
        model_classes: dict,
        layer_map: list[int] | str | None = None,
        config_key: str | None = None,
        **kwargs,
    ):
        """
        Read HF model config and prepare it for instantiation and loading

        :param directory:
            Directory containg the model config.json, weights, etc.

        :param layer_map:
            List of layer indices for RYS relayering. Forward passes will traverse the model in this order.
            If layers repeat, attached cache will allocate individual key/value tensors for each instance of
            each layer. Model weights are still loaded in the original layer order.

            Alternatively, can be a string spec, e.g.:
                "0,1,2,3,4,5,6,4,5,6"   list of ints to parse
                "0..6,4..6"             inclusive intervals
                "0..6,4,5,6"            mixed ints and intervals
                "..,4.."                open-ended intervals (limited by model)
        """

        self.directory = directory
        self.model_classes = model_classes
        self.uuid = uuid.uuid4()

        # Verify architecture
        self.config_filename = os.path.join(directory, "config.json")
        with open(self.config_filename, encoding = "utf8") as f:
            self.config_dict = json.load(f)

        assert len(self.config_dict["architectures"]) == 1, \
            f"Multiple architectures defined in {self.config_filename}"

        arch = self.config_dict["architectures"][0]
        assert arch == self.arch_string, \
            f"Unexpected architecture {arch} in {self.config_filename}, should be {self.arch_string}."
        self.architecture = arch

        # Some multimodal wrappers keep the language model's HF config in a named sub-dict.
        # The wrapper architecture is still checked above, while architecture-specific parsers
        # can read model dimensions and layer layouts from the nested language-model config.
        if config_key is not None:
            assert config_key in self.config_dict, \
                f"Missing {config_key!r} in {self.config_filename}"
            # Keep wrapper-level token IDs and shared generation settings available while
            # using the nested config as the source of language-model dimensions.
            self.config_dict = {**self.config_dict[config_key], **self.config_dict}

        # Collect all .safetensors files in directory
        self.stc = SafetensorsCollection(directory, kwargs.get("load_method"), self.get_tensor_name_fixes())

        # Standard params, vocab
        self.bos_token_id = self.read_cfg(int, ["bos_token_id", "text_config->bos_token_id"], None)
        self.eos_token_id = self.read_cfg([int, list], ["eos_token_id", "text_config->eos_token_id"], None)
        self.pad_token_id = self.read_cfg(int, ["pad_token_id", "text_config->pad_token_id"], None)
        # Placeholder token a multimodal prompt carries in place of each image (older configs: image_token_index)
        self.image_token_id = self.read_cfg(int, ["image_token_id", "image_token_index"], None)
        self.vocab_size = self.read_cfg(int, ["vocab_size", "text_config->vocab_size"], None)
        if isinstance(self.eos_token_id, list):
            self.eos_token_id_list = self.eos_token_id
            self.eos_token_id = self.eos_token_id[0]
        else:
            self.eos_token_id_list = [self.eos_token_id]

        # Make sure no None entries in list
        self.eos_token_id_list = [e for e in self.eos_token_id_list if e is not None]

        # Standard params, unused
        self.initializer_range = self.read_cfg(float, "initializer_range", 0.02)

        # Universal params
        self.num_hidden_layers = -1
        self.head_dim = -1
        self.num_q_heads = -1
        self.num_kv_heads = -1
        self.pos_encoding_mode = "NONE"
        # Multimodal configs keep the text model's limit under text_config (Qwen3.5/3.8, Gemma4,
        # Mistral3, GLM-4v/5, Muse, Step3.7 ...); the RoPE settings already read the nested dict,
        # this keeps the public value in step with them
        self.max_position_embeddings = self.read_cfg(
            int,
            ["max_position_embeddings", "text_config->max_position_embeddings"],
            self.default_max_position_embeddings()
        )

        # Main RoPE module (for MRoPE, individual attn layers have their own modules)
        self.g_rope = None

        # Load parameters
        self.load_isq = False

        # Layer map
        if layer_map is None:
            self.layer_map = None
            self.layer_map_str = None
        elif isinstance(layer_map, str):
            self.layer_map = None
            self.layer_map_str = layer_map
        else:
            assert isinstance(layer_map, list), "layer_map must be string or list of ints"
            self.layer_map = layer_map
            self.layer_map_str = None

        # Inference parameters
        self.infer_params = InferParams()


    def get_tensor_name_fixes(self):
        return {}


    def default_max_position_embeddings(self):
        return 8192


    def read_cfg(self, *args):
        """
        Read from config.json, see read()
        """
        return read_dict(self.config_dict, *args)


    def assert_cfg(
        self,
        expected_type: type | list[type],
        keys: str | list[str],
        expected_value = no_value,
        optional = False
    ):
        """
        Read from config.json, see read(). Assert that config item either:
            - has expected value, or
            - has one of the expected values (if expected_value is list), or
            - is not present (if expected_value == no_value), or
        """

        value = self.read_cfg(expected_type, keys, no_value)
        if isinstance(expected_value, list):
            if value not in expected_value:
                raise ValueError(f"Key {keys} expected to be one of {expected_value} but was {value}")
        else:
            if value == no_value and not optional:
                raise ValueError(f"Key {keys} expected but not present.")
            if value != no_value and value != expected_value:
                raise ValueError(f"Key {keys} expected to have value {expected_value} but was {value}")


    @staticmethod
    # def from_directory(directory: str, arch_override: str | None = None, **kwargs) -> Config:
    def from_directory(directory: str, **kwargs) -> Config:
        """
        Create config from the specified directory if it contains a HF model of a supported architecture

        :param directory:
            Directory containing model files

        :param kwargs:
            load_method:
                See exllamav3.loader.safetensors.SafetensorsCollection

        :return:
            Architecture-specific config deriving from Exl2Config
        """

        from exllamav3.architecture.architectures import get_architectures
        architectures = get_architectures()

        config_filename = os.path.join(directory, "config.json")
        with open(config_filename, encoding = "utf8") as f:
            config_dict = json.load(f)

        assert "architectures" in config_dict, f"No architecture defined in {config_filename}"
        archs = config_dict["architectures"]
        assert len(archs) == 1, f"Multiple architectures defined in {config_filename}"
        arch = archs[0]
        # Derived looped-config route (Looped-Qwen4-35B-A3B sidecar release):
        # loop_config lives in the sidecar ckpt_best.json, NOT in the base
        # config.json. With the seam toggle armed (EXL3_LOOPED_QWEN=1) and a
        # loopable Qwen4 config that does not carry loop_config itself, derive
        # the augmented dict (looped arch string + injected loop_config) and
        # hand it to the looped config class. Toggle OFF, configs that already
        # carry loop_config (the X3 contract) and non-loop archs all take the
        # untouched path below.
        derived = None
        if int(os.environ.get("EXL3_LOOPED_QWEN", "0")):
            from exllamav3.architecture.qwen4_exp_loop import derive_looped_config
            derived = derive_looped_config(directory, config_dict)
        if derived is not None:
            arch = derived["architectures"][0]
        assert arch in architectures, f"Unknown architecture {arch} in {config_filename}"

        arch_def = architectures[arch]
        config_class = arch_def["config_class"]
        # config = config_class(directory, arch_override = arch_override, **kwargs)
        if derived is not None:
            config = config_class(directory, derived_config=derived, **kwargs)
        else:
            config = config_class(directory, **kwargs)
        return config


    def read_rope_settings_default(
        self,
        rope_style: RopeStyle,
        default_rope_theta: float = 10000.0,
        default_partial_rotary_factor: float = 1.0,
        config_dict: dict | None = None,
        theta_key: str | list = None,
        override_type: str = None,
        override_head_dim: int | None = None,
        yarn_mscale_ratio: bool = False
    ):
        if config_dict is None:
            config_dict = self.config_dict

        if theta_key is None:
            theta_key = ["rope_theta", "rope_parameters->rope_theta"]

        return RopeSettings(
            head_dim = override_head_dim or self.head_dim,
            rope_theta = read_dict(
                config_dict,
                float,
                theta_key,
                default_rope_theta,
                wrong_type_as_missing = True
            ),
            rope_scaling = read_dict(config_dict, dict, ["rope_scaling", "rope_parameters"], None),
            rotary_dim = read_dict(config_dict, int, "rotary_dim", None),
            partial_rotary_factor = read_dict(
                config_dict,
                float,
                ["partial_rotary_factor", "rope_parameters->partial_rotary_factor"],
                default_partial_rotary_factor,
                wrong_type_as_missing = True
            ),
            max_position_embeddings = read_dict(config_dict, int, "max_position_embeddings", None),
            original_max_position_embeddings = read_dict(config_dict, int, "original_max_position_embeddings", None),
            rope_style = rope_style,
            override_type = override_type,
            yarn_mscale_ratio = yarn_mscale_ratio
        )


    def override_dynamic_seq_len(self, new_max_position_embeddings: int):
        """
        Override max_position_embeddings from the config. Necessary for some models (like Phi) that have two
        sets of RoPE factors, so the correct set can be loaded as the model is initialized. Changing this after
        the model is created has no effect.
        """
        pass
