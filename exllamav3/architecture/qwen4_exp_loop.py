from __future__ import annotations
import json
import os
from typing_extensions import override
import torch
from ..model.config import Config
from ..model.model import Model
from ..model.loop_cd import outlier_guarded_loopcd_hidden
from ..modules.module import Module

# Looped / recurrent-depth Qwen3.8-Flash-Next: the engine carrier of the Strata
# reference implementation (github.com/alesha-pro/Strata, looped Qwen3.8 model).
# Vendored conformance oracle: tests/loop_parity/_vendor/strata_layers.py.
# Reference arch strings are accepted VERBATIM: official HF configs for
# Looped-Qwen3.8-Flash-Next load with config.json untouched. The Looped-Qwen4-35B-A3B
# release carries the SAME loop mechanics over the qwen4_moe member family
# (LoopedQwen4MoeForCausalLM / …ForConditionalGeneration); its classes below reuse
# this seam with the qwen4_moe base config/model (qwen4_exp.py's Qwen4MoeConfig/
# Qwen4MoeModel subclass the Qwen4Exp pair), so no seam logic is duplicated.
#
# Conformance mechanics (judged by tests/loop_fin against the vendored oracle):
#   prelude layers run once -> anchor; core [cs,ce) runs T passes over SHARED
#   quant weights (the reference clones layer shells per pass; we relayer one physical
#   set through config.layer_map — output-equal — with per-pass state isolation from
#   the engine's (layer_idx, layer_instance) state banks); per pass p>=1:
#   x = workspace_entry_p (anchor, m_prev); before each core layer:
#   x = mixer_{p,i}(x, m_prev); pass outputs captured; after the final pass
#   LoopCD-HIDDEN vs pass-0 output (ref "first") or pass-(T-2) output (ref "prev"),
#   omega default 0.0 = identity (published RLVR recipe); coda runs once.
#   With EXL3_LOOPED_QWEN unset, effective T=1 -> the EXACT Qwen4ExpModel graph and
#   forward (the reference's own T<=1 passthrough).

#: Stock member arch strings the derived-config route maps onto the looped
#: variants (the 35B sidecar releases carry loop_config in ckpt_best.json, so
#: their BASE config.json still names the stock arch).
_PLAIN_TO_LOOPED = {
    "Qwen4ExpForCausalLM": "LoopedQwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration": "LoopedQwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "LoopedQwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration": "LoopedQwen4MoeForConditionalGeneration",
}


def _has_loop_config(cfg: dict) -> bool:
    if "loop_config" in cfg:
        return True
    tc = cfg.get("text_config")
    return isinstance(tc, dict) and "loop_config" in tc


def sidecar_json(path: str) -> str:
    """Producer metadata json paired with an overlay sidecar. A converted
    directory prefers the legacy ckpt_final.json (X3) and falls back to
    ckpt_best.json; a safetensors path uses the stem-mate sibling
    (ckpt_best.safetensors -> ckpt_best.json), falling back to the legacy
    ckpt_final.json when no stem-mate exists. Never invents a file: callers
    check existence and fail closed."""
    if os.path.isdir(path):
        for name in ("ckpt_final.json", "ckpt_best.json"):
            p = os.path.join(path, name)
            if os.path.isfile(p):
                return p
        return os.path.join(path, "ckpt_final.json")
    mate = os.path.join(os.path.dirname(path),
                        os.path.splitext(os.path.basename(path))[0] + ".json")
    if os.path.isfile(mate):
        return mate
    return os.path.join(os.path.dirname(path), "ckpt_final.json")


def derive_looped_config(directory: str, config_dict: dict) -> dict | None:
    """Derived-config route for the Looped-Qwen4-35B-A3B sidecar release
    (called ONLY when EXL3_LOOPED_QWEN is armed; see Config.from_directory).
    The release ships ckpt_best.safetensors + ckpt_best.json and NO looped
    config.json: loop_config lives in the sidecar json. Returns a copy of the
    base dict with loop_config injected (at the level read_cfg traverses:
    top-level, or inside text_config for the nested CG release) and
    architectures swapped to the looped variant, so loader dispatch lands on
    Qwen4MoeLoop{Config,Model}. Returns None when nothing must change:
    the dict already carries loop_config (the X3 contract, config.json is
    self-describing, path byte-for-byte) or the arch is not a loopable Qwen4
    member. Raises fail-closed for loop-family configs that cannot be armed.
    Never mutates config_dict."""
    if _has_loop_config(config_dict):
        return None
    arch = (config_dict.get("architectures") or ["<missing>"])[0]
    if not arch.startswith("Qwen4"):
        return None
    looped = _PLAIN_TO_LOOPED.get(arch)
    if looped is None:
        raise ValueError(
            f"LoopedQwen4: EXL3_LOOPED_QWEN armed but config.json arch {arch!r} "
            f"has no loop_config and no derived mapping (known: "
            f"{sorted(_PLAIN_TO_LOOPED)}); fail-closed")
    ov = os.environ.get("EXL3_LOOPED_QWEN_OVERLAY", "")
    if not ov:
        raise ValueError(
            "LoopedQwen4: derived config needs EXL3_LOOPED_QWEN_OVERLAY=<path> "
            "(the ckpt_best.safetensors or converted dir carrying ckpt_best.json)")
    cj = sidecar_json(ov)
    if not os.path.isfile(cj):
        raise FileNotFoundError(
            f"LoopedQwen4: derived config found no sidecar json next to {ov} "
            f"(looked for {cj})")
    with open(cj, encoding="utf8") as f:
        jlc = json.load(f).get("loop_config", {})
    if not jlc:
        raise ValueError(f"LoopedQwen4: sidecar {cj} carries no loop_config")
    derived = dict(config_dict)
    if isinstance(derived.get("text_config"), dict):
        text = dict(derived["text_config"])
        text["loop_config"] = dict(jlc)
        derived["text_config"] = text
    else:
        derived["loop_config"] = dict(jlc)
    derived["architectures"] = [looped]
    return derived


KEY_ANCHOR = "loop_anchor"
KEY_PASS_PREV = "loop_pass_prev"     # output of the previous pass (reference m_prev)
KEY_PASS_PREV2 = "loop_pass_prev2"   # output of the pass before that (LoopCD ref "prev")
KEY_M0 = "loop_m0"                   # pass-0 core output (LoopCD ref "first")


class Qwen4ExpLoopConfig(Config):
    arch_string = "LoopedQwen4ExpForCausalLM"
    #: arch strings this seam accepts from config.json, verbatim (loader dispatch
    #: resolves the class by the SAME string via architecture/architectures.py)
    arch_whitelist = ("LoopedQwen4ExpForCausalLM",
                      "LoopedQwen4ExpForConditionalGeneration")
    loop_model_class = None

    @classmethod
    def _base_config_class(cls):
        """Stock member config the seam parses through (dims, PLE ids, vision
        probe). Overridden by the qwen4_moe members below; the Exp default keeps
        the original Qwen4Exp behaviour unchanged."""
        from .qwen4_exp import Qwen4ExpConfig
        return Qwen4ExpConfig

    @classmethod
    def base_model_class(cls):
        """Stock (non-looped) model class the seam splices onto — the engine's
        own config→text_model mapping, so members never redeclare it."""
        return cls._base_config_class().text_model()

    def __init__(self, directory: str, derived_config: dict | None = None, **kwargs):
        import json, os
        base = self._base_config_class()
        # Base parse via the stock member config. The stock config hard-asserts
        # its own arch_string; looped checkpoints carry LoopedQwen* strings, so
        # widen the base check JUST for this construction, then enforce OUR
        # whitelist below.
        with open(os.path.join(directory, "config.json"), "r", encoding="utf8") as fh:
            raw_arch = (json.load(fh).get("architectures") or ["<missing>"])[0]
        _orig = base.arch_string
        base.arch_string = raw_arch
        try:
            parent = base(directory, **kwargs)
        finally:
            base.arch_string = _orig
        self.__dict__.update(parent.__dict__)
        for _attr in ("use_moe", "text_cfg", "indexer_defaults"):
            if hasattr(base, _attr) and _attr not in self.__dict__:
                setattr(self, _attr, getattr(base, _attr))
        if self.loop_model_class is not None and isinstance(getattr(self, "model_classes", None), dict):
            self.model_classes = dict(self.model_classes)
            self.model_classes["text"] = self.loop_model_class
        if derived_config is not None:
            # Derived-config route (Config.from_directory -> derive_looped_config):
            # the file itself carries the STOCK arch and no loop_config; the base
            # parse correctly consumed the file, and every read from here on sees
            # the derived dict (loop_config injected + looped arch), which is a
            # strict superset of the file dict.
            self.config_dict = derived_config
            self.architecture = (derived_config.get("architectures") or ["<missing>"])[0]
        else:
            self.architecture = parent.architecture  # verified against OUR whitelist below
        assert self.architecture in self.arch_whitelist, \
            f"Unexpected architecture {self.architecture} " \
            f"({self.arch_string} requires a whitelisted LoopedQwen arch string)"
        self.arch_string = self.architecture
        lc = self.read_cfg(dict, ["loop_config", "text_config->loop_config"], {}) or {}
        self.loop_cfg = dict(lc)
        self.loop_core_start = int(lc.get("core_start", 0))
        self.loop_core_end = int(lc.get("core_end", 0))
        self.loop_passes_train = int(lc.get("num_passes", 1))
        self.loop_max_passes = int(lc.get("max_passes", 8))
        self.loop_mode = str(lc.get("mode", "gated_workspace"))
        self.mixer_rank = int(lc.get("mixer_rank", 128))
        self.entry_rank = int(lc.get("entry_rank", 128))
        self.lora_rank = int(lc.get("lora_rank", 16))
        self.lora_alpha = float(lc.get("lora_alpha", 32.0))
        self.loop_cd_omega = float(lc.get("loop_cd_omega", 0.0))
        self.loop_cd_ref = str(lc.get("loop_cd_ref", "prev"))
        self.loop_cd_rms_match = bool(lc.get("loop_cd_rms_match", True))
        assert self.loop_mode in ("gated_workspace", "anchor_reset", "residual_refine"), \
            f"LoopedQwen4Exp: unsupported loop mode {self.loop_mode!r}"
        # Master toggle; default OFF preserves current behaviour
        import os
        self.looped_qwen = int(os.environ.get("EXL3_LOOPED_QWEN", "0"))
        self.looped_qwen_passes = int(os.environ.get("EXL3_LOOPED_QWEN_PASSES", "0"))
        self.looped_qwen_overlay = os.environ.get("EXL3_LOOPED_QWEN_OVERLAY", "")
        self.loop_passes = int(self.looped_qwen_passes) if self.looped_qwen_passes > 0 \
            else self.loop_passes_train
        if self.loop_passes > self.loop_max_passes:
            raise ValueError(f"LoopedQwen4Exp: passes {self.loop_passes} > trained "
                             f"max_passes {self.loop_max_passes} (reference clamp; "
                             f"trained T={self.loop_passes_train})")
        self.loop_enabled = (bool(self.looped_qwen) and self.loop_passes > 1
                             and 0 <= self.loop_core_start < self.loop_core_end <= self.num_hidden_layers)
        # The runtime loop-count probe and the mid-loop guards read config.loop_enabled
        # on the SAME instance the model carries (Model.__init__ stores self.config =
        # this object), and set_loop_passes only writes the config copy — so mirroring
        # loop_enabled here on self completes the contract. A Config has no `.config`
        # attribute while it is still constructing itself, so assigning
        # self.config.loop_enabled here would crash the parse.
        # Reference hard constraint: every PLE layer lives in the prelude (a PLE
        # inside the loop would re-hash n-grams per pass). ple_layer_ids are 1-based.
        ple0 = [pid - 1 for pid in self.ple_layer_ids]
        if self.loop_enabled:
            bad = sorted(l for l in ple0 if l >= self.loop_core_start)
            assert not bad, \
                f"LoopedQwen4Exp: PLE layer(s) {bad} must precede core_start={self.loop_core_start}"
        # layer_map is installed by the model only in the looped build; base-init
        # must see the unmapped graph
        self.layer_map = None
        self.layer_map_str = None

    def loop_layer_spans(self):
        return self.loop_core_start, self.loop_core_end, self.loop_passes

    def __getattr__(self, name: str):
        base = self._base_config_class()
        if hasattr(base, name):
            return getattr(base, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


class Qwen4ExpLoopModel(Model):
    config_class = None  # bound per variant below

    def __init__(self, config, **kwargs):
        # Build through the STOCK member model (module graph + key wiring),
        # then splice the loop seam. Toggle-off leaves the graph untouched.
        # Member selection follows the config class (qwen4_exp for the Exp
        # seam, qwen4_moe for the 35B seam) via config.text_model()'s mapping.
        base = type(config).base_model_class()
        tmp = base.__new__(base)
        base.__init__(tmp, config, **kwargs)
        self.__dict__.update(tmp.__dict__)
        self.loop_aux = []
        self.overlay_loaded = False
        if not getattr(config, "loop_enabled", False):
            return
        self._build_loop_seam(config)

    def _seam_module(self, name: str, c):
        if name == "anchor":
            return LoopSeamModule("loop.anchor", "cap", key_slot=KEY_ANCHOR)
        if name.startswith("entry"):
            return LoopSeamModule(f"loop.{name}", "entry", mode=c.loop_mode)
        if name.startswith("mixer"):
            return LoopSeamModule(f"loop.{name}", "mixer")
        if name.startswith("cap"):
            return LoopSeamModule(f"loop.{name}", "cap", first=(name == "cap0"))
        if name == "cd":
            m = LoopSeamModule("loop.cd", "loopcd")
            m.cd_omega = c.loop_cd_omega
            m.cd_ref = c.loop_cd_ref
            m.cd_rms_match = c.loop_cd_rms_match
            return m
        raise RuntimeError(f"LoopedQwen4Exp: unknown seam {name!r}")

    def _build_loop_seam(self, c):
        cs, ce, T = c.loop_layer_spans()
        n = c.num_hidden_layers
        blocks, ples, head, tail = {}, {}, [], []
        for m in self.modules:
            li = m.layer_idx
            if li is None or li < 0:
                (head if not blocks else tail).append(m)
                if li is not None and li < 0:      # PLE carries -(idx+1)
                    ples[-li - 1] = m
            else:
                blocks[li] = m
        assert len(blocks) == n, f"LoopedQwen4Exp: expected {n} blocks, found {len(blocks)}"
        pid = {id(v) for v in ples.values()}
        head = [m for m in head if id(m) not in pid]
        tail = [m for m in tail if id(m) not in pid]
        # Retain the unmapped base so set_loop_passes can re-splice at a new T
        # without reloading weights (the blocks keep their loaded tensors).
        self._loop_base = (head, dict(blocks), ples, tail)
        self._loop_epoch = getattr(self, "_loop_epoch", 0)
        self._splice_loop_chain(c, cs, ce, T, head, blocks, ples, tail)

    def _splice_loop_chain(self, c, cs, ce, T, head, blocks, ples, tail):
        from ..model.loop_layout import build_loop_layout
        n = c.num_hidden_layers
        lay = build_loop_layout(n, cs, ce, T,
                                tuple(sorted(int(p) - 1 for p in c.ple_layer_ids)))
        chain = []
        for item in lay["physical"]:
            if item.kind == "block":
                m = blocks[item.ref]
            elif item.kind == "ple":
                m = ples[item.ref]
            else:
                m = self._seam_module(item.ref, c)
            new_idx = len(chain)
            m.layer_idx = new_idx
            for sm in m:
                if getattr(sm, "layer_idx", None) is not None:
                    sm.layer_idx = new_idx
            chain.append(m)
        self.modules = head + chain + tail
        self.first_block_idx = len(head)
        self.last_kv_module_idx = len(head) + lay["block_pos"][n - 1]
        self.logit_layer_idx = len(self.modules) - 1
        c.layer_map = lay["lm"]
        c.layer_map_str = None
        self.modules_dict = None            # rebuilt lazily over the new list
        self.prepare_layer_map()            # recompute fwd_modules + instance counts
        from ..modules.hyperconnections import GatedResidual
        GatedResidual.link_sites(self.modules)
        for bi in range(max(0, cs - 1), ce):
            blk = blocks.get(bi)
            mlp_hc = getattr(blk, "mlp_hc", None) if blk is not None else None
            if isinstance(mlp_hc, GatedResidual):
                mlp_hc.next_site = None
        self.loop_aux = [m for m in chain if isinstance(m, LoopSeamModule)]
        print(f"[LOOPFIN] graph: n={n} core=[{cs},{ce}) T={T} mode={c.loop_mode} "
              f"omega={c.loop_cd_omega} ref={c.loop_cd_ref} map_len={len(lay['lm'])} "
              f"inner={len(chain)} aux={len(self.loop_aux)}")

    def set_loop_passes(self, n: int):
        """Runtime loop-depth mutation (serving front-ends change depth at runtime).
        Re-splices
        the seam at the new T from the retained base modules (weights stay resident),
        clears the old per-pass adapters, re-mounts the overlay (carriers + LoRA folds
        for the new T), and bumps the epoch so stale loop state / graphs invalidate.
        Returns {previous, current, epoch, map_len}. Fail-closed on invalid depth."""
        n = int(n)
        c = self.config
        if not getattr(c, "looped_qwen", 0):
            raise RuntimeError("set_loop_passes: loop lane not enabled (EXL3_LOOPED_QWEN=0)")
        if n < 1 or n > c.loop_max_passes:
            raise ValueError(f"set_loop_passes: n={n} outside [1, {c.loop_max_passes}]")
        if not hasattr(self, "_loop_base"):
            raise RuntimeError("set_loop_passes: base modules not retained (seam never built)")
        previous = int(c.loop_passes)
        if n == previous:
            return {"previous": previous, "current": n,
                    "epoch": self._loop_epoch, "map_len": len(c.layer_map or [])}
        head, blocks, ples, tail = self._loop_base
        c.loop_passes = n
        c.loop_enabled = (bool(c.looped_qwen) and n > 1
                          and 0 <= c.loop_core_start < c.loop_core_end <= c.num_hidden_layers)
        # Drop the old per-pass adapters from the reused block modules before re-mount.
        for m in blocks.values():
            for sm in m:
                lp = getattr(sm, "lora_perpass", None)
                if lp:
                    lp.clear()
        self._splice_loop_chain(c, c.loop_core_start, c.loop_core_end, n,
                                head, blocks, ples, tail)
        self.overlay_loaded = False
        if c.loop_enabled:
            self.mount_loop_overlay()
        self._loop_epoch += 1
        return {"previous": previous, "current": n,
                "epoch": self._loop_epoch, "map_len": len(c.layer_map or [])}

    # ---- overlay mount ------------------------------------------------------

    @override
    def load(self, *args, **kwargs):
        r = super().load(*args, **kwargs)
        if getattr(self.config, "loop_enabled", False) and not self.overlay_loaded:
            self.mount_loop_overlay()
        return r

    @override
    def load_gen(self, *args, **kwargs):
        for m in self.loop_aux:
            m._in_load = True
        try:
            yield from super().load_gen(*args, **kwargs)
        finally:
            for m in self.loop_aux:
                m._in_load = False
        if getattr(self.config, "loop_enabled", False) and not self.overlay_loaded:
            self.mount_loop_overlay()

    def overlay_files(self, path: str):
        """Sidecar is ONE safetensors (real ckpt_final.safetensors or
        ckpt_best.safetensors) or a converted directory holding shard .safetensors
        files + the producer json. The json is located by sidecar_json: stem-mate
        sibling (ckpt_best.safetensors -> ckpt_best.json) or the legacy
        ckpt_final.json; directories prefer ckpt_final.json then ckpt_best.json."""
        if os.path.isdir(path):
            shards = sorted(os.path.join(path, f) for f in os.listdir(path)
                            if f.endswith(".safetensors"))
            cj = sidecar_json(path)
            assert shards and os.path.isfile(cj), \
                f"overlay dir {path}: need shard *.safetensors + ckpt_final.json"
            return shards, cj
        assert os.path.isfile(path), \
            f"LoopedQwen4Exp overlay file missing: {path}"
        return [path], sidecar_json(path)

    def mount_loop_overlay(self, path: str | None = None):
        """Consume the FP32 overlay sidecar: per-pass LoRA folds onto Linear.lora_perpass
        + FP32 carrier staging. FAIL-CLOSED: loop-ON with no readable overlay raises.
        Inside a quantized pack directory the LoRA halves bind through loop_overlay.
        bind_target's lora-suffix rewrites onto the already-loaded quant Linears."""
        from ..model.loop_overlay import (load_loop_lora, stage_carriers,
                                          carrier_consumed_names, OverlayLayout)
        from safetensors.torch import load_file
        c = self.config
        path = path or c.looped_qwen_overlay
        if not path:
            raise FileNotFoundError(
                "LoopedQwen4Exp: EXL3_LOOPED_QWEN=1 requires EXL3_LOOPED_QWEN_OVERLAY=<path>; "
                "fail-closed, never a silent base-weights loop")
        files, ckpt_json = self.overlay_files(path)
        if os.path.isfile(ckpt_json):
            with open(ckpt_json, encoding="utf8") as f:
                jlc = json.load(f).get("loop_config", {})
            for k, ours in (("core_start", c.loop_core_start), ("core_end", c.loop_core_end),
                            ("mode", c.loop_mode)):
                if k in jlc and jlc[k] != ours:
                    raise ValueError(f"LoopedQwen4Exp: {os.path.basename(ckpt_json)} "
                                     f"{k}={jlc[k]!r} disagrees with config.json {ours!r}")
        tensors = {}
        for fp in files:
            tensors.update(load_file(fp))
        cs, ce, T = c.loop_layer_spans()
        # Producer-grammar dispatch: the ckpt_best release addresses tensors
        # ABSOLUTELY (layers.<L>…, cross_pass_mixers.<L>…). The layout is derived
        # from the already-cross-checked loop_config; the legacy relative dialect
        # (X3) keeps layout=None and its byte-for-byte path.
        abs_dialect = any(n.startswith("layers.") or n.startswith("cross_pass_mixers.")
                          for n in tensors)
        layout = (OverlayLayout.from_producer(c.loop_cfg, c.num_hidden_layers)
                  if abs_dialect else None)
        entries, mixers = stage_carriers(
            tensors, hidden_size=c.hidden_size, hc_mult=c.hc_mult,
            entry_rank=c.entry_rank, mixer_rank=c.mixer_rank,
            core_steps=ce - cs, T=T, storage_dtype=torch.bfloat16, layout=layout)
        if self.modules_dict is None:
            self.modules_dict = {m.key: m for m in self}
        adapter, census = load_loop_lora(
            tensors, modules_dict=self.modules_dict, loop_config=c.loop_cfg, T=T,
            layout=layout)
        aux = [m for m in self.loop_aux if m.slot_kind in ("entry", "mixer")]
        k = 0
        dev = next(m for m in self.modules if m.key and m.key.endswith(f"layers.{cs}")).device
        if c.loop_mode == "gated_workspace":
            for p in range(1, T):
                aux[k].attach(entries[p - 1], dev); k += 1
                for i in range(ce - cs):
                    if mixers[p - 1][i] is None:   # sparse declared-mixer layout
                        aux[k].disable()
                    else:
                        aux[k].attach(mixers[p - 1][i], dev)
                    k += 1
        else:
            # anchor_reset / residual_refine: no entry carrier; mixers still staged
            for p in range(1, T):
                for i in range(ce - cs):
                    if mixers[p - 1][i] is None:
                        aux[k + 1].disable()
                    else:
                        aux[k + 1].attach(mixers[p - 1][i], dev)
                k += 1 + (ce - cs)
        self.overlay_loaded = True
        consumed = carrier_consumed_names(ce - cs, T, layout=layout)
        print(f"[LOOPFIN] overlay mounted: T={T} tensors={census.total} "
              f"accounted={census.accounted}/{census.total} carriers={len(consumed)} "
              f"adapters_bound=yes path={path}")
        return census

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        # Fresh per-forward loop state (the loop re-runs every forward, eager and
        # graph alike; stale anchors from a previous step must never leak)
        for key in (KEY_ANCHOR, KEY_PASS_PREV, KEY_PASS_PREV2, KEY_M0):
            params.pop(key, None)
        return type(self.config).base_model_class().prepare_inputs(self, input_ids, params)

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        return type(self.config).base_model_class().default_chat_prompt(self, prompt, system_prompt)


class LoopSeamModule(Module):
    """One engine Module per carrier/capture position. Pure function of (x, params)
    plus a staged carrier; no hidden device state. CPU-importable and CUDA-graph
    friendly."""

    def __init__(self, name: str, slot_kind: str, key_slot: str | None = None,
                 mode: str = "gated_workspace", first: bool = False):
        super().__init__(config=None, key=name, qmap=None)
        self.slot_kind = slot_kind
        self.key_slot = key_slot
        self.disabled = False
        self.mode = mode
        self.first = first
        self.carrier = None
        self.cd_omega = 0.0
        self.cd_ref = "prev"
        self.cd_rms_match = True

    def attach(self, carrier, device):
        self.carrier = carrier.to(device) if device is not None else carrier

    def disable(self):
        """Sparse declared-mixer layout: this (pass, step) has NO producer mixer,
        so the seam is identity. Explicit opt-out only — a mixer that WAS declared
        but never attached (the X3/dense lane) still fail-closes in forward."""
        self.disabled = True

    @override
    def optimizer_targets(self):
        return []

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None):
        sk = self.slot_kind
        if sk == "cap":
            snap = x.clone()
            prev = params.get(KEY_PASS_PREV)
            if prev is not None:
                params[KEY_PASS_PREV2] = prev
            params[KEY_PASS_PREV] = snap
            # The anchor seam carries key_slot=KEY_ANCHOR: publish the anchor
            # (prelude output) so the workspace-entry carrier mixes against it.
            # Without this the anchor is never written and the entry gate reads
            # an unset/stale anchor -> garbage across passes.
            if self.key_slot is not None:
                params[self.key_slot] = snap
            if self.first:
                params[KEY_M0] = snap
            return x
        if sk == "entry":
            anchor = params[KEY_ANCHOR]
            if self.mode == "anchor_reset":       # reference variant: x = anchor
                return anchor
            if self.mode == "residual_refine":    # reference variant: x = m_prev
                return x
            if self.carrier is None:
                if getattr(self, "_in_load", False):
                    return x
                raise RuntimeError(f"{self.key}: workspace-entry carrier not mounted (fail-closed)")
            return self.carrier(anchor, x)
        if sk == "mixer":
            if self.disabled:
                return x
            if self.carrier is None:
                if getattr(self, "_in_load", False):
                    return x
                raise RuntimeError(f"{self.key}: cross-pass mixer carrier not mounted (fail-closed)")
            return self.carrier(x, params[KEY_PASS_PREV])
        if sk == "loopcd":
            ref = params[KEY_M0] if self.cd_ref == "first" else params[KEY_PASS_PREV2]
            return outlier_guarded_loopcd_hidden(
                x, ref, omega=self.cd_omega, rms_match_enabled=self.cd_rms_match)
        raise RuntimeError(f"{self.key}: unknown seam {sk}")


class Qwen4ExpLoopCGConfig(Qwen4ExpLoopConfig):
    """Second official arch string accepted verbatim (multimodal-wrapper release)."""
    arch_string = "LoopedQwen4ExpForConditionalGeneration"


Qwen4ExpLoopModel.config_class = Qwen4ExpLoopConfig
Qwen4ExpLoopConfig.loop_model_class = Qwen4ExpLoopModel


class Qwen4ExpLoopCGModel(Qwen4ExpLoopModel):
    config_class = Qwen4ExpLoopCGConfig


Qwen4ExpLoopCGConfig.loop_model_class = Qwen4ExpLoopCGModel


# ---- Looped Qwen4-35B-A3B (qwen4_moe members) --------------------------------
# Same seam, stock member bases: Qwen4MoeConfig is the FLAT (text_cfg=None)
# qwen4_moe config, Qwen4MoeVLConfig the nested text_config one — the release's
# two published arch strings map onto them exactly like Qwen4MoeForCausalLM /
# Qwen4MoeForConditionalGeneration map onto the non-looped pair (qwen4_exp.py).
# loop_config lives in the sidecar ckpt_best.json, NOT config.json:
# the seam injects it from EXL3_LOOPED_QWEN_OVERLAY's sibling json when absent.

class Qwen4MoeLoopConfig(Qwen4ExpLoopConfig):
    arch_string = "LoopedQwen4MoeForCausalLM"
    arch_whitelist = ("LoopedQwen4MoeForCausalLM",
                      "LoopedQwen4MoeForConditionalGeneration")

    @classmethod
    def _base_config_class(cls):
        from .qwen4_exp import Qwen4MoeConfig
        return Qwen4MoeConfig


class Qwen4MoeLoopCGConfig(Qwen4MoeLoopConfig):
    """Multimodal-wrapper arch string, accepted verbatim like the Exp CG variant."""
    arch_string = "LoopedQwen4MoeForConditionalGeneration"

    @classmethod
    def _base_config_class(cls):
        from .qwen4_exp import Qwen4MoeVLConfig
        return Qwen4MoeVLConfig


class Qwen4MoeLoopModel(Qwen4ExpLoopModel):
    config_class = Qwen4MoeLoopConfig


Qwen4MoeLoopConfig.loop_model_class = Qwen4MoeLoopModel


class Qwen4MoeLoopCGModel(Qwen4ExpLoopModel):
    config_class = Qwen4MoeLoopCGConfig


Qwen4MoeLoopCGConfig.loop_model_class = Qwen4MoeLoopCGModel