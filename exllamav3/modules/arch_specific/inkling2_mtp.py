from __future__ import annotations
from typing_extensions import override
import warnings
import torch
import torch.nn.functional as F
from .. import Linear, Module, RMSNorm
from ...model.config import Config
from ...util.device_copy import to_device
from ...architecture import gs_witness_f as gs_wf
from ...ext import exllamav3_ext as ext

"""
Modules of the Inkling 2 block drafter (the "mtp" component, architecture/inkling2_loop_mtp.py). Reference:
vLLM models/inkling2/nvidia/dspark.py.
"""

# Named tolerance for the batch-vs-single identity-readout self-check: a misplaced
# bias (magnitude ~0.1+) trips it, while fp32-of-half GEMM rounding (~1e-6 on the
# CPU probe; fp16 one-hot reads are exact) does not.
SELF_CHECK_ATOL = 0.01

# Fail-closed unquantized-head contract. The upstream markov head stays UNQUANTIZED
# (see the Inkling2MarkovHead class doc and its raw-weight preference on load). When
# the loader silently tolerates EXL3-quantized component groups, a pack can ship a
# quantized head and draft acceptance silently collapses. Default False = a quantized
# head is refused loudly. A caller may flip this to True KNOWINGLY to assemble the
# degraded path anyway (with a warning).
ALLOW_QUANTIZED_MARKOV_HEAD = False

# Component-group suffixes of an EXL3-quantized linear; used only to NAME the offending groups in
# the gate error, never to assemble (assembly lives in assemble_exl3_weight below).
QUANT_COMPONENT_SUFFIXES = (".trellis", ".suh", ".svh", ".mul1")


def exl3_identity_readout(linear, in_features: int, device, chunk: int = 1024) -> torch.Tensor:
    """
    Recover a loaded Linear's weight columns as (in_features, out_features) fp32 by feeding
    identity rows: a one-hot input makes the GEMM emit exactly one weight column per row (plus
    the Linear's own bias, which the caller subtracts). Output buffers are zero-initialized
    before the diagonal write, so nothing uninitialized reaches the readout.
    """
    rows = []
    for i0 in range(0, in_features, chunk):
        nrows = min(chunk, in_features - i0)
        eye = torch.zeros((nrows, in_features), dtype = torch.half, device = device)
        idx = torch.arange(nrows, device = device)
        eye[idx, i0 + idx] = 1.0
        rows.append(linear.forward(eye, {}).float())
    return torch.cat(rows, dim = 0)


def assemble_exl3_weight(config, base_key: str, in_features: int, out_features: int, device) -> torch.Tensor:
    """
    Pack-compat fallback for the markov head: some Inkling 2 Mini packs carry the
    head's rnn_proj/hidden_out as exl3 component groups ({base_key}.trellis/.suh/.svh/.mul1, plus
    {base_key}.bias) instead of the raw {base_key}.weight the upstream head loads. Assemble the raw
    (out, in) fp32 matrix through Linear's own exl3 loader and an identity readout; the group bias is
    subtracted because LinearEXL3.forward applies it. Wrong widths fail loudly at the head's shape
    assert, not silently.
    """
    lin = Linear(
        config = config,
        key = base_key,
        in_features = in_features,
        out_features = out_features,
        out_dtype = torch.float,
        trim_padded_out = True,
    )
    lin.load(device)
    try:
        # Loud bias contract: the assembly subtracts the group bias because
        # LinearEXL3.forward applies it. A silent numel-skip would hide the case where the
        # kernel applies bias only on some paths/placements — the assembled matrix then
        # carries a wrong-sign correction and the markov head proposes a constant
        # attractor. Refuse silence.
        bias = config.stc.get_tensor(base_key + ".bias", device, optional = True, allow_bf16 = True, no_defer = True)
        if bias is None:
            raise ValueError(f"[GS-MARKOV-H] {base_key}: {base_key}.bias absent from a component-group pack — "
                             "refusing silent no-bias assembly (layout changed; audit candidate #1)")
        bias = bias.view(-1).float()
        if bias.numel() != out_features:
            raise ValueError(f"[GS-MARKOV-H] {base_key}: bias numel {bias.numel()} != out width "
                             f"{out_features} — unrecognized bias placement, refusing silent skip")
        w_in_out = exl3_identity_readout(lin, in_features, device)
        # load-time bias-placement self-check: same one-hot probe rows fed once as a
        # batched GEMM and once row-by-row (b=1). If the kernel applies bias on one path but not the
        # other, the readout is path-dependent and the assembled weight is garbage; raise, don't serve.
        sc_rows = min(in_features, 64)
        probe = torch.zeros((sc_rows, in_features), dtype = torch.half, device = device)
        pidx = torch.arange(sc_rows, device = device)
        probe[pidx, pidx] = 1.0
        batched = lin.forward(probe, {}).float()
        max_dev = 0.0
        for i in range(sc_rows):
            single = lin.forward(probe[i:i + 1, :], {}).float()
            max_dev = max(max_dev, (batched[i:i + 1, :] - single).abs().max().item())
        if max_dev > SELF_CHECK_ATOL:
            raise ValueError(f"[GS-MARKOV-H] {base_key}: batch-vs-single identity readout diverges "
                             f"max_dev={max_dev:.6f} > SELF_CHECK_ATOL={SELF_CHECK_ATOL} — bias applied "
                             "inconsistently across kernel paths (audit candidate #1), refusing to assemble")
        print(f"[GS-MARKOV-H] SELFCHECK {base_key} rows={sc_rows} max_dev={max_dev:.6f} atol={SELF_CHECK_ATOL} OK", flush = True)
        w_in_out = w_in_out - bias.unsqueeze(0)
        return w_in_out.t().contiguous()
    finally:
        lin.unload()


class Inkling2DraftInput(Module):
    """
    Both inputs of the drafter.

    The block (forward): the anchor token's embedding as the target normalizes it, then the learned mask
    vector on the remaining positions.

    The context (context): every consumer of the target's tap states takes its own mix of them, softmax
    weights over the taps (a row of fuse_weight) followed by its own norm. The consumers are the draft
    layers, in order, and last the head.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        key_fuse: str,
        norm_keys: list[str],
        block_size: int,
        rms_norm_eps: float,
        embed_modules: int = 1,
        out_dtype: torch.dtype | None = torch.float,
    ):
        super().__init__(config, key, None)
        self.module_name = "Inkling2DraftInput"
        self.key_fuse = key_fuse
        self.block_size = block_size
        self.out_dtype = out_dtype
        # Leading modules of the target that make its input embedding (embedding table, embedding norm)
        self.embed_modules = embed_modules

        self.norms = [
            RMSNorm(config = config, key = k, rms_norm_eps = rms_norm_eps, out_dtype = torch.half)
            for k in norm_keys
        ]
        for norm in self.norms:
            self.register_submodule(norm)

        self.mask = None
        self.fuse = None
        self.alpha = None

        # Populated by attach_to()
        self.attached_model = None

        self.caps.update({"x_cpu": True})


    @override
    def optimizer_targets(self):
        return []


    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.mask = stc.get_tensor(self.key, device, float2half = True, allow_bf16 = True, no_defer = True).view(-1)
        self.fuse = stc.get_tensor(self.key_fuse, device, allow_bf16 = True, no_defer = True)
        assert self.fuse.shape[0] == len(self.norms), "Inkling2 drafter: one row of tap weights per consumer"
        self.alpha = torch.softmax(self.fuse.float(), dim = -1)
        # C-load: the full alpha matrix (num_consumers rows x num_taps cols).
        # A uniform row, or rows that look permuted relative to the checkpoint's fuse, =>
        # fuse row misbind (consumer i reads row j).
        _a = self.alpha.detach().float().tolist()
        _rows = " ".join("r%d:[%s]" % (i, ",".join("%.4g" % v for v in row)) for i, row in enumerate(_a))
        print("[GS-WITNESS-F] CL rows=%dx%d %s" % (len(_a), len(_a[0]), _rows), flush=True)


    @override
    def unload(self):
        super().unload()
        self.mask = None
        self.fuse = None
        self.alpha = None


    @override
    def weights_numel(self):
        return super().weights_numel() + (self.mask.numel() if self.mask is not None else 0)


    @override
    def get_tensors(self):
        if self.mask is None:
            return {}
        return {self.key: self.mask.contiguous(), self.key_fuse: self.fuse.contiguous()}


    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x


    def context(self, taps: torch.Tensor, consumer: int) -> torch.Tensor:
        """
        taps (.., num_taps, hidden) -> the consumer's normalized mix (.., hidden), half
        """
        taps = to_device(taps, self.device)
        mixed = (taps.float() * self.alpha[consumer].view(-1, 1)).sum(dim = -2)
        out = self.norms[consumer].forward(mixed, {}, out_dtype = torch.half)
        # C-mix: this consumer's alpha row, mixed RMS, per-tap RMS and norm
        # output RMS. mixed >> every tap_rms x 10 => wrong norm module on the output;
        # uniform alpha (see CL) => fuse row misbind.
        if gs_wf.fire("CM"):
            _tr = ["%.4g" % gs_wf.rms(_c) for _c in taps.detach().float().unbind(dim = -2)]
            gs_wf.line("CM", "consumer=%d alpha=[%s] mixed_rms=%.4g tap_rms=[%s] out_rms=%.4g" % (
                consumer,
                ",".join("%.4g" % v for v in self.alpha[consumer].tolist()),
                gs_wf.rms(mixed),
                ",".join(_tr),
                gs_wf.rms(out)))
        return out


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ):
        bsz, seqlen = x.shape
        assert seqlen == 1, "Inkling2 drafter: one anchor token per block"
        p = {}
        for m in self.attached_model().modules[:self.embed_modules]:
            x = m.forward(m.prepare_for_device(x, p), p)
        x = to_device(x, self.device).to(self.out_dtype)
        mask = self.mask.to(x.dtype).view(1, 1, -1).expand(bsz, self.block_size - 1, -1)
        return torch.cat((x, mask), dim = 1)


class Inkling2MarkovHead(Module):
    """
    Recurrent correction of the drafter's block, one step per drafted position, left to right. A step reads
    its state, the embedding of the token before the position (the anchor, then each drafted token), the
    block's hidden state at the position and the head's own mix of the target taps at the last committed
    position; it returns the next state and a correction of the hidden state, which then goes through the
    target's output head:

        gate, cand, out = rnn_proj([state, w1[previous token], hidden, taps])
        state           = sigmoid(gate) * state + (1 - sigmoid(gate)) * tanh(cand)
        hidden         += hidden_out(tanh(out))

    The state starts at zero for every block. The head is small and stays unquantized; an identity in the
    module walk, so that loading, device placement and compilation account for its tensors.

    A walk on a CUDA device runs each step as one call (walk_step, ext.markov_head_step), or all of them as one
    when the tokens come from a sparse output head (walk_sparse); step is the same in torch.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        rank: int,
    ):
        super().__init__(config, key, None)
        self.module_name = "Inkling2MarkovHead"
        self.hidden_size = hidden_size
        self.rank = rank
        self.w1 = None
        self.w_step = None
        self.w_block = None
        self.b_rnn = None
        self.w_out = None
        self.b_out = None
        self._numel = 0


    @override
    def optimizer_targets(self):
        return []


    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc

        def get(name: str):
            return stc.get_tensor(f"{self.key}.{name}", device, float2half = True, allow_bf16 = True, no_defer = True)

        def get_weight(name: str, out_features: int, in_features: int):
            # Unquantized-head contract: prefer the raw {key}.{name}.weight of the
            # upstream head layout, byte-unchanged when present. A pack that ships these
            # two matrices as EXL3 component groups instead loads the head LOSSILY, and a
            # silent tolerance for that masks collapsed draft acceptance. Refuse by
            # default; assemble only through the named escape hatch.
            weight_key = f"{self.key}.{name}.weight"
            if stc.has_tensor(weight_key):
                return get(f"{name}.weight").float()
            base_key = f"{self.key}.{name}"
            groups = tuple(base_key[len(self.key) + 1:] + suffix for suffix in QUANT_COMPONENT_SUFFIXES
                           if stc.has_tensor(base_key + suffix))
            group_desc = ", ".join(groups) if groups else "no recognized component groups"
            if not ALLOW_QUANTIZED_MARKOV_HEAD:
                raise ValueError(
                    f"[GS-HEAD-GATE] {weight_key}: raw .weight absent while quantized component groups are "
                    f"present ({group_desc}). The Inkling 2 markov head contract is UNQUANTIZED (see the "
                    "Inkling2MarkovHead class doc): assembling an EXL3-quantized rnn_proj/hidden_out is "
                    "lossy and silently collapses draft acceptance (2026-11-23 pack, 8 days masked). "
                    "Rebuild the pack with raw unquantized markov_head tensors, or set "
                    "inkling2_mtp.ALLOW_QUANTIZED_MARKOV_HEAD = True to accept this degraded path knowingly."
                )
            warnings.warn(
                f"[GS-HEAD-GATE] {weight_key}: ALLOW_QUANTIZED_MARKOV_HEAD = True — assembling a QUANTIZED "
                f"markov head from component groups ({group_desc}); degraded draft acceptance expected "
                "until the pack carries raw unquantized head tensors.", stacklevel = 2)
            return assemble_exl3_weight(self.config, base_key, in_features, out_features, device)

        r, d = self.rank, self.hidden_size
        # Half precision like the rest of the head (the step kernel reads its rows as such)
        self.w1 = get("markov_w1.weight").half()
        rnn = get_weight("rnn_proj", 3 * r, 2 * r + 2 * d)
        assert rnn.shape == (3 * r, 2 * r + 2 * d), "Inkling2 drafter: unexpected rnn_proj shape"
        # Columns [state, previous token] change with every step, [hidden, taps] are known for the whole block
        self.w_step = rnn[:, : 2 * r].contiguous()
        self.w_block = rnn[:, 2 * r :].contiguous()
        self.b_rnn = get("rnn_proj.bias").float()
        self.w_out = get_weight("hidden_out", d, r)
        self.b_out = get("hidden_out.bias").float()
        self._numel = self.w1.numel() + rnn.numel() + self.b_rnn.numel() + self.w_out.numel() + self.b_out.numel()


    @override
    def unload(self):
        super().unload()
        self.w1 = self.w_step = self.w_block = self.b_rnn = self.w_out = self.b_out = None


    @override
    def weights_numel(self):
        return self._numel


    @override
    def get_tensors(self):
        if self.w1 is None:
            return {}
        return {
            f"{self.key}.markov_w1.weight": self.w1.contiguous(),
            f"{self.key}.rnn_proj.weight": torch.cat((self.w_step, self.w_block), dim = -1).half(),
            f"{self.key}.rnn_proj.bias": self.b_rnn.half(),
            f"{self.key}.hidden_out.weight": self.w_out.half(),
            f"{self.key}.hidden_out.bias": self.b_out.half(),
        }


    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        return x


    def block_terms(self, hidden: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
        """
        hidden (bsz, steps, hidden), taps (bsz, hidden) -> the part of rnn_proj that does not change between
        the steps, with its bias, (bsz, steps, 3 * rank) fp32
        """
        x = torch.cat((hidden.float(), taps.float().unsqueeze(1).expand_as(hidden)), dim = -1)
        return F.linear(x, self.w_block, self.b_rnn)


    def step(self, state: torch.Tensor, prev_ids: torch.Tensor, terms: torch.Tensor) -> tuple:
        """
        state (bsz, rank) fp32, prev_ids (bsz,), terms (bsz, 3 * rank): one position of block_terms
        -> next state, correction of the hidden state (bsz, hidden) fp32
        """
        x = torch.cat((state, self.w1[prev_ids].float()), dim = -1)
        gate, cand, out = torch.addmm(terms, x, self.w_step.T).chunk(3, dim = -1)
        gate = torch.sigmoid(gate)
        state = gate * state + (1.0 - gate) * torch.tanh(cand)
        return state, F.linear(torch.tanh(out), self.w_out, self.b_out)


    def walk_step(self, state: torch.Tensor, prev_ids: torch.Tensor, terms: torch.Tensor, hidden: torch.Tensor,
                  scratch: torch.Tensor, out: torch.Tensor):
        """
        One step on the device, for contiguous tensors: state (bsz, rank) fp32 is updated in place, prev_ids
        (bsz,) int64, terms (bsz, 3 * rank) fp32, hidden (bsz, hidden) fp32 the block's state at the position,
        scratch (bsz, 3 * rank) fp32 -> out (bsz, hidden) half, the corrected hidden state
        """
        ext.markov_head_step(state, prev_ids, terms, hidden, self.w1, self.w_step, self.w_out, self.b_out, scratch, out)


    def walk_sparse(self, anchor: torch.Tensor, terms: torch.Tensor, hidden: torch.Tensor, sparse_head) -> tuple | None:
        """
        The whole walk on the device, greedy through a sparse output head (modules/sparse_head.py): anchor
        (bsz,) int64, terms (steps, bsz, 3 * rank) and hidden (steps, bsz, hidden) fp32, contiguous
        -> ids (steps + 1, bsz) starting with the anchors, the winning logit per step (steps, bsz); None when
        the sparse head's kernel does not take a step of this shape
        """
        steps, bsz = hidden.shape[:2]
        dev = hidden.device
        args = sparse_head.fused_args(bsz) if torch.device(sparse_head.device) == dev else None
        if args is None or sparse_head.k < self.hidden_size:
            return None
        ids = torch.empty((steps + 1, bsz), dtype = torch.long, device = dev)
        ids[0] = anchor
        state = torch.zeros((bsz, self.rank), dtype = torch.float, device = dev)
        scratch = torch.empty((bsz, 3 * self.rank), dtype = torch.float, device = dev)
        # When the sparse head is wider than hidden, the walk writes only the first
        # hidden-size columns, so the rest must be zeroed rather than left uninitialized
        make = torch.zeros if sparse_head.k > self.hidden_size else torch.empty
        out = make((steps, bsz, sparse_head.k), dtype = torch.half, device = dev)
        conf = torch.empty((steps, bsz), dtype = torch.float, device = dev)
        ext.markov_head_walk(
            state, ids, terms, hidden, self.w1, self.w_step, self.w_out, self.b_out, scratch, out, conf, *args
        )
        return ids, conf
