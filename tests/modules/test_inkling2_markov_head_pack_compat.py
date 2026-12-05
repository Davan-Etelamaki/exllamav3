"""
CPU unit fence for the Inkling2 markov-head pack-compat load (boot blocker 2026-12-01).

The upstream merge (cf446cf7, modules/arch_specific/inkling2_mtp.py) loads the drafter head
through raw markov_head.rnn_proj.weight / markov_head.hidden_out.weight tensors. The Inkling 2
Mini pack (2026-11-23) ships those two matrices as exl3 component groups
({base}.trellis/.suh/.svh/.mul1 + {base}.bias) instead, and the engine died on
"Required tensor markov_head.rnn_proj.weight not found" (evidence/2026-12-01-update/).

Layouts exercised here: (1) raw single-weight pack -> upstream path, assembler must not run;
(2) component pack -> assemble_exl3_weight path through a fake Linear honoring the identity-
readout contract; (3) chunk-boundary stitching of the readout; (4) neither layout -> loud fail;
(5) [GS-HEAD-GATE] fail-closed contract arms: quantized-only raises by default (RED), raw loads
clean (GREEN), ALLOW_QUANTIZED_MARKOV_HEAD=True assembles with a warning (escape hatch). The
assembly-path fences below (2)-(4) and the [GS-MARKOV-H] fences opt into the hatch explicitly.

Run: CUDA_VISIBLE_DEVICES="" python -m pytest tests/modules/test_inkling2_markov_head_pack_compat.py
"""
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.nogpu

from exllamav3.modules.arch_specific import inkling2_mtp as mtp
from exllamav3.modules.arch_specific.inkling2_mtp import (
    Inkling2MarkovHead,
    assemble_exl3_weight,
    exl3_identity_readout,
)

RANK = 4
HIDDEN = 8
IN_RNN = 2 * RANK + 2 * HIDDEN   # 24, mirrors the head's rnn_proj in-features
OUT_RNN = 3 * RANK               # 12


def poison(shape, zeros = ()):
    """
    Distinct nonzero fp values (powers of two, exact in fp16/fp32), with zeros at fixed
    positions as the positive control: a zero in the result must be traceable to the poison
    table, never to an untouched buffer.
    """
    n = 1
    for s in shape:
        n *= s
    vals = [float(2.0 ** ((i % 9) - 4)) for i in range(n)]
    for z in zeros:
        vals[z] = 0.0
    return torch.tensor(vals, dtype = torch.float32).reshape(shape)


ZERO_RNN = (7, 51)
ZERO_HO = (3,)


class FakeStc:
    def __init__(self, tensors):
        self.tensors = {k: v.clone() for k, v in tensors.items()}

    def has_tensor(self, key):
        return key in self.tensors

    def get_tensor(self, key, device = None, optional = False, **kwargs):
        t = self.tensors.get(key)
        if t is None:
            if optional:
                return None
            raise ValueError(f"Required tensor {key} not found in any *.safetensors file in fake")
        return t.to(device)


class FakeLinear:
    """
    Stands in for a loaded LinearEXL3: forward(one-hot rows) emits exactly one weight column
    per row plus the group bias (the identity-readout contract the helper depends on), and
    unload() flips the flag the test checks. Constructor mirrors the real kwargs the helper
    passes (config/key/in_features/out_features/out_dtype/trim_padded_out).
    """

    WEIGHTS = {}   # base_key -> (out, in) fp32
    BIASES = {}    # base_key -> (out,) fp32
    INSTANCES = []
    FAIL_KEYS = set()
    BIAS_MODE = "both"        # "both" = LinearEXL3 contract; "matvec_only" = SABOTEUR (bias only at b=1)
    FORWARD_SHAPES = []       # proof-of-contact: every forward's batch size, recorded on the LANDED path

    def __init__(self, config = None, key = None, in_features = 0, out_features = 0, **kwargs):
        assert "out_dtype" in kwargs and "trim_padded_out" in kwargs, \
            "helper must pin out_dtype and trim_padded_out on the assembly Linear"
        self.key = key
        self.in_features = in_features
        self.out_features = out_features
        self.unloaded = False
        FakeLinear.INSTANCES.append(self)

    def load(self, device):
        if self.key in FakeLinear.FAIL_KEYS:
            raise ValueError(f"No tensors found for {self.key} matching supported quantization format.")

    def unload(self):
        self.unloaded = True

    def forward(self, x, params, out_dtype = None):
        w = FakeLinear.WEIGHTS[self.key]
        assert x.shape[-1] == self.in_features and w.shape == (self.out_features, self.in_features)
        FakeLinear.FORWARD_SHAPES.append(int(x.shape[0]))
        y = x.float() @ w.T
        b = FakeLinear.BIASES.get(self.key)
        if b is not None and (FakeLinear.BIAS_MODE == "both" or x.shape[0] == 1):
            # "both" mirrors LinearEXL3's contract; "matvec_only" is the audit candidate #1 SABOTEUR:
            # bias applied only on the b=1 path, absent from batched GEMM
            y = y + b
        return y


@pytest.fixture
def fake_linear(monkeypatch):
    FakeLinear.WEIGHTS = {
        "markov_head.rnn_proj": poison((OUT_RNN, IN_RNN), ZERO_RNN),
        "markov_head.hidden_out": poison((HIDDEN, RANK), ZERO_HO),
    }
    FakeLinear.BIASES = {
        # Must match common_tensors(): the fake forward APPLIES the bias exactly like LinearEXL3,
        # the helper SUBTRACTS the group bias read from stc, so the assembled result is pure W.
        "markov_head.rnn_proj": torch.full((OUT_RNN,), 0.125),
        "markov_head.hidden_out": torch.full((HIDDEN,), -0.25),
    }
    FakeLinear.INSTANCES = []
    FakeLinear.FAIL_KEYS = set()
    FakeLinear.BIAS_MODE = "both"
    FakeLinear.FORWARD_SHAPES = []
    monkeypatch.setattr(mtp, "Linear", FakeLinear)
    yield FakeLinear


@pytest.fixture
def hatch(monkeypatch):
    # escape hatch: the assembly-path fences below fence the machinery BEHIND the
    # gate, so they opt into the degraded path knowingly. The gate's own default is fenced by the
    # dedicated arms at the bottom (which must NOT take this fixture).
    monkeypatch.setattr(mtp, "ALLOW_QUANTIZED_MARKOV_HEAD", True)


def make_head(stc):
    head = Inkling2MarkovHead.__new__(Inkling2MarkovHead)
    head.config = SimpleNamespace(stc = stc)
    head.key = "markov_head"
    head.rank = RANK
    head.hidden_size = HIDDEN
    head.module_name = "Inkling2MarkovHead"
    head.modules = []
    return head


def common_tensors():
    return {
        "markov_head.markov_w1.weight": torch.zeros(9, RANK),
        "markov_head.rnn_proj.bias": torch.full((OUT_RNN,), 0.125),
        "markov_head.hidden_out.bias": torch.full((HIDDEN,), -0.25),
    }


def test_raw_layout_preferred(fake_linear, monkeypatch):
    # Upstream layout: raw .weight present -> assembler must not be invoked at all
    def boom(*a, **k):
        raise AssertionError("assemble_exl3_weight ran despite a raw {key}.weight")
    monkeypatch.setattr(mtp, "assemble_exl3_weight", boom)

    w_rnn = poison((OUT_RNN, IN_RNN), ZERO_RNN)
    w_ho = poison((HIDDEN, RANK), ZERO_HO)
    stc = FakeStc({
        **common_tensors(),
        "markov_head.rnn_proj.weight": w_rnn.half(),
        "markov_head.hidden_out.weight": w_ho.half(),
    })
    head = make_head(stc)
    head.load(torch.device("cpu"))

    assert torch.equal(head.w_step.float(), w_rnn[:, : 2 * RANK])
    assert torch.equal(head.w_block.float(), w_rnn[:, 2 * RANK :])
    assert torch.equal(head.w_out.float(), w_ho)
    assert torch.equal(head.b_rnn, torch.full((OUT_RNN,), 0.125))
    assert torch.equal(head.b_out, torch.full((HIDDEN,), -0.25))
    assert FakeLinear.INSTANCES == []


def test_component_layout_falls_back_and_matches_poison(fake_linear, hatch):
    # Pack layout 2026-11-23: no raw .weight, components only -> assembled through the fake Linear
    # (behind the hatch; the gate's own default is fenced at the bottom)
    stc = FakeStc({
        **common_tensors(),
        # component groups exist per key; the fake Linear owns their contents
        "markov_head.rnn_proj.trellis": torch.zeros(4),
        "markov_head.hidden_out.trellis": torch.zeros(4),
    })
    head = make_head(stc)
    head.load(torch.device("cpu"))

    expected_rnn = fake_linear.WEIGHTS["markov_head.rnn_proj"]
    expected_ho = fake_linear.WEIGHTS["markov_head.hidden_out"]
    assert torch.equal(head.w_step, expected_rnn[:, : 2 * RANK])
    assert torch.equal(head.w_block, expected_rnn[:, 2 * RANK :])
    assert torch.equal(head.w_out, expected_ho)
    # bias subtraction landed: w_* equals the raw W, NOT W+bias (forward added it, helper removed it)
    assert not torch.allclose(head.w_out, expected_ho + fake_linear.BIASES["markov_head.hidden_out"].unsqueeze(1))
    # poison positive control (policy/5): planted zeros survive exactly at their slots, nowhere else
    flat = head.w_out.flatten()
    zeros = (flat == 0).nonzero().flatten().tolist()
    assert zeros == [ZERO_HO[0]], f"unexpected zero set {zeros}: uninitialized buffer leaked or poison lost"
    # every assembly Linear released
    assert all(inst.unloaded for inst in fake_linear.INSTANCES) and len(fake_linear.INSTANCES) == 2


def test_identity_readout_chunk_boundary(fake_linear):
    w = fake_linear.WEIGHTS["markov_head.rnn_proj"]
    fake = fake_linear(key = "markov_head.rnn_proj", in_features = IN_RNN, out_features = OUT_RNN,
                       out_dtype = torch.float, trim_padded_out = True)
    got = exl3_identity_readout(fake, IN_RNN, torch.device("cpu"), chunk = 5)
    # readout returns (in, out) WITH the applied bias (subtracting it is assemble's job)
    assert got.shape == (IN_RNN, OUT_RNN)
    assert torch.equal(got, w.T + fake_linear.BIASES["markov_head.rnn_proj"])


def test_missing_both_layouts_fails_loudly(fake_linear, hatch):
    fake_linear.FAIL_KEYS.add("markov_head.rnn_proj")   # gate passed via hatch; loader itself must fail
    stc = FakeStc(common_tensors())   # no raw weights, no component groups for the loader to find
    head = make_head(stc)
    with pytest.raises(ValueError, match = "markov_head.rnn_proj"):
        head.load(torch.device("cpu"))


# ---- bias-contract fences (audit candidate #1, 2026-12-02) --------------------

def _component_stc(bias_keys = True):
    tensors = {"markov_head.markov_w1.weight": torch.zeros(9, RANK)}
    if bias_keys:
        tensors.update({
            "markov_head.rnn_proj.bias": torch.full((OUT_RNN,), 0.125),
            "markov_head.hidden_out.bias": torch.full((HIDDEN,), -0.25),
        })
    tensors.update({
        "markov_head.rnn_proj.trellis": torch.zeros(4),
        "markov_head.hidden_out.trellis": torch.zeros(4),
    })
    return FakeStc(tensors)


def test_selfcheck_GREEN_bias_in_both_with_contact_proof(fake_linear, hatch, capsys):
    # GREEN arm: bias applied identically on batch and b=1 paths -> assembly succeeds,
    # SELFCHECK line printed, and the check really exercised BOTH paths (poison/contact, policy)
    head = make_head(_component_stc())
    head.load(torch.device("cpu"))
    out = capsys.readouterr().out
    assert "[GS-MARKOV-H] SELFCHECK markov_head.rnn_proj" in out and "[GS-MARKOV-H] SELFCHECK markov_head.hidden_out" in out
    batch_calls = [s for s in fake_linear.FORWARD_SHAPES if s >= 12]
    single_calls = [s for s in fake_linear.FORWARD_SHAPES if s == 1]
    assert batch_calls and single_calls, f"self-check never contacted batch/single paths: {fake_linear.FORWARD_SHAPES}"


def test_selfcheck_RED_bias_only_in_matvec(fake_linear, hatch):
    # SABOTEUR: bias applied only at b=1 (kernel-path asymmetry = audit candidate #1). The
    # batch-vs-single self-check must refuse assembly naming key + measured divergence.
    fake_linear.BIAS_MODE = "matvec_only"
    head = make_head(_component_stc())
    with pytest.raises(ValueError, match = r"markov_head\.rnn_proj.*max_dev"):
        head.load(torch.device("cpu"))
    # poison landed: batched probes actually ran without bias (else no divergence could be seen)
    assert any(s >= 12 for s in fake_linear.FORWARD_SHAPES)


def test_bias_absent_raises_loudly(fake_linear, hatch):
    # silent numel-skip era is over: a component pack without {base}.bias is a layout change
    head = make_head(_component_stc(bias_keys = False))
    with pytest.raises(ValueError, match = "absent"):
        head.load(torch.device("cpu"))


def test_bias_wrong_numel_raises_loudly(fake_linear, hatch):
    stc = _component_stc()
    stc.tensors["markov_head.rnn_proj.bias"] = torch.full((OUT_RNN - 7,), 0.125)  # stc bias numel 5 != 12
    head = make_head(stc)
    with pytest.raises(ValueError, match = "numel"):
        head.load(torch.device("cpu"))


# ---- fail-closed unquantized-head contract (markov-I, 2026-12-02) ----------------
# 39512588 turned a contract violation (quantized markov_head.rnn_proj/hidden_out component groups
# where the upstream head stays raw/unquantized) into silent tolerance; the 2026-11-23 pack shipped
# exactly that and 0% draft acceptance was masked for 8 days. These arms fence the refusal, the
# clean raw path and the named escape hatch. NONE of them may take the `hatch` fixture except the
# escape-hatch arm itself.

def test_gate_RED_quantized_only_raises_by_default(fake_linear, capsys):
    # SABOTEUR/RED arm (policy/7b): a 2026-11-23-style pack (no raw .weight, component groups only)
    # must RAISE with the DEFAULT constant, before any assembly machinery runs.
    assert mtp.ALLOW_QUANTIZED_MARKOV_HEAD is False, "gate default flipped in this process"
    head = make_head(_component_stc())
    with pytest.raises(ValueError) as ei:
        head.load(torch.device("cpu"))
    msg = str(ei.value)
    assert "[GS-HEAD-GATE]" in msg, f"raise lacks the wheel-gate marker: {msg[:120]}"
    assert "markov_head.rnn_proj.weight" in msg, f"raise must name the offending tensor: {msg[:120]}"
    assert "UNQUANTIZED" in msg, "raise must state the unquantized-head contract"
    assert "ALLOW_QUANTIZED_MARKOV_HEAD" in msg, "raise must name the escape hatch"
    # positive control the GATE (not the loader, not the self-check) fired first:
    # no assembly Linear was ever constructed and no line ran
    assert fake_linear.INSTANCES == [], "gate must refuse BEFORE constructing any assembly Linear"
    assert "[GS-MARKOV-H]" not in capsys.readouterr().out, "self-check ran despite the gate refusal"


def test_gate_GREEN_raw_weight_loads_clean(fake_linear, capsys):
    # GREEN arm: the fixed-data pack (raw markov_head tensors present, as the pack was rebuilt)
    # loads clean under the DEFAULT constant: no gate error, no gate warning, assembler untouched.
    # The SELFCHECK machinery applies only on the assembled/quantized path and is
    # proven alive by the escape-hatch arm below.
    w_rnn = poison((OUT_RNN, IN_RNN), ZERO_RNN)
    w_ho = poison((HIDDEN, RANK), ZERO_HO)
    stc = FakeStc({
        **common_tensors(),
        "markov_head.rnn_proj.weight": w_rnn.half(),
        "markov_head.hidden_out.weight": w_ho.half(),
    })
    head = make_head(stc)
    head.load(torch.device("cpu"))
    assert torch.equal(head.w_step.float(), w_rnn[:, : 2 * RANK])
    assert torch.equal(head.w_block.float(), w_rnn[:, 2 * RANK :])
    assert torch.equal(head.w_out.float(), w_ho)
    out = capsys.readouterr().out
    assert "GS-HEAD-GATE" not in out, "raw layout must not trip the gate at all"
    assert fake_linear.INSTANCES == []


def test_gate_ESCAPE_HATCH_assembles_with_warning(fake_linear, monkeypatch, capsys):
    # escape hatch exercised: flipping ALLOW_QUANTIZED_MARKOV_HEAD=True lets the same quantized-only
    # pack assemble — loudly (warning naming the marker, the constant and the tensor), and the
    # SELFCHECK OK line still proves the assembled path is exercised end-to-end.
    monkeypatch.setattr(mtp, "ALLOW_QUANTIZED_MARKOV_HEAD", True)
    head = make_head(_component_stc())
    with pytest.warns(UserWarning, match = r"\[GS-HEAD-GATE\].*ALLOW_QUANTIZED_MARKOV_HEAD"):
        head.load(torch.device("cpu"))
    expected_rnn = fake_linear.WEIGHTS["markov_head.rnn_proj"]
    assert torch.equal(head.w_step, expected_rnn[:, : 2 * RANK])
    assert len(fake_linear.INSTANCES) == 2 and all(inst.unloaded for inst in fake_linear.INSTANCES)
    out = capsys.readouterr().out
    assert "[GS-MARKOV-H] SELFCHECK markov_head.rnn_proj" in out and "OK" in out, \
        "SELFCHECK machinery must stay intact behind the hatch"