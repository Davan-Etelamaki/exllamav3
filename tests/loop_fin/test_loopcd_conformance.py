"""LoopCD-Hidden numeric conformance vs the VENDORED reference oracle
(tests/loop_fin/_oracle_loopcd.py, verbatim extract of Strata loop_guards.py).
Published serving recipe ships loop_cd_omega 0.0 -> the identity fast path must
be bit-for-bit; nonzero omega must match the reference extrapolation + masked
renorm to fp32 exactness (identical op sequence -> bitwise)."""
import pytest

pytestmark = pytest.mark.nogpu
import torch
from loop_fin._oracle_loopcd import outlier_guarded_loopcd_hidden as oracle
from exllamav3.model.loop_cd import outlier_guarded_loopcd_hidden as ours


def _rand(seed, shape=(2, 8, 1024)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32)


@pytest.mark.parametrize("seed", [7, 1234])
def test_omega_zero_identity_bitwise(seed):
    m, r = _rand(seed), _rand(seed + 1)
    out = ours(m, r, omega=0.0)
    assert out is m  # reference fast path returns the input object untouched
    o_out, o_info = oracle(m, r, omega=0.0, return_stats=True)
    assert torch.equal(o_out, m) and o_info["applied"] is False


@pytest.mark.parametrize("omega", [0.25, -0.5, 1.0])
@pytest.mark.parametrize("thresh,rms_match", [(8.0, True), (0.0, True), (8.0, False)])
def test_nonzero_omega_matches_oracle(omega, thresh, rms_match):
    m, r = _rand(42, (3, 5, 512)), _rand(43, (3, 5, 512))
    out = ours(m, r, omega=omega, rms_match_enabled=rms_match, outlier_rms_thresh=thresh)
    exp, _ = oracle(m, r, omega=omega, rms_match_enabled=rms_match,
                    outlier_rms_thresh=thresh, thinking=True, return_stats=False)
    assert torch.equal(out.float(), exp.float()), (
        f"divergence max={(out.float()-exp.float()).abs().max().item():.3e}")


def test_positive_control_sabotage_fires():
    m, r = _rand(9), _rand(10)
    a = ours(m, r, omega=0.25)
    b = ours(m, r, omega=0.50)
    assert not torch.equal(a, b)          # comparison discriminates
    exp, _ = oracle(m, r, omega=0.25, return_stats=False)
    assert torch.equal(a.float(), exp.float())


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        ours(_rand(1), _rand(2, (2, 4, 64)), omega=0.5)