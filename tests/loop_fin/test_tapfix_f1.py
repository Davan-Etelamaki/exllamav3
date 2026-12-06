"""CPU unit tests for fork defect F1: MTP drafter taps derived from the effective pass count.

F1 (loop-sweep findings): mtp_config.target_layer_ids are ABSOLUTE indices
into the loop layer map (len = 12N+12 for the inkling2-mini pack), so the pack-default taps
[5,23,41,48] only booted at N=3; every other N died at the assert in read_inkling2_mtp_config
before model load. The fix derives taps when the stored ones belong to another N and logs
[GS-LOOP-TAPFIX]; a native-N boot keeps the stored taps byte-identical.

Covers (fence):
(a) derivation for N=1/2/4 == the sweep-validated on-card taps, and N=5/8 extrapolation shape;
(b) native-N passthrough: stored taps unchanged and NO tapfix line at N=3;
(c) the F1 assert no longer fires: full read_inkling2_mtp_config succeeds for every N in 1..8,
    with export_layers built;
(d) positive control: with the tapfix neutralised, the N=1 boot raises AssertionError
    again — the fence fires, so a GREEN in (c) is conditioned on the fix, not a dead check.

Runs CPU-only (CUDA_VISIBLE_DEVICES=""); pure config-parsing, no weights, no CUDA, no model load."""
import pytest

pytestmark = pytest.mark.nogpu
from exllamav3.architecture import inkling2_loop_mtp as mtp_mod
from exllamav3.architecture.inkling2_loop_mtp import _tapfix_for_pass_count, read_inkling2_mtp_config

NATIVE_TAPS = [5, 23, 41, 48]          # pack default, trained at N=3
VALIDATED = {                          # sweep-validated on device
    1: [5, 17, 23, 24],
    2: [5, 23, 29, 36],
    3: [5, 23, 41, 48],
    4: [5, 23, 41, 60],
}


def loop_map(n):  # mirror of Inkling2LoopConfig.loop_layer_map for the pack geometry
    return list(range(6)) + list(range(6, 18)) * n + list(range(18, 24))


class _Stc:
    def has_tensor(self, key):
        return True


class _Cfg:
    """Config stand-in carrying the pack geometry + a native-N mtp_config, as loaded from disk."""

    def __init__(self, passes, taps=NATIVE_TAPS):
        self.loop_passes = passes
        self.loop_start = 6
        self.loop_end = 18
        self.num_hidden_layers = 24
        self.hidden_size = 1024
        self.stc = _Stc()
        self._mtp = dict(
            hidden_size=1024, num_hidden_layers=1, num_attention_heads=8,
            num_key_value_heads=8, head_dim=128, intermediate_size=4096,
            rms_norm_eps=1e-6, local_layer_ids=[0], sliding_window_size=1024,
            block_size=4, markov_rank=256, target_layer_ids=list(taps),
        )

    def read_cfg(self, typ, key, default=None):
        return self._mtp if key == "mtp_config" else default


def test_derivation_matches_sweep_validated_taps():
    for n, want in VALIDATED.items():
        got = _tapfix_for_pass_count(_Cfg(n), list(NATIVE_TAPS), loop_map(n))
        assert got == want, f"N={n}: derived {got}, sweep-validated {want}"
        assert len(loop_map(n)) == 12 * n + 12  # map-length formula the taps index into


def test_extrapolation_beyond_validated_points():
    # N>=3 keeps the pass-2/pass-3 anchors; only the final tap tracks the map length
    for n in (5, 8):
        got = _tapfix_for_pass_count(_Cfg(n), list(NATIVE_TAPS), loop_map(n))
        assert got == [5, 23, 41, 12 * n + 12]


def test_native_passthrough_byte_identical(capsys):
    stored = list(NATIVE_TAPS)
    got = _tapfix_for_pass_count(_Cfg(3), stored, loop_map(3))
    assert got is stored and got == NATIVE_TAPS  # untouched object, untouched values
    assert "GS-LOOP-TAPFIX" not in capsys.readouterr().out  # no derivation on a native boot


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_full_config_read_assert_no_longer_fires(n, capsys):
    m = read_inkling2_mtp_config(_Cfg(n), loop_map(n))
    assert m is not None
    want = VALIDATED.get(n, [5, 23, 41, 12 * n + 12])
    assert m.target_layer_ids == want
    assert m.target_layer_ids[-1] == len(loop_map(n))  # the F1 assert condition holds
    assert len(m.export_layers) == len(want) - 1       # taps before the final export built
    out = capsys.readouterr().out
    assert ("[GS-LOOP-TAPFIX]" in out) == (n != 3)      # logs exactly when it derived


def test_positive_control_fence_still_fires_without_the_fix(monkeypatch):
    # prove the fence is alive — neutralise the tapfix and the original F1 assert must raise
    monkeypatch.setattr(mtp_mod, "_tapfix_for_pass_count", lambda c, i, v: i)
    with pytest.raises(AssertionError, match="target_layer_ids must be ascending"):
        read_inkling2_mtp_config(_Cfg(1), loop_map(1))