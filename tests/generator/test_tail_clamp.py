# Fence for the padded-tail non-finite clamp in Job.receive_logits
# (2026-12-02 incident: NonFiniteLogits 1030/201088 at step 0 on the serial/logprobs path,
# all of it in columns past the tokenizer's actual vocabulary that no sampler can pick).
import torch

from exllamav3.generator.job import clamp_nonfinite_padded_tail

import pytest

pytestmark = pytest.mark.nogpu

V, VR = 64, 40


def make():
    return torch.full((1, 3, V), 0.5)


def test_clean_tensor_returned_unchanged():
    t = make()
    assert clamp_nonfinite_padded_tail(t, VR) is t


def test_dirty_tail_laundered_real_region_bit_exact():
    t = make()
    t[..., VR + 5] = float("nan")
    t[..., VR + 9] = float("inf")
    t[..., VR + 13] = float("-inf")
    o = clamp_nonfinite_padded_tail(t, VR)
    assert o is not t
    assert bool(torch.isfinite(o[..., :VR]).all())  # real vocab clean
    expected_tail = torch.where(torch.isfinite(t[..., VR:]), t[..., VR:], torch.full_like(t[..., VR:], float("-inf")))
    assert torch.equal(o[..., VR:], expected_tail)  # positive control: only dirty columns laundered to -inf, finite tail columns bit-exact
    assert torch.equal(o[..., :VR], t[..., :VR])  # real vocab bit-for-bit untouched


def test_real_vocab_fault_still_visible():
    t = make()
    t[..., 7] = float("nan")
    o = clamp_nonfinite_padded_tail(t, VR)
    assert not bool(torch.isfinite(o[..., :VR]).all())  # receive_logits still raises


def test_unknown_or_absent_tail_is_noop():
    t = make()
    assert clamp_nonfinite_padded_tail(t, 0) is t  # unknown vocab: no-op
    assert clamp_nonfinite_padded_tail(t, V) is t  # no padding: no-op
    assert clamp_nonfinite_padded_tail(t, V + 8) is t  # degenerate bound: no-op