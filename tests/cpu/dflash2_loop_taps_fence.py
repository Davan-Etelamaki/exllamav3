# CPU fence: DFlash2 tap ids trained on a looped target's unfolded execution
# stream resolve to the (layer, instance) pairs that the target's tap gate
# matches, while a non-loop target keeps the plain physical-id path. Loads the
# mapping module straight from the source tree; no GPU, no model, no package
# import, so it runs with CUDA_VISIBLE_DEVICES="" on any checkout.

import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODULE = os.path.join(_HERE, "..", "..", "exllamav3", "architecture", "loop_taps.py")


def _load():
    spec = importlib.util.spec_from_file_location("loop_taps", _MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _visits(core_start, core_end, passes, num_layers):
    core = list(range(core_start, core_end))
    return list(range(core_start)) + core * passes + list(range(core_end, num_layers))


def test_pack_ids_resolve_to_native_pairs():
    lt = _load()
    visits = _visits(6, 18, 3, 24)
    assert len(visits) == 48, len(visits)
    ids = [5, 23, 41, 48]
    pairs = lt.loop_stream_tap_pairs(ids, visits)
    # Hard-coded expectations: the head tap (layer 4 pass 0), the fixed pass-2
    # anchor (layer 10, second run), the fixed pass-3 anchor (layer 16, third
    # run) and the final coda layer (layer 23, its single run). These match the
    # pair set the native loop drafter derives for the same pack ids.
    assert pairs == [(4, 0), (10, 1), (16, 2), (23, 0)], pairs
    seen = []
    for layer, inst in pairs:
        idx = next(i for i, l in enumerate(visits)
                   if l == layer and visits[:i].count(l) == inst)
        seen.append(idx + 1)
    assert sorted(seen) == ids, seen


def test_each_pair_matches_exactly_one_visit():
    # Walk the stream the way the export gate does: each visit presents
    # (layer, occurrence-so-far); exactly one visit per declared pair matches.
    lt = _load()
    visits = _visits(6, 18, 3, 24)
    pairs = lt.loop_stream_tap_pairs([5, 23, 41, 48], visits)
    assert len(set(pairs)) == len(pairs), pairs
    seen = {}
    hits = []
    for layer in visits:
        inst = seen.get(layer, 0)
        seen[layer] = inst + 1
        if (layer, inst) in pairs:
            hits.append((layer, inst))
    assert sorted(hits) == sorted(pairs), (hits, pairs)


def test_non_loop_targets_keep_plain_ids():
    lt = _load()
    ids = [5, 23, 41, 48]
    # A target without a loop map hands visits None: ids stay physical ints.
    streamed, taps = lt.resolve_dflash_taps(ids, None)
    assert not streamed
    assert taps == ids
    # The physical range check stays the judge there, and for this pack on a
    # 24-layer non-loop target it still rejects ids beyond the last layer.
    assert any(not 0 <= layer_id < 24 for layer_id in taps)


def test_stream_bounds_fire_loudly():
    lt = _load()
    visits = _visits(6, 18, 2, 24)
    try:
        lt.loop_stream_tap_pairs([5, 23, 41, 48], visits)
        raise AssertionError("ids past a shorter loop map must fail")
    except ValueError as e:
        assert "outside the target execution stream 1..36" in str(e), str(e)
    try:
        lt.loop_stream_tap_pairs([0, 5, 23, 41], visits)
        raise AssertionError("stream id 0 must fail")
    except ValueError as e:
        assert "[0, 41]" in str(e), str(e)


if __name__ == "__main__":
    import traceback
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS %s" % name)
            except Exception:
                failed += 1
                print("FAIL %s" % name)
                traceback.print_exc()
    print("%d test(s) failed" % failed)
    sys.exit(1 if failed else 0)
