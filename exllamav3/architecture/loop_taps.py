# Shared mapping between a looped target's unfolded execution stream and the
# (layer, instance) taps its forward gate matches. A looped target runs its core
# layer block several times per forward, so a drafter trained on the unfolded
# stream must name taps as (layer, instance) pairs; the export gates in
# modules/transformer.py and modules/arch_specific/inkling2_loop.py match both
# plain layer indices (first instance) and pairs.

def loop_stream_tap_pairs(ids, visits):
    """Map 1-based execution ids on a loop layer map to (layer, instance) pairs.

    A tap id v names the state exported after execution v - 1 of visits, the
    convention the native loop drafter derives from (architecture/inkling2_loop_mtp.py).
    The instance counts how often that layer ran before this visit, selecting one
    specific pass of a repeated core layer. Valid ids span 1..len(visits): id 0
    has no preceding execution, and the highest id selects the final layer visit.
    """
    bad = sorted({v for v in ids if not 1 <= v <= len(visits)})
    if bad:
        raise ValueError(
            f"drafter tap ids {bad} are outside the target execution stream 1..{len(visits)}"
        )
    return [(visits[v - 1], visits[:v - 1].count(visits[v - 1])) for v in ids]


def resolve_dflash_taps(ids, visits):
    """(streamed, taps): (layer, instance) pairs when ids index a looped target's
    execution stream (visits is that layer map), or the physical ids unchanged
    when the target has no loop map.
    """
    if not visits:
        return False, list(ids)
    return True, loop_stream_tap_pairs(ids, visits)
