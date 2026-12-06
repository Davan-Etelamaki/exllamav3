"""
VRAM admission gate: may this job start now, given the device's free bytes?

Decision only. This module deliberately imports nothing (no torch, no CUDA, no exllamav3)
so it unit-tests on a machine without a GPU or even without torch installed; the caller in
Generator.iterate_start_jobs supplies the live figure from torch.cuda.mem_get_info().

A second concurrent large prefill busts the card's VRAM, so large prefills are
serialized; the tiers below express that limit in the allocator's own unit, a
~20 MiB granule.
"""

# The CUDA caching allocator's expandable-segment granule on the deployed
# card (an allocation can fail at ~2 MiB free because the 20 MiB granule
# cannot be expanded). Every figure in this module is counted in granules
# of this size.
GRANULE_BYTES = 20 * 1024 * 1024

# Headroom demanded on top of a job's tier cost, in granules. Engine default; a
# deployment overrides it through the model section key admission_margin_granules.
DEFAULT_ADMISSION_MARGIN_GRANULES = 8

# Peak cost of ingesting a prompt, in granules, by prompt size:
# (inclusive token ceiling, cost) for the profiled tiers, and the tier above the last
# ceiling. A prompt of 0 tokens has nothing left to ingest -- it is a decode-only
# admission (a resumed job) -- and costs nothing.
PROMPT_COST_TIERS = ((8192, 20), (16384, 41))
LARGE_PROMPT_COST_GRANULES = 87

# An admission this cheap is never a prefill, and a decoder must not wait on VRAM: it
# holds its pages and its state already, so it always proceeds.
DECODE_EXEMPT_GRANULES = 2


def prompt_cost_granules(prompt_tokens: int) -> int:
    """Peak VRAM cost, in granules, of ingesting a prompt of prompt_tokens tokens"""
    if prompt_tokens <= 0:
        return 0
    for ceiling, cost in PROMPT_COST_TIERS:
        if prompt_tokens <= ceiling:
            return cost
    return LARGE_PROMPT_COST_GRANULES


# Consecutive admission refusals after which a pending job is failed loudly with an
# explicit error instead of staying queued forever (large prompts can be refused
# every pass under system load). 0 disables the cap (pure queueing).
DEFAULT_ADMISSION_STARVE_LIMIT_SKIPS = 300


def refusal_reason(free_bytes: int, prompt_tokens: int, margin_granules: int) -> str | None:
    """
    None when the job may start; otherwise a one-line, loggable reason naming the
    prompt tokens, the tier cost, the margin, the total need in granules and MiB,
    and what the device actually reported free. A refusal that prints nothing is
    indistinguishable from a lost job, which is exactly the failure this closes.
    """
    cost = prompt_cost_granules(prompt_tokens)
    if cost <= DECODE_EXEMPT_GRANULES:
        return None
    need = cost + int(margin_granules)
    free_granules = int(free_bytes) // GRANULE_BYTES
    if free_granules >= need:
        return None
    return (
        "prompt_tokens=%d tier_cost=%d margin=%d need=%d granules (%d MiB) "
        "device_free=%d granules (%d MiB)"
        % (prompt_tokens, cost, int(margin_granules), need,
           need * GRANULE_BYTES // 2**20, free_granules, int(free_bytes) // 2**20)
    )


def admits(free_bytes: int, prompt_tokens: int, margin_granules: int) -> bool:
    """
    True when a job that still has to ingest prompt_tokens may start on a device that
    currently reports free_bytes free.

    Requirement: free_granules >= cost_granules + margin_granules, with both sides counted
    in GRANULE_BYTES units (free floors down, so a partial granule is not spendable).
    Equality admits. A decode-only admission (cost within DECODE_EXEMPT_GRANULES) is
    never refused.
    """
    return refusal_reason(free_bytes, prompt_tokens, margin_granules) is None