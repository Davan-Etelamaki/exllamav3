"""Pass-aware per-instance rewind for the looped re-pass.

The cache already banks every per-layer state object by VISIT INSTANCE, not by layer:
Cache.__init__ builds ``layers``/``recurrent_layers`` keyed by the tuples returned from
``model.get_layer_instances(layer_idx)`` (cache.py), and for a looped model that
helper yields one instance per layer_map occurrence (model/model.py), i.e. a core
layer visited P times owns P independent state objects (conv ring + recurrent pool +
staged scan inputs each). What is NOT per-instance is the SETTLEMENT side: GDNState.rewind
(modules/gated_delta_net.py) and PairedState.rewind (cache/recurrent.py) drive one
sequence-wide (last_history, spec_row, spec_shape, parity) across every recurrent layer at
once — correct for a single pass per token, wrong for a looped token, where each visit
instance must commit and roll back its own bank.

This module closes that gap as pure Python (CPU-verifiable, no CUDA import):

* ``LoopPassPlan`` — the banking map: instance -> bank, layer -> visit count, and the
  row addressing a consumer uses against ITS OWN instance pool. For a model without a
  loop (every layer visited once) the plan is DEGENERATE: addressing and settlement
  collapse to exactly the plain GDNState arithmetic (2 * slot + parity), which is the
  regression contract tests/loop_rewind pins.
* ``PassRewindState`` — per-(instance, slot) settlement records with the same rules as
  GDNState.rewind (speculative pass stages history; a partial accept replays the
  accepted prefix then flips parity — modeled here as the flip; a full discard keeps the
  base row), plus the loop-only verbs: ``advance_pass`` (commit one visit's provisional
  pass into its own bank without touching any other instance) and ``sequence_reset``
  (rewind every bank of the slot and mark it needing re-init).

Reference semantics (blog.tiltastech.com/projects/looped-qwen38-flash-next-recurrent-depth,
github.com/alesha-pro/Strata feat/looped-qwen4exp layers.py): the decode step runs entry
layers once, the core span P times, coda layers once; each pass instance carries its own
recurrent stream across tokens (advance-on-pass), and a new sequence resets all streams.

Device-side pool CLONES for the extra banks (per-instance rows at the 262k regime) await
an on-card run: the pools themselves are allocated per instance already (each bank is
its own GDNLayerState allocation), so no pool resize is needed for GDN conv/recurrent
state — the seam is (1) feeding params["layer_instance"] (model_ls.py) into the
state row choice at forward, (2) per-instance staging rows for rewind replay, (3) the
QSA/attention-side per-instance plumbing at capture/topology level.
"""

from collections import Counter


class UninitializedBankError(RuntimeError):
    pass


class LoopPassPlan:
    """Visit-instance banking mirroring Cache.__init__'s per-layer state dicts.

    :param instances: iterable of (layer_idx, instance_no) — exactly the keys the cache
        uses for its per-layer state dicts (from model.get_layer_instances)
    :param max_batch_size: sequence slots per pool (Cache default 16)
    """

    def __init__(self, instances, max_batch_size: int = 16):
        instances = list(dict.fromkeys(tuple(inst) for inst in instances))
        self.max_batch_size = max_batch_size
        self.banks = sorted(instances)
        # A dense (non-recurrent) model legitimately yields an empty instance set:
        # that is a DEGENERATE plan (no banking, looped=False), not a wiring bug.
        # Non-empty sets take the exact same path as before; looped models unchanged.
        if not self.banks:
            self.bank_of = {}
            self.visits = {}
            self.pass_no = {}
            self.looped = False
            return
        self.bank_of = {inst: b for b, inst in enumerate(self.banks)}
        visits = Counter(layer for layer, _ in self.banks)
        self.visits = dict(visits)
        # A layer with >1 instance is looped; the plan is degenerate iff none is
        self.looped = any(c > 1 for c in visits.values())
        # Visit position of an instance within its layer's pass order (0 = entry/base pass)
        self.pass_no = {}
        for layer, count in visits.items():
            insts = sorted(i for (l, i) in self.bank_of if l == layer)
            assert insts == list(range(count)), \
                f"LoopPassPlan: layer {layer} instances {insts} != range({count})"
            for p, i in enumerate(insts):
                self.pass_no[(layer, i)] = p

    @property
    def num_banks(self) -> int:
        return len(self.banks)

    @property
    def max_passes(self) -> int:
        return max(self.visits.values())

    def verify_against_layer_map(self, layer_map) -> list:
        """Fence: the banked instance count of every layer must equal how often the
        layer_map revisits it (Model.get_layer_instances derives one from the other;
        a divergence means the per-instance banking collapsed somewhere upstream).
        Returns [(layer_idx, expected_visits, banked_instances), ...] — empty = sound."""
        want = Counter(layer_map)
        return sorted(
            (layer, want[layer], self.visits.get(layer, 0))
            for layer in set(want) | set(self.visits)
            if want.get(layer, 0) != self.visits.get(layer, 0)
        )

    def rows(self, instance, slot: int, parity: int) -> tuple:
        """(base_row, scratch_row) inside the state pool OF THAT INSTANCE.

        Identical arithmetic to GDNState.base_row/scratch_row; the difference is that a
        looped consumer resolves `instance` per visit (params["layer_instance"]) so each
        pass keeps its own two rows, while the default single-instance path selects the
        same rows as the plain path — bit-identical when the plan is degenerate.
        """
        if not 0 <= slot < self.max_batch_size:
            raise IndexError(f"state slot {slot} outside [0, {self.max_batch_size})")
        return 2 * slot + parity, 2 * slot + 1 - parity

    def collisions(self) -> list:
        """Rows reused by two different (instance, slot, parity) addresses within one pool.

        Empty list = sound banking. The regression/sabotage tests assert both directions:
        GREEN on the real plan, RED when a bank index is forced to collide.
        """
        seen = {}
        out = []
        for inst in self.banks:
            for slot in range(self.max_batch_size):
                for par in (0, 1):
                    r = self.rows(inst, slot, par)[0]
                    key = (r,)
                    if key in seen and seen[key] != inst:
                        out.append((r, seen[key], inst))
                    seen[key] = inst
        return out

    def describe(self) -> dict:
        return {
            "looped": self.looped,
            "num_banks": self.num_banks,
            "max_passes": self.max_passes,
            "looped_layers": sorted(l for l, c in self.visits.items() if c > 1),
        }


class _PassRecord:
    __slots__ = ("position", "last_history", "parity", "spec_row", "spec_shape",
                 "initialized", "provisional_tokens")

    def __init__(self):
        self.position = 0
        self.last_history = 0
        self.parity = 0
        self.spec_row = None
        self.spec_shape = None
        # Cached buffers arrive dirty: a bank that was just (re)set
        # must be zero-initialized by the pool holder before its first read
        self.initialized = True
        self.provisional_tokens = 0


class PassRewindState:
    """Per-(visit-instance, slot) settlement for one sequence slot of one cache.

    Mirrors GDNState's contract per bank: ``begin_pass`` records the staged inputs of a
    provisional pass; ``rewind`` settles it (partial accept replays-then-flips, full
    discard keeps the base row); ``advance_pass`` is the loop-only pass-advance commit —
    the provisional rows become the committed rows of THAT instance only; and
    ``sequence_reset`` rewinds every bank at once. Settlement rules are copied verbatim
    from modules/gated_delta_net.py GDNState.rewind so the degenerate (single-pass) plan
    is provably equivalent to the plain single-pass path.
    """

    def __init__(self, plan: LoopPassPlan, slot: int):
        assert 0 <= slot < plan.max_batch_size
        self.plan = plan
        self.slot = slot
        self.records = {inst: _PassRecord() for inst in plan.banks}

    def record(self, instance) -> _PassRecord:
        try:
            return self.records[instance]
        except KeyError:
            raise KeyError(
                f"PassRewindState: visit instance {instance!r} is not banked in this cache") from None

    def touch(self, instance) -> tuple:
        """Read path: returns (base_row, scratch_row) AFTER checking init.

        Raises UninitializedBankError when the bank has not been (re)initialized since the
        last reset — the caller (forward/state op) initializes the pool rows first.
        """
        rec = self.record(instance)
        if not rec.initialized:
            raise UninitializedBankError(
                f"loop bank {instance!r} slot {self.slot}: read before init (arrives dirty)")
        return self.plan.rows(instance, self.slot, rec.parity)

    def initialize(self, instance):
        """Pool-holder callback AFTER zeroing the bank's rows: marks the bank clean"""
        self.record(instance).initialized = True

    def begin_pass(self, instance, num_tokens: int, spec_row=None, spec_shape=None):
        """Record a provisional pass over the LAST fed window of this bank; the next
        rewind(num_tokens') decides what survives. Mirrors GDNState's staged history."""
        rec = self.touch(instance) and self.record(instance)
        assert rec.last_history == 0, \
            f"begin_pass on bank {instance!r}: previous pass not settled (rewind/advance first)"
        rec.last_history = num_tokens
        rec.provisional_tokens = num_tokens
        rec.spec_row = spec_row
        rec.spec_shape = spec_shape

    def advance_pass(self, instance):
        """Pass-advance commit: full accept of the provisional pass.
        Scratch becomes base (parity flip) and this bank's committed position advances by
        the tokens that pass carried. Position is PER BANK: every visit instance of a
        layer processes the same tokens, but each bank commits independently, so banks
        of one layer can sit at different positions mid-step (between visits) — which is
        exactly what a blanket sequence-wide rewind could not express."""
        rec = self.touch(instance) and self.record(instance)
        assert rec.last_history > 0, \
            f"advance_pass on bank {instance!r}: no provisional pass recorded"
        rec.parity = 1 - rec.parity
        rec.position += rec.provisional_tokens
        rec.last_history = 0
        rec.provisional_tokens = 0
        rec.spec_row = None
        rec.spec_shape = None

    def rewind(self, instance, num_tokens: int):
        """Settle this bank after its last pass, keeping last_history + 1 - num_tokens
        tokens. Same arithmetic as GDNState.rewind (full-discard rule): a full
        discard (num_tokens == last_history + 1) keeps the untouched base row (no flip);
        anything else lands on the scratch row and flips parity."""
        assert num_tokens >= 0, f"rewind: negative num_tokens {num_tokens}"
        rec = self.touch(instance) and self.record(instance)
        if rec.last_history > 0:
            assert num_tokens <= rec.last_history + 1, (
                f"rewind: {num_tokens} tokens exceeds recorded history "
                f"{rec.last_history} (+1 full-discard)")
            full_discard = num_tokens == rec.last_history + 1
            if not full_discard:
                rec.parity = 1 - rec.parity
            rec.last_history = 0
            rec.provisional_tokens = 0
            rec.spec_row = None
            rec.spec_shape = None
        rec.position -= num_tokens

    def sequence_reset(self):
        """New sequence: rewind EVERY bank of this slot to origin and mark all banks as
        arriving dirty — consumers must initialize before first read"""
        for rec in self.records.values():
            rec.position = 0
            rec.last_history = 0
            rec.parity = 0
            rec.spec_row = None
            rec.spec_shape = None
            rec.provisional_tokens = 0
            rec.initialized = False

    def positions(self) -> dict:
        return {inst: rec.position for inst, rec in self.records.items()}