#!/usr/bin/env bash
# Fence for the CDB scheduler core: exllamav3/cdb (continuous depth batching,
# arXiv:2608.09444v2; default-off module, nothing imports it from the engine).
#
# Arms (a fence that has not been seen to fire is not trusted):
#   GREEN    the landed tree: unit suite + latency stub pass on CPU
#   RED-a    scheduler.py poisoned in a temp copy (coda threshold >= -> >):
#            exactly the sabotage-armed behaviour tests must fail
#   RED-b    the suite pointed at a directory without the package: collection
#            dies with the named missing-package message, not a silent zero
#   SCRUB    project-internal vocabulary grep over the added files: zero hits,
#            with a positive control that the grep pattern list matches a
#            planted token (a pattern list that matches nothing is vacuous)
#
# Any failure for any other reason is a fence failure. CPU only: no GPU, no
# torch, no model load.
set -euo pipefail
trap 'echo "check_cdb_scheduler.sh:${LINENO}: ${BASH_COMMAND}" >&2' ERR

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TESTS="tests/generator/test_cdb_scheduler.py tests/generator/test_cdb_latency_fence.py"
PY="${PY:-/usr/bin/python3}"
SCRUB_ENV=(env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=)
WORK="$(mktemp -d)"
trap 'rm -rf -- "${WORK}"' EXIT
BAD=0

banner() { printf '\n== %s\n' "$*"; }
die() { printf 'FENCE FAIL: %s\n' "$*" >&2; BAD=1; }

run_suite() {  # $1 = output file, $2... = env assignments
    local out="$1"; shift
    ( cd "${REPO}" && env "$@" "${SCRUB_ENV[@]}" "${PY}" -m pytest --noconftest -q -rf ${TESTS} ) \
        >"${out}" 2>&1 || true
}

banner "GREEN: landed tree"
run_suite "${WORK}/green.txt"
grep -qE "^[0-9]+ passed" "${WORK}/green.txt" || die "green arm: no pass summary: $(tail -3 "${WORK}/green.txt")"
grep -qE "^[0-9]+ passed.*[0-9]+ skipped" "${WORK}/green.txt" || die "green arm: latency stub did not skip visibly"
tail -2 "${WORK}/green.txt"

banner "RED-a: poisoned coda threshold (>= -> >)"
POISON="${WORK}/cdb_poison"; mkdir -p "${POISON}"
cp exllamav3/cdb/*.py "${POISON}/"
sed -i 's/if len(self.q.q_c) >= cfg.min_coda_batch:/if len(self.q.q_c) > cfg.min_coda_batch:/' "${POISON}/scheduler.py"
if ! grep -q "q_c) > cfg.min_coda_batch" "${POISON}/scheduler.py"; then die "RED-a: poison did not land"; fi
run_suite "${WORK}/reda.txt" "EXL3_CDB_DIR=${POISON}"
grep -qE "^[0-9]+ failed" "${WORK}/reda.txt" || die "RED-a: expected failures, got: $(tail -3 "${WORK}/reda.txt")"
grep -q "test_sabotage_coda_priority_threshold" "${WORK}/reda.txt" || die "RED-a: expected sabotage test did not fail"
tail -2 "${WORK}/reda.txt"

banner "RED-b: missing package directory"
run_suite "${WORK}/redb.txt" "EXL3_CDB_DIR=${WORK}/absent-dir"
grep -q "cdb package not found" "${WORK}/redb.txt" || die "RED-b: expected named collection abort, got: $(tail -3 "${WORK}/redb.txt")"
grep -m1 "cdb package not found" "${WORK}/redb.txt"

banner "SCRUB: internal vocabulary over added files"
VOCAB='dot26|estate|queue item|\blaws?\b|owner|governor|p25|p26|boot-pending|musicman89|/data/|tabbyAPI-fork|dsh|Launchers|dev tip|50\.26'
HITS="$(grep -nE "${VOCAB}" exllamav3/cdb/*.py ${TESTS} | grep -v 'users.noreply' || true)"
if [[ -n "${HITS}" ]]; then printf '%s\n' "${HITS}"; die "scrub: vocabulary hits above"; fi
# positive control: the same pattern list must match a planted token
printf 'estate dot26 law owner\n' > "${WORK}/plant.txt"
grep -qE "${VOCAB}" "${WORK}/plant.txt" || die "scrub positive control: pattern list matches nothing"
echo "scrub: 0 hits over added files; pattern list proven live on planted token"

banner "VERDICT"
if [[ "${BAD}" -eq 0 ]]; then echo "CDB FENCE GREEN (all arms)"; else echo "CDB FENCE RED"; exit 1; fi