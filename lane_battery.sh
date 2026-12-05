#!/usr/bin/env bash
# LOOPFIN CPU suite: golden conformance + toggle-off no-regression +
# launcher value-gate, serialized under the host's heavy-lock when present.
# Raw tails feed the final status report. Exclusions named honestly in status:
# tp/e2e/graph/conversion/generator/kernels need device presence (this suite is CPU-only).
set -u
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9+PTX}"  # ext.py needs an arch list when no GPU is visible; override for other targets
export CUDA_VISIBLE_DEVICES=""
LOG="${LOOPFIN_LOG_DIR:-/tmp/loopfin-logs}"; mkdir -p "$LOG"
cd "${LOOPFIN_WORKTREE:-/tmp/loopfin-wt}"
PY="${LOOPFIN_PYTHON:-python3}"
echo "=== LOOPFIN SUITE start $(date -Is) ==="
echo "--- 0) py_compile loop files"
"$PY" -m py_compile exllamav3/model/loop_layout.py exllamav3/architecture/qwen4_exp_loop.py exllamav3/model/loop_cd.py tests/loop_fin/*.py && echo "PY_COMPILE_OK" || echo "PY_COMPILE_FAIL"
echo "--- 1) tests/loop_fin (golden conformance)"
"$PY" -m pytest tests/loop_fin -q 2>&1 | tail -15; echo "RC_loopfin=${PIPESTATUS[0]}"
echo "--- 2) no-regression: loop suites (41+23+22 riders)"
"$PY" -m pytest tests/loop_parity -q 2>&1 | tail -4;  echo "RC_loop_parity=${PIPESTATUS[0]}"
"$PY" -m pytest tests/loop_carriers -q 2>&1 | tail -4; echo "RC_loop_carriers=${PIPESTATUS[0]}"
"$PY" -m pytest tests/loop_rewind -q 2>&1 | tail -4;   echo "RC_loop_rewind=${PIPESTATUS[0]}"
echo "--- 3) no-regression: existing CPU suites (toggle-off path unchanged)"
for S in cpu parity modules moe_cpu cache attention tokenizer loader; do
  "$PY" -m pytest "tests/$S" -q 2>&1 | tail -3 | sed "s/^/[$S] /"; echo "RC_$S=${PIPESTATUS[0]}"
done
echo "--- 4) launcher value gate (static dump, SKIP-GPU)"
if [ -n "${LAUNCHERS_DIR:-}" ] && [ -x "$LAUNCHERS_DIR/check_launcher_values.sh" ]; then
  (cd "$LAUNCHERS_DIR" && ./check_launcher_values.sh 2>&1 | tail -6; exit "${PIPESTATUS[0]}")
  echo "RC_valuegate=$?"
else
  echo "RC_valuegate=SKIPPED (set LAUNCHERS_DIR to the launcher directory)"
fi
echo "=== LOOPFIN SUITE end $(date -Is) ==="