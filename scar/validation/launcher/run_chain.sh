#!/usr/bin/env bash
# run_chain.sh — Check 7 → 10 → 11 autonomous chain.
# Invoked by gpu_watch.sh after it has claimed an idle H200 and spawned the
# 2-GiB holder.  Inherited env:
#   CLAIMED_GPU            index of the H200 (also set as CUDA_VISIBLE_DEVICES)
#   HOLDER_PID             pid of the dummy holder (killed on exit)
# CUDA_VISIBLE_DEVICES is already exported by the watcher.

set -u -o pipefail

REPO="/mnt/md0/ajay/MTP1_experiment/mtp-experiments"
LAUNCHER="${REPO}/scar_phase0/launcher"
STATUS="${LAUNCHER}/status.txt"
PROGRESS="${REPO}/scar_phase0/progress.md"
VENV_PY="/mnt/md0/ajay/MTP1_experiment/venv_scar/bin/python"
CHAIN_LOG="${LAUNCHER}/chain_stdout.log"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

: > "${CHAIN_LOG}"

say() { echo "[run_chain] $(date -u +%FT%TZ) $*" | tee -a "${CHAIN_LOG}"; }

release_holder() {
  if [ -n "${HOLDER_PID:-}" ]; then
    say "release holder pid=${HOLDER_PID}"
    kill -TERM "${HOLDER_PID}" 2>/dev/null || true
    sleep 2
    kill -KILL "${HOLDER_PID}" 2>/dev/null || true
  fi
}

append_progress() {
  # $1 = CHECK id (7|10|11), $2 = verdict path, $3 = PASS|FAIL
  local chk="$1" verdict_json="$2" verdict="$3"
  {
    echo ""
    echo "---"
    echo ""
    echo "## $(date -u +%FT%TZ) — CHECK ${chk} verdict: ${verdict}"
    echo ""
    echo "Raw verdict dumped to \`${verdict_json#$REPO/}\`:"
    echo ""
    echo '```json'
    cat "${verdict_json}"
    echo ""
    echo '```'
    echo ""
    echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (claimed=${CLAIMED_GPU})."
  } >> "${PROGRESS}"
}

run_check() {
  # $1 = check number, $2 = runner path (relative to REPO)
  local n="$1" runner="$2"
  local vjson="${REPO}/scar_phase0/reports/check${n}/verdict.json"
  say "START CHECK ${n}: ${runner}"
  if ! "${VENV_PY}" "${REPO}/${runner}" 2>&1 | tee -a "${CHAIN_LOG}"; then
    local rc=$?
    say "CHECK ${n} runner exited non-zero (rc=${rc})"
    if [ -f "${vjson}" ]; then
      append_progress "${n}" "${vjson}" "FAIL"
    else
      {
        echo ""
        echo "---"
        echo ""
        echo "## $(date -u +%FT%TZ) — CHECK ${n} verdict: FAIL (no verdict.json produced; runner exit rc=${rc})"
      } >> "${PROGRESS}"
    fi
    echo "FAIL_AT_CHECK_${n}" > "${STATUS}"
    release_holder
    exit 2
  fi
  if [ ! -f "${vjson}" ]; then
    say "CHECK ${n}: runner exited 0 but no verdict.json at ${vjson}"
    echo "FAIL_AT_CHECK_${n}" > "${STATUS}"
    append_progress "${n}" "/dev/null" "FAIL"
    release_holder
    exit 2
  fi
  local v=$(grep -o '"verdict"[^"]*"[A-Z]*"' "${vjson}" | sed -E 's/.*"([A-Z]+)"$/\1/')
  say "CHECK ${n} verdict=${v}"
  append_progress "${n}" "${vjson}" "${v}"
  if [ "${v}" != "PASS" ]; then
    echo "FAIL_AT_CHECK_${n}" > "${STATUS}"
    release_holder
    exit 2
  fi
}

say "chain start on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (claimed=${CLAIMED_GPU}) holder=${HOLDER_PID:-unset}"
say "venv: ${VENV_PY}"
say "HF_HUB_OFFLINE=${HF_HUB_OFFLINE}  TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE}"

run_check 7  "scar_phase0/tier3_pipeline/check7_routing_vs_label.py"
run_check 10 "scar_phase0/tier3_pipeline/check10_single_teacher_kl_drop.py"
run_check 11 "scar_phase0/tier3_pipeline/check11_mini_pilot.py"

say "chain complete — ALL_DONE"
echo "ALL_DONE" > "${STATUS}"
release_holder
exit 0
