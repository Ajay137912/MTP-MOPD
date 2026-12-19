#!/usr/bin/env bash
# gpu_watch.sh — poll for a fully idle H200 (any GPU with no compute process
# from ANY user AND used-memory < 500 MiB).  On success: claim it (export
# CUDA_VISIBLE_DEVICES=<N>, spawn a 2-GiB torch holder in the background, log
# the claim), then exec run_chain.sh and exit.  On 2026-12-15 12:01 IST
# cutoff: write "CUTOFF_HIT" to status.txt and exit.
#
# Launched via:
#   nohup setsid bash scar_phase0/launcher/gpu_watch.sh \
#     > scar_phase0/launcher/watch_stdout.log 2>&1 &
#   echo $! > scar_phase0/launcher/watch.pid
# Stop:
#   kill -TERM -$(cat scar_phase0/launcher/watch.pid)

set -u -o pipefail

REPO="/mnt/md0/ajay/MTP1_experiment/mtp-experiments"
LAUNCHER="${REPO}/scar_phase0/launcher"
STATUS="${LAUNCHER}/status.txt"
CLAIM_LOG="${LAUNCHER}/gpu_claimed.log"
VENV_PY="/mnt/md0/ajay/MTP1_experiment/venv_scar/bin/python"

# Cutoff: 2026-12-15 12:01 IST = 2026-12-15 06:31 UTC
CUTOFF_EPOCH=$(date -u -d "2026-12-15 06:31:00 UTC" +%s)

POLL_INTERVAL="${GPU_POLL_INTERVAL:-60}"
MEM_FLOOR_MIB="${MEM_FLOOR_MIB:-500}"

: > "${STATUS}"
echo "RUNNING" > "${STATUS}"
echo "[gpu_watch] start $(date -u +%FT%TZ)  cutoff=$(date -u -d @"${CUTOFF_EPOCH}" +%FT%TZ)  poll=${POLL_INTERVAL}s"

pick_idle_gpu() {
  # Echoes the idle GPU index (0-7) or empty. Skips GPU 5 (explicit user rule).
  local n_gpus idx apps mem
  n_gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
  for idx in $(seq 0 $((n_gpus - 1))); do
    if [ "${idx}" = "5" ]; then continue; fi
    # (a) any compute app on this GPU?
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "${idx}" 2>/dev/null \
           | sed '/^\s*$/d' | wc -l)
    if [ "${apps}" -gt 0 ]; then continue; fi
    # (b) used memory < MEM_FLOOR_MIB?
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${idx}" 2>/dev/null \
          | tr -d ' ')
    if [ -z "${mem}" ]; then continue; fi
    if [ "${mem}" -lt "${MEM_FLOOR_MIB}" ]; then
      echo "${idx}"
      return 0
    fi
  done
  echo ""
}

while :; do
  NOW=$(date -u +%s)
  if [ "${NOW}" -ge "${CUTOFF_EPOCH}" ]; then
    echo "[gpu_watch] CUTOFF_HIT at $(date -u +%FT%TZ) — 2026-12-15 12:01 IST reached, no idle H200 appeared"
    echo "CUTOFF_HIT" > "${STATUS}"
    exit 0
  fi
  IDX=$(pick_idle_gpu)
  if [ -n "${IDX}" ]; then
    CLAIM_TIME=$(date -u +%FT%TZ)
    echo "[gpu_watch] CLAIM gpu=${IDX} at ${CLAIM_TIME}"
    echo "gpu_index=${IDX}  claim_time=${CLAIM_TIME}" >> "${CLAIM_LOG}"
    export CUDA_VISIBLE_DEVICES="${IDX}"
    # 2-GiB holder — tiny bf16 tensor on cuda:0 (which maps to the claimed card
    # under CUDA_VISIBLE_DEVICES), sleeping forever. PGID matches the watcher's
    # so a TERM to the watcher's PGID also kills the holder.
    nohup "${VENV_PY}" -c "
import torch, time, sys
torch.zeros(2**30, dtype=torch.float16, device='cuda:0')   # ~2 GiB bf16-equivalent
sys.stdout.write('HOLDER_READY pid=' + str(__import__('os').getpid()) + '\n')
sys.stdout.flush()
while True:
    time.sleep(3600)
" > "${LAUNCHER}/holder_stdout.log" 2>&1 &
    HOLDER_PID=$!
    echo "holder_pid=${HOLDER_PID}" >> "${CLAIM_LOG}"
    # Wait for holder to be ready (at most 60s)
    for _ in $(seq 1 60); do
      if grep -q "HOLDER_READY" "${LAUNCHER}/holder_stdout.log" 2>/dev/null; then break; fi
      sleep 1
    done
    echo "GPU_CLAIMED gpu=${IDX} holder=${HOLDER_PID} time=${CLAIM_TIME}" > "${STATUS}"
    # Hand off to the chain runner. Pass the claimed index + holder pid.
    echo "[gpu_watch] exec run_chain.sh"
    exec env HOLDER_PID="${HOLDER_PID}" CLAIMED_GPU="${IDX}" \
      bash "${LAUNCHER}/run_chain.sh"
    exit $?
  fi
  sleep "${POLL_INTERVAL}"
done
