#!/usr/bin/env bash
# gpu_acquire.sh — background GPU acquirer for the SCAR paper run.
#
# Polls every 30 seconds. A GPU is "fully idle" iff:
#   * NO compute process (any user) runs on it
#   * memory.used < 500 MiB
# When an idle GPU is found, immediately spawns a 2 GiB holder (python) to
# reserve it against races, then invokes run_matrix.sh with --gpu <N> so the
# matrix pops the next queued seed and spawns its trainer.
#
# Skips GPU 5 (shared with kundeshwar+).
#
# Stop:
#   kill -TERM -$(cat scar_phase0/paper_run/acquirer.pid)
# (negative PID = whole process group — kills the acquirer AND everything it
#  spawned, including holders and the trainers.  Use SIGTERM; SIGKILL leaves
#  holders dangling.)
#
# This script runs until stop-signal OR until matrix_progress.md writes
# "ALL_SEEDS_DONE" to paper_run/status.txt — on which case it exits 0.

set -u

MTPROOT=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PAPER_RUN="$MTPROOT/scar_phase0/paper_run"
PID_FILE="$PAPER_RUN/acquirer.pid"
STATUS_FILE="$PAPER_RUN/status.txt"
LOG_FILE="$PAPER_RUN/acquire_stdout.log"
HOLDER_PIDS_FILE="$PAPER_RUN/holder_pids.txt"
POLL_INTERVAL=30
SKIP_GPUS="5"               # space/comma separated indices to skip
MIN_FREE_MIB=500            # memory.used threshold for "idle"
HOLDER_BYTES=$((2 * 1024 * 1024 * 1024))   # 2 GiB float32 = 2^29 elements
PY=/mnt/md0/ajay/MTP1_experiment/venv_scar/bin/python

mkdir -p "$PAPER_RUN"
: > "$HOLDER_PIDS_FILE"

# Record own PID so operator can SIGTERM the process group.
echo "$$" > "$PID_FILE"
echo "[acquire] starting pid=$$ at $(date -Is)" | tee -a "$LOG_FILE"
echo "[acquire] poll_interval=${POLL_INTERVAL}s  skip_gpus=${SKIP_GPUS}  min_free_mib=${MIN_FREE_MIB}" | tee -a "$LOG_FILE"

# Allow immediate termination of the whole process group.
trap 'echo "[acquire] TERM received, stopping holders+matrix" | tee -a "$LOG_FILE"; pkill -TERM -g $$; exit 0' TERM INT

claimed_gpus=""             # space-separated list of GPUs we have claimed so far
is_claimed() { case " $claimed_gpus " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
is_skipped() { for g in $SKIP_GPUS; do [ "$g" = "$1" ] && return 0; done; return 1; }

while :; do
    # Check for completion sentinel
    if [ -f "$STATUS_FILE" ] && grep -q "^ALL_SEEDS_DONE$" "$STATUS_FILE"; then
        echo "[acquire] ALL_SEEDS_DONE observed; exiting" | tee -a "$LOG_FILE"
        break
    fi
    # Check for fail sentinel
    if [ -f "$STATUS_FILE" ] && grep -q "^FAIL_" "$STATUS_FILE"; then
        echo "[acquire] FAIL sentinel observed; stopping acquirer" | tee -a "$LOG_FILE"
        break
    fi

    # Snapshot: (gpu_index, memory_used_mib) + (gpu_index, pid, used_mem) from
    # compute-apps.  A GPU is idle if no row in compute_apps references it
    # AND memory.used_mib < threshold.
    mem_rows=$(nvidia-smi --query-gpu=index,memory.used \
               --format=csv,noheader,nounits 2>/dev/null)
    busy_rows=$(nvidia-smi --query-compute-apps=gpu_uuid \
                --format=csv,noheader 2>/dev/null)
    # Map gpu_uuid -> index
    uuid_rows=$(nvidia-smi --query-gpu=index,uuid \
                --format=csv,noheader 2>/dev/null)

    # Build busy_gpu set
    busy_set=""
    while IFS= read -r uuid; do
        uuid_s=$(echo "$uuid" | tr -d '[:space:]')
        [ -z "$uuid_s" ] && continue
        idx=$(echo "$uuid_rows" | awk -F',' -v u="$uuid_s" \
              '{gsub(/ /,"",$0); if ($2==u) print $1}')
        [ -n "$idx" ] && busy_set="$busy_set $idx"
    done <<< "$busy_rows"

    while IFS= read -r line; do
        idx=$(echo "$line" | awk -F',' '{gsub(/ /,"",$1); print $1}')
        mem=$(echo "$line" | awk -F',' '{gsub(/ /,"",$2); print $2}')
        [ -z "$idx" ] && continue
        if is_skipped "$idx"; then continue; fi
        if is_claimed "$idx"; then continue; fi
        case " $busy_set " in *" $idx "*) continue ;; esac
        if [ "$mem" -ge "$MIN_FREE_MIB" ]; then continue; fi

        # Claim it.
        echo "[acquire] $(date -Is) GPU $idx is idle (mem=${mem}MiB, no compute apps) — claiming" | tee -a "$LOG_FILE"
        # Round-2 patch 4-b: FIFO-based holder-ready sentinel. Wait up to 20s
        # for the python to actually allocate 2 GiB on the chosen GPU before
        # dispatching run_matrix. If allocation fails (race-lost / OOM / ImportError),
        # un-claim the GPU and let the next poll retry.
        READY_FIFO="$PAPER_RUN/.holder_${idx}_$$.fifo"
        rm -f "$READY_FIFO"
        mkfifo "$READY_FIFO"
        (CUDA_VISIBLE_DEVICES="$idx" "$PY" -c "
import torch, time, signal, sys
try:
    t = torch.zeros(2**29, device='cuda')
except Exception as e:
    open('$READY_FIFO', 'w').write('FAIL:' + str(e) + '\n'); sys.exit(2)
open('$READY_FIFO', 'w').write('OK\n')
def _g(*_): sys.exit(0)
signal.signal(signal.SIGTERM, _g); signal.signal(signal.SIGINT, _g)
time.sleep(60*60*24)
" >> "$LOG_FILE" 2>&1) &
        holder_pid=$!
        # Block up to 20s on the FIFO; on timeout treat as FAIL.
        ready=$(timeout 20 cat "$READY_FIFO" 2>/dev/null || echo "TIMEOUT")
        rm -f "$READY_FIFO"
        if [ "$ready" != "OK" ]; then
            echo "[acquire] holder on GPU $idx FAILED ($ready) — un-claiming" | tee -a "$LOG_FILE"
            kill -TERM "$holder_pid" 2>/dev/null || true
            continue
        fi
        echo "gpu=$idx pid=$holder_pid" >> "$HOLDER_PIDS_FILE"
        claimed_gpus="$claimed_gpus $idx"
        echo "[acquire] GPU $idx holder READY (pid=$holder_pid)" | tee -a "$LOG_FILE"

        # Dispatch to run_matrix.sh in-process (it will release the holder
        # once its spawned trainer Python has actually allocated — 5-b).
        bash "$PAPER_RUN/run_matrix.sh" --gpu "$idx" --holder-pid "$holder_pid" \
            >> "$LOG_FILE" 2>&1 &
        matrix_pid=$!
        echo "[acquire] dispatched run_matrix --gpu $idx (pid=$matrix_pid)" | tee -a "$LOG_FILE"
    done <<< "$mem_rows"

    sleep "$POLL_INTERVAL"
done

echo "[acquire] clean exit at $(date -Is)" | tee -a "$LOG_FILE"
