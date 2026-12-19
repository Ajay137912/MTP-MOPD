#!/usr/bin/env bash
# run_matrix.sh — dispatch SCAR paper-run seed jobs across claimed GPUs.
#
# Called by gpu_acquire.sh exactly once per GPU claim:
#     run_matrix.sh --gpu <N> --holder-pid <P>
#
# Pops the next queued seed from paper_run/queue.txt under flock.  First
# queued job is the π0 floor smoke; only after the smoke passes does the
# first real training seed start.  If the smoke fails, writes FAIL_AT_PI0_SMOKE
# to status.txt and does not touch the rest of the queue.
#
# Per-seed job = (1) train_scar_paper.py one epoch, (2) eval_all.py on final
# checkpoint.  Both inherit CUDA_VISIBLE_DEVICES=<gpu>.
#
# Status transitions (status.txt is a single-line current-state flag;
# matrix_progress.md accumulates full history):
#   QUEUED_<N>
#   PI0_SMOKE_RUNNING
#   PI0_SMOKE_PASSED | FAIL_AT_PI0_SMOKE
#   SEED_<N>_TRAIN_RUNNING  SEED_<N>_TRAIN_DONE  SEED_<N>_EVAL_DONE
#   ALL_SEEDS_DONE | FAIL_AT_SEED_<N>_<step>

set -u

MTPROOT=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
PAPER_RUN="$MTPROOT/scar_phase0/paper_run"
STATUS="$PAPER_RUN/status.txt"
PROGRESS="$PAPER_RUN/matrix_progress.md"
QUEUE="$PAPER_RUN/queue.txt"
LOCK="$PAPER_RUN/.queue.lock"
PY=/mnt/md0/ajay/MTP1_experiment/venv_scar/bin/python
BIG=/mnt/md0/ajay/MTP1_experiment/mtp-experiments
export BIG PYTHONUNBUFFERED=1

GPU=""
HOLDER_PID=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        --holder-pid) HOLDER_PID="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
[ -z "$GPU" ] && { echo "--gpu required" >&2; exit 2; }

log() { echo "[matrix][gpu=$GPU] $(date -Is) $*" | tee -a "$PROGRESS"; }
set_status() { echo "$1" > "$STATUS"; log "STATUS -> $1"; }

# Initialise queue file on first invocation.
if [ ! -f "$QUEUE" ]; then
    (
        flock -x 9
        {
            echo "pi0_smoke"
            echo "seed_42"
            echo "seed_1337"
            echo "seed_2024"
        } > "$QUEUE"
    ) 9>"$LOCK"
    log "queue initialised: pi0_smoke seed_42 seed_1337 seed_2024"
fi

# Pop head of queue under lock.
pop_job() {
    (
        flock -x 9
        head -n 1 "$QUEUE" > "$QUEUE.head" 2>/dev/null || true
        tail -n +2 "$QUEUE" > "$QUEUE.rest" 2>/dev/null || true
        mv "$QUEUE.rest" "$QUEUE"
        if [ -s "$QUEUE.head" ]; then cat "$QUEUE.head"; fi
        rm -f "$QUEUE.head"
    ) 9>"$LOCK"
}

# Kill the holder — releases the GPU to our own process.
release_holder() {
    if [ -n "$HOLDER_PID" ] && kill -0 "$HOLDER_PID" 2>/dev/null; then
        log "releasing holder pid=$HOLDER_PID"
        kill -TERM "$HOLDER_PID" 2>/dev/null || true
        sleep 2
    fi
}

# Round-2 patch 5-b: poll nvidia-smi for $target_pid on $GPU; up to
# $timeout_s seconds. Returns 0 if the pid appears as a compute app on
# that GPU, 1 on timeout. We use this to delay release_holder until the
# trainer python has actually allocated, closing the race window.
wait_until_allocated() {
    local target_pid="$1"
    local gpu="$2"
    local timeout_s="${3:-180}"
    local waited=0
    local uuid
    uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader \
            | awk -F',' -v g="$gpu" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==g) print $2}')
    if [ -z "$uuid" ]; then
        log "wait_until_allocated: cannot resolve uuid for gpu=$gpu; failing open"
        return 1
    fi
    while [ "$waited" -lt "$timeout_s" ]; do
        # Match target pid with target gpu uuid
        if nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader \
            | awk -F',' -v p="$target_pid" -v u="$uuid" '
                {gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==p && $2==u) {found=1; exit}}
                END{exit !found}
              '; then
            return 0
        fi
        # Also exit early if the target has died.
        if ! kill -0 "$target_pid" 2>/dev/null; then
            log "wait_until_allocated: pid=$target_pid died before allocating"
            return 1
        fi
        sleep 2
        waited=$((waited + 2))
    done
    log "wait_until_allocated: pid=$target_pid did not appear in ${timeout_s}s"
    return 1
}

JOB=$(pop_job)
if [ -z "$JOB" ]; then
    log "queue empty on claim; nothing to do (idle GPU returned)"
    release_holder
    exit 0
fi
log "popped job=$JOB"

if [ "$JOB" = "pi0_smoke" ]; then
    set_status "PI0_SMOKE_RUNNING"
    OUT="$PAPER_RUN/pi0_smoke_results.json"
    # Round-2 patch 5-b: launch background, wait-until-allocated, then release.
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$PAPER_RUN/scripts/eval_all.py" \
        --ckpt "$MTPROOT/models/student_base" \
        --out "$OUT" --pi0-smoke \
        > "$PAPER_RUN/pi0_smoke_stdout.log" 2>&1 &
    job_pid=$!
    if wait_until_allocated "$job_pid" "$GPU" 180; then
        log "pi0_smoke pid=$job_pid allocated on GPU $GPU; releasing holder"
        release_holder
    else
        log "pi0_smoke pid=$job_pid failed to allocate — aborting"
        kill -TERM "$job_pid" 2>/dev/null || true
        release_holder
        set_status "FAIL_AT_PI0_SMOKE_NOALLOC"
        exit 1
    fi
    wait "$job_pid"
    rc=$?
    if [ "$rc" -ne 0 ]; then
        set_status "FAIL_AT_PI0_SMOKE_RC_${rc}"
        log "pi0 smoke crashed rc=$rc"
        exit 1
    fi
    # Parse pi0_floor_check.passed
    PASSED=$("$PY" -c "import json; d=json.load(open('$OUT')); print('yes' if d.get('pi0_floor_check',{}).get('passed') else 'no')")
    if [ "$PASSED" != "yes" ]; then
        set_status "FAIL_AT_PI0_SMOKE"
        log "pi0 floor FAILED: see $OUT"
        exit 1
    fi
    set_status "PI0_SMOKE_PASSED"
    log "pi0 floor PASSED"
    exit 0
fi

# Regular seed job: $JOB = "seed_N"
SEED="${JOB#seed_}"
SEED_DIR="$PAPER_RUN/scar_seed_${SEED}"
mkdir -p "$SEED_DIR"
set_status "SEED_${SEED}_TRAIN_RUNNING"

log "TRAIN seed=${SEED}  out=$SEED_DIR"
# Round-2 patch 5-b: launch training in background, wait-until-allocated, then release holder.
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$PAPER_RUN/scripts/train_scar_paper.py" \
    --seed "$SEED" --out "$SEED_DIR" --max-prompts 16054 --epochs 1 \
    > "$SEED_DIR/train_stdout.log" 2>&1 &
train_pid=$!
if wait_until_allocated "$train_pid" "$GPU" 300; then
    log "train pid=$train_pid allocated on GPU $GPU; releasing holder"
    release_holder
else
    log "train pid=$train_pid failed to allocate — aborting"
    kill -TERM "$train_pid" 2>/dev/null || true
    release_holder
    set_status "FAIL_AT_SEED_${SEED}_TRAIN_NOALLOC"
    exit 1
fi
wait "$train_pid"
rc=$?
if [ "$rc" -ne 0 ]; then
    cp "$SEED_DIR/train_stdout.log" "$SEED_DIR/crash.txt" 2>/dev/null || true
    set_status "FAIL_AT_SEED_${SEED}_TRAIN_RC_${rc}"
    log "train seed=${SEED} crashed rc=$rc"
    exit 1
fi
set_status "SEED_${SEED}_TRAIN_DONE"
log "TRAIN seed=${SEED} done"

log "EVAL seed=${SEED}"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$PAPER_RUN/scripts/eval_all.py" \
    --ckpt "$SEED_DIR/ckpt/final" \
    --out "$SEED_DIR/results.json" \
    > "$SEED_DIR/eval_stdout.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
    cp "$SEED_DIR/eval_stdout.log" "$SEED_DIR/eval_crash.txt" 2>/dev/null || true
    set_status "FAIL_AT_SEED_${SEED}_EVAL_RC_${rc}"
    log "eval seed=${SEED} crashed rc=$rc"
    exit 1
fi
set_status "SEED_${SEED}_EVAL_DONE"
log "EVAL seed=${SEED} done"

# If queue is now empty AND no FAIL_ status, mark ALL_SEEDS_DONE.
(
    flock -x 9
    if [ ! -s "$QUEUE" ]; then
        if ! grep -q "^FAIL_" "$STATUS" 2>/dev/null; then
            echo "ALL_SEEDS_DONE" > "$STATUS"
            echo "[matrix] $(date -Is) ALL_SEEDS_DONE" >> "$PROGRESS"
        fi
    fi
) 9>"$LOCK"
exit 0
