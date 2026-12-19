#!/bin/bash
# Disk space watchdog — pops the 50GB balloon when free space drops below threshold
BALLOON="/mnt/md0/ajay/MTP1_experiment/mtp-experiments/.disk_balloon_50G"
THRESHOLD_GB=40
LOG="/mnt/md0/ajay/MTP1_experiment/mtp-experiments/logs/pipeline/disk_watchdog.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG"; }

log "Disk watchdog started. Balloon: $BALLOON ($(du -sh "$BALLOON" 2>/dev/null | cut -f1)). Threshold: ${THRESHOLD_GB}GB free."

while true; do
    FREE_KB=$(df /mnt/md0/ | tail -1 | awk '{print $4}')
    FREE_GB=$((FREE_KB / 1024 / 1024))

    if [ "$FREE_GB" -lt "$THRESHOLD_GB" ] && [ -f "$BALLOON" ]; then
        log "ALERT: Only ${FREE_GB}GB free (< ${THRESHOLD_GB}GB). Popping balloon!"
        rm -f "$BALLOON"
        NEW_FREE_KB=$(df /mnt/md0/ | tail -1 | awk '{print $4}')
        NEW_FREE_GB=$((NEW_FREE_KB / 1024 / 1024))
        log "Balloon popped. Now ${NEW_FREE_GB}GB free."
    fi

    # Also clean old B1 resume checkpoints (keep only latest)
    if [ "$FREE_GB" -lt "$THRESHOLD_GB" ] && [ ! -f "$BALLOON" ]; then
        log "ALERT: Still low (${FREE_GB}GB) after balloon. Cleaning old B1 resume checkpoints..."
        CKPT_DIR="/mnt/md0/ajay/MTP1_experiment/mtp-experiments/checkpoints/phase2/single_generalist_async/resume"
        LATEST=$(ls -d "$CKPT_DIR"/e1_p* 2>/dev/null | sort -V | tail -1)
        for d in $(ls -d "$CKPT_DIR"/e1_p* 2>/dev/null | sort -V); do
            if [ "$d" != "$LATEST" ]; then
                rm -rf "$d"
                log "  Deleted old resume: $d"
            fi
        done
        NEW_FREE_KB=$(df /mnt/md0/ | tail -1 | awk '{print $4}')
        NEW_FREE_GB=$((NEW_FREE_KB / 1024 / 1024))
        log "After cleanup: ${NEW_FREE_GB}GB free."
    fi

    # Exit if pipeline is done (no training process running)
    if ! pgrep -f "opd_train_async" > /dev/null 2>&1; then
        # Check if it was running before (not just pre-start)
        if [ -f "$CKPT_DIR/../rolling/e1_b000312_s000155/rolling_state.json" ] 2>/dev/null; then
            log "Training process ended. Watchdog exiting."
            # Clean up balloon if still there
            [ -f "$BALLOON" ] && rm -f "$BALLOON" && log "Cleaned up balloon on exit."
            break
        fi
    fi

    sleep 30
done
