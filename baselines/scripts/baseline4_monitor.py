"""Observe baseline4 periodically; never starts or restarts training/evaluation."""
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

proj = Path(__file__).resolve().parents[1]
out = proj / 'baseline4'
parent_pid = int(sys.argv[1])
health_log = out / 'logs/health.jsonl'
cushion = proj / '.disk_balloon_50G'
running = True

def stop(*_):
    global running
    running = False

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
last_state = None
last_recorded = 0.0
while running:
    try:
        os.kill(parent_pid, 0)
    except ProcessLookupError:
        break
    stamp = datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds')
    entry = {'time': stamp, 'disk_free_bytes': shutil.disk_usage(out / 'checkpoints').free, 'cushion_present': cushion.exists()}
    # Baseline4 uses compact local checkpoints and never deletes other files.
    try:
        entry['stage'] = json.loads((out / 'status.json').read_text())['stage']
    except (OSError, ValueError, KeyError):
        entry['stage'] = 'UNKNOWN'
    run = 'uniform_async_smoke' if entry['stage'] == 'SMOKE_RUNNING' else 'uniform_async'
    telem = out / 'logs/phase2' / run / 'telemetry.jsonl'
    if telem.exists():
        lines = telem.read_text().splitlines()
        try:
            last = json.loads(lines[-1])
            entry['training'] = {k: last.get(k) for k in ['prompts_done', 'global_step', 'loss', 'grad_norm', 'reward_mean', 'ratio_mean', 'lr']}
            entry['telemetry_age_s'] = time.time() - telem.stat().st_mtime
            entry['finite'] = all(v is None or not isinstance(v, (int, float)) or math.isfinite(v) for v in entry['training'].values())
            if not entry['finite']:
                entry['alert'] = 'Nonfinite training telemetry: trainer watchdog and final validation gate apply'
        except (ValueError, IndexError):
            entry['alert'] = 'Telemetry write in progress; recheck next poll'
    if time.monotonic() - last_recorded >= 60 or entry['stage'] != last_state or 'action' in entry or 'alert' in entry:
        try:
            entry['gpus'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits', '-i', os.environ.get('CUDA_VISIBLE_DEVICES', '0,7')], text=True, timeout=10).strip().splitlines()
        except (subprocess.SubprocessError, OSError) as e:
            entry['gpu_query_error'] = str(e)
        with health_log.open('a') as f:
            f.write(json.dumps(entry) + '\n')
        last_recorded = time.monotonic()
        last_state = entry['stage']
    for _ in range(10):
        if not running:
            break
        time.sleep(1)
