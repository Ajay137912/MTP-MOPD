"""Baseline 4 bookkeeping and strict completion checks; never launches jobs."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / 'baseline4'
BENCHMARKS = {
    'mathif': ('mathif', 'joint_success_rate', 512),
    'indicqa': ('indicqa', 'accuracy', 256),
    'xhotpotqa': ('xhotpotqa', 'accuracy', 256),
    'mhumaneval': ('mhumaneval_expert', 'joint_success_rate', 512),
    'constructed': ('constructed_4k', 'joint_success_rate', 512),
}
RUN = 'uniform_async'


def now():
    return datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds')


def update(stage, detail=''):
    import fcntl
    with (PROJ / '.progress.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _update_locked(stage, detail)


def _update_locked(stage, detail=''):
    p = PROJ / 'progress.md'
    text = p.read_text()
    stamp = now()
    train_path = PROJ / 'data/student_train/opd_composite_train.jsonl'
    total = sum(bool(line.strip()) for line in train_path.open()) if train_path.exists() else '?'
    telem = OUT / 'logs/phase2' / RUN / 'telemetry.jsonl'
    done = json.loads(telem.read_text().splitlines()[-1])['prompts_done'] if telem.exists() and telem.stat().st_size else 0
    ready = f'`baseline4/checkpoints/phase2/{RUN}/final`' if (OUT / 'checkpoints/phase2' / RUN / 'final/config.json').exists() else '—'
    row = f'| **`{RUN}`** | Baseline 4 (Uniform 1/6 over six teachers) | **{stage}** | {stamp} | **{done} / {total}** | {ready} |'
    text = re.sub(r'^\| \*\*`uniform_async`\*\*.*$', lambda _: row, text, flags=re.M)
    text += f'\n- **{stamp} — {stage}**: {detail}\n'
    p.write_text(text)
    (OUT / 'status.json').write_text(json.dumps({'stage': stage, 'detail': detail, 'updated_at': stamp}, indent=2) + '\n')
    print(f'[{stamp}] {stage}: {detail}', flush=True)


def weights(path):
    """Check all indexed tensors and shard headers without loading model weights."""
    from safetensors import safe_open
    assert (path / 'config.json').is_file(), f'Missing model config: {path}'
    index = path / 'model.safetensors.index.json'
    mapping = json.loads(index.read_text())['weight_map'] if index.exists() else None
    shards = sorted(set(mapping.values())) if mapping else ['model.safetensors']
    total = 0
    for name in shards:
        shard = path / name
        assert shard.is_file() and shard.stat().st_size > 0, f'Missing shard: {shard}'
        total += shard.stat().st_size
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            keys = set(f.keys())
            if mapping:
                assert {k for k, v in mapping.items() if v == name} <= keys, f'Incomplete shard: {shard}'
    return total


def fingerprint():
    h = hashlib.sha256()
    for name in ['launch_baseline4.sh', 'smoke_baseline4.sh', 'scripts/baseline4_train.py', 'scripts/opd_train_async.py', 'scripts/opd_train.py', 'logs/competence_matrix.json', 'data/student_train/opd_composite_train.jsonl']:
        h.update((PROJ / name).read_bytes())
    h.update(os.environ.get('CUDA_VISIBLE_DEVICES', '0,7').encode())
    h.update(str((OUT / 'models/student_init').resolve()).encode())
    return h.hexdigest()


def preflight(mode):
    checkpoint_dir = OUT / 'checkpoints'
    assert checkpoint_dir.exists(), 'Baseline4 checkpoint storage is not configured'
    model_bytes = weights(OUT / 'models/student_init')
    weights(PROJ / 'models/student_base')
    for teacher in ['T_gen', 'T_IF', 'T_language', 'T_evidence', 'T_math', 'T_code']:
        weights(PROJ / 'models/teachers' / teacher)
    for data, _, _ in BENCHMARKS.values():
        assert list((PROJ / 'data/student_eval' / data).glob('*.jsonl')), f'Missing eval data: {data}'
    policy = json.loads((OUT / 'storage_plan.json').read_text())
    assert policy['model_bytes'] == model_bytes, 'Storage proof is for different model weights'
    b3_args = json.loads((PROJ / 'baseline3/run_manifest.json').read_text())['command']
    for flag, value in [('--epochs', '1'), ('--ckpt-every-prompts', '500'), ('--milestone-every-prompts', '4000'), ('--rolling-ckpt-hours', '2.0')]:
        assert b3_args[b3_args.index(flag) + 1] == value, 'Baseline3 storage policy changed; recompute budget'
    assert sum(bool(x.strip()) for x in (PROJ / 'data/student_train/opd_composite_train.jsonl').open()) == 16054
    def allocated(root):
        seen = set()
        total = 0
        for path in root.rglob('*'):
            try:
                stat = path.stat()
                key = (stat.st_dev, stat.st_ino)
                if path.is_file() and key not in seen:
                    seen.add(key)
                    total += stat.st_blocks * 512
            except FileNotFoundError:
                pass  # atomic checkpoint rename/pruning in the other run
        return total
    b3_root = PROJ / 'baseline3/checkpoints'
    same_disk = checkpoint_dir.stat().st_dev == b3_root.stat().st_dev
    b3_remaining = max(0, policy['baseline3_peak_checkpoint_bytes'] - allocated(b3_root)) if same_disk else 0
    b4_peak = policy['baseline4_smoke_peak_checkpoint_bytes' if mode == 'smoke' else 'baseline4_full_peak_checkpoint_bytes']
    required = b3_remaining + max(0, b4_peak - allocated(checkpoint_dir)) + policy['reserve_bytes']
    free = shutil.disk_usage(checkpoint_dir).free
    assert free >= required, f'Insufficient concurrent checkpoint budget: {free / 2**30:.1f} GiB free; need {required / 2**30:.1f} GiB including baseline3 growth and shared reserve'
    print(f'Concurrent checkpoint budget OK: {free / 2**30:.1f} GiB free >= {required / 2**30:.1f} GiB required', flush=True)
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,7').split(',')
    assert not set(devices) & {'3', '4'}, 'Do not use baseline3 GPUs'
    assert len(devices) == 2, 'Current placement requires two GPUs: student+replica, six teachers.'
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    available = {a.strip(): int(b.strip()) * 2**20 for a, b in (line.split(',') for line in raw.splitlines())}
    # The actual replica fallback is the student GPU (not teacher GPU).
    for gpu, need in zip(devices, [105 * 2**30, 7 * model_bytes]):
        assert available.get(gpu, 0) >= need, f'Insufficient free GPU memory on GPU {gpu}: need {need / 2**30:.1f} GiB.'
    print(f'{mode} preflight OK; local models verified; no downloads/data rebuilds.')


def verify(mode):
    smoke = mode == 'smoke'
    run = RUN + ('_smoke' if smoke else '')
    telem_path = OUT / 'logs/phase2' / run / 'telemetry.jsonl'
    records = [json.loads(line) for line in telem_path.read_text().splitlines() if line.strip()]
    expected = 64 if smoke else sum(bool(line.strip()) for line in (PROJ / 'data/student_train/opd_composite_train.jsonl').open())
    assert records and records[-1]['prompts_done'] == expected, f'Incomplete {mode}: expected {expected} prompts'
    assert records[-1]['global_step'] > 0, 'No optimizer updates'
    for record in records:
        for key in ['loss', 'grad_norm', 'reward_mean', 'ratio_mean', 'lr']:
            value = record.get(key)
            assert value is None or math.isfinite(value), f'Nonfinite {key}'
    log = (OUT / 'logs' / ('smoke.log' if smoke else 'train.log')).read_text()
    assert '[async] resuming from' not in log, 'Run unexpectedly resumed rather than starting from SFT-warmup'
    assert f'[async] done. prompts={expected} ' in log, 'Missing trainer completion marker'
    assert not re.search(r'(?:resume save failed|rolling checkpoint failed|final save failed|Traceback)', log, re.I), 'Training/checkpoint failure in log'
    checkpoint = OUT / 'checkpoints/phase2' / run
    if smoke:
        assert not re.search(r'(?:WARN|WARNING|watchdog:)', log), 'Smoke contains warnings; review before full launch'
        latest = checkpoint / 'resume/e1_p0000064'
        weights(latest)
        import torch
        state = torch.load(latest / 'resume_state.pt', map_location='cpu', weights_only=False)
        assert state['prompts_done'] == 64 and state['global_step'] == records[-1]['global_step'], 'Incorrect smoke resume state'
        assert state['optimizer']['state'], 'Empty optimizer state'
        (OUT / 'smoke_passed.json').write_text(json.dumps({'verified_at': now(), 'fingerprint': fingerprint(), 'prompts_done': 64, 'global_step': state['global_step'], 'checkpoint': str(latest)}, indent=2) + '\n')
    else:
        weights(checkpoint / 'final')
        assert (checkpoint / 'final/tokenizer_config.json').is_file(), 'Missing final tokenizer'
    print(json.dumps({'mode': mode, 'prompts_done': expected, 'global_step': records[-1]['global_step'], 'checkpoint': str(checkpoint)}, indent=2))


def check_smoke():
    marker = json.loads((OUT / 'smoke_passed.json').read_text())
    assert marker['fingerprint'] == fingerprint(), 'Configuration changed since smoke; smoke must be repeated explicitly'
    root = OUT / 'checkpoints/phase2' / RUN
    assert not root.exists(), f'Existing full-run checkpoint directory: {root}; refusing implicit resume/relaunch'
    assert not (OUT / 'full_launch_attempted.json').exists(), 'Full launch already attempted; no automatic relaunch allowed'


def release_smoke():
    check_smoke()
    marker_path = OUT / 'smoke_passed.json'
    marker = json.loads(marker_path.read_text())
    root = OUT / 'checkpoints/phase2' / (RUN + '_smoke')
    assert root.is_dir() and not root.is_symlink(), 'Missing or unsafe smoke scratch directory'
    before = shutil.disk_usage(OUT / 'checkpoints').free
    shutil.rmtree(root)
    marker['checkpoint_scratch_released_at'] = now()
    marker['reclaimed_bytes'] = shutil.disk_usage(OUT / 'checkpoints').free - before
    marker_path.write_text(json.dumps(marker, indent=2) + '\n')
    update('SMOKE_SCRATCH_RELEASED', 'Verified smoke optimizer/model checkpoints pruned before full run; smoke logs, telemetry and verification record retained. Cushion untouched.')


def report():
    results = {}
    rows = []
    errors = []
    passed = 0
    for bm, (_, metric, _) in BENCHMARKS.items():
        p = OUT / f'eval_results/{bm}_baseline4.json'
        try:
            data = json.loads(p.read_text())
            t, b = data['trained'], data['base']
            assert t['n_samples'] == b['n_samples'] and t['n_samples'] > 0, 'Sample counts differ or empty'
            tv, bv = t[metric], b[metric]
            assert all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 100 for v in [tv, bv]), 'Invalid metric'
            # Validate the compared records as well as aggregate counts.
            ts = data.get('trained_per_sample', t.get('per_sample'))
            bs = data.get('base_per_sample', b.get('per_sample'))
            assert ts is not None and bs is not None and len(ts) == len(bs) == t['n_samples'], 'Incomplete per-sample results'
            for tr, ba in zip(ts, bs):
                assert tr.get('id') == ba.get('id'), 'Per-sample IDs differ'
            ok = tv >= bv
            passed += int(ok)
            results[bm] = {'metric': metric, 'trained': tv, 'base': bv, 'delta_pp': tv - bv, 'trained_ge_base': ok, 'evaluation': data}
            rows.append(f'| {bm} | {t["n_samples"]} | {metric} | {tv:.2f}% | {bv:.2f}% | {tv-bv:+.2f} | {"PASS" if ok else "FAIL"} |')
        except (OSError, KeyError, AssertionError, ValueError, TypeError) as e:
            errors.append(f'{bm}: {e}')
            rows.append(f'| {bm} | — | {metric} | — | — | — | ERROR |')
    status = 'EVALUATION_FAILED' if errors else ('COMPLETED' if passed >= 2 else 'SANITY_FAILED')
    telemetry_path = OUT / 'logs/phase2' / RUN / 'telemetry.jsonl'
    training = json.loads(telemetry_path.read_text().splitlines()[-1]) if telemetry_path.exists() else {}
    result = {'training_exit_code': 0, 'pipeline_exit_code': 0 if status == 'COMPLETED' else 1, 'prompts_processed': training.get('prompts_done'), 'global_step': training.get('global_step'), 'gpu_allocation': os.environ.get('CUDA_VISIBLE_DEVICES'), 'evaluation_protocol_notes': ['Existing data/student_eval reused without rebuild.', 'XHotpotQA uses test.jsonl once (7,405 unique samples), reads translated passage sentences and bounds context while preserving questions. Prior B1/B2 XHotpotQA scores used a defective loader and are not directly comparable.'], 'experiment': 'uniform', 'status': status, 'finished_at': now(), 'checkpoint': str(OUT / 'checkpoints/phase2' / RUN / 'final'), 'student_init': str(OUT / 'models/student_init'), 'base_model': str(PROJ / 'models/student_base'), 'config': {'lr': 5e-6, 'adv_clip': 5.0, 'grad_clip': 0.5, 'watchdog_streak': 100, 'epochs': 1, 'lag': 1}, 'sanity_check': {'rule': 'trained >= base on >=2/5', 'passed_benchmarks': passed, 'complete_benchmarks': len(results), 'passed': not errors and passed >= 2}, 'errors': errors, 'benchmarks': results}
    (OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Baseline 4 results', '', f'Status: **{status}**. Updated: {now()}.', '', 'Base: local Qwen/Qwen2.5-7B. Init: local AjayRangoji/Qwen2.5-7B-Student-SFT-Warmup.', '', '| Benchmark | N | Metric | Trained | Base | Delta pp | Check |', '|---|---:|---|---:|---:|---:|---|', *rows, '', f'Sanity: trained >= base on {passed}/5 benchmarks; need at least 2 and complete results for all five.', '', *errors, '', 'Stopped after baseline 3. No further launches.']
    (OUT / 'results_summary.md').write_text('\n'.join(lines) + '\n')
    update(status, f'Training exit 0; prompts={training.get("prompts_done")}; steps={training.get("global_step")}; pipeline exit {0 if status == "COMPLETED" else 1}; evaluated {len(results)}/5; trained >= base on {passed}/5. Results written to baseline4/results.json and baseline4/results_summary.md. STOP; no further launches.')
    return 0 if status == 'COMPLETED' else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['status', 'preflight', 'verify', 'check-smoke', 'report', 'fingerprint', 'release-smoke'])
    parser.add_argument('value', nargs='?', default='')
    parser.add_argument('detail', nargs='?', default='')
    args = parser.parse_args()
    if args.command == 'status': update(args.value, args.detail)
    elif args.command == 'preflight': preflight(args.value)
    elif args.command == 'verify': verify(args.value)
    elif args.command == 'check-smoke': check_smoke()
    elif args.command == 'report': return report()
    elif args.command == 'release-smoke': release_smoke()
    elif args.command == 'fingerprint': print(fingerprint())
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
