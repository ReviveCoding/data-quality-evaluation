"""Run the frozen training grid with per-fit locks and resume-from-epoch checkpoints."""
import argparse
import concurrent.futures
from datetime import datetime
import fcntl
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / 'results' / 'training'
LOGS = BASE / 'logs'

def tasks():
    for opt in (11, 23, 37, 53, 71):
        for audit in (17, 29, 43):
            for classes in (10, 100):
                for arm in ('uncertain', 'gain', 'v1', 'raw'):
                    if arm=='raw' and audit!=17:
                        continue
                    yield classes, arm, 0 if arm=='raw' else audit, opt

def run_one(task, threads, device, batch_checkpoints=False, serial_cpu=False):
    classes, arm, audit, seed = task
    tag = f'{classes}_{arm}_{audit}_{seed}'
    output = OUT / (tag + '.json')
    if output.exists():
        return
    with (LOGS / (tag + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            return
        partial_batch = BASE/'cache'/'batch_checkpoints'/(tag+'.pt')
        save_batches = batch_checkpoints or partial_batch.exists()
        runner = 'downstream_resumable.py' if save_batches else 'downstream.py'
        cmd = [
            sys.executable, '-u', str(BASE / runner),
            '--classes', str(classes), '--arm', arm, '--audit', str(audit),
            '--seed', str(seed), '--threads', str(threads), '--device', device,
        ]
        if serial_cpu:
            cmd = ['flock', '--no-fork', str(LOGS / 'resnet_cpu.lock'), *cmd]
        with (LOGS / ('downstream_' + tag + '.log')).open('a') as log:
            ordinary_failures = 0
            retry_delay = 30
            attempt = 0
            while True:
                attempt += 1
                started = time.monotonic()
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
                if not result.returncode and output.exists():
                    return
                log.write(f'{datetime.now().astimezone().isoformat(timespec="seconds")} '
                          f'{tag} process exit {result.returncode} after {time.monotonic()-started:.1f}s '
                          f'on attempt {attempt}\n')
                log.flush()
                if result.returncode == -signal.SIGKILL:
                    time.sleep(retry_delay)
                    retry_delay = min(300, 2 * retry_delay)
                    continue
                ordinary_failures += 1
                if ordinary_failures >= 2:
                    break
        raise RuntimeError(f'{tag} did not finish. See its individual log.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--initial-raw-active', action='store_true')
    parser.add_argument('--batch-checkpoints', action='store_true',
                        help='Commit an interrupted CPU epoch after 8 batches and then every 32.')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    queue = list(tasks())
    if args.initial_raw_active:
        queue.remove((10, 'raw', 0, 11))
    if args.jobs == 1:
        for item in queue:
            run_one(item, args.threads, args.device, args.batch_checkpoints, serial_cpu=args.device == 'cpu')
    else:
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda item: run_one(item, args.threads, args.device, args.batch_checkpoints), queue))
