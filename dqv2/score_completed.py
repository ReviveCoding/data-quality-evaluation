"""Score new completed fits once per batch and log their status until the queue is done."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'
def supervise(delay, repeat):
    lock = BASE / 'logs' / 'score_completed.lock'
    with lock.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        marker = RESULTS / 'scored_models.json'
        while True:
            finished = sorted(p.stem for p in (RESULTS / 'training').glob('*.json'))
            scored = json.loads(marker.read_text()) if marker.exists() else []
            if finished != scored:
                subprocess.run([sys.executable, str(BASE / 'score_downstream.py')], check=True)
                if (RESULTS/'structural_revision'/'temperature_results.csv').exists():
                    subprocess.run([sys.executable, str(BASE/'exchange_calibration.py')], check=True)
                    subprocess.run([sys.executable, str(BASE/'exchange_check_scores.py')], check=True)
                subprocess.run([sys.executable, str(BASE/'original_reference_scores.py')], check=True)
                tmp = marker.with_suffix('.pending')
                tmp.write_text(json.dumps(finished))
                tmp.replace(marker)
                print(f'Scored {len(finished)}/100 completed fits', flush=True)
            if not repeat or len(finished) == 100:
                return
            time.sleep(delay)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--watch', action='store_true')
    p.add_argument('--interval', type=int, default=180)
    a = p.parse_args()
    supervise(a.interval, a.watch)
