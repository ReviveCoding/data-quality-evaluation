"""Restore public source assets for a fresh checkout using the archived digests."""
import argparse
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'audit'))
from fetch import SOURCES, fetch
from images import DATA, encoder, features, prep

CACHE = ROOT / 'dqv2' / 'cache'
CIFAR101 = {
    'data': '2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6',
    'labels': 'ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448',
}
def download_verified(url, file, sha):
    if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == sha:
        return
    temporary = file.with_suffix('.download')
    with urllib.request.urlopen(url, timeout=180) as stream, temporary.open('wb') as out:
        while part := stream.read(1 << 20):
            out.write(part)
    if hashlib.sha256(temporary.read_bytes()).hexdigest() != sha:
        temporary.unlink()
        raise ValueError(f'Unexpected source digest for {file.name}')
    temporary.replace(file)

def restore(mode):
    from audit_archive import diagnostic_hashes
    diagnostic_hashes(restore=True)
    DATA.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    for name in ('logs', 'results'):
        (CACHE.parent / name).mkdir(exist_ok=True)
    if mode == 'ledgers':
        source = [(k, v) for k, v in SOURCES.items() if k.endswith('human.pt')]
    else:
        source = list(SOURCES.items())
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, source))
    if mode == 'ledgers':
        return
    if (CACHE.parent/'results/partial_training/frozen_archive_index.json').is_file():
        from frozen_archive import restore as restore_frozen_predictions
        restore_frozen_predictions()
    for n in (10, 100):
        prep(n)
    encoder('r18')
    base = 'https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/'
    for what, sha in CIFAR101.items():
        name = f'cifar10.1_v6_{what}.npy'
        download_verified(base + name, CACHE / name, sha)
    if not (CACHE / 'cifar101_eligible.npy').exists():
        features(10, 'r18')
    if mode == 'full':
        for kind in ('r18', 'wide'):
            for n in (10, 100):
                features(n, kind)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('ledgers', 'training', 'full'))
    restore(parser.parse_args().mode)
