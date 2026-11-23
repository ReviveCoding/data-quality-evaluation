"""Fetch the original CIFAR archives and UCSC-REAL human labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import urllib.request
import shutil
import time

DATA = Path(__file__).resolve().parent / 'data'
SOURCES = {
    'cifar-10-python.tar.gz': ('https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz', 'c58f30108f718f92721af3b95e74349a'),
    'cifar-100-python.tar.gz': ('https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz', 'eb9058c3a382ffc7106e4002c42a8d85'),
    **{f'CIFAR-{n}_human.pt': (f'https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-{n}_human.pt', None) for n in (10, 100)}
}
HUMAN_SHA256 = {
    'CIFAR-10_human.pt': '873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310',
    'CIFAR-100_human.pt': 'bd2d80409754d420292d622e15e25248ba21e37d27429efac49c8da723f44394'
}
def fetch(item):
    name, (url, md5) = item
    dest = DATA / name
    for attempt in range(3):
        try:
            if not dest.exists():
                with urllib.request.urlopen(url, timeout=120) as r, dest.with_suffix('.part').open('wb') as f:
                    shutil.copyfileobj(r, f)
                if md5 and hashlib.md5(dest.with_suffix('.part').read_bytes()).hexdigest() != md5:
                    raise ValueError(f'Invalid archive hash {name}')
                dest.with_suffix('.part').replace(dest)
            if md5 and hashlib.md5(dest.read_bytes()).hexdigest() != md5:
                raise ValueError(f'Existing archive checksum failed: {name}')
            sha=hashlib.sha256(dest.read_bytes()).hexdigest()
            if name in HUMAN_SHA256 and sha!=HUMAN_SHA256[name]:raise ValueError(f'Annotation file changed: {name}')
            print(name, dest.stat().st_size, sha, flush=True)
            return
        except Exception:
            if attempt == 2: raise
            time.sleep(2)
if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(fetch, SOURCES.items()))
