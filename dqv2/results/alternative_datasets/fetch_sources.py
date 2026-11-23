from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import csv
import shutil
import time

HERE = Path(__file__).resolve().parent
SOURCES = {
    'cifar10h-counts.npy': 'https://raw.githubusercontent.com/jcpeterson/cifar-10h/389f22d9d300ec71a4c44735d46f550c94b957ab/data/cifar10h-counts.npy',
    'openimages-val-machine.csv': 'https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-machine-imagelabels.csv',
    'openimages-val-human.csv': 'https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv',
}
EXPECTED = {
    'cifar10h-counts.npy': '9b36b4550349af56c79083356312eb4af856cc5fd3caf1f669d40b9d0bbb69ff',
    'openimages-val-machine.csv': '912df0b0cb905d02a6011de61f61fdfad80ac1b946075571f7b66852ba64d12e',
    'openimages-val-human.csv': '92ddbdfceb3626e044df5e89100b24f6c22a79c1888a4bddd00a6f231d86d56a',
}
def fetch(item):
    name,url = item
    root = HERE / 'data'
    root.mkdir(exist_ok=True)
    out = root / name
    partial = out.with_suffix('.part')
    if not out.exists() or sha256(out.read_bytes()).hexdigest() != EXPECTED[name]:
        for attempt in range(3):
            try:
                with urlopen(url,timeout=40) as r, partial.open('wb') as dest:
                    shutil.copyfileobj(r,dest)
                    expected = r.headers.get('Content-Length')
                if expected and partial.stat().st_size != int(expected):
                    raise IOError(f'Incomplete download of {name}')
                if sha256(partial.read_bytes()).hexdigest() != EXPECTED[name]:
                    raise ValueError(f"Unexpected source digest for {name}")
                partial.replace(out)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    digest = sha256(out.read_bytes()).hexdigest()
    print(name, out.stat().st_size, digest, flush=True)
    return [name,url,out.stat().st_size,digest]

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(fetch,SOURCES.items()))
    with (HERE/'input_manifest.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename','public_url','bytes','sha256'])
        writer.writerows(rows)
