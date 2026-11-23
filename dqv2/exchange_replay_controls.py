"""Re-execute the original factorial and propagation policies in an isolated output directory."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import extensions
from development import load_cifar
from exchange_common import BASE, check_protocol, write_json


def run():
    check_protocol()
    original=BASE/'results'
    records={}
    with tempfile.TemporaryDirectory(prefix='dq-controls-') as directory:
        extensions.OUT=Path(directory)
        for n in (10,100):
            d,g=load_cifar(n)
            extensions.factorial(n,d,g,100)
            extensions.group_transfer(n,d,g)
            for stem,keys,outputs in [
                ('factorial_rows',['seed','offer','signal','review_mode','id'],['ok','harm']),
                ('group_rows',['seed','id'],['arm','queried','before','after'])
            ]:
                file=f'{stem}_{n}.parquet'
                a=pd.read_parquet(original/file).set_index(keys).sort_index()
                b=pd.read_parquet(extensions.OUT/file).set_index(keys).sort_index()
                assert a.index.is_unique and a.index.equals(b.index)
                count=int(np.any(a[outputs].to_numpy()!=b[outputs].to_numpy(),axis=1).sum())
                records[file]=dict(replayed=len(a),different_rows=count,compared=outputs)
    write_json('control_replay.json',records)
    print(records,flush=True)


if __name__=='__main__':
    run()
