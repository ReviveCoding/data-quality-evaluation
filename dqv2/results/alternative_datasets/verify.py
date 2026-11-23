"""Cross-check saved CSV joins in SQL and the paired intervals by direct image resampling."""
from datetime import datetime, timezone
from pathlib import Path
import json
import csv
import sqlite3
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
def verify_openimages():
    connection = sqlite3.connect(':memory:')
    with connection:
        for alias,suffix in (('ml','machine'),('hu','human')):
            connection.execute(f'CREATE TABLE {alias} (ImageID TEXT, LabelName TEXT, Confidence REAL)')
            with (HERE/'data'/f'openimages-val-{suffix}.csv').open(newline='') as f:
                records = csv.reader(f)
                assert next(records) == ['ImageID','Source','LabelName','Confidence']
                connection.executemany(f'INSERT INTO {alias} VALUES (?,?,?)',
                                       ((image,label,float(confidence)) for image,_,label,confidence in records))
            connection.execute(f'CREATE INDEX {alias}_key ON {alias}(ImageID,LabelName)')
    counts = connection.execute('''
        WITH machine AS (SELECT DISTINCT ImageID,LabelName FROM ml),
        reference AS (SELECT ImageID,LabelName,MIN(CAST(Confidence AS INT)) AS verified
            FROM hu GROUP BY ImageID,LabelName HAVING COUNT(DISTINCT CAST(Confidence AS INT))=1)
        SELECT COUNT(*), COUNT(DISTINCT ImageID), SUM(verified), COUNT(*) - SUM(verified)
        FROM machine JOIN reference USING (ImageID,LabelName)
    ''').fetchone()
    ref = json.loads((HERE/'openimages_validation_coverage.json').read_text())
    keys = ['machine_pairs_with_clear_human_verdict','images_with_matched_pairs','explicitly_positive','explicitly_negative']
    assert list(counts) == [ref[k] for k in keys]
    for table,expected in [('ml','unique_machine_pairs'),('hu','unique_human_pairs')]:
        assert connection.execute(f'SELECT COUNT(*) FROM (SELECT DISTINCT ImageID,LabelName FROM {table})').fetchone()[0] == ref[expected]
    connection.close()
    return dict(zip(keys,counts))

def verify_cifar():
    ref = json.loads((HERE/'cifar10h_summary.json').read_text())
    policies = pd.read_csv(HERE/'cifar10h_policy_counts.csv')
    by_image = []
    with np.load(HERE/'cifar10h_decisions.npz') as data:
        raw = np.load(HERE/'data'/'cifar10h-counts.npy')[data['test_index']]
        allowed = raw == raw.max(axis=1,keepdims=True)
        assert np.array_equal(allowed,data['accepted'])
        ids = np.arange(len(raw))
        okay = allowed[ids,data['canonical']]
        for seed in (17,29,43):
            scores = []
            for policy in ('gain','uncertain'):
                base = f'{policy}_{seed}_'
                result = allowed[ids,data[base+'out']]
                scores.append(result.astype(int))
                row = policies[(policies.seed==seed)&(policies.policy==policy)].iloc[0]
                assert row.fixed == (result & ~okay).sum() and row.harmed == (okay & ~result).sum()
                assert (data[base+'act']>=2).sum() == 500 and data[base+'used'].sum() == 1000
            by_image.append(scores[0]-scores[1])
    values = np.mean(by_image,axis=0)
    points = [1000*values.mean(),-1000*values[okay].mean()]
    rng = np.random.default_rng(20261121)
    estimates = []
    for batch in range(200):
        sample = rng.integers(0,len(raw),size=(50,len(raw)),dtype=np.int32)
        base_correct = okay[sample]
        per_image = values[sample]
        estimates.append(np.column_stack([1000*per_image.mean(1),
                                          -1000*(per_image*base_correct).sum(1)/base_correct.sum(1)]))
    ends = np.quantile(np.concatenate(estimates),[.025,.975],axis=0)
    output = {}
    for col,name in enumerate(['net','harm']):
        reported = ref['per_1000_paired_conditional_point_low95_high95'][name]
        assert np.isclose(reported[0],points[col])
        # A second Monte Carlo sample can shift a discrete boundary by one image/seed unit.
        assert np.allclose(reported[1:],ends[:,col],rtol=0,atol=.07)
        output[name] = [float(points[col]),*ends[:,col].tolist()]
    return output

if __name__ == '__main__':
    result = {'openimages_independent_sql':verify_openimages(),'cifar10h_direct_image_bootstrap_new_seed':verify_cifar(),
              'verified_at_utc':datetime.now(timezone.utc).isoformat()}
    (HERE/'independent_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
