"""Replay the two existing v2 routing policies with held-out CIFAR-10H votes."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import argparse
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = Path(__file__).resolve().parent

def main(project):
    sys.path.insert(0, str(project / 'dqv2'))
    from features import summarize
    from routing import Gold, SEEDS, prepare, acquire, decide, summary
    from inference import paired_predictions
    v1, v2 = project / 'audit' / 'cache', project / 'dqv2' / 'cache'
    ids = np.load(v2 / 'eligible_test_10.npy')
    y_full = np.load(v1 / 'test10.npy')
    assert len(y_full) == 10000 and np.array_equal(np.arange(10000), ids)
    y = y_full[ids]
    groups = np.load(v1 / 'groups10.npy',mmap_mode='r')[50000:][ids]
    raw = np.load(v1 / 'r18_10.npy', mmap_mode='r')[50000:][ids]
    wide = np.load(v1 / 'wide_10.npy', mmap_mode='r')[50000:][ids]
    projection = np.random.default_rng(71).normal(0,1/np.sqrt(512),(wide.shape[1],512)).astype('float32')
    wide = wide @ projection
    base_scores, wide_scores, head_hashes = [], [], {}
    for fold in range(3):
        path = v2 / f'head_10_{fold}.npz'
        head_hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        with np.load(path) as head:
            base_logits = ((raw-head['lo_mean'])/head['lo_sd']) @ head['weight'].T + head['bias']
            base_scores.append(softmax(base_logits,axis=1))
            wide_scores.append(((wide-head['hi_mean'])/head['hi_sd']) @ head['coef'] + head['intercept'])
    d = summarize(np.mean(base_scores,axis=0), np.mean(wide_scores,axis=0), y)
    d.update(y=y, ids=ids, groups=groups)
    counts = np.load(HERE / 'data' / 'cifar10h-counts.npy')[ids]
    assert counts.shape == (10000,10) and (counts >= 0).all() and np.all(counts.sum(axis=1)>0)
    members = counts == counts.max(axis=1, keepdims=True)
    gold = Gold(members)
    rows = np.arange(len(y))
    original = gold.at(rows, y)
    outcomes = {'gain': [], 'uncertain': []}
    stats = []
    actions = {}
    for seed in SEEDS:
        w = prepare(d, gold, seed, multi=True)
        for method in outcomes:
            selected,_ = acquire(d, w, method, alpha=100)
            res = decide(d,gold,w,selected)
            outcomes[method].append(res)
            cur = summary(d, gold, res)
            is_correct = members[rows, res['out']]
            assert cur['fixed'] == np.count_nonzero(~original & is_correct)
            assert cur['harmed'] == np.count_nonzero(original & ~is_correct)
            assert np.isclose(cur['net'],1000*(is_correct.sum()-original.sum())/len(y))
            assert (cur['audit'],cur['review'],cur['extra']) == (50,450,1000)
            stats.append(dict(seed=seed, policy=method, initial_audit_disagreements=int((~original[w['a']]).sum()), **cur))
            for key in ('out','used','act'):
                actions[f'{method}_{seed}_{key}'] = res[key]
    pd.DataFrame(stats).to_csv(HERE/'cifar10h_policy_counts.csv',index=False)
    np.savez_compressed(HERE/'cifar10h_decisions.npz', test_index=ids, canonical=y, accepted=members,**actions)
    intervals = paired_predictions(d,gold,outcomes['gain'],outcomes['uncertain'])
    net_checks, harm_checks = [], []
    for seed in SEEDS:
        final_gain = members[rows,actions[f'gain_{seed}_out']].astype(int)
        final_baseline = members[rows,actions[f'uncertain_{seed}_out']].astype(int)
        delta = final_gain-final_baseline
        net_checks.append(1000. * delta.mean())
        harm_checks.append(-1000. * delta[original].mean())
    assert np.isclose(intervals['net'][0],np.mean(net_checks))
    assert np.isclose(intervals['harm'][0],np.mean(harm_checks))
    info = dict(n=len(y), groups=len(np.unique(groups)), total_human_responses=int(counts.sum()), tied_plurality_rows=int((members.sum(axis=1)>1).sum()),
                initial_accepted=int(original.sum()), initial_disagreements=int((~original).sum()), frozen_head_sha256=head_hashes,
                per_1000_paired_conditional_point_low95_high95={k:v.tolist() for k,v in intervals.items()},
                arm_means=pd.DataFrame(stats).groupby('policy')[['fixed','harmed','residual','net','damage']].mean().to_dict(orient='index'),
                completed_at_utc=datetime.now(timezone.utc).isoformat())
    (HERE/'cifar10h_summary.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path.cwd())
    main(parser.parse_args().project.resolve())
