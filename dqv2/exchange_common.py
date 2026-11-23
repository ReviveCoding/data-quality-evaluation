"""Budgeted-exchange protocol, atomic result writes and paired group inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE/'results'/'structural_revision'
LOCK = json.loads((OUT/'protocol_lock.json').read_text())
OLD = LOCK['old_seeds']
NEW = LOCK['new_seeds']


def check_protocol():
    for path, expected in [(OUT/LOCK['protocol_file'], LOCK['protocol_sha256']),
                           (BASE/'results/external_lock.json', LOCK['prior_v2_lock_sha256'])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Protocol digest mismatch for {path.name}')


def write_rows(name, rows):
    destination = OUT/name
    temp = destination.with_suffix('.pending')
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(destination)


def write_json(name, data):
    destination = OUT/name
    temp = destination.with_suffix('.pending')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(destination)


def paired_interval(differences, originally_correct, groups):
    """Resample independent image groups and the matched audit seeds on crossed axes."""
    delta = np.asarray(differences, dtype=np.int16)
    nseeds, n = delta.shape
    initial = np.asarray(originally_correct, dtype=bool)
    assert len(initial) == n and initial.any()
    _, inverse = np.unique(groups, return_inverse=True)
    units = np.column_stack([delta.T, -(delta*initial).T, np.ones(n, np.int16), initial])
    grouped = np.zeros((inverse.max()+1, units.shape[1]), dtype=np.int64)
    np.add.at(grouped, inverse, units)
    patterns, counts = np.unique(grouped, axis=0, return_counts=True)
    rng = np.random.default_rng(113027)
    reps = LOCK['crossed_replicates']
    draws = np.empty((reps, 2))
    for start in range(0, reps, 160):
        length = min(160, reps-start)
        weights = rng.multinomial(nseeds, np.full(nseeds, 1/nseeds), size=length)
        cells = rng.multinomial(len(grouped), counts/len(grouped), size=length) @ patterns
        draws[start:start+length,0] = (weights*cells[:,:nseeds]).sum(1)/(nseeds*cells[:,-2])
        draws[start:start+length,1] = (weights*cells[:,nseeds:2*nseeds]).sum(1)/(nseeds*cells[:,-1])
    draws *= 1000
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    alpha = LOCK['one_sided_alpha']
    net = float(1000*delta.mean())
    harm = float(-1000*delta[:,initial].mean())
    net_floor = float(np.quantile(draws[:,0], alpha))
    harm_ceiling = float(np.quantile(draws[:,1], 1-alpha))
    return dict(net=net, net_lo=lo[0], net_hi=hi[0], harm=harm, harm_lo=lo[1], harm_hi=hi[1],
                adjusted_net_lower=net_floor, adjusted_harm_upper=harm_ceiling,
                meets_threshold=net>=2 and net_floor>0 and harm_ceiling<=1)
