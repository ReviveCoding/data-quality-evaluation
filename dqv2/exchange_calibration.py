"""Fit one temperature on a group-disjoint calibration split for each completed original model."""
import hashlib
import json
import fcntl
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from scipy.stats import t

from exchange_common import BASE, OUT, check_protocol, write_rows

RAW = BASE.parent/'audit/cache'
TRAIN = BASE/'results/training'


def group_split(classes):
    path = OUT/f'calibration_split_{classes}.npz'
    ids = np.load(BASE/'cache'/f'eligible_test_{classes}.npy')
    if path.exists():
        with np.load(path) as z:
            assert np.array_equal(ids,z['ids'])
            return z['groups'],z['calibration']
    from features import near_groups
    images = np.load(RAW/f'images{classes}.npy',mmap_mode='r')[50000:][ids]
    features = np.load(RAW/f'r18_{classes}.npy',mmap_mode='r')[50000:][ids]
    exact = np.load(RAW/f'groups{classes}.npy',mmap_mode='r')[50000:][ids]
    group_indices,_,_ = near_groups(images,features,exact)
    groups = ids[group_indices]
    unique,inv = np.unique(groups,return_inverse=True)
    use = np.array([int.from_bytes(hashlib.sha256(f'DQ-temp-v1|{classes}|{key}'.encode()).digest()[:8],
                                    'big')%5==0 for key in unique])[inv]
    assert not (set(groups[use]) & set(groups[~use]))
    np.savez_compressed(path,ids=ids,groups=groups,calibration=use)
    return groups,use


def per_image(logits,y,temperature):
    z=logits/temperature
    row=np.arange(len(z))
    p=softmax(z,axis=1)
    conf=p.max(axis=1)
    ok=logits.argmax(axis=1)==y
    assert np.array_equal(np.argmax(z,axis=1),logits.argmax(axis=1))
    nll=logsumexp(z,axis=1)-z[row,y]
    brier=(p*p).sum(axis=1)-2*p[row,y]+1
    bins=np.minimum((15*conf).astype(int),14)
    ece=np.abs(np.bincount(bins,weights=conf-ok,minlength=15)).sum()/len(y)
    return nll,brier,dict(accuracy=ok.mean(),ece=ece,mean_confidence=conf.mean())


def paired_mean_ci(difference,groups):
    _,inv=np.unique(groups,return_inverse=True)
    scores=np.bincount(inv,weights=difference-difference.mean())
    g=len(scores)
    radius=t.ppf(.975,g-1)*np.sqrt(g/(g-1)*np.sum(scores**2))/len(difference)
    return difference.mean()-radius,difference.mean()+radius


def _refresh():
    check_protocol()
    splits={c:group_split(c) for c in (10,100)}
    file=OUT/'temperature_results.csv'
    prior=pd.read_csv(file) if file.exists() else pd.DataFrame()
    done=set(prior.tag) if len(prior) else set()
    records=prior.to_dict('records')
    for p in sorted(TRAIN.glob('*.json')):
        meta=json.loads(p.read_text());n=meta['classes'];tag=p.stem
        if tag in done or (n==10 and not (TRAIN/(tag+'.cifar101.npz')).exists()):
            continue
        assert len(meta['loss'])==meta['epochs']==30
        groups,use=splits[n]
        with np.load(p.with_suffix('.npz')) as z:
            ids,logits=z['idx'],z['test'].astype(float)
        assert np.array_equal(ids,np.load(BASE/'cache'/f'eligible_test_{n}.npy'))
        y=np.load(RAW/f'test{n}.npy')[ids]
        def objective(log_t):
            values=logits[use]/np.exp(log_t)
            return np.mean(logsumexp(values,axis=1)-values[np.arange(len(values)),y[use]])
        fit=minimize_scalar(objective,bounds=(np.log(.05),np.log(30)),method='bounded')
        assert fit.success and fit.fun<=objective(0)+1e-8
        T=float(np.exp(fit.x))
        tests=[(f'CIFAR-{n}',logits[~use],y[~use],groups[~use])]
        if n==10:
            with np.load(TRAIN/(tag+'.cifar101.npz')) as ext:
                exids,z=ext['idx'],ext['logits'].astype(float)
            assert np.array_equal(exids,np.load(BASE/'cache/cifar101_eligible.npy'))
            tests.append(('CIFAR-10.1',z,np.load(BASE/'cache/cifar10.1_v6_labels.npy')[exids],exids))
        for split,z,target,g in tests:
            n0,b0,m0=per_image(z,target,1.)
            n1,b1,m1=per_image(z,target,T)
            lo,hi=paired_mean_ci(n1-n0,g)
            blo,bhi=paired_mean_ci(b1-b0,g)
            assert m0['accuracy']==m1['accuracy']
            records.append(dict(tag=tag,split=split,calibration=int(use.sum()),evaluation=len(z),
                                temperature=T,accuracy=m0['accuracy'],nll_raw=n0.mean(),nll_scaled=n1.mean(),
                                delta_nll_low=lo,delta_nll_high=hi,brier_raw=b0.mean(),brier_scaled=b1.mean(),
                                delta_brier_low=blo,delta_brier_high=bhi,ece_raw=m0['ece'],ece_scaled=m1['ece'],
                                confidence_raw=m0['mean_confidence'],confidence_scaled=m1['mean_confidence']))
    if len(records)!=len(prior):
        write_rows('temperature_results.csv',records)
    return len({r['tag'] for r in records})


def run():
    with (BASE/'logs/temperature_refresh.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _refresh()


if __name__=='__main__':
    print('Calibrated completed fits',run(),flush=True)
