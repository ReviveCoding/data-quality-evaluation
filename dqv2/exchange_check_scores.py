"""Check scaling by the inverse-temperature score equation and probes by an independent ridge fit."""
import json
import fcntl
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import log_softmax, softmax
from sklearn.linear_model import Ridge

from exchange_common import BASE, OUT, NEW, check_protocol, write_json
from exchange_calibration import RAW, TRAIN, run as calibrate


def check_temperatures():
    calibrate()
    temp=pd.read_csv(OUT/'temperature_results.csv')
    worst=0.
    for tag,table in temp.groupby('tag'):
        n=int(tag.split('_')[0])
        with np.load(OUT/f'calibration_split_{n}.npz') as s:
            use,ids=s['calibration'],s['ids']
            assert not set(s['groups'][use]) & set(s['groups'][~use])
        y=np.load(RAW/f'test{n}.npy')[ids]
        with np.load(TRAIN/(tag+'.npz')) as s:
            z=s['test'].astype(float)
        fit=z[use]
        def gradient(beta):
            return ((softmax(beta*fit,axis=1)*fit).sum(1)-fit[np.arange(len(fit)),y[use]]).mean()
        lo,hi=1/30,1/.05
        beta=lo if gradient(lo)>=0 else (hi if gradient(hi)<=0 else brentq(gradient,lo,hi))
        T=1/beta
        assert np.allclose(table.temperature,T,rtol=1e-5)
        worst=max(worst,abs(table.temperature.iloc[0]-T))
        for row in table.itertuples(index=False):
            if row.split=='CIFAR-10.1':
                with np.load(TRAIN/(tag+'.cifar101.npz')) as s:
                    logits=s['logits'].astype(float)
                    labels=np.load(BASE/'cache/cifar10.1_v6_labels.npy')[s['idx']]
            else:
                logits,labels=z[~use],y[~use]
            for title,t in [('raw',1.),('scaled',row.temperature)]:
                logp=log_softmax(logits/t,axis=1)
                p=np.exp(logp)
                guess=p.argmax(1)
                ok=guess==labels
                c=p[np.arange(len(p)),guess]
                nll=-logp[np.arange(len(p)),labels].mean()
                brier=np.square(p-np.eye(n)[labels]).sum(1).mean()
                idx=np.searchsorted(np.arange(1,15)/15,c,side='right')
                ece=sum(abs((ok[idx==k]-c[idx==k]).sum()) for k in range(15))/len(p)
                assert np.allclose([nll,brier,ece,ok.mean()],[getattr(row,'nll_'+title),
                                    getattr(row,'brier_'+title),getattr(row,'ece_'+title),row.accuracy])
    return len(temp),worst


def check_probes():
    figures=pd.read_csv(OUT/'probe_results.csv')
    checks=0
    for n in (10,100):
        with np.load(BASE/'cache'/f'v2_{n}.npz') as data:
            ids=data['ids']
        key=f's{NEW[0]}_C'
        with np.load(OUT/f'exchange_decisions_{n}.npz') as data:
            target=data[key+'_out']
        if not (RAW/f'r18_{n}.npy').exists():
            sys.path.insert(0,str(BASE.parent/'audit'))
            from images import features
            with (BASE/'logs/partial_features.lock').open('a') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX)
                features(n,'r18',threads=1)
        bank=np.load(RAW/f'r18_{n}.npy',mmap_mode='r')
        train=bank[ids].astype(float)
        mu,sd=train.mean(0),np.maximum(train.std(0),.12)
        train-=mu
        train/=sd
        model=Ridge(alpha=.01*len(ids),solver='cholesky').fit(train,np.eye(n)[target])
        with np.load(OUT/f'probe_predictions_{n}.npz') as saved:
            testids=saved['test_ids']
            for split,tbl in figures[figures.classes==n].groupby('split'):
                if split=='cifar101':
                    path=BASE/'cache/cifar101_eligible.npy'
                    reference=np.load(BASE/'cache/cifar10.1_v6_labels.npy')[np.load(path)]
                    with np.load(OUT/'probe_cifar101_features.npz') as z:
                        features=z['features']
                else:
                    reference=np.load(RAW/f'test{n}.npy')[testids]
                    features=bank[50000+testids]
                assert np.array_equal(model.predict((features-mu)/sd).argmax(1),saved[key+'_'+split])
                for row in tbl.itertuples(index=False):
                    correct=saved[row.condition+'_'+split]==reference
                    macro=np.mean([correct[reference==i].mean() for i in np.unique(reference)])
                    assert row.correct==correct.sum() and np.isclose(row.accuracy,correct.mean())
                    assert np.isclose(row.macro_recall,macro)
                    checks+=1
    return checks


if __name__=='__main__':
    check_protocol()
    totals,delta=check_temperatures()
    probes=check_probes()
    results=dict(temperature_fit_split_rows=totals,max_absolute_optimal_temperature_difference=delta,
                 probe_fit_split_rows=probes,independent_ridge_fits=2)
    write_json('independent_score_checks.json',results)
    print(results)
