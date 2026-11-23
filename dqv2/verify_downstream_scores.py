"""Independently recompute each scored 30-epoch model from its saved logits."""
from pathlib import Path
from statistics import NormalDist
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest

BASE=Path(__file__).resolve().parent
RESULTS=BASE/'results'
CACHE=BASE/'cache'
ORIGINAL=BASE.parent/'audit'/'cache'

def verify_metrics(metrics):
    rows=[]
    z=NormalDist().inv_cdf(.975)
    for row in metrics.itertuples(index=False):
        tag=f'{row.classes}_{row.arm}_{row.audit}_{row.optimization_seed}'
        meta=json.loads((RESULTS/'training'/(tag+'.json')).read_text())
        assert meta['epochs']==len(meta['loss'])==30
        if row.split=='CIFAR-10.1':
            name,key,labels,ids=tag+'.cifar101.npz','logits',CACHE/'cifar10.1_v6_labels.npy',CACHE/'cifar101_eligible.npy'
        else:
            assert row.split=='CIFAR'
            name,key,labels,ids=tag+'.npz','test',ORIGINAL/f'test{row.classes}.npy',CACHE/f'eligible_test_{row.classes}.npy'
        with np.load(RESULTS/'training'/name) as record:
            idx,logits=record['idx'],record[key].astype(np.float64)
        assert np.array_equal(idx,np.load(ids)) and len(idx)==len(np.unique(idx))
        y=np.load(labels)[idx]
        assert logits.shape==(len(y),row.classes) and np.isfinite(logits).all()
        okay=logits.argmax(axis=1)==y
        correct,total=int(okay.sum()),len(y)
        rate=correct/total
        nll=float(np.mean(np.logaddexp.reduce(logits,axis=1)-logits[np.arange(total),y]))
        recall=float(np.mean([okay[y==k].mean() for k in np.unique(y)]))
        assert total==row.N and np.isclose(rate,row.accuracy,atol=1e-12,rtol=0)
        assert np.isclose(nll,row.nll,atol=2e-5,rtol=0) and np.isclose(recall,row.macro_recall,atol=1e-12,rtol=0)
        ci=binomtest(correct,total).proportion_ci(.95,method='wilson')
        center=(rate+z*z/(2*total))/(1+z*z/total)
        radius=z*np.sqrt(rate*(1-rate)/total+z*z/(4*total**2))/(1+z*z/total)
        assert np.allclose([ci.low,ci.high],[center-radius,center+radius],atol=1e-12,rtol=0)
        rows.append(dict(tag=tag,split=row.split,images=total,correct=correct,accuracy=rate,
                         wilson_low=ci.low,wilson_high=ci.high,nll_from_logits=nll,macro_recall=recall))
    checked=pd.DataFrame(rows)
    path=RESULTS/'downstream_score_checks.csv'
    temp=path.with_suffix('.pending')
    checked.to_csv(temp,index=False)
    temp.replace(path)
    return checked

if __name__=='__main__':
    verify_metrics(pd.read_csv(RESULTS/'downstream_metrics.csv'))
