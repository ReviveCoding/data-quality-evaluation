"""Second implementation of metric, loss, supervision and paired interval checks."""
import json

import numpy as np
import pandas as pd
import torch

from exchange_calibration import group_split
from partial_models import RAW, CACHE, Supervision, filesha
from partial_targets import OUT, DIGEST, PLAN, atomic_json, bank, target_path


def accuracy_interval(deltas,groups,seed,replicates=4000,multiplier=100.):
    """Draw original group IDs directly, independently from the count-pattern bootstrap."""
    audits,opts,images=deltas.shape
    _,inverse,count=np.unique(groups,return_inverse=True,return_counts=True)
    totals=np.stack([np.bincount(inverse,weights=x,minlength=len(count)) for x in deltas.reshape(-1,images)])
    out=[]
    rng=np.random.default_rng(seed)
    for _ in range(replicates):
        g=rng.integers(len(count),size=len(count))
        weights=np.bincount(g,minlength=len(count))
        sub=(totals@weights).reshape(audits,opts)
        aa=rng.choice(audits,audits)
        oo=rng.choice(opts,opts)
        out.append(multiplier*sub[np.ix_(aa,oo)].mean()/np.dot(count,weights))
    return np.quantile(out,[.025,.975])


def verify_loss():
    tests=0
    for n in PLAN["datasets"]:
        for arm in PLAN["arms"]:
            sup=Supervision(n,101,arm)
            rng=np.random.default_rng(234)
            rows=np.r_[rng.choice(len(sup.ids),16,replace=False),
                       rng.choice(np.flatnonzero(sup.focal.numpy()),64,replace=False)]
            logits=torch.tensor(rng.normal(size=(len(rows),n)),dtype=torch.float64,requires_grad=True)
            actual=sup.loss(logits,rows)
            p=torch.softmax(logits.detach(),1).numpy()
            expected=[]
            for j,i in enumerate(rows):
                mode=int(sup.mode[i])
                if mode==0: val=-np.log(p[j,int(sup.out[i])])
                elif mode==1: val=0.
                elif mode==2: val=-np.dot(sup.teacher[i].numpy(),np.log(p[j]))
                else:
                    mask=sup.mask[i].numpy()
                    mass=p[j,mask].sum()
                    r=float(sup.weights[i])
                    val=2*(1-mass/mask.sum()) if mode==4 else -(r*np.log(mass)+(1-r)*np.log1p(-mass))
                expected.append(val)
            np.testing.assert_allclose(float(actual.detach()),np.mean(expected),rtol=1e-9,atol=1e-10)
            actual.backward()
            assert torch.isfinite(logits.grad).all()
            assert (logits.grad[sup.mode[rows]==1]==0).all()
            tests+=1
    return tests


def verify():
    torch.set_num_threads(1)
    scores=pd.read_csv(OUT/"classification_scores.csv")
    pairs=pd.read_csv(OUT/"classification_paired.csv")
    checked=0
    worst_nll=0.
    ci_checks=[]
    loss_checks=[]
    loss_table=pd.read_csv(OUT/"likelihood_paired.csv") if (OUT/"likelihood_paired.csv").exists() and (OUT/"likelihood_paired.csv").stat().st_size>1 else pd.DataFrame()
    aliases=0
    for kind in ("frozen","resnet30"):
        for n in PLAN["datasets"]:
            groups,cal=group_split(n)
            part=scores[(scores.kind==kind)&(scores.classes==n)]
            for (a,arm,opt),g in part.groupby(["audit","arm","opt"]):
                meta=json.loads((OUT/kind/f"{n}_{a}_{arm}_{opt}.json").read_text())
                if meta["shared_from"]:
                    ref=json.loads((OUT/kind/(meta["shared_from"]+".json")).read_text())
                    assert ref["input_signature"]==meta["input_signature"] and ref["opt"]==opt and ref["audit"]==a
                    assert ref["prediction"]==meta["prediction"]
                    aliases+=1
                with np.load(OUT/kind/meta["prediction"]) as z:
                    for row in g.itertuples():
                        ext=row.split=="CIFAR-10.1"
                        labels=np.load(CACHE/"cifar10.1_v6_labels.npy" if ext else RAW/f"test{n}.npy")
                        target=labels[z["extidx" if ext else "idx"]]
                        logits=z["ext" if ext else "test"].astype(float)
                        hit=int(np.equal(logits.argmax(axis=1),target).sum())
                        assert hit==row.correct and np.isclose(hit/len(logits),row.accuracy,atol=1e-12)
                        ev=np.ones(len(target),bool) if ext else ~cal
                        for t,expected in [(1.,row.nll_raw),(row.temperature,row.nll_scaled)]:
                            zz=logits[ev]/t
                            ll=np.logaddexp.reduce(zz,axis=1)-zz[np.arange(len(zz)),target[ev]]
                            error=abs(ll.mean()-expected)
                            assert error<1e-8
                            worst_nll=max(worst_nll,error)
                        checked+=1
            for v in pairs[(pairs.kind==kind)&(pairs.classes==n)&(pairs.left=="adaptive")&(pairs.right=="drop")].itertuples():
                sub=part[part.split==v.split]
                matrices={}
                loss_by_arm={}
                ext=v.split=="CIFAR-10.1"
                labels=np.load(CACHE/"cifar10.1_v6_labels.npy" if ext else RAW/f"test{n}.npy")
                for arm in ("adaptive","drop"):
                    mat={}; losses={}
                    for e in sub[sub.arm==arm].itertuples():
                        with np.load(OUT/kind/e.prediction) as z:
                            ix=z["extidx" if ext else "idx"]
                            y=labels[ix]
                            raw=z["ext" if ext else "test"]
                            mat[(e.audit,e.opt)]=(raw.argmax(1)==y).astype("int8")
                            ev=np.ones(len(y),bool) if ext else ~cal
                            raw=raw[ev].astype(float)
                            losses[e.audit,e.opt]=[]
                            for temperature in (1.,e.temperature):
                                zz=raw/temperature
                                losses[e.audit,e.opt].append(np.logaddexp.reduce(zz,axis=1)-zz[np.arange(len(zz)),y[ev]])
                    matrices[arm]=mat
                    loss_by_arm[arm]=losses
                keys=sorted(set(matrices["adaptive"])&set(matrices["drop"]))
                a=sorted({k[0] for k in keys});o=sorted({k[1] for k in keys})
                if len(keys)!=len(a)*len(o): continue
                delta=np.array([[matrices["adaptive"][aa,oo]-matrices["drop"][aa,oo] for oo in o] for aa in a])
                np.testing.assert_allclose(100*delta.mean(),v.diff_pp,atol=1e-11)
                interval=accuracy_interval(delta,ix if ext else groups,94237)
                ci_checks.append(dict(kind=kind,split=v.split,pairs=len(keys),second_lo=interval[0],
                    second_hi=interval[1],endpoint_difference_pp=max(abs(interval-np.array([v.lo,v.hi])))))
                if len(loss_table):
                    for j,scale in enumerate(("raw","scaled")):
                        selected=loss_table[(loss_table.kind==kind)&(loss_table.split==v.split)&(loss_table.right=="drop")&(loss_table.scale==scale)]
                        if len(selected)!=1: continue
                        reference=selected.iloc[0]
                        loss_d=np.array([[loss_by_arm["adaptive"][aa,oo][j]-loss_by_arm["drop"][aa,oo][j] for oo in o] for aa in a])
                        np.testing.assert_allclose(loss_d.mean(),reference.delta,atol=1e-11)
                        second=accuracy_interval(loss_d,ix if ext else groups[~cal],94237,multiplier=1.)
                        loss_checks.append(dict(kind=kind,split=v.split,scale=scale,second_lo=second[0],second_hi=second[1],
                            endpoint_difference=max(abs(second-np.array([reference.lo,reference.hi])))))
    result=dict(protocol=DIGEST,fit_split_rows=checked,shared_conditions_verified=aliases,
                scalar_losses_verified=verify_loss(),max_nll_error=worst_nll,
                independent_group_bootstrap_reps=4000,confidence_checks=ci_checks,likelihood_interval_checks=loss_checks)
    atomic_json(OUT/"independent_checks.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__": verify()
