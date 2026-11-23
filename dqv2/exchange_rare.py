"""Uniform and probability-weighted stratified audits under identical per-policy budgets."""
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import hypergeom
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from exchange_common import BASE, OUT, NEW, check_protocol, paired_interval, write_rows, write_json
from features import summarize
from openimages_policy import BudgetedReference, evaluate_images, encoder, clipped_logit
from openimages_policy_data import CACHE as OI_CACHE, PROTO
from routing import Gold, action_values, select, states, summary


def cifar_inputs():
    v1=BASE.parent/'audit/cache'
    v2=BASE/'cache'
    with np.load(BASE/'results/alternative_datasets/cifar10h_decisions.npz') as z:
        ids,y,ref=z['test_index'],z['canonical'],z['accepted']
    groups=np.load(v1/'groups10.npy',mmap_mode='r')[50000:][ids]
    dest=OUT/'rare_features_cifar10h.npz'
    if dest.exists():
        with np.load(dest) as z:
            assert np.array_equal(z['ids'],ids)
            return z['x'],z['high'],y,z['candidate'],groups,Gold(ref)
    base=np.load(v1/'r18_10.npy',mmap_mode='r')[50000:][ids]
    wide=np.load(v1/'wide_10.npy',mmap_mode='r')[50000:][ids]
    projection=np.random.default_rng(71).normal(0,1/np.sqrt(512),(wide.shape[1],512)).astype('float32')
    wide=wide@projection
    bases,extras=[],[]
    for fold in range(3):
        with np.load(v2/f'head_10_{fold}.npz') as h:
            bases.append(softmax(((base-h['lo_mean'])/h['lo_sd'])@h['weight'].T+h['bias'],axis=1))
            extras.append(((wide-h['hi_mean'])/h['hi_sd'])@h['coef']+h['intercept'])
    d=summarize(np.mean(bases,axis=0),np.mean(extras,axis=0),y)
    np.savez_compressed(dest,ids=ids,x=d['x'],high=d['high'],candidate=d['c'])
    return d['x'],d['high'],y,d['c'],groups,Gold(ref)


def oi_inputs():
    table=pd.read_csv(BASE/'results/openimages_policy/cohort.csv',dtype={'ImageID':str,'LabelName':str})
    with np.load(BASE/'results/openimages_policy/decisions.npz') as z:
        x,high,lbl=z['base_features'],z['observed_wide_features'],z['labels']
    dest=OUT/'rare_features_openimages.npz'
    if dest.exists():
        with np.load(dest) as z:
            assert np.array_equal(z['ids'],table.ImageID.to_numpy(dtype='U'))
            high=z['high']
    assert (lbl>=0).all()
    return (x,high,np.ones(len(x),int),np.zeros(len(x),int),table.ImageID.to_numpy(dtype='U'),
            Gold(np.column_stack([lbl==0,lbl==1]))),table


def purchase_missing(table, x, high, requested):
    missing=requested[~np.isfinite(high[requested,0])]
    if len(missing):
        import torch
        torch.set_num_threads(1)
        tags=np.zeros((len(x),1000),dtype=bool)
        for i in missing:
            row=table.iloc[i]
            crop=np.load(OI_CACHE/'crops'/(row.ImageID+'.npy'),allow_pickle=False)
            assert hashlib.sha256(crop.tobytes()).hexdigest()==row.crop_sha256
            tags[i,PROTO['mapping'][row.LabelName]['indices']]=True
        mass=evaluate_images(encoder('wide'),missing,table,tags)[:,0]
        high[missing]=np.column_stack([mass,clipped_logit(mass),mass-x[missing,2]])
    np.savez_compressed(OUT/'rare_features_openimages.npz',ids=table.ImageID.to_numpy(dtype='U'),high=high)
    return len(missing)


def weighted_prob(train, prediction, state, weights, multi):
    k=4 if multi else 3
    p=np.zeros((len(prediction),k),dtype=float)
    if len(np.unique(state))==1:
        p[:,state[0]]=1
    else:
        norm=weights/weights.mean()
        scaler=StandardScaler().fit(train,sample_weight=norm)
        model=LogisticRegression(C=1,max_iter=500).fit(scaler.transform(train),state,sample_weight=norm)
        p[:,model.classes_.astype(int)]=model.predict_proba(scaler.transform(prediction))
    return (len(state)*p+.25)/(len(state)+k*.25) if multi else p


def sampling_design(risk, stratified):
    n=len(risk)
    audit=round(.005*n)
    ids=np.arange(n)
    if stratified:
        ranking=np.argsort(-risk,kind='stable')
        top=round(.2*n)
        sets=(np.sort(ranking[:top]),np.sort(ranking[top:]))
        samples=(audit//2,audit-audit//2)
    else:
        sets,samples=(ids,),(audit,)
    probability=np.zeros(n)
    for rows,k in zip(sets,samples):
        probability[rows]=k/len(rows)
    assert (probability>0).all()
    return sets,samples,probability


def audit_power(name, label, sets, samples, wrong):
    n=len(wrong); p0=1.; exact_variance=0.
    rng=np.random.default_rng(21919)
    failures=np.zeros(5000,dtype=int); estimate=np.zeros(5000)
    for rows,k in zip(sets,samples):
        pop=len(rows); defects=int(wrong[rows].sum())
        observed=rng.hypergeometric(defects,pop-defects,k,size=len(estimate))
        p0*=hypergeom.pmf(0,pop,defects,k)
        exact_variance+=(pop/n)**2*(1-k/pop)*wrong[rows].var(ddof=1)/k
        failures+=observed
        estimate+=pop/n*observed/k
    return dict(dataset=name,audit_design=label,images=n,initial_errors=int(wrong.sum()),
                audit=sum(samples),stratum_sizes='|'.join(str(len(r)) for r in sets),
                stratum_errors='|'.join(str(int(wrong[r].sum())) for r in sets),
                exact_zero=p0,simulated_zero=(failures==0).mean(),exact_rmse=np.sqrt(exact_variance),
                simulated_rmse=np.sqrt(np.mean((estimate-wrong.mean())**2)),bias=estimate.mean()-wrong.mean())


def create_plan(data, gold, seed, design, multi):
    x,y,c=data['x'],data['y'],data['c']
    sets,samples,probability=design
    rng=np.random.default_rng(seed)
    audit=np.sort(np.concatenate([rng.choice(rows,k,replace=False) for rows,k in zip(sets,samples)]))
    h,m=round(.05*len(y)),round(.1*len(y))
    reference=BudgetedReference(gold,audit,h)
    state=states(reference.packet(audit),y[audit],c[audit])
    weights=1/probability[audit]
    p=weighted_prob(x[audit],x,state,weights,multi)
    _,rank=action_values(p,2.)
    pool=np.setdiff1d(np.arange(len(y)),audit)
    explore=np.random.default_rng(20261120+seed).choice(pool,round(.1*(m-len(audit))),replace=False)
    rest=select(np.setdiff1d(pool,explore),rank,m-len(audit)-len(explore))
    selected=np.r_[audit,explore,rest]
    assert len(np.unique(selected))==m
    return audit,weights,state,p,pool,selected,reference


def decide_rare(data, plan, multi):
    audit,weights,state,base,pool,selected,reference=plan
    x,high,y,c=data['x'],data['high'],data['y'],data['c']
    assert np.isfinite(high[selected]).all()
    p=base.copy()
    p[selected]=weighted_prob(np.c_[x[audit],high[audit]],np.c_[x[selected],high[selected]],state,weights,multi)
    u,r=action_values(p,2.)
    review=select(pool,r,reference.limit-len(audit))
    acted=(u>0).astype(np.int8)
    output=np.where(acted,c,y)
    acted[audit]=2;acted[review]=3
    queried=np.r_[audit,review]
    output[queried]=reference.reply(queried,y)
    used=np.zeros(len(y),bool);used[selected]=True
    return dict(out=output,act=acted,used=used)


def main():
    check_protocol()
    counts, power, contrasts, metadata=[],[],[],{}
    previous=OUT/'rare_execution.json'
    history=json.loads(previous.read_text()) if previous.exists() else {}
    for name in ['cifar10h','openimages']:
        if name=='cifar10h':
            x,high,y,c,groups,gold=cifar_inputs()
            risk=1-x[:,0]
        else:
            pack,table=oi_inputs()
            x,high,y,c,groups,gold=pack
            risk=1-(x[:,0]+x[:,2])/2
        ids=np.arange(len(y));original=gold.at(ids,y);multi=name=='cifar10h'
        data=dict(x=x,y=y,c=c)
        plans={}; records={'original':original,'group':groups}
        for label in ['uniform','stratified']:
            design=sampling_design(risk,label=='stratified')
            power.append(audit_power(name,label,*design[:2],~original))
            records[label+'_inclusion_probability']=design[2]
            for seed in NEW:
                plans[seed,label]=create_plan(data,gold,seed,design,multi)
        union=np.unique(np.concatenate([p[5] for p in plans.values()]))
        forwards=purchase_missing(table,x,high,union) if name=='openimages' else 0
        archived=history.get(name,{})
        first=archived.get('new_wide_forwards_first_run',archived.get('new_wide_forwards_this_run',forwards))
        metadata[name]=dict(requested_union=len(union),new_wide_forwards_this_run=forwards,
                            new_wide_forwards_first_run=first,
                            per_arm_wide=round(.1*len(y)),per_arm_human=round(.05*len(y)))
        completed={}
        for (seed,label),plan in plans.items():
            selected=plan[5]
            masked=np.full_like(high,np.nan);masked[selected]=high[selected]
            result=decide_rare(dict(data,high=masked),plan,multi)
            st=summary(data,gold,result)
            assert st['audit']+st['review']==round(.05*len(y)) and st['extra']==round(.1*len(y))
            value=gold.at(ids,result['out'])
            completed[seed,label]=value.astype(np.int8)
            for key in ('out','act','used'):
                records[f's{seed}_{label}_{key}']=result[key].astype(np.uint8)
            counts.append(dict(dataset=name,seed=seed,audit_design=label,
                               initial_errors_found=int((~original[plan[0]]).sum()),**st))
        deltas=np.stack([completed[s,'stratified']-completed[s,'uniform'] for s in NEW])
        contrasts.append(dict(dataset=name,**paired_interval(deltas,original,groups)))
        np.savez_compressed(OUT/f'rare_decisions_{name}.npz',**records)
        print(name,metadata[name],flush=True)
    write_rows('rare_counts.csv',counts)
    write_rows('rare_power.csv',power)
    write_rows('rare_contrasts.csv',contrasts)
    write_json('rare_execution.json',metadata)


if __name__=='__main__':
    main()
