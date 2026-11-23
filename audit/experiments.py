"""Label experiments and paired downstream ridge-head retraining on fixed embeddings."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from images import CACHE,OUT,human
from diagnostics import VARIANTS,compute
from policy import SEEDS,BUDGETS,arms,learn,predictions,resolve,score

def ids(n):
    dig=np.load(CACHE/f'groups{n}.npy')
    tr=np.sort(np.unique(dig[:50000],return_index=True)[1])
    te=np.sort(np.unique(dig[50000:],return_index=True)[1])
    te=te[~np.isin(dig[50000:][te],dig[:50000])]
    return tr,te
def replay(n,v):
    compute(n,v)
    take,te=ids(n)
    raw=human(n)
    y=raw[v][take].astype(int); ref=raw['clean_label'][take].astype(int)
    data=np.load(CACHE/f'diag_{n}_{v}.npz');f=data['feat'][take];cand=data['cand'][take]
    primary=(n==100 or v=='random_label1')
    rows=[];labels={}; pairs=[];deltas=[];calrows=[]
    index=np.arange(len(y));hard=f[:,0]<=np.quantile(f[:,0],.20)
    zero=np.zeros(len(y),np.int8)
    rawrow=score(y,y,ref,zero,hard)
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        audit=np.sort(rng.choice(len(y),250,replace=False))
        rank=dict(random=rng.random(len(y)),uncertainty=data['entropy'][take],high_loss=-data['obs'][take],cl=data['cl'][take],aum=-data['aum'][take])
        j,s=predictions(learn(f,y,cand,audit,ref[audit]),f)
        # Audit targets are the only references provided to the policy.
        states=np.where(y==ref,0,np.where(cand==ref,1,2))
        held=np.ones(len(y),bool);held[audit]=False
        for name,p in [('joint',j),('two_stage',s)]:
            q=p[held];t=states[held]
            flags=q.argmax(1)==t;confidence=q.max(1)
            ece=sum(np.abs(np.mean((flags-confidence)*((confidence>=i/10)&(confidence<(i+1)/10 if i<9 else confidence<=1)))) for i in range(10))
            calrows.append(dict(n=n,variant=v,seed=seed,method=name,brier=np.mean((q*q).sum(1)-2*q[np.arange(len(t)),t]+1),logloss=-np.log(q[np.arange(len(t)),t].clip(1e-12)).mean(),ece=ece))
        for budget in BUDGETS:
            total=round(budget*len(y));suffix=f'{seed}_{round(budget*100)}'
            def record(method,out,actions):
                rows.append(dict(n=n,variant=v,seed=seed,budget=budget,method=method,**score(y,out,ref,actions,hard)))
                if method in ['joint','two_stage','cl_review','aum_review','high_loss_review','uncertainty_review','random_review','joint_review_only','joint_auto_only','keep_after_audit','cl_full_budget','high_loss_full_budget','aum_full_budget','random_full_budget','uncertainty_full_budget','untrained_posterior']:
                    labels[method+'__'+suffix]=out.astype(np.uint8)
                return (out==ref).astype(np.int8)
            outcomes={}
            rows.append(dict(n=n,variant=v,seed=seed,budget=budget,method='raw',**rawrow))
            for name,priority,auto,review in arms(j,s,rank,primary):
                corrected,action=resolve(y,cand,audit,review,auto,priority,total,ref)
                outcomes[name]=record(name,corrected,action)
            for name,r in rank.items():
                corrected,act=resolve(y,cand,np.array([],int),True,zero.astype(bool),r,total,ref)
                outcomes[name+'_full_budget']=record(name+'_full_budget',corrected,act)
            direct,act=resolve(y,cand,np.array([],int),True,f[:,1]>f[:,0],1-f[:,:2].max(1),total,ref)
            outcomes['untrained_posterior']=record('untrained_posterior',direct,act)
            for comp in ['untrained_posterior','two_stage','cl_full_budget','aum_full_budget','high_loss_full_budget','joint_review_only']:
                diff=outcomes['joint']-outcomes[comp]
                pairs.append(dict(n=n,variant=v,seed=seed,budget=budget,comparator=comp,delta_per_1000=diff.mean()*1000,joint_wins=(diff>0).sum(),comparator_wins=(diff<0).sum(),rows=len(diff)))
                if budget==.05: deltas.append((seed,comp,diff))
    labels['raw']=y.astype(np.uint8)
    label_file=CACHE/f'labels_{n}_{v}.npz'
    temporary=label_file.with_suffix('.pending.npz')
    np.savez_compressed(temporary,**labels)
    temporary.replace(label_file)
    for prefix,data in [('policy',rows),('paired',pairs),('calibration',calrows)]:
        pd.DataFrame(data).to_csv(OUT/f'{prefix}_{n}_{v}.csv',index=False)
    # Across-seed average effect with one paired resample unit per unique image.
    ci=[]
    for comp in sorted({x[1] for x in deltas}):
        dif=np.stack([x[2] for x in deltas if x[1]==comp]).mean(0)
        val,count=np.unique(dif,return_counts=True)
        boots=np.random.default_rng(20261120).multinomial(len(dif),count/len(dif),size=4000)@val/len(dif)*1000
        ci.append(dict(n=n,variant=v,budget=.05,comparator=comp,delta_per_1000=dif.mean()*1000,lo=np.quantile(boots,.025),hi=np.quantile(boots,.975)))
    pd.DataFrame(ci).to_csv(OUT/f'ci_{n}_{v}.csv',index=False)
    print('policy completed',n,v,len(rows),flush=True)
def downstream(n,kind):
    tr,te=ids(n)
    raw=np.load(CACHE/f'{kind}_{n}.npy',mmap_mode='r')
    x=raw[tr];test=raw[50000+te]
    if kind=='wide':
        # Fixed random projection keeps the ridge solve small for the wider backbone.
        p=np.random.default_rng(71).normal(0,1/np.sqrt(512),(x.shape[1],512)).astype('float32')
        x=x@p;test=test@p
    mean=x.mean(0);std=np.maximum(x.std(0),.12)
    x=(x-mean)/std;test=(test-mean)/std
    x=np.column_stack((x,np.ones(len(x),np.float32)))
    test=np.column_stack((test,np.ones(len(test),np.float32)))
    gt=np.load(CACHE/f'test{n}.npy')[te]
    gram=x.T@x;gram.flat[::len(gram)+1]+=len(x)*.01
    gram[-1,-1]-=len(x)*.01
    fac=cho_factor(gram,check_finite=False)
    for v in VARIANTS[n]:
        out=OUT/f'downstream_{kind}_{n}_{v}.csv'
        labels=np.load(CACHE/f'labels_{n}_{v}.npz')
        if out.exists() and set(pd.read_csv(out).key)==set(labels.files):continue
        base=labels['raw'].astype(int);eye=np.eye(n,dtype=np.float32)
        base_rhs=x.T@eye[base]
        rows=[];preds={}
        for key in labels.files:
            cur=labels[key].astype(int)
            changed=cur!=base
            rhs=base_rhs if not changed.any() else base_rhs+x[changed].T@(eye[cur[changed]]-eye[base[changed]])
            scores=test@cho_solve(fac,rhs,check_finite=False)
            p=scores.argmax(1)
            rows.append(dict(n=n,variant=v,backbone=kind,key=key,correct=int((p==gt).sum()),test_rows=len(gt),accuracy=(p==gt).mean()))
            if key=='raw' or key.endswith('_5'):preds[key]=p.astype(np.uint8)
        pd.DataFrame(rows).to_csv(out,index=False)
        np.savez_compressed(CACHE/f'testpred_{kind}_{n}_{v}.npz',truth=gt.astype(np.uint8),**preds)
        print('heads completed',kind,n,v,len(rows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('n',type=int);args=ap.parse_args()
    if args.mode=='policy':
        for v in VARIANTS[args.n]:replay(args.n,v)
    else:downstream(args.n,args.mode)
