"""Reconcile the archived experiment, select ridge strength, generate immutable action ledgers."""
import hashlib,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from routing import *
from images import human
from policy import learn,predictions,resolve
CACHE=BASE/'cache';OUT=BASE/'results';V1=ROOT/'audit'/'cache'
def load_cifar(n,stage='v2'):
    z=np.load(CACHE/f'{stage}_{n}.npz');d={k:z[k] for k in z.files}
    h=human(n);return d,Gold.single(h['clean_label'][d['ids']],n)
def legacy(n):
    d,g=load_cifar(n,'replica');ref=g.members.argmax(1);y=d['y'];c=d['c'];entries=[]
    v='random_label1' if n==10 else 'noisy_label'
    arr=np.load(V1/f'labels_{n}_{v}.npz')
    for seed in SEEDS:
        for m,route in [(0.,'none'),(.10,'random'),(.10,'uncertain'),(1.,'all')]:
            w=prepare(d,g,seed,mr=m,compute_gain=False)
            mask=acquire(d,w,route,1,legacy=True)[0] if m else np.array([],int)
            rr=decide(d,g,w,mask)
            if not m:assert np.array_equal(rr['out'],arr[f'joint__{seed}_5'])
            entries.append(dict(classes=n,seed=seed,method=route,**summary(d,g,rr)))
        # Flat policy for two more candidates, same 6 available features.
        opt=np.column_stack([y,c,d['next1'],d['next2']]);a=w['a'];p=g.packet(a)
        match=opt[a]==ref[a,None];s=np.where(match.any(1),match.argmax(1),4)
        pp=proba(fit(d['x'][a],s),d['x'],5)[:,:4];ch=pp.argmax(1);pos=np.arange(len(y))
        out,act=resolve(y,opt[pos,ch],a,True,ch!=0,1-pp.max(1),round(.05*len(y)),ref)
        entries.append(dict(classes=n,seed=seed,method='expand',**summary(d,g,dict(out=out,act=act,used=np.zeros(len(y),bool)))))
    return entries
def ledger(d,g,run,w,method,seed,n):
    pos=np.arange(len(d['y']));ex=np.isin(pos,w['explore']) if w['M'] else np.zeros(len(pos),bool)
    hcols=dict(classes=n,seed=seed,method=method,id=d['ids'],group=d['groups'],fold=d['fold'],observed=d['y'],candidate=d['c'],final=run['out'],action=run['act'],model_used=run['used'],random_exploration=ex,initial_correct=g.at(pos,d['y']),final_correct=g.at(pos,run['out']),eligible=g.valid,review_score=run['r'].astype('float32'))
    return pd.DataFrame(hcols)
def main():
    previous=[]
    for n in (10,100):previous.extend(legacy(n))
    rep=pd.DataFrame(previous);rep.to_csv(OUT/'v1_replay.csv',index=False)
    tgt={10:[61.69,62.26,66.29,67.71,61.84],100:[66.25,66.54,67.17,67.55,66.12]}
    for n in (10,100):
        row=rep[rep.classes==n].groupby('method').net.mean()[['none','random','uncertain','all','expand']]
        assert np.all(np.abs(row.to_numpy()-tgt[n])<.0051),(n,row)
    tune=[];data={n:load_cifar(n) for n in (10,100)}
    for n,(d,g) in data.items():
        for seed in SEEDS:
            w=prepare(d,g,seed)
            ctrl=summary(d,g,decide(d,g,w,acquire(d,w,'uncertain',1)[0]))['net']
            for alpha in (1,10,100):
                z=summary(d,g,decide(d,g,w,acquire(d,w,'gain',alpha)[0]))
                tune.append(dict(classes=n,seed=seed,alpha=alpha,delta=z['net']-ctrl))
    t=pd.DataFrame(tune);t.to_csv(OUT/'alpha_selection.csv',index=False)
    scores=t.groupby(['alpha','classes']).delta.mean().groupby('alpha').min()
    alpha=int(max(scores.index,key=lambda i:(scores[i],i)))
    (OUT/'selected_alpha.json').write_text(json.dumps(dict(alpha=alpha,min_delta=scores.to_dict())))
    print('locked alpha',alpha,scores.to_dict(),flush=True)
    mainrows=[];grid=[];cal=[]
    for n,(d,g) in data.items():
        led=[]
        for seed in SEEDS:
            for hr,mr in itertools.product((.01,.02,.05,.10),(0.,.05,.10,.25,1.)):
                for harm in ((1.,2.,4.) if (hr,mr)==(.05,.10) else (1.,)):
                    w=prepare(d,g,seed,hr,mr,harm,compute_gain=0 < mr < 1)
                    for how in (('none',) if mr==0 else ('all',) if mr==1 else ('uncertain','random','gain')):
                        sel,pred=acquire(d,w,how,alpha) if mr else (np.array([],int),None)
                        for head in (('joint','two_stage') if (hr,mr,harm)==(.05,.10,1.) else ('joint',)):
                            rr=decide(d,g,w,sel,head=head);s=summary(d,g,rr)
                            row=dict(classes=n,seed=seed,hr=hr,mr=mr,lambda_harm=harm,route=how,head=head,**s);grid.append(row)
                            if (hr,mr,harm)==(.05,.10,1.):
                                mainrows.append(row);name=how+'_'+head
                                led.append(ledger(d,g,rr,w,name,seed,n))
                                if head=='joint' and how in ('uncertain','gain'):np.save(CACHE/f'trainlabels_{n}_{how}_{seed}.npy',rr['out'].astype(np.uint8))
                    if (hr,mr,harm)==(.05,.10,1.):cal.append(dict(classes=n,seed=seed,audit_fitting=len(w['af']),oof_brier_cheap=w['brier'][0],oof_brier_with_extra=w['brier'][1],gain_target_positive=int((w['target']>0).sum()),gain_target_negative=int((w['target']<0).sum())))
            print('grid complete',n,seed,flush=True)
        pd.concat(led,ignore_index=True).to_parquet(OUT/f'ledger_{n}.parquet',compression='zstd',index=False)
    pd.DataFrame(grid).to_csv(OUT/'budget_risk_grid.csv',index=False);pd.DataFrame(mainrows).to_csv(OUT/'routing_primary.csv',index=False);pd.DataFrame(cal).to_csv(OUT/'audit_calibration.csv',index=False)
if __name__=='__main__':main()
