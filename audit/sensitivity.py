"""Additional, separately identified operating-point and transfer checks."""
import numpy as np
import pandas as pd
from policy import SEEDS,BUDGETS,learn,predictions,resolve,score
from images import CACHE,OUT,human
from experiments import ids
from diagnostics import VARIANTS
def inputs(n,v):
    ix,_=ids(n);raw=human(n);data=np.load(CACHE/f'diag_{n}_{v}.npz')
    return raw[v][ix],raw['clean_label'][ix],data['cand'][ix],data['feat'][ix]
def sensitivity():
    rows=[];src_y,src_ref,src_c,src_x=inputs(100,'noisy_label')
    for n,vs in VARIANTS.items():
        for v in vs:
            y,ref,c,x=inputs(n,v);hard=x[:,0]<=np.quantile(x[:,0],.2)
            for seed in SEEDS:
                audit=np.sort(np.random.default_rng(seed).choice(len(y),250,replace=False))
                joint=predictions(learn(x,y,c,audit,ref[audit]),x)[0]
                sa=np.sort(np.random.default_rng(seed).choice(len(src_y),250,replace=False))
                transferred=predictions(learn(src_x,src_y,src_c,sa,src_ref[sa]),x)[0] if n==10 else None
                for budget in BUDGETS:
                    total=round(budget*len(y))
                    def add(name,p0,p1,risk,a,spend,overhead=0):
                        # Loss 1 for leaving a wrong label, penalty risk for injecting a new error.
                        ua=p1-risk*p0
                        # Review competes with the best zero-query action.
                        gain=1-p0-np.maximum(ua,0)
                        o,act=resolve(y,c,a,True,ua>0,gain,spend,ref)
                        rows.append(dict(n=n,variant=v,seed=seed,budget=budget,method=name,external_audit_cost=overhead,**score(y,o,ref,act,hard)))
                    add('untrained_posterior',x[:,0],x[:,1],1,np.array([],int),total)
                    for risk in (1.,2.,4.):add('joint_penalty_'+str(int(risk)),joint[:,0],joint[:,1],risk,audit,total)
                    if transferred is not None:
                        add('frozen_cifar100_policy',transferred[:,0],transferred[:,1],1,np.array([],int),total-250,250)
    pd.DataFrame(rows).to_csv(OUT/'sensitivity.csv',index=False)
    size_rows=[]
    for n,v in ((100,'noisy_label'),(10,'random_label1')):
        y,ref,c,x=inputs(n,v)
        hard=x[:,0]<=np.quantile(x[:,0],.2)
        for seed in SEEDS:
            order=np.random.default_rng(seed).permutation(len(y))
            for count in (50,100,250,500,1000):
                a=np.sort(order[:count])
                j=predictions(learn(x,y,c,a,ref[a]),x)[0]
                o,act=resolve(y,c,a,True,j[:,1]>j[:,0],1-j[:,:2].max(1),round(.05*len(y)),ref)
                size_rows.append(dict(n=n,variant=v,seed=seed,fit_audits=count,**score(y,o,ref,act,hard)))
    pd.DataFrame(size_rows).to_csv(OUT/'audit_allocation.csv',index=False)
if __name__=='__main__':sensitivity()
