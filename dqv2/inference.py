"""Paired group inference on locked route decisions, refitting requested for the external cohort."""
import numpy as np,pandas as pd,json
from scipy.stats import norm,t
from development import *
def cluster_interval(numerator,denominator,groups,B=10000,seed=5617):
    _,inv=np.unique(groups,return_inverse=True)
    num=np.bincount(inv,weights=numerator);den=np.bincount(inv,weights=denominator)
    # Collapse equal sufficient-statistic vectors, exactly equivalent to group resampling.
    vals,counts=np.unique(np.round(np.column_stack([num,den]),9),axis=0,return_counts=True)
    rng=np.random.default_rng(seed);samples=[]
    for _ in range(0,B,500):
        b=rng.multinomial(len(num),counts/len(num),size=min(500,B-_))@vals
        samples.extend(1000*b[:,0]/np.maximum(1.,b[:,1]))
    return np.array([1000*np.sum(num)/np.sum(den),*np.quantile(samples,[.025,.975])])
def paired_predictions(d,g,a,b):
    y=d['y'];idx=np.arange(len(y));before=g.at(idx,y)
    okA=np.asarray([g.at(idx,v['out']) for v in a]);okB=np.asarray([g.at(idx,v['out']) for v in b])
    delta=(okA.astype(int)-okB).mean(0)
    return dict(net=cluster_interval(delta*g.valid,g.valid,d['groups']),harm=cluster_interval(-delta*before,before,d['groups']))
def inference():
    paired=[];slices=[];fstats=[];gstats=[]
    for n in (10,100):
        d,g=load_cifar(n);z=pd.read_parquet(OUT/f'ledger_{n}.parquet')
        before=g.at(np.arange(len(d['y'])),d['y'])
        for cmp in ('uncertain_joint','random_joint','gain_two_stage','uncertain_two_stage'):
            methods=[z[z.method==m].sort_values(['seed','id']).final_correct.to_numpy().reshape(3,-1).astype(int) for m in ('gain_joint',cmp)]
            delta=(methods[0]-methods[1]).mean(0)
            for measure,num,den in [('net',delta,np.ones(len(delta))),('harm',-before.astype(int)*delta,before)]:
                pt,lo,hi=cluster_interval(num,den,d['groups']);paired.append(dict(classes=n,comparison='gain_joint vs '+cmp,measure=measure,delta=pt,lo=lo,hi=hi))
            if cmp=='uncertain_joint':
                for name,values in [('original_correct',before.astype(int)),('margin_quintile',pd.qcut(d['x'][:,2],5,labels=False,duplicates='drop')),('top_class_frequency',pd.qcut(pd.Series(d['y']).map(pd.Series(d['y']).value_counts()),4,labels=False,duplicates='drop')),('low_observed_confidence',d['x'][:,0]<=np.quantile(d['x'][:,0],.2))]:
                    for level in np.unique(values):
                        mask=np.array(values==level)
                        if np.sum(mask):slices.append(dict(classes=n,slice=name,level=str(level),rows=int(mask.sum()),delta_net=1000*delta[mask].mean(),delta_harm_per1000_initial=-1000*(before[mask]*delta[mask]).sum()/max(1,before[mask].sum())))
        f=pd.read_parquet(OUT/f'factorial_rows_{n}.parquet')
        for mode,tbl in f.groupby('review_mode'):
            mat={}
            for (o,s),a in tbl.groupby(['offer','signal']):
                mat[o,s]=a.sort_values(['seed','id']).ok.to_numpy().reshape(3,-1).mean(0)
            diff={'proposal':.5*(mat[1,0]+mat[1,1]-mat[0,0]-mat[0,1]),'score':.5*(mat[0,1]+mat[1,1]-mat[0,0]-mat[1,0]),'interaction':mat[1,1]-mat[1,0]-mat[0,1]+mat[0,0]}
            entries=[]
            for name,vec in diff.items():
                pt,lo,hi=cluster_interval(vec,np.ones(len(vec)),d['groups'])
                _,inv=np.unique(d['groups'],return_inverse=True);sums=np.bincount(inv,weights=vec-vec.mean())
                se=sums.std(ddof=1)*len(sums)**.5/len(vec)*1000
                p=float(2*norm.sf(abs(pt)/se)) if se else float(pt==0)
                entries.append(dict(classes=n,review_mode=mode,effect=name,delta=pt,lo=lo,hi=hi,p=p))
            a=sorted(entries,key=lambda r:r['p']);prev=0.
            for j,r in enumerate(a):prev=max(prev,min(1.,r['p']*(3-j)));r['p_holm']=prev
            fstats+=entries
        gf=pd.read_csv(OUT/f'group_effects_{n}.csv'); rng=np.random.default_rng(1359)
        for seed,gf1 in gf.groupby('seed'):
            for arm in (1,2):
                t1=gf1[gf1.arm.isin([0,arm])];treated=t1.arm.to_numpy()==arm
                den=t1.nonqueried.to_numpy();num=t1.delta.to_numpy();hnum=t1.delta_harm.to_numpy();strat=t1.stratum.to_numpy()
                def effect(trg,x):return 1000*((x[trg].sum()/max(1,den[trg].sum()))-(x[~trg].sum()/max(1,den[~trg].sum())))
                point=effect(treated,num); null=[]
                strata_indices = [np.flatnonzero(strat == level) for level in np.unique(strat)]
                for b in range(1000):
                    perm=treated.copy()
                    for ix in strata_indices:
                        perm[ix] = rng.permutation(perm[ix])
                    null.append(effect(perm,num))
                gstats.append(dict(classes=n,seed=seed,arm=arm,delta_net=point,delta_harm=effect(treated,hnum),groups=len(t1),p_randomization=(1+np.sum(np.abs(null)>=abs(point)))/(len(null)+1)))
    for name,rows in [('paired_cifar',paired),('paired_slices',slices),('factorial_effects',fstats),('group_randomization',gstats)]:pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
if __name__=='__main__':inference()
