"""Budgeted acquisition. Policy can request references only through the query interface."""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
BASE=Path(__file__).resolve().parent;ROOT=BASE.parent
sys.path.insert(0,str(ROOT/'audit'))
from policy import fit,proba
SEEDS=(17,29,43)
class Gold:
    def __init__(self,members):
        self.members=members
        self.valid=members.any(axis=1)
    @classmethod
    def single(cls,labels,k):
        return cls(np.eye(k,dtype=bool)[labels])
    def at(self,rows,labels):
        return self.members[rows,labels]
    def packet(self,rows):
        return self.members[rows].copy()
    def reply(self,rows,y):
        m=self.members[rows]
        return np.where(m[np.arange(len(rows)),y[rows]]|~m.any(1),y[rows],m.argmax(1))
    def subset(self,rows):return Gold(self.members[rows])
def take_data(d,idx):return {k:a[idx] for k,a in d.items()}
def posterior(z,F,state,multi,method):
    # 0 observed only, 1 candidate only, 2 neither, 3 both acceptable.
    k=4 if multi else 3
    if not len(state):return np.full((len(F),k),1/k)
    if method=='joint':
        p=proba(fit(z,state),F,k)
    else:
        good=(state==0)|(state==3); can=(state==1)|(state==3)
        po=proba(fit(z,good.astype(int)),F,2)[:,1]
        def cond(mask):
            if not mask.any():return np.full(len(F),.5)
            return proba(fit(z[mask],can[mask].astype(int)),F,2)[:,1]
        bad=cond(~good);yes=cond(good) if multi else np.zeros(len(F))
        p=np.column_stack((po*(1-yes),(1-po)*bad,(1-po)*(1-bad),po*yes))[:,:k]
    if multi:p=(len(state)*p+.25)/(len(state)+k*.25)
    return p
def action_values(p,damage):
    u=p[:,1]-damage*p[:,0]
    benefit=p[:,1]+p[:,2]-np.maximum(u,0.)
    return u,benefit
def states(pack,y,c):
    ids=np.arange(len(y));o=pack[ids,y];v=pack[ids,c]
    return np.where(o,np.where(v,3,0),np.where(v,1,2))
def select(pool, score, k):
    if k == 0:
        return pool[:0]
    keys = -score[pool]
    if 0 < k < len(pool) // 2:
        cutoff = np.partition(keys, k - 1)[k - 1]
        if np.isfinite(cutoff):
            # Take boundary ties in original pool order, then rank only the winners.
            better = np.flatnonzero(keys < cutoff)
            ties = np.flatnonzero(keys == cutoff)[:k - len(better)]
            winners = np.concatenate((better, ties))
            return pool[winners[np.argsort(keys[winners], kind="stable")]]
    return pool[np.argsort(keys, kind="stable")[:k]]
def prepare(d,gold,seed,hr=.05,mr=.10,damage=1.,multi=False,head='joint',compute_gain=True):
    n=len(d['y']); allid=np.arange(n);H=round(hr*n);M=round(mr*n)
    A=min(250,round(.005*n),H);A=min(A,M) if M else A
    a=np.sort(np.random.default_rng(seed).choice(n,A,replace=False))
    pool=allid[~np.isin(allid,a)]; pack=gold.packet(a);valid=pack.any(1);a_fit=a[valid];pack=pack[valid]
    st=states(pack,d['y'][a_fit],d['c'][a_fit]);x=d['x']
    pre=posterior(x[a_fit],x,st,multi,head)
    u0,r0=action_values(pre,damage)
    cutoff=np.partition(r0[pool], -(H-len(a)))[-(H-len(a))] if H>len(a) else float('inf')
    remaining=max(0,M-len(a));nexplore=round(.10*remaining)
    exploration=np.random.default_rng(20261120+seed).choice(pool,nexplore,replace=False) if nexplore else np.array([],int)
    ret=dict(a=a,af=a_fit,st=st,pool=pool,explore=exploration,H=H,M=M,u=u0,r=r0,p=pre,multi=multi,head=head,damage=damage,seed=seed,cutoff=cutoff)
    if not M or not compute_gain:return ret
    paired_x=np.column_stack([x[a_fit],d['high'][a_fit]])
    target=np.zeros(len(a_fit));oof=np.zeros((len(a_fit),2))
    gkf=GroupKFold(n_splits=min(5,len(np.unique(d['groups'][a_fit]))),shuffle=True,random_state=202+seed)
    def realized(u,r,t,boundary):
        use=u>0
        utility=np.where(use,np.where(t==1,1.,np.where(t==0,-damage,0.)),0.)
        review=r>boundary
        if np.isfinite(boundary):utility[review]=np.isin(t[review],[1,2]).astype(float)-boundary
        return utility
    for train,test in gkf.split(a_fit,groups=d['groups'][a_fit]):
        p_all=posterior(x[a_fit[train]],x,st[train],multi,head)
        p0=p_all[a_fit[test]]
        _,rank_train=action_values(p_all,damage)
        boundary=np.partition(rank_train[pool],-(H-len(a)))[-(H-len(a))] if H>len(a) else float('inf')
        p1=posterior(paired_x[train],paired_x[test],st[train],multi,head)
        u,r=action_values(p0,damage);v,s=action_values(p1,damage)
        target[test]=realized(v,s,st[test],boundary)-realized(u,r,st[test],boundary)
        oof[test]=np.column_stack([(p0**2).sum(1)-2*p0[np.arange(len(test)),st[test]]+1,(p1**2).sum(1)-2*p1[np.arange(len(test)),st[test]]+1])
    ret.update(target=target,brier=oof.mean(0));return ret
def acquire(d,w,method,alpha,*,legacy=False):
    a,pool,H,M=w['a'],w['pool'],w['H'],w['M']
    if M==0:return np.array([],int),None
    if method=='all' or M==len(d['y']):return np.arange(len(d['y'])),None
    e=np.array([],int) if legacy else w['explore'];available=pool[~np.isin(pool,e)]
    if method=='random':
        rng=np.random.default_rng(20261120+w['seed'] if legacy else 14011+w['seed'])
        chosen=rng.choice(available,M-len(a)-len(e),replace=False);pred=None
    else:
        if method=='gain':
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(d['x'][w['af']],w['target'])
            pred=model.predict(d['x'])
        elif method=='uncertain':pred=w['r']
        else:raise KeyError(method)
        chosen=select(available,pred,M-len(a)-len(e))
    idx=np.r_[a,e,chosen];assert len(np.unique(idx))==M;return idx,pred
def decide(d,gold,w,selected,*,head=None):
    h=head or w['head'];a=w['a'];af=w['af'];st=w['st'];x=d['x']
    pre=w['p'] if h==w['head'] else posterior(x[af],x,st,w['multi'],h)
    post=pre.copy()
    if len(selected):
        high_train=np.column_stack([x[af],d['high'][af]])
        high_selected=np.column_stack([x[selected],d['high'][selected]])
        post[selected]=posterior(high_train,high_selected,st,w['multi'],h)
    u,r=action_values(post,w['damage'])
    reviews=select(w['pool'],r,w['H']-len(a))
    out=np.where(u>0,d['c'],d['y']);act=(u>0).astype(np.int8);act[a]=2;act[reviews]=3
    acquired=np.r_[a,reviews];out[acquired]=gold.reply(acquired,d['y'])
    assert len(acquired)==w['H']
    used=np.zeros(len(x),bool);used[selected]=True
    return dict(out=out,act=act,used=used,u=u,r=r)
def summary(d,gold,run):
    y=d['y'];idx=np.arange(len(y));orig=gold.at(idx,y);cur=gold.at(idx,run['out']);v=gold.valid
    fixed=v&~orig&cur;harm=v&orig&~cur;actions=run['act'];auto=actions==1;rev=actions==3
    assert int(fixed.sum()-harm.sum())==int((v&~orig).sum()-(v&~cur).sum())
    return dict(N=len(y),eligible=int(v.sum()),initial_correct=int(orig.sum()),fixed=int(fixed.sum()),harmed=int(harm.sum()),residual=int((v&~cur).sum()),net=1000*(fixed.sum()-harm.sum())/v.sum(),damage=1000*harm.sum()/max(1,orig.sum()),audit=int((actions==2).sum()),review=int(rev.sum()),extra=int(run['used'].sum()),auto=int(auto.sum()),auto_precision=(fixed&auto).sum()/max(1,auto.sum()),review_yield=(v&~orig&rev).sum()/max(1,(v&rev).sum()),unreviewed_fixed=int((fixed&(actions<2)).sum()),unreviewed_harm=int((harm&(actions<2)).sum()))
