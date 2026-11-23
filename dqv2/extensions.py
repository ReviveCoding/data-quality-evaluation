"""Paired candidate/signal factorial, paid human reannotation, and cluster interventions."""
import json
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from development import *

def factorial(n,d,g,alpha):
    rows=[];led=[]
    for seed in SEEDS:
        w=prepare(d,g,seed);a=w['a'];sel,_=acquire(d,w,'uncertain',alpha);pos=np.arange(len(d['y']))
        simple=decide(d,g,w,np.array([],int));fixed=np.flatnonzero(simple['act']==3)
        for offer,signal in [(0,0),(0,1),(1,0),(1,1),(2,0)]:
            # 2 is the cheap extra-candidate control. All factorial cells charge the shared mask.
            wr=d['extra'] if offer==1 else d['next1'];candidate=d['c'];obs=d['y']
            def view(ids):
                cols=[d['x'][ids]]
                if signal:cols.append(d['high'][ids])
                if offer:
                    opts=wr[ids]
                    cols.extend([(opts==obs[ids])[:,None],(opts==candidate[ids])[:,None]])
                    if offer==1:cols.append(np.eye(n,dtype=np.float32)[opts])
                return np.column_stack(cols)
            menu=np.column_stack([obs,candidate,wr]);atruth=g.packet(a).argmax(1)
            aa=menu[a,:3 if offer else 2]==atruth[:,None]
            state=np.where(aa.any(1),aa.argmax(1),aa.shape[1]);p=proba(fit(view(a),state),view(sel),aa.shape[1]+1)[:,:aa.shape[1]]
            if offer:p[:,2]=np.where((wr[sel]==obs[sel])|(wr[sel]==candidate[sel]),0,p[:,2])
            chosen=p.argmax(1);chosen_label=menu[sel,chosen]
            proposed=np.where(w['u']>0,candidate,obs);proposed[sel]=chosen_label
            r=w['r'].copy();r[sel]=1-p.max(1)
            for allocation,rev in [('fixed',fixed),('reranked',select(w['pool'],r,w['H']-len(a)))]:
                out=proposed.copy();act=(out!=obs).astype(np.int8);act[a]=2;act[rev]=3;paid=np.r_[a,rev];out[paid]=g.reply(paid,obs)
                used=np.isin(pos,sel);new=used&(wr!=obs)&(wr!=candidate);orig=g.at(pos,obs);first=g.at(pos,candidate);right=g.at(pos,wr)
                st=summary(d,g,dict(out=out,act=act,used=used))
                chosen_new=new&(out==wr)&(act==1) if offer else np.zeros(len(out),bool)
                rows.append(dict(classes=n,seed=seed,offer=offer,signal=signal,review_mode=allocation,candidate_discovered=int((new&~orig&~first&right).sum()) if offer else 0,accepted_new_correct=int((chosen_new&~orig&right).sum()),accepted_new_harmed=int((chosen_new&orig&~right).sum()),available_original_pair_final_correct=int(((orig|first)&g.at(pos,out)).sum()),**st))
                led.append(pd.DataFrame(dict(id=d['ids'],group=d['groups'],seed=seed,offer=offer,signal=signal,review_mode=allocation,ok=g.at(pos,out),harm=orig&~g.at(pos,out))))
    pd.DataFrame(rows).to_csv(OUT/f'factorial_{n}.csv',index=False)
    pd.concat(led,ignore_index=True).to_parquet(OUT/f'factorial_rows_{n}.parquet',index=False,compression='zstd')

def worker_experiment(d,g):
    h=human(10);y=d['y'];c=d['c'];N=len(y);idx=np.arange(N)
    ans2=h['random_label2'][d['ids']];ans3=h['random_label3'][d['ids']]
    outrows=[];logs=[]
    for seed in SEEDS:
        w=prepare(d,g,seed,mr=0,compute_gain=False);a=w['a'];pool=w['pool'];ref=g.packet(a).argmax(1)
        options=np.column_stack([y,c,ans2]);newcols=np.column_stack([d['x'],ans2==y,ans2==c])
        mm=options[a]==ref[:,None];st=np.where(mm.any(1),mm.argmax(1),3)
        model=fit(newcols[a],st)
        for route in ['random','uncertain']:
            order=np.random.default_rng(seed+6100).permutation(pool) if route=='random' else select(pool,w['r'],len(pool))
            for rule in ['take_second','learned_second','majority_third']:
                # Same paid trusted and secondary annotations for the calibration rows in every arm.
                left=w['H']-2*len(a);cur=np.where(w['u']>0,c,y);cur[a]=ref
                second=np.zeros(N,bool);second[a]=True;third=np.zeros(N,bool);cur_mode=np.zeros(N,np.int8)
                if rule!='majority_third':
                    pick=order[:left];second[pick]=True;cur_mode[pick]=1
                    if rule=='take_second':cur[pick]=ans2[pick]
                    else:
                        pp=proba(model,newcols[pick],4)[:,:3]
                        pp[:,2]=np.where((ans2[pick]==y[pick])|(ans2[pick]==c[pick]),0,pp[:,2])
                        cur[pick]=options[pick,pp.argmax(1)]
                else:
                    for i in order:
                        if not left:break
                        second[i]=True;cur_mode[i]=1;left-=1;cur[i]=y[i]
                        if ans2[i]!=y[i] and left:
                            third[i]=True;left-=1;cur_mode[i]=2
                            if ans3[i]==ans2[i]:cur[i]=ans2[i]
                assert len(a)+int(second.sum()+third.sum())==w['H']
                ok=g.at(idx,cur);initial=g.at(idx,y);seen=second&~np.isin(idx,a)
                outrows.append(dict(seed=seed,route=route,rule=rule,N=N,trusted=len(a),second=second.sum(),third=third.sum(),net=1000*(ok.sum()-initial.sum())/N,fixed=(ok&~initial).sum(),harmed=(initial&~ok).sum(),disagreements=((y!=ans2)&seen).sum(),queried_row_accuracy=ok[seen].mean()))
                logs.append(pd.DataFrame(dict(id=d['ids'],seed=seed,route=route,rule=rule,queried_second=second,queried_third=third,out=cur,correct=ok)))
    pd.DataFrame(outrows).to_csv(OUT/'human_repeat.csv',index=False)
    pd.concat(logs,ignore_index=True).to_parquet(OUT/'human_rows.parquet',compression='zstd',index=False)

def group_transfer(n,d,g):
    y=d['y'];c=d['c'];ix=np.arange(len(y));N=len(y)
    emb=np.load(V1/f'r18_{n}.npy',mmap_mode='r')[d['ids']]
    # One label-blind visual partition. Exact/near duplicates share a group.
    emb=normalize(emb); km=MiniBatchKMeans(n_clusters=8,batch_size=1024,n_init=3,random_state=316)
    cluster=km.fit_predict(emb);groups=np.unique(np.column_stack([cluster,y,c]),axis=0,return_inverse=True)[1]
    _,first,inv=np.unique(d['groups'],return_index=True,return_inverse=True);groups=groups[first][inv]
    size=np.bincount(groups); nodes=np.flatnonzero(size); quantities=[]; logs=[]; grouped={k:np.flatnonzero(groups==k) for k in nodes}
    for seed in SEEDS:
        rng=np.random.default_rng(seed+900);w=prepare(d,g,seed,mr=0,compute_gain=False);a=w['a']
        # Random representatives, with largest-remainder proportional stratification and seeded tiebreaks.
        pool=w['pool'];count=np.bincount(groups[pool],minlength=len(size));quota=count*(w['H']-len(a))/len(pool);alloc=np.floor(quota).astype(int)
        order=np.lexsort((rng.random(len(size)),-(quota-alloc)));alloc[order[:w['H']-len(a)-alloc.sum()]]+=1
        isa=np.zeros(N,bool);isa[a]=True
        donors={k:rng.choice(grouped[k][~isa[grouped[k]]],alloc[k],replace=False) for k in nodes}
        paid=np.concatenate([a,*donors.values()]);assert len(np.unique(paid))==w['H']
        ispaid=np.isin(ix,paid);strata=np.floor(np.log2(size[nodes])).astype(int)
        assignment={}
        for s in np.unique(strata):
            order=rng.permutation(nodes[strata==s])
            shift=int(rng.integers(3))
            for j,k in enumerate(order):assignment[k]=(j+shift)%3
        base=np.where(w['u']>0,c,y);initial=g.at(ix,y);base_ok=g.at(ix,base)
        # Training on the separate common trusted calibration set is permitted for every arm.
        global_counts=np.bincount(w['st'],minlength=3).astype(float)+.5
        prior=global_counts/global_counts.sum();out=base.copy()
        for k in nodes:
            rec=grouped[k][~ispaid[grouped[k]]];obs=donors[k];arm=assignment[k]
            if not len(rec) or not len(obs) or arm==0:continue
            dst=states(g.packet(obs),y[obs],c[obs])
            if arm==2:
                cnt=np.bincount(dst,minlength=3)+10*prior
                # Use calibrated expected probabilities as item-specific prior means.
                p=(np.bincount(dst,minlength=3)+10*w['p'][rec])/(len(dst)+10)
            else:
                nearest=np.argsort(cdist(emb[rec],emb[obs],metric='cosine'),axis=1,kind='stable')[:,:10]
                counts=np.eye(3)[dst[nearest]].sum(axis=1);p=(counts+1*w['p'][rec])/(nearest.shape[1]+1)
            out[rec]=np.where(p[:,1]>p[:,0],c[rec],y[rec])
        ok=g.at(ix,out)
        for k in nodes:
            rec=grouped[k][~ispaid[grouped[k]]]
            quantities.append(dict(classes=n,seed=seed,group=int(k),size=size[k],stratum=int(np.floor(np.log2(size[k]))),arm=assignment[k],nonqueried=len(rec),donors=len(donors[k]),delta=int(ok[rec].sum())-int(base_ok[rec].sum()),harmed=int((initial[rec]&~ok[rec]).sum()),delta_harm=int((initial[rec]&~ok[rec]).sum())-int((initial[rec]&~base_ok[rec]).sum())))
        logs.append(pd.DataFrame(dict(id=d['ids'],group=groups,seed=seed,arm=np.array([assignment[int(k)] for k in groups]),queried=ispaid,before=base_ok,after=ok)))
    pd.DataFrame(quantities).to_csv(OUT/f'group_effects_{n}.csv',index=False)
    pd.concat(logs,ignore_index=True).to_parquet(OUT/f'group_rows_{n}.parquet',index=False,compression='zstd')
if __name__=='__main__':
    alpha=json.loads((OUT/'selected_alpha.json').read_text())['alpha']
    for n in (10,100):
        d,g=load_cifar(n);factorial(n,d,g,alpha)
        if n==10:worker_experiment(d,g)
        group_transfer(n,d,g);print('secondary experiments complete',n,flush=True)
