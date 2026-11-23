"""Primary-budget label-quality controls across the five human annotation variants."""
import numpy as np,pandas as pd,json
from development import *
from features import fold_scores,summarize
def main():
    alpha=json.loads((OUT/'selected_alpha.json').read_text())['alpha'];rows=[]
    for n in (10,100):
        base,_=load_cifar(n);vlist=['random_label1','aggre_label','random_label2','random_label3','worse_label'] if n==10 else ['noisy_label'];take=base['ids'];raw=np.load(V1/f'r18_{n}.npy',mmap_mode='r')[:50000]
        h=human(n);wide=np.load(V1/f'wide_{n}.npy',mmap_mode='r')[:50000];wide=wide@np.random.default_rng(71).normal(0,1/np.sqrt(512),(wide.shape[1],512)).astype('float32')
        for j,v in enumerate(vlist):
            ds=np.load(V1/f'diag_{n}_{v}.npz');y=h[v].astype('int64');g=Gold.single(h['clean_label'][take],n)
            if not j:d=base
            else:
                s,b=fold_scores(raw,wide,y,ds['fold'],n);out=summarize(s,b,y);assert np.array_equal(out['c'],ds['cand'])
                d=dict(base);d.update({k:a[take] for k,a in out.items()});d['y']=y[take]
            for seed in SEEDS:
                w=prepare(d,g,seed)
                for route in ('gain','uncertain','random'):
                    idx,_=acquire(d,w,route,alpha);z=decide(d,g,w,idx)
                    rows.append(dict(classes=n,variant=v,seed=seed,method=route,**summary(d,g,z)))
                # Archived CIFAR-100 AUM/CL diagnostics are reported as v1 controls if three near-duplicate rows were reassigned.
                pos=np.arange(len(take))
                for name,rank in [('AUM_v1',-ds['aum'][take]),('CL_v1',ds['cl'][take]),('high_loss_v1',-ds['obs'][take]),('keep',np.zeros(len(take)))]:
                    rev=select(pos,rank,0 if name=='keep' else w['H']);out=d['y'].copy();out[rev]=g.reply(rev,d['y']);act=np.zeros(len(take),np.int8);act[rev]=3
                    rows.append(dict(classes=n,variant=v,seed=seed,method=name,**summary(d,g,dict(out=out,act=act,used=np.zeros(len(take),bool)))))
            print(n,v,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'annotation_quality.csv',index=False)
if __name__=='__main__':main()
