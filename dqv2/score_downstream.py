"""Score each completed frozen model's unmodified outputs. Independent evaluation is never used for selection."""
import json,hashlib,math,sys,os
from pathlib import Path
import numpy as np,pandas as pd,torch
from torchvision.models import resnet18
from features import near_groups
from development import *
from images import encoder,transform
TR=OUT/'training'
def external_ids():
    path=CACHE/'cifar101_eligible.npy'
    if path.exists():return np.load(path)
    im=np.load(CACHE/'cifar10.1_v6_data.npy').transpose(0,3,1,2)
    old=np.load(V1/'images10.npy',mmap_mode='r');f0=np.load(V1/'r18_10.npy',mmap_mode='r')
    net=encoder('r18').eval().to(memory_format=torch.channels_last);net.fc=torch.nn.Identity()
    with torch.inference_mode():features=np.concatenate([net(transform(torch.from_numpy(b),64)).numpy() for b in np.array_split(im,16)])
    full=np.concatenate([old,im]);feat=np.concatenate([f0,features]);hashes=list(np.load(V1/'groups10.npy'))+[hashlib.sha256(x.tobytes()).hexdigest() for x in im]
    g,_,_=near_groups(full,feat,np.array(hashes));ids=np.arange(len(im))
    ids=ids[(g[len(old):]>=len(old))&(g[len(old):]==np.arange(len(old),len(full)))]
    np.save(path,ids);return ids
def metrics(logits,y):
    pos=np.arange(len(y));pred=logits.argmax(1);ok=pred==y
    from scipy.special import logsumexp
    classes = logits.shape[1]
    valid = (y >= 0) & (y < classes)
    counts = np.bincount(y[valid].astype(np.intp, copy=False), minlength=classes)
    hits = np.bincount(y[ok].astype(np.intp, copy=False), minlength=classes)
    recall = [float(hit / count) if count else None for hit, count in zip(hits, counts)]
    return dict(N=len(y),accuracy=ok.mean(),nll=float((logsumexp(logits,axis=1)-logits[pos,y]).mean()),macro_recall=np.mean([v for v in recall if v is not None])),recall
def external_logits(net, images, indices):
    batches = np.array_split(indices, math.ceil(len(indices)/128))
    with torch.inference_mode():
        return np.concatenate([
            net(transform(torch.from_numpy(images[ids]), 32)).numpy()
            for ids in batches
        ])

def all_scores():
    assert (OUT/'external_lock.json').exists(),'Freeze the design and acquisition configuration before independent scoring'
    complete=sorted(TR.glob('*.json'))
    if not complete:return
    torch.set_num_threads(2);rows=[];recs=[];perseed=[]
    for p in complete:
        meta=json.loads(p.read_text());n=meta['classes']
        t=np.load(p.with_suffix('.npz'));y=np.load(V1/f'test{n}.npy')[t['idx']]
        tables=[('CIFAR',t['test'],y)]
        if n==10:
            ext=TR/(p.stem+'.cifar101.npz')
            if not ext.exists():
                ix=external_ids();imgs=np.load(CACHE/'cifar10.1_v6_data.npy',mmap_mode='r').transpose(0,3,1,2)
                net=resnet18(num_classes=10);net.load_state_dict(torch.load(CACHE/'checkpoints'/(p.stem+'.final.pt'),weights_only=True));net.eval().to(memory_format=torch.channels_last)
                logits = external_logits(net, imgs, ix)
                np.savez_compressed(ext,logits=logits,idx=ix)
            z=np.load(ext);tables.append(('CIFAR-10.1',z['logits'],np.load(CACHE/'cifar10.1_v6_labels.npy')[z['idx']]))
        for split,logits,y in tables:
            met,recall=metrics(logits,y);setting=dict(classes=n,arm=meta['policy'],audit=meta['audit'],optimization_seed=meta['optimization_seed'],split=split)
            rows.append(dict(**setting,**met));recs.extend(dict(**setting,label=k,recall=v) for k,v in enumerate(recall))
            if meta['policy'] in ('gain','uncertain'):perseed.append((setting,logits.argmax(1)==y))
    for name,data in [('downstream_metrics',rows),('downstream_class_recalls',recs)]:
        f=OUT/(name+'.csv');tmp=f.with_suffix('.pending');pd.DataFrame(data).to_csv(tmp,index=False);tmp.replace(f)
    intervals=[]
    for split in ('CIFAR','CIFAR-10.1'):
        for n in (10,100):
            a={(s['audit'],s['optimization_seed']):arr for s,arr in perseed if s['classes']==n and s['arm']=='gain' and s['split']==split}
            b={(s['audit'],s['optimization_seed']):arr for s,arr in perseed if s['classes']==n and s['arm']=='uncertain' and s['split']==split}
            keys=sorted(set(a)&set(b))
            if not keys:continue
            delta=np.stack([a[k].astype(np.int8)-b[k] for k in keys]);row=delta.mean(0)
            v,c=np.unique(row,return_counts=True);rng=np.random.default_rng(1317)
            samples=rng.multinomial(len(row),c/len(row),size=10000)@v/len(row)*100
            seedavg=np.array([np.mean([delta[j].mean() for j,k in enumerate(keys) if k[1]==o])*100 for o in sorted({k[1] for k in keys})])
            out=dict(classes=n,split=split,paired_fits=len(keys),opt_seeds=len(seedavg),delta_pp=row.mean()*100,image_low=np.quantile(samples,.025),image_high=np.quantile(samples,.975),seed_min=seedavg.min(),seed_max=seedavg.max())
            if len(keys)==15:
                # Crossed audit, optimizer, and test-image resampling with paired predictions.
                vals=delta.reshape(3,5,-1);boot=[]
                for rep in range(3000):
                    R=rng.integers(3,size=3);S=rng.integers(5,size=5);I=rng.integers(len(row),size=len(row))
                    boot.append(100*vals[R][:,S][:,:,I].mean())
                out.update(crossed_low=np.quantile(boot,.025),crossed_high=np.quantile(boot,.975))
            intervals.append(out)
    if intervals:pd.DataFrame(intervals).to_csv(OUT/'downstream_paired.csv',index=False)
if __name__=='__main__':all_scores()
