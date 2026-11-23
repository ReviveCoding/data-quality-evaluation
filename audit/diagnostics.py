"""Three-fold image-disjoint noisy-label diagnostic and in-training AUM."""
import numpy as np
from sklearn.model_selection import GroupKFold
from scipy.special import softmax
from cleanlab.filter import find_label_issues
from images import CACHE, human

VARIANTS={100:['noisy_label'],10:['random_label1','aggre_label','random_label2','random_label3','worse_label']}
def margin(logits,y):
    row=np.arange(len(y))
    orig=logits[row,y].copy()
    logits[row,y]=-np.inf
    return orig-logits.max(1)
def compute(n, variant):
    out=CACHE/f'diag_{n}_{variant}.npz'
    if out.exists():return
    import torch
    torch.set_num_threads(2)
    raw=np.load(CACHE/f'r18_{n}.npy',mmap_mode='r')[:50000]
    y=human(n)[variant].astype('int64')
    groups=np.load(CACHE/f'groups{n}.npy')[:50000]
    probs=np.zeros((len(y),n),np.float32)
    aum=np.zeros(len(y))
    foldid=np.empty(len(y),int)
    for fold,(tr,va) in enumerate(GroupKFold(3,shuffle=True,random_state=310).split(y,y,groups)):
        assert not set(groups[tr])&set(groups[va])
        torch.manual_seed(202+fold)
        m=raw[tr].mean(0)
        s=np.maximum(raw[tr].std(0),.12)
        features=torch.from_numpy((raw-m)/s)
        target=torch.from_numpy(y)
        head=torch.nn.Linear(raw.shape[1],n)
        optim=torch.optim.SGD(head.parameters(),lr=.075,momentum=.8,weight_decay=.002)
        rng=np.random.default_rng(52+fold)
        for epoch in range(10):
            for b in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/256))):
                optim.zero_grad()
                torch.nn.functional.cross_entropy(head(features[b]),target[b]).backward()
                optim.step()
            # AUM tracks the observed-class logit margin on training examples.
            with torch.no_grad():
                for b in np.array_split(tr,16):
                    aum[b]+=margin(head(features[b]).numpy(),y[b])/20
        with torch.no_grad():probs[va]=torch.softmax(head(features[va]),1).numpy()
        foldid[va]=fold
    row=np.arange(len(y));obs=probs[row,y].copy()
    altp=probs.copy();altp[row,y]=-1
    cand=altp.argmax(1);alt=altp[row,cand]
    second=np.partition(altp,-2,axis=1)[:,-2]
    entropy=-(probs*np.log(probs.clip(1e-12))).sum(1)/np.log(n)
    feat=np.stack([obs,alt,alt-obs,alt-second,entropy,np.log((alt+1e-8)/(obs+1e-8))],axis=1)
    mask=find_label_issues(labels=y,pred_probs=probs,filter_by='confident_learning',n_jobs=1)
    # Within each CL tier use normalized margin; ties resolve by row index.
    confidence_rank=mask.astype(float)*3+alt-obs
    np.savez_compressed(out,feat=feat,cand=cand,obs=obs,entropy=entropy,aum=aum,cl=confidence_rank,fold=foldid)
    print('OOF complete',n,variant,flush=True)
if __name__=='__main__':
    for n,variants in VARIANTS.items():
        for v in variants:compute(n,v)
