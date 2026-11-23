"""Prepare out-of-fold source scores and label-blind duplicate groups."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
from scipy.fft import dctn
from scipy.linalg import solve
import torch
BASE=Path(__file__).resolve().parent; ROOT=BASE.parent; CACHE=BASE/'cache'; OUT=BASE/'results'
V1=ROOT/'audit'/'cache'
sys.path.insert(0,str(ROOT/'audit'))
from images import human
from policy import learn,predictions,resolve

def near_groups(images,features,exact):
    n=len(images);parent=np.arange(n)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=root(i),root(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    hashes=[]; scale=np.linalg.norm(features,axis=1).clip(1e-7)
    for i in range(0,n,512):
        rgb=images[i:i+512];gray=.299*rgb[:,0]+.587*rgb[:,1]+.114*rgb[:,2]
        d=dctn(gray,axes=(1,2),norm='ortho')[:,:8,:8].reshape(-1,64)
        bits=np.packbits(d>np.median(d[:,1:],axis=1)[:,None],axis=1)
        hashes.extend(int.from_bytes(bytes(x),'little') for x in bits)
    seen={}; buckets=[{} for _ in range(3)];merged=0
    for i,h in enumerate(hashes):
        k=exact[i]
        if k in seen:union(i,seen[k])
        else:seen[k]=i
        candidates=set()
        for part,(offset,mask) in enumerate(((0,(1<<22)-1),(22,(1<<21)-1),(43,(1<<21)-1))):
            group=buckets[part].setdefault((h>>offset)&mask,[])
            candidates.update(group);group.append(i)
        for j in candidates:
            if exact[i]==exact[j] or (h^hashes[j]).bit_count()>2:continue
            if np.dot(features[i],features[j])>=.995*scale[i]*scale[j]:
                if root(i)!=root(j):merged+=1
                union(i,j)
    return np.array([root(i) for i in range(n)]),merged,np.asarray(hashes,dtype=np.uint64)

def fold_scores(raw,wide,y,folds,n,export=None):
    torch.set_num_threads(2)
    idx=np.arange(len(y));target=torch.from_numpy(y.astype('int64'))
    probs=np.zeros((len(y),n),np.float32);high=np.empty_like(probs)
    for fold in range(3):
        tr=idx[folds!=fold];va=idx[folds==fold]
        torch.manual_seed(202+fold)
        lo_mean=raw[tr].mean(0);lo_sd=np.maximum(raw[tr].std(0),.12)
        feat=torch.from_numpy((raw-lo_mean)/lo_sd)
        head=torch.nn.Linear(raw.shape[1],n);opt=torch.optim.SGD(head.parameters(),lr=.075,momentum=.8,weight_decay=.002);rng=np.random.default_rng(52+fold)
        for ep in range(10):
            for b in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/256))):
                opt.zero_grad();torch.nn.functional.cross_entropy(head(feat[b]),target[b]).backward();opt.step()
        with torch.no_grad():probs[va]=torch.softmax(head(feat[va]),1).numpy()
        z=wide[tr];m=z.mean(0);s=np.maximum(z.std(0),.12);z=(z-m)/s
        hot=np.eye(n,dtype=np.float32)[y[tr]];gram=z.T@z;gram.flat[::len(gram)+1]+=.01*len(tr)
        w=solve(gram,z.T@(hot-hot.mean(0)),assume_a='pos')
        high[va]=((wide[va]-m)/s)@w+hot.mean(0)
        if export is not None:
            np.savez_compressed(CACHE/f'head_{export}_{fold}.npz',lo_mean=lo_mean,lo_sd=lo_sd,weight=head.weight.detach().numpy(),bias=head.bias.detach().numpy(),hi_mean=m,hi_sd=s,coef=w,intercept=hot.mean(0))
    return probs,high

def summarize(probs,wide,y):
    pos=np.arange(len(probs));low=probs.copy();obs=low[pos,y].copy();low[pos,y]=-1
    order=[]
    for k in range(3):
        a=low.argmax(1);order.append(a);low[pos,a]=-1
    c=order[0];alt=probs[pos,c];sec=probs[pos,order[1]]
    ent=-(probs*np.log(probs.clip(1e-12))).sum(1)/np.log(probs.shape[1])
    x=np.stack([obs,alt,alt-obs,alt-sec,ent,np.log((alt+1e-8)/(obs+1e-8))],axis=1)
    we=wide.copy();wm=we.argmax(1);a=we[pos,y].copy();b=we[pos,c].copy();we[pos,y]=-np.inf;we[pos,c]=-np.inf
    hi=np.column_stack([a,b,we.max(1)])
    return dict(x=x,high=hi,c=c,extra=wm,next1=order[1],next2=order[2])

def main(n):
    v='random_label1' if n==10 else 'noisy_label'; h=human(n);y=h[v].astype(int)
    orig=np.load(V1/f'diag_{n}_{v}.npz');exact=np.load(V1/f'groups{n}.npy')
    raw=np.load(V1/f'r18_{n}.npy',mmap_mode='r');wm=np.load(V1/f'wide_{n}.npy',mmap_mode='r')[:len(y)]
    wx=wm@np.random.default_rng(71).normal(0,1/np.sqrt(512),(wm.shape[1],512)).astype('float32')
    images=np.load(V1/f'images{n}.npy',mmap_mode='r')
    near,merged,phash=near_groups(images,raw,exact)
    take=np.sort(np.unique(exact[:50000],return_index=True)[1]);te=np.sort(np.unique(exact[50000:],return_index=True)[1]);te=te[~np.isin(near[50000:][te],near[:50000])]
    np.save(CACHE/f'eligible_test_{n}.npy',te)
    fold=orig['fold'].copy();updated=fold[near[:50000]]
    print('group scan',n,merged,'fold changes',int((updated!=fold).sum()),'test',len(te),flush=True)
    base_scores=None
    for stage,ids in [('replica',fold),('v2',updated)]:
        if stage=='replica' or not np.array_equal(fold,updated):
            s,higher=fold_scores(raw[:50000],wx,y,ids,n);br=summarize(s,higher,y)
        else:br=base_scores
        if stage=='replica':
            assert np.array_equal(br['c'],orig['cand']);assert np.allclose(br['x'],orig['feat'],atol=2e-6)
            br['x']=orig['feat'];base_scores=br
        out={k:v[take] for k,v in br.items()}
        out.update(y=y[take],ids=take,groups=near[take],fold=ids[take],phash=phash[take])
        np.savez_compressed(CACHE/f'{stage}_{n}.npz',**out)
    (OUT/f'groups_{n}.json').write_text(json.dumps(dict(unique_train=len(take),near_merges=merged,fold_reassigned=int((updated!=fold).sum()),eligible_test=len(te),phash_distance=2,cosine=.995)))
if __name__=='__main__':
    for n in (10,100):main(n)
