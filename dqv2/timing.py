"""Five paired online CPU replays. Unpurchased features are NaN and derived head weights are fixed."""
import time,json,platform
import numpy as np,pandas as pd,torch
from scipy.special import softmax
from development import *
from images import encoder,transform
def infer(net,side,images,original,embedding_dim):
    features=np.empty((len(original),embedding_dim),np.float32);prep=forward=0.
    for i in range(0,len(original),128):
        t=time.monotonic();x=transform(torch.from_numpy(images[original[i:i+128]]),side);prep+=time.monotonic()-t
        t=time.monotonic();features[i:i+len(x)]=net(x).numpy();forward+=time.monotonic()-t
    return features,prep,forward
def primary_features(p,y):
    ids=np.arange(len(y));a=p[ids,y].copy();z=p.copy();z[ids,y]=-1
    c=z.argmax(1);alt=z[ids,c].copy();z[ids,c]=-1;sec=z.max(1)
    entropy=-(p*np.log(p.clip(1e-12))).sum(1)/np.log(p.shape[1])
    return np.column_stack((a,alt,alt-a,alt-sec,entropy,np.log((alt+1e-8)/(a+1e-8)))),c
def main():
    torch.set_num_threads(2)
    first=encoder('r18').eval().to(memory_format=torch.channels_last);second=encoder('wide').eval().to(memory_format=torch.channels_last)
    first.fc=torch.nn.Identity();second.fc=torch.nn.Identity()
    path=OUT/'measured_timing.csv';results=pd.read_csv(path).to_dict('records') if path.exists() else []
    for n in (10,100):
        d0,g=load_cifar(n);nrows=len(d0['y']);seed=17
        layers=[dict(np.load(CACHE/f'head_{n}_{k}.npz')) for k in range(3)]
        proj=np.random.default_rng(71).normal(0,1/np.sqrt(512),(2048,512)).astype('float32')
        alpha=json.loads((OUT/'selected_alpha.json').read_text())['alpha']
        images=np.load(V1/f'images{n}.npy',mmap_mode='c');audit=np.sort(np.random.default_rng(seed).choice(nrows,250,replace=False))
        with torch.inference_mode():
            for net,side in [(first,64),(second,32)]:net(transform(torch.from_numpy(images[:128]),side))
            for rep in range(5):
                for route in (('gain','uncertain') if rep%2==0 else ('uncertain','gain')):
                    if any(z['classes']==n and z['rep']==rep and z['route']==route for z in results):continue
                    start=time.monotonic();rows=d0['ids'];d=dict(d0)
                    feat,bp,bf=infer(first,64,images,rows,512);p=np.empty((nrows,n),np.float32)
                    for f,head in enumerate(layers):
                        ii=np.flatnonzero(d['fold']==f)
                        p[ii]=softmax(((feat[ii]-head['lo_mean'])/head['lo_sd'])@head['weight'].T+head['bias'],axis=1)
                    d['x'],d['c']=primary_features(p,d['y']);d['high']=np.full((nrows,3),np.nan,np.float32)
                    hprep=hforward=0.
                    def get_extra(ii):
                        nonlocal hprep,hforward
                        h,t1,t2=infer(second,32,images,rows[ii],2048);h=h@proj;hprep+=t1;hforward+=t2
                        for f,head in enumerate(layers):
                            loc=np.flatnonzero(d['fold'][ii]==f);idx=ii[loc]
                            if not len(idx):continue
                            hi=((h[loc]-head['hi_mean'])/head['hi_sd'])@head['coef']+head['intercept'];i=np.arange(len(idx))
                            ov=hi[i,d['y'][idx]].copy();alt=hi[i,d['c'][idx]].copy()
                            hi[i,d['y'][idx]]=-np.inf;hi[i,d['c'][idx]]=-np.inf;d['high'][idx]=np.column_stack([ov,alt,hi.max(1)])
                    get_extra(audit);t0=time.monotonic();w=prepare(d,g,seed,compute_gain=route=='gain');sel,_=acquire(d,w,route,alpha);plan=time.monotonic()-t0
                    get_extra(np.setdiff1d(sel,audit));assert np.sum(np.isfinite(d['high'][:,0]))==len(sel)
                    t0=time.monotonic();rr=decide(d,g,w,sel);dec=time.monotonic()-t0;elapsed=time.monotonic()-start
                    st=summary(d,g,rr)
                    refsel=np.load(CACHE/f'trainlabels_{n}_{route}_17.npy')
                    results.append(dict(classes=n,rep=rep,route=route,N=nrows,extra=len(sel),review_plus_audit=w['H'],cpu_threads=2,batch=128,precision='FP32',device=platform.machine(),plan_s=plan,base_prep_s=bp,base_forward_s=bf,extra_prep_s=hprep,extra_forward_s=hforward,decision_s=dec,total_s=elapsed,net=st['net'],original_candidate_agreement=np.mean(d0['c']==d['c']),cached_label_agreement=np.mean(rr['out']==refsel)))
                    tmp=path.with_suffix('.pending');pd.DataFrame(results).to_csv(tmp,index=False);tmp.replace(path)
                    print(n,rep,route,round(elapsed,2),st['net'],flush=True)
if __name__=='__main__':main()
