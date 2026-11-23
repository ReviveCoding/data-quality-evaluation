"""Matched, end-to-end ResNet-18 fine-tunes at the prespecified 5% operating point."""
import argparse
import json
import time
import numpy as np
import torch
import pandas as pd
from images import CACHE,OUT,encoder,transform
from experiments import ids
def run(n):
    tr,te=ids(n)
    variant='noisy_label' if n==100 else 'random_label1'
    keys=('raw','joint__17_5','two_stage__17_5','cl_full_budget__17_5')
    with np.load(CACHE/f'labels_{n}_{variant}.npz') as data:
        labels={k:data[k].copy() for k in keys}
    images=np.load(CACHE/f'images{n}.npy',mmap_mode='c')
    gt=np.load(CACHE/f'test{n}.npy')[te]
    torch.set_num_threads(4)
    for key in keys:
        path=OUT/f'finetune_{n}_{key}.csv'
        if path.exists():continue
        torch.manual_seed(914)
        rng=np.random.default_rng(914)
        model=encoder('r18')
        model.fc=torch.nn.Linear(model.fc.in_features,n)
        model=model.to(memory_format=torch.channels_last)
        optim=torch.optim.SGD([{'params':[p for name,p in model.named_parameters() if not name.startswith('fc.')],'lr':.006},{'params':model.fc.parameters(),'lr':.04}],momentum=.9,weight_decay=.0002)
        target=torch.tensor(labels[key].astype('int64'))
        start=time.monotonic();losses=[]
        for epoch in range(2):
            model.train();epoch_loss=0.
            for step,idx in enumerate(np.array_split(rng.permutation(len(tr)),int(np.ceil(len(tr)/128)))):
                x=transform(torch.from_numpy(images[tr[idx]]),32)
                flips=torch.from_numpy(rng.random(len(idx))<.5)
                x[flips]=x[flips].flip(-1)
                optim.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(model(x),target[idx])
                loss.backward();optim.step()
                epoch_loss+=loss.item()*len(idx)
            losses.append(epoch_loss/len(tr))
            for g in optim.param_groups:g['lr']*=.35
            print('fit',n,key,epoch+1,round(time.monotonic()-start,1),flush=True)
        model.eval();pred=[]
        with torch.inference_mode():
            for ids_ in np.array_split(te,int(np.ceil(len(te)/192))):
                z=transform(torch.from_numpy(images[50000+ids_]),32);pred.append(model(z).argmax(1).numpy())
        p=np.concatenate(pred)
        np.savez_compressed(CACHE/f'fullpred_{n}_{key}.npz',truth=gt,pred=p)
        pd.DataFrame([dict(n=n,variant=variant,key=key,epochs=2,seed=914,policy_seed=17,parameter_count=sum(p.numel() for p in model.parameters()),train_rows=len(tr),test_rows=len(gt),correct=int((gt==p).sum()),accuracy=(gt==p).mean(),loss_ep1=losses[0],loss_ep2=losses[1],seconds=time.monotonic()-start)]).to_csv(path,index=False)
if __name__=='__main__':
    import fcntl
    ap=argparse.ArgumentParser();ap.add_argument('n',type=int);n=ap.parse_args().n
    with (CACHE/f'finetune_{n}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(n)
