"""Paired full-parameter training, resumable after every epoch. Usage: downstream.py --help."""
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torchvision.models import resnet18

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
V1=ROOT/'audit'/'cache'
CACHE=BASE/'cache'
OUT=BASE/'results'/'training'
SEEDS=(11,23,37,53,71)
AUDITS=(17,29,43)

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def training_labels(classes, arm, audit, device):
    if arm in ('raw', 'v1'):
        source = 'random_label1' if classes == 10 else 'noisy_label'
        with np.load(V1/f'labels_{classes}_{source}.npz') as labels:
            values = labels['raw' if arm == 'raw' else f'joint__{audit}_5']
    else:
        values = np.load(CACHE/f'trainlabels_{classes}_{arm}_{audit}.npy')
    return torch.from_numpy(values.astype('int64', copy=False)).to(device)


def normalize_batch(images, mean, std):
    batch = images.to(dtype=torch.float32, memory_format=torch.channels_last, copy=True)
    return batch.mul_(1/255).sub_(mean).div_(std)


def finish_training(model, images, mean, std, n, arm, audit, seed, device, loss_trace, elapsed):
    tag = f'{n}_{arm}_{audit}_{seed}'
    done = OUT/(tag+'.json')
    ck = CACHE/'checkpoints'/(tag+'.pt')
    eligible = CACHE/f'eligible_test_{n}.npy'
    if eligible.exists():
        te = np.load(eligible)
    else:
        groups = np.load(V1/f'groups{n}.npy', mmap_mode='r')
        te = np.sort(np.unique(groups[50000:], return_index=True)[1])
        te = te[~np.isin(groups[50000:][te], groups[:50000])]
    model.eval()
    with torch.inference_mode():
        batches = []
        for start in range(0, max(1, len(te)), 192):
            batch = images[50000 + te[start:start+192]]
            batches.append(model(normalize_batch(batch, mean, std)).cpu())
        predictions = torch.cat(batches).numpy().astype(np.float32, copy=False)
    # External scoring is performed by a separate command only after every policy is fixed.
    # Keeping the trained tensors permits independent evaluation without retraining a run.
    atomic_save(model.state_dict(),CACHE/'checkpoints'/(tag+'.final.pt'))
    np.savez_compressed(OUT/(tag+'.npz'),test=predictions,idx=te)
    obj=dict(classes=n,policy=arm,audit=audit,optimization_seed=seed,epochs=len(loss_trace),loss=loss_trace,training_seconds=elapsed,device=device)
    temp=done.with_suffix('.pending');temp.write_text(json.dumps(obj));temp.replace(done);ck.unlink()

def train(n,arm,audit,seed,device,threads):
    tag=f'{n}_{arm}_{audit}_{seed}'
    done=OUT/(tag+'.json')
    if done.exists():return
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    target = training_labels(n, arm, audit, device)
    group=np.load(V1/f'groups{n}.npy')
    tr=np.sort(np.unique(group[:50000],return_index=True)[1])
    images=torch.from_numpy(np.load(V1/f'images{n}.npy',mmap_mode='c')).to(device)
    mean=torch.tensor([.485,.456,.406],device=device).view(1,3,1,1)
    std=torch.tensor([.229,.224,.225],device=device).view(1,3,1,1)
    ck=CACHE/'checkpoints'/(tag+'.pt'); ck.parent.mkdir(exist_ok=True)
    resume = ck.exists()
    model=resnet18()
    if not resume:
        model.load_state_dict(torch.load(V1/'weights'/'resnet18-f37072fd.pth',weights_only=True))
    model.fc=torch.nn.Linear(model.fc.in_features,n)
    model=model.to(device=device,memory_format=torch.channels_last)
    opt=torch.optim.SGD([{'params':[p for name,p in model.named_parameters() if not name.startswith('fc.')],'lr':.006},{'params':model.fc.parameters(),'lr':.04}],momentum=.9,weight_decay=.0002)
    loss_trace=[];elapsed=0.
    if resume:
        q=torch.load(ck,weights_only=False,map_location=device)
        model.load_state_dict(q['state']); opt.load_state_dict(q['opt']);rng.bit_generator.state=q['rng']
        loss_trace=q['loss'];elapsed=q['elapsed']
        del q
    for ep in range(len(loss_trace),30):
        t0=time.monotonic();model.train(); summed=torch.zeros((),device=device)
        for g,lr in zip(opt.param_groups,(.006,.04)):g['lr']=lr*(1+math.cos(math.pi*ep/29))/2
        for b in np.array_split(rng.permutation(len(tr)),math.ceil(len(tr)/128)):
            pack=images[tr[b]];flips=rng.random(len(b))<.5
            pack[flips]=pack[flips].flip((-1,))
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(normalize_batch(pack, mean, std)),target[b])
            loss.backward();opt.step();summed+=loss.detach()*len(b)
        elapsed+=time.monotonic()-t0;loss_trace.append(float(summed)/len(tr))
        atomic_save(dict(state=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,loss=loss_trace,elapsed=elapsed),ck)
        print(tag,ep+1,round(loss_trace[-1],4),round(elapsed,1),flush=True)
    opt.zero_grad(set_to_none=True)
    del opt
    finish_training(model, images, mean, std, n, arm, audit, seed, device, loss_trace, elapsed)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--classes',type=int,required=True);ap.add_argument('--arm',default='raw');ap.add_argument('--audit',type=int,default=0);ap.add_argument('--seed',type=int,default=11);ap.add_argument('--threads',type=int,default=3);ap.add_argument('--device',default='cpu')
    a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);train(a.classes,a.arm,a.audit,a.seed,a.device,a.threads)
