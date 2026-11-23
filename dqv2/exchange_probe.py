"""Independent frozen-feature downstream check of every new-seed label policy."""
import hashlib
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from exchange_calibration import RAW, group_split
from exchange_common import BASE, OUT, NEW, check_protocol, paired_interval, write_rows
from features import V1
from images import encoder, transform


def external_features():
    path=OUT/'probe_cifar101_features.npz'
    ids=np.load(BASE/'cache/cifar101_eligible.npy')
    if path.exists():
        with np.load(path) as z:
            assert np.array_equal(z['ids'],ids)
            return z['features']
    import torch
    torch.set_num_threads(1)
    images=np.load(BASE/'cache/cifar10.1_v6_data.npy')[ids].transpose(0,3,1,2)
    model=encoder('r18').eval().to(memory_format=torch.channels_last)
    model.fc=torch.nn.Identity()
    with torch.inference_mode():
        features=np.concatenate([model(transform(torch.from_numpy(b),64)).numpy()
                                 for b in np.array_split(images,16)])
    np.savez_compressed(path,ids=ids,features=features)
    return features


def predict(n):
    with np.load(BASE/'cache'/f'v2_{n}.npz') as pack:
        ids,y=pack['ids'],pack['y']
    with np.load(OUT/f'exchange_decisions_{n}.npz') as z:
        assert np.array_equal(ids,z['id'])
        targets={f's{s}_{arm}':z[f's{s}_{arm}_out'] for s in NEW for arm in ['A','B','C','G']}
    targets={'raw':y,**targets}
    features=np.load(V1/f'r18_{n}.npy',mmap_mode='r')
    train=features[ids].astype(np.float64)
    mean,std=train.mean(0),np.maximum(train.std(0),.12)
    train-=mean
    train/=std
    gram=train.T@train
    gram.flat[::len(gram)+1]+=.01*len(y)
    factor=cho_factor(gram,check_finite=False)
    original=np.zeros((n,train.shape[1]))
    np.add.at(original,y,train)
    feature_sum=train.sum(0)[:,None]
    test_ids=np.load(BASE/'cache'/f'eligible_test_{n}.npy')
    eval_features={f'cifar{n}':(features[50000+test_ids]-mean)/std}
    if n==10:
        eval_features['cifar101']=(external_features()-mean)/std
    frozen={}; registry=[]; cache={}
    for key,target in targets.items():
        digest=hashlib.sha256(np.array(target,dtype=np.uint8).tobytes()).hexdigest()
        if digest not in cache:
            changed=np.flatnonzero(y!=target)
            sufficient=original.copy()
            np.add.at(sufficient,y[changed],-train[changed])
            np.add.at(sufficient,target[changed],train[changed])
            intercept=np.bincount(target,minlength=n)/len(y)
            coef=cho_solve(factor,sufficient.T-feature_sum*intercept,check_finite=False)
            weight_digest=hashlib.sha256(coef.tobytes()+intercept.tobytes()).hexdigest()
            output={split:(z@coef+intercept).argmax(1).astype(np.uint8) for split,z in eval_features.items()}
            cache[digest]=(output,weight_digest)
        output,weight_digest=cache[digest]
        for split,pred in output.items():
            frozen[f'{key}_{split}']=pred
        registry.append(dict(classes=n,condition=key,label_sha256=digest,head_sha256=weight_digest,
                             train=len(y),changed_from_raw=int(np.count_nonzero(y!=target)),
                             changed_from_A=(int(np.count_nonzero(target!=targets[key.split('_')[0]+'_A']))
                                             if key!='raw' else 0)))
    np.savez_compressed(OUT/f'probe_predictions_{n}.npz',test_ids=test_ids,**frozen)
    return registry


def score(n):
    groups,_=group_split(n)
    tests={f'cifar{n}':(np.load(RAW/f'test{n}.npy')[np.load(BASE/'cache'/f'eligible_test_{n}.npy')],groups)}
    if n==10:
        ids=np.load(BASE/'cache/cifar101_eligible.npy')
        tests['cifar101']=(np.load(BASE/'cache/cifar10.1_v6_labels.npy')[ids],ids)
    metrics,contrasts=[],[]
    with np.load(OUT/f'probe_predictions_{n}.npz') as record:
        for split,(y,groups) in tests.items():
            for key in ['raw']+[f's{s}_{a}' for s in NEW for a in ['A','B','C','G']]:
                pred=record[f'{key}_{split}']
                ok=pred==y
                macro=np.mean([ok[y==k].mean() for k in np.unique(y)])
                metrics.append(dict(classes=n,split=split,condition=key,images=len(y),
                                    correct=int(ok.sum()),accuracy=ok.mean(),macro_recall=macro))
            for left,right in [('B','A'),('C','A'),('C','B'),('G','A')]:
                delta=[]
                for s in NEW:
                    a=record[f's{s}_{left}_{split}']==y
                    b=record[f's{s}_{right}_{split}']==y
                    delta.append(a.astype(int)-b.astype(int))
                # The net contrast in per-thousand correct predictions is ten times the pp contrast.
                ci=paired_interval(delta,np.ones(len(y),bool),groups)
                contrasts.append(dict(classes=n,split=split,left=left,right=right,delta_pp=ci['net']/10,
                                      low_pp=ci['net_lo']/10,high_pp=ci['net_hi']/10))
    return metrics,contrasts


if __name__=='__main__':
    check_protocol()
    add=json.loads((OUT/'probe_lock.json').read_text())
    assert hashlib.sha256((OUT/add['file']).read_bytes()).hexdigest()==add['sha256']
    registry=predict(10)+predict(100)
    write_rows('probe_fits.csv',registry)
    results,intervals=[],[]
    for classes in (10,100):
        scored,paired=score(classes)
        results.extend(scored);intervals.extend(paired)
    write_rows('probe_results.csv',results)
    write_rows('probe_contrasts.csv',intervals)
    print('Frozen-feature probe conditions',len(registry),'unique label sets',
          len({(r['classes'],r['label_sha256']) for r in registry}),flush=True)
