"""Compare the two locked v2 acquisition rules on a held-out binary tag verification task."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import torch
from scipy.special import logit

from routing import Gold, SEEDS, prepare, acquire, decide, summary
from inference import paired_predictions
from images import encoder
from openimages_policy_data import CACHE, OUT, PROTO, LOCK, digest

class BudgetedReference:
    def __init__(self, reference, initial, limit):
        self._reference = reference
        self.initial = set(map(int,initial))
        self.limit = limit
        self.reviewed = set()
    def packet(self, indices):
        if set(map(int,indices)) != self.initial:
            raise ValueError('Preliminary fit requested an unbudgeted reference')
        return self._reference.packet(indices)
    def reply(self, indices, original):
        self.reviewed |= set(map(int,indices))
        if len(self.reviewed)!=self.limit or not self.initial<=self.reviewed:
            raise ValueError('Unexpected number of paid references')
        return self._reference.reply(indices, original)

def evaluate_images(net,indices,cohort,tag_matrix):
    net.eval().to(memory_format=torch.channels_last)
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1)
    std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    rows=[]
    with torch.inference_mode():
        for start in range(0,len(indices),24):
            ii=indices[start:start+24]
            pixels=np.stack([np.load(CACHE/'crops'/(cohort.ImageID.iat[i]+'.npy'),allow_pickle=False) for i in ii])
            batch=torch.from_numpy(pixels).permute(0,3,1,2).float().div_(255)
            probs=net(((batch-mean)/std).contiguous(memory_format=torch.channels_last)).softmax(1).numpy()
            mass=(probs*tag_matrix[ii]).sum(1)
            entropy=-(probs*np.log(probs.clip(1e-12))).sum(1)/np.log(probs.shape[1])
            rows.append(np.column_stack([mass,entropy]))
    return np.concatenate(rows) if rows else np.empty((0,2))

def reference_for(cohort):
    keys=['ImageID','LabelName']
    ids=set(cohort.ImageID)
    chunks=[]
    for frame in pd.read_csv(CACHE/'human_test.csv',usecols=keys+['Confidence'],dtype={'ImageID':str,'LabelName':str},chunksize=200000):
        chunks.append(frame[frame.ImageID.isin(ids)])
    raw=pd.concat(chunks,ignore_index=True)
    assert set(raw.Confidence.unique()) <= {0,1}
    by=raw.groupby(keys).Confidence.agg(['min','max']).reset_index()
    matched=cohort[keys].merge(by,on=keys,how='left',validate='one_to_one',sort=False)
    known=(matched['min']==matched['max'])
    labels=np.where(known,matched['min'].fillna(0),-1).astype(np.int8)
    return labels,Gold(np.column_stack([labels==0,labels==1]))

def clipped_logit(s):
    return logit(np.clip(s.astype(np.float64),1e-6,1-1e-6))

def run():
    torch.set_num_threads(2)
    table=pd.read_csv(OUT/'cohort.csv',dtype={'ImageID':str,'LabelName':str})
    n=len(table)
    assert n==PROTO['target_images'] and table.ImageID.is_unique and table.crop_sha256.is_unique
    for row in table.itertuples(index=False):
        pix=np.load(CACHE/'crops'/(row.ImageID+'.npy'),allow_pickle=False)
        if hashlib.sha256(pix.tobytes()).hexdigest()!=row.crop_sha256: raise ValueError(row.ImageID)
    idx=np.arange(n)
    tags=np.zeros((n,1000),dtype=np.bool_)
    for i,k in enumerate(table.LabelName): tags[i,PROTO['mapping'][k]['indices']]=True
    base=evaluate_images(encoder('r18'),idx,table,tags)
    print('ResNet-18 forward',n,flush=True)
    machine=table.Confidence.to_numpy()
    x=np.column_stack([machine,clipped_logit(machine),base[:,0],clipped_logit(base[:,0]),base[:,1],machine-base[:,0]])
    high=np.full((n,3),np.nan)
    data=dict(x=x,high=high,y=np.ones(n,int),c=np.zeros(n,int),groups=table.ImageID.to_numpy())
    initial_n=min(250,round(.005*n))
    audits={s:np.sort(np.random.default_rng(s).choice(n,initial_n,replace=False)) for s in SEEDS}
    net=encoder('wide')
    def reveal_features(ii):
        mass=evaluate_images(net,ii,table,tags)[:,0]
        high[ii]=np.column_stack([mass,clipped_logit(mass),mass-base[ii,0]])
    reveal_features(np.unique(np.concatenate(list(audits.values()))))
    labels,gold=reference_for(table)
    plans={}; selected={}; outputs={'gain':[],'uncertain':[]}
    for seed in SEEDS:
        partial_ref=BudgetedReference(gold,audits[seed],round(.05*n))
        initial_data=dict(data)
        initial_data['high']=np.full_like(high,np.nan)
        initial_data['high'][audits[seed]]=high[audits[seed]]
        plan=prepare(initial_data,partial_ref,seed,hr=.05,mr=.1,multi=False,damage=1.,head='joint')
        plans[seed]=plan
        assert set(plan['a'])==partial_ref.initial and len(partial_ref.reviewed)==0
        for name in outputs:
            purchased,_=acquire(data,plan,name,100)
            assert len(purchased)==round(.1*n) and set(plan['a'])<=set(purchased)
            selected[(seed,name)]=purchased
    all_purchased=np.unique(np.concatenate(list(selected.values())))
    missing=all_purchased[~np.isfinite(high[all_purchased,0])]
    reveal_features(missing)
    assert np.array_equal(np.flatnonzero(np.isfinite(high[:,0])),all_purchased)
    print('Unique Wide-ResNet forwards across paired replays',len(all_purchased),flush=True)
    decisions={'labels':labels,'base_features':x,'observed_wide_features':high}
    counts=[]
    for seed in SEEDS:
        for name,runs in outputs.items():
            sl=selected[(seed,name)]
            scoped=dict(data)
            scoped['high']=np.full_like(high,np.nan)
            scoped['high'][sl]=high[sl]
            reference=BudgetedReference(gold,audits[seed],round(.05*n))
            out=decide(scoped,reference,plans[seed],sl)
            assert np.array_equal(np.flatnonzero(out['act']>=2),sorted(reference.reviewed))
            record=summary(data,gold,out)
            assert record['audit']+record['review']==round(.05*n) and record['extra']==round(.1*n)
            runs.append(out)
            for k in ('out','act','used'):
                decisions[f'{name}_{seed}_{k}']=out[k]
            counts.append(dict(seed=seed,policy=name,init_rejected=int(np.sum(labels[audits[seed]]==0)),**record))
    estimates=paired_predictions(data,gold,outputs['gain'],outputs['uncertain'])
    counts=pd.DataFrame(counts)
    counts.to_csv(OUT/'policy_counts.csv',index=False)
    np.savez_compressed(OUT/'decisions.npz',**decisions)
    weights=Path(__file__).resolve().parent.parent/'audit'/'cache'/'weights'
    info=dict(finished_utc=datetime.now(timezone.utc).isoformat(),N=n,valid=int(gold.valid.sum()),
              accepted=int((labels==1).sum()),rejected=int((labels==0).sum()),unknown=int((labels==-1).sum()),
              cnn_base_images=n,cnn_wide_unique=int(len(all_purchased)),unique_tags=int(table.LabelName.nunique()),
              per_arm_budget={'historical_human_verdicts':round(.05*n),'initial_random':initial_n,'wide_resnet':round(.1*n)},
              conditional_95={k:v.tolist() for k,v in estimates.items()},
              mean_by_policy=counts.groupby('policy')[['fixed','harmed','net','damage']].mean().to_dict(orient='index'),
              software={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__},
              protocol_sha256=digest(LOCK),cohort_sha256=digest(OUT/'cohort.csv'),
              weights_sha256={p.name:digest(p) for p in weights.glob('*.pth') if 'resnet' in p.name})
    (OUT/'test_results.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info),flush=True)

if __name__=='__main__': run()
