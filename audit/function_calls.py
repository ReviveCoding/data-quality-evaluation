"""APIGen-MT offline tool-name corruption and repair; no external calls are executed."""
import collections
import difflib
import hashlib
import json
import re
import urllib.request
import numpy as np
import pandas as pd
from scipy.special import softmax
from images import DATA,OUT
from policy import SEEDS,BUDGETS,learn,predictions,resolve,score

def tok(x):return set(re.findall(r'[a-z0-9]+',x.lower().replace('_',' ')))
def name_score(name,obs):
    return difflib.SequenceMatcher(None,name,obs).ratio()
def schema_score(d,args):
    spec=d.get('parameters',{})
    props=set(spec.get('properties',{}));keys=set(args)
    required=set(spec.get('required',[]))
    overlap=len(keys&props)/max(1,len(keys|props))
    return 2*overlap-2*len(keys-props)-1.25*len(required-keys)
def entries(rows):
    cases=[];seen=set();stats=collections.Counter()
    for i,row in enumerate(rows):
        tools=json.loads(row['tools']) if isinstance(row['tools'],str) else row['tools']
        names={t['name']:t for t in tools}
        calls=[];context='';first=None
        for turn in row['conversations']:
            payload=turn['value']
            if turn['from']=='human':
                context=str(payload);first=first or context
            if turn['from']!='function_call':continue
            stats['annotated_call_turns']+=1
            try: c=json.loads(payload) if isinstance(payload,str) else payload
            except (ValueError,TypeError):stats['unparseable_turns']+=1;continue
            for c1 in (c if isinstance(c,list) else [c]):
                if not isinstance(c1,dict) or c1.get('name') not in names:stats['unlisted_or_malformed']+=1;continue
                a=c1.get('arguments')
                if isinstance(a,str):
                    try:a=json.loads(a)
                    except ValueError:pass
                    if isinstance(a,dict):stats['string_encoded_objects_decoded']+=1
                if not isinstance(a,dict):stats['non_object_arguments']+=1;continue
                if c1['name']=='think':continue
                calls.append((c1['name'],a,context))
        if not first or not calls or len(names)<3:continue
        key=hashlib.sha256(' '.join(first.casefold().split()).encode()).hexdigest()
        if key in seen:continue
        seen.add(key)
        truth,args,context=calls[int(key[:12],16)%len(calls)]
        cases.append((key,names,args,context,truth))
    return cases,stats
def development_inputs(cases):
    allnames=sorted({name for _,tools,*_ in cases for name in tools})
    ids={name:i for i,name in enumerate(allnames)}
    y=[];ref=[];cand=[];feats=[];kinds=[]
    rng=np.random.default_rng(1011)
    for key,tools,args,context,truth in cases:
        obs=truth;kind='untouched'
        alt=[x for x in tools if x!=truth]
        level=rng.random()
        if level<.08:
            at=max(1,len(truth)//2);obs=truth[:at]+truth[at+1:];kind='deleted_character'
        elif level<.16:
            obs=max(alt,key=lambda v:(schema_score(tools[v],args),name_score(v,truth),v));kind='schema_similar'
        elif level<.24:
            obs=rng.choice(alt);kind='random_valid'
        ids.setdefault(obs,len(ids))
        names=list(tools)
        if obs not in tools:names.append(obs)
        # Scores rely on the observed call, arguments, schema and preceding user utterance.
        terms=tok(context)
        def val(v):
            if v not in tools:return -5.
            d=tools[v];words=tok(v+' '+str(d.get('description','')))
            return schema_score(d,args)+3.0*name_score(v,obs)+1.5*len(words&terms)/max(1,len(words|terms))
        scores=np.array([val(v) for v in names]);p=softmax(scores);oi=names.index(obs)
        q=p.copy();q[oi]=-1;ci=q.argmax();a=q[ci];o=p[oi]
        entropy=-(p*np.log(p.clip(1e-12))).sum()/np.log(len(p))
        feats.append([o,a,a-o,a-max(0.,np.partition(q,-2)[-2]),entropy,np.log((a+1e-8)/(o+1e-8))])
        y.append(ids[obs]);ref.append(ids[truth]);cand.append(ids[names[ci]]);kinds.append(kind)
    y,ref,cand,x=map(np.asarray,(y,ref,cand,feats));kinds=np.array(kinds)
    return y,ref,cand,x,kinds

def evaluate_calls(y,ref,cand,x,kinds):
    raw_hard=x[:,0]<=np.quantile(x[:,0],.2)
    result=[];slices=[];operating_point={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed);audit=np.sort(rng.choice(len(y),max(12,round(len(y)*.005)),replace=False))
        j,s=predictions(learn(x,y,cand,audit,ref[audit]),x)
        for budget in BUDGETS:
            total=round(len(y)*budget);false=np.zeros(len(y),bool)
            for name,p,auto,acq,review in [
                ('raw',x[:,0],false,np.array([],int),False),('joint',1-j[:,:2].max(1),j[:,1]>j[:,0],audit,True),
                ('two_stage',1-s[:,:2].max(1),s[:,1]>s[:,0],audit,True),('joint_review_only',1-j[:,:2].max(1),false,audit,True),
                ('uncertainty_full_budget',x[:,4],false,np.array([],int),True),('random_full_budget',rng.random(len(y)),false,np.array([],int),True)]:
                o,act=resolve(y,cand,acq,review,auto,p,total,ref)
                result.append(dict(seed=seed,budget=budget,method=name,**score(y,o,ref,act,raw_hard)))
                if budget==.05:
                    operating_point[seed,name]=(o.copy(),act.copy())
                    for k in np.unique(kinds):
                        m=kinds==k
                        slices.append(dict(seed=seed,method=name,kind=k,rows=m.sum(),before=(y[m]!=ref[m]).sum(),after=(o[m]!=ref[m]).sum()))
    return pd.DataFrame(result),pd.DataFrame(slices),operating_point

def run():
    path=DATA/'apigen-mt_5k.json'
    if not path.exists():urllib.request.urlretrieve('https://huggingface.co/datasets/Salesforce/APIGen-MT-5k/resolve/main/apigen-mt_5k.json',path)
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!='5225b54198c1d4d2ae9ff14ddd98341751677138efe64ded10dcb770276b5841':raise ValueError('APIGen-MT file changed')
    rows=json.loads(payload)
    cases,stats=entries(rows)
    y,ref,cand,x,kinds=development_inputs(cases)
    result,slices,_=evaluate_calls(y,ref,cand,x,kinds)
    result.to_csv(OUT/'apigen_mt_policy.csv',index=False)
    slices.to_csv(OUT/'apigen_mt_slices.csv',index=False)
    (OUT/'apigen_mt_integrity.json').write_text(json.dumps(dict(dialogues=len(rows),eligible_unique_first_prompts=len(y),controlled_corruptions=int((y!=ref).sum()),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**stats),indent=2))
    print('APIGen MT completed',len(y),flush=True)
if __name__=='__main__':run()
