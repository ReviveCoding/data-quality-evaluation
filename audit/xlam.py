"""Evaluate controlled tool-name repair on the licensed Salesforce single-turn release."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from function_calls import development_inputs, evaluate_calls
from images import DATA, OUT
from policy import SEEDS, BUDGETS, resolve, score

SOURCE_SHA = '4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6'
POINTER_BLOB = 'e3a0920447577124a6ab69f6be93b64178782ecb'
SOURCE_SIZE = 96116570

def read_source(path):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    pointer = f'version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(raw)}\n'.encode()
    blob = hashlib.sha1(b'blob ' + str(len(pointer)).encode() + b'\0' + pointer).hexdigest()
    if (digest, len(raw), blob) != (SOURCE_SHA, SOURCE_SIZE, POINTER_BLOB):
        raise ValueError('Input differs from the verified official Salesforce release')
    return json.loads(raw)

def normalize(tool):
    params = tool['parameters']
    if isinstance(params.get('properties'), dict) and params.get('type')=='object':
        return tool
    required = [name for name, desc in params.items()
                if isinstance(desc, dict) and desc.get('required') is True]
    return {**tool, 'parameters':{'type':'object','properties':params,'required':required}}

def cohorts(rows):
    seen = {'three_plus':set(), 'two':set(), 'one':set()}
    case_lists = {key:[] for key in seen}
    counts = Counter()
    for r in rows:
        tools = {t['name']:normalize(t) for t in json.loads(r['tools'])}
        answers = json.loads(r['answers'])
        counts['source_calls'] += len(answers)
        if not tools or not r['query'].strip():
            counts['empty_tool_set_or_query'] += 1
            continue
        group = 'three_plus' if len(tools)>=3 else ('two' if len(tools)==2 else 'one')
        counts[group+'_rows'] += 1
        usable = []
        for a in answers:
            if a.get('name') not in tools or not isinstance(a.get('arguments'),dict):
                counts['invalid_calls'] += 1
                continue
            if a['name']!='think': usable.append(a)
        if not usable:
            counts[group+'_without_eligible_call'] += 1
            continue
        text = r['query']
        key = hashlib.sha256(' '.join(text.casefold().split()).encode()).hexdigest()
        if key in seen[group]:
            counts[group+'_repeated_prompt'] += 1
            continue
        seen[group].add(key)
        target = usable[int(key[:12],16)%len(usable)]
        case_lists[group].append((key,tools,target['arguments'],text,target['name']))
    return case_lists,counts

def run(path):
    rows=read_source(path)
    cases,stats=cohorts(rows)
    assert sum(stats[k+'_rows'] for k in cases)+stats['empty_tool_set_or_query']==len(rows)
    tables=[];slices=[];pairs=[];ledgers=[];direct_rows=[]
    inventory={'source_rows':len(rows),'bytes':SOURCE_SIZE,'sha256':SOURCE_SHA,
               'official_git_pointer_blob':POINTER_BLOB,'official_revision':'1d5ae9b3285c9ab6ec147a2baba438a170ea7947',
               'unique_source_ids':len({r['id'] for r in rows}),**stats}
    for group in ('three_plus','two'):
        items=cases[group]
        y,ref,candidate,x,kinds=development_inputs(items)
        res,sl,states=evaluate_calls(y,ref,candidate,x,kinds)
        assert len(res)==len(SEEDS)*len(BUDGETS)*6
        actual=res.audit_queries+res.review_queries
        assert np.all(actual[res.method!='raw']==np.rint(res.rows*res.budget)[res.method!='raw'])
        assert np.all(res.fixed-res.injected==res.before_errors-res.residual_errors)
        res.insert(0,'cohort',group);sl.insert(0,'cohort',group)
        tables.append(res);slices.append(sl)
        inventory[group+'_evaluated']=len(ref)
        inventory[group+'_injected']=int((y!=ref).sum())
        for budget in BUDGETS:
            total=round(len(y)*budget)
            out,actions=resolve(y,candidate,np.array([],int),True,x[:,1]>x[:,0],
                                1-x[:,:2].max(1),total,ref)
            direct_rows.append(dict(cohort=group,budget=budget,method='untrained_scores',
                                    **score(y,out,ref,actions,x[:,0]<=np.quantile(x[:,0],.2))))
            if budget==.05:
                for seed in SEEDS:states[seed,'untrained_scores']=(out,actions)
        for comp in ('two_stage','uncertainty_full_budget','random_full_budget','joint_review_only','untrained_scores'):
            differences=[]
            for seed in SEEDS:
                joint=states[seed,'joint'][0]==ref
                base=states[seed,comp][0]==ref
                differences.append(joint.astype(int)-base.astype(int))
            delta=np.mean(differences,axis=0)
            val,ct=np.unique(delta,return_counts=True)
            samples=np.random.default_rng(1701).multinomial(len(delta),ct/len(delta),4000)@val/len(delta)*1000
            pairs.append(dict(cohort=group,comparator=comp,delta_net_per_1000=delta.mean()*1000,lower=np.quantile(samples,.025),upper=np.quantile(samples,.975)))
        records={'cohort':group,'prompt_sha256':[entry[0] for entry in items],'corruption':kinds,
                 'initial_error':y!=ref,'candidate_matches_reference':candidate==ref}
        for seed in SEEDS:
            for m in ('joint','two_stage','uncertainty_full_budget','random_full_budget','joint_review_only','untrained_scores'):
                out,act=states[seed,m]
                records[f'{m}_{seed}_action']=act
                records[f'{m}_{seed}_final_error']=out!=ref
        ledgers.append(pd.DataFrame(records))
    # A single offered name has no in-schema alternative for the forced-choice benchmark.
    # Report literal schema-membership repair under the applicable typo injection separately.
    rg=np.random.default_rng(1011)
    edits=0;fixed=0
    for _,tools,_,_,truth in cases['one']:
        if rg.random()<.08:
            at=max(1,len(truth)//2)
            obs=truth[:at]+truth[at+1:]
            edits += int(obs!=truth)
            fixed += int(obs!=truth and obs not in tools and next(iter(tools))==truth)
    inventory.update(one_evaluated=len(cases['one']),one_changed_typos=edits,one_schema_rule_fixed=fixed)
    inventory['unique_evaluated_prompts_across_cohorts']=len({item[0] for items in cases.values() for item in items})
    inventory['cohort_unit']='one eligible call per normalized prompt within each offered-tool-count cohort'
    pd.DataFrame(direct_rows).to_csv(OUT/'xlam_60k_untrained_scores.csv',index=False)
    pd.concat(tables).to_csv(OUT/'xlam_60k_policy.csv',index=False)
    pd.concat(slices).to_csv(OUT/'xlam_60k_slices.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'xlam_60k_paired_ci.csv',index=False)
    pd.concat(ledgers).to_csv(OUT/'xlam_60k_ledger_budget5.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    (OUT/'xlam_60k_integrity.json').write_text(json.dumps(inventory,indent=2))
    print('Evaluated xLAM', {k:len(i) for k,i in cases.items()}, flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('path',type=Path,nargs='?',default=DATA/'xlam_function_calling_60k.json')
    run(ap.parse_args().path)
