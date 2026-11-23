"""Produce row-level audit ledgers, paired test intervals and consistency checks."""
import itertools
import json
import numpy as np
import pandas as pd
from images import CACHE,DATA,OUT,human
from policy import SEEDS,BUDGETS,learn,predictions,resolve
from experiments import ids
from diagnostics import VARIANTS
def paired_boot(d,unit=100.):
    vals,counts=np.unique(d,return_counts=True)
    b=np.random.default_rng(1701).multinomial(len(d),counts/len(d),4000)@vals/len(d)*unit
    return d.mean()*unit,*np.quantile(b,[.025,.975])
def ledger(n,v):
    tr,_=ids(n);dg=np.load(CACHE/f'groups{n}.npy')[tr]
    z=np.load(CACHE/f'diag_{n}_{v}.npz');h=human(n)
    y=h[v][tr];truth=h['clean_label'][tr];c=z['cand'][tr];x=z['feat'][tr]
    seed=17;a=np.sort(np.random.default_rng(seed).choice(len(y),250,replace=False))
    j,s=predictions(learn(x,y,c,a,truth[a]),x)
    frame=dict(row=tr,image_sha256=dg,fold=z['fold'][tr],observed=y,candidate=c,reference=truth)
    for name,p in [('joint',j),('two_stage',s)]:
        o,act=resolve(y,c,a,True,p[:,1]>p[:,0],1-p[:,:2].max(1),round(.05*len(y)),truth)
        frame.update({name+'_action':np.array(['keep','auto','audit','review'])[act],name+'_label':o,name+'_p_original':p[:,0],name+'_p_candidate':p[:,1]})
    import tarfile,pickle
    with tarfile.open(DATA/f'cifar-{n}-python.tar.gz') as archive:
        path='cifar-100-python/meta' if n==100 else 'cifar-10-batches-py/batches.meta'
        meta=pickle.load(archive.extractfile(path),encoding='bytes')
        names=meta[b'fine_label_names' if n==100 else b'label_names']
    class_rows=[]
    for cl,name in enumerate(names):
        m=truth==cl
        for method in ('joint','two_stage'):
            after=frame[method+'_label'];before_wrong=(y!=truth)&m;after_wrong=(after!=truth)&m
            class_rows.append(dict(n=n,variant=v,reference_class=cl,class_name=name.decode(),method=method,rows=m.sum(),baseline_errors=before_wrong.sum(),final_errors=after_wrong.sum(),fixed=(before_wrong&~after_wrong).sum(),injected=(~before_wrong&after_wrong).sum(),net_per_1000=1000*(before_wrong.sum()-after_wrong.sum())/m.sum()))
    pd.DataFrame(class_rows).to_csv(OUT/f'class_slices_{n}_{v}.csv',index=False)
    pd.DataFrame(frame).to_csv(OUT/f'ledger_{n}_{v}_seed17_budget5.csv.gz',index=False,float_format='%.7g',compression={'method':'gzip','mtime':0})
def validate():
    checks={}
    for n,vs in VARIANTS.items():
        integ=json.loads((OUT/f'integrity{n}.json').read_text());src=json.loads((OUT/f'source_{n}.json').read_text())
        assert src['all_rows_label_aligned'] and src['canonical_image_sha256']==integ['image_sha256']
        tr,te=ids(n);groups=np.load(CACHE/f'groups{n}.npy')
        assert not set(groups[tr])&set(groups[50000+te])
        for v in vs:
            z=np.load(CACHE/f'diag_{n}_{v}.npz')
            assert pd.DataFrame({'g':groups[:50000],'f':z['fold']}).groupby('g').f.nunique().max()==1
            df=pd.read_csv(OUT/f'policy_{n}_{v}.csv')
            assert np.all(df.fixed-df.injected==df.before_errors-df.residual_errors)
            assert (df.audit_queries+df.review_queries<=np.rint(df.rows*df.budget)).all()
            assert np.allclose((df.fixed-df.injected)/df.rows*1000,df.net_per_1000)
            assert set(df.seed)==set(SEEDS) and set(df.budget)==set(BUDGETS)
            for k in ('r18','wide'):
                dd=pd.read_csv(OUT/f'downstream_{k}_{n}_{v}.csv')
                assert (dd.test_rows==len(te)).all() and not dd.key.duplicated().any()
                assert np.allclose(dd.correct/dd.test_rows,dd.accuracy)
        primary='noisy_label' if n==100 else 'random_label1'
        ledger_df=pd.read_csv(OUT/f'ledger_{n}_{primary}_seed17_budget5.csv.gz')
        pol=pd.read_csv(OUT/f'policy_{n}_{primary}.csv')
        for method in ('joint','two_stage'):
            row=pol[(pol.seed==17)&(pol.budget==.05)&(pol.method==method)].iloc[0]
            final=ledger_df[method+'_label'];original=ledger_df.observed;truth=ledger_df.reference
            assert int(((original!=truth)&(final==truth)).sum())==row.fixed
            assert int(((original==truth)&(final!=truth)).sum())==row.injected
        for key in ('raw','joint__17_5','two_stage__17_5','cl_full_budget__17_5'):
            ck=np.load(CACHE/f'fullpred_{n}_{key}.npz')
            fit=pd.read_csv(OUT/f'finetune_{n}_{key}.csv').iloc[0]
            assert fit.epochs==2 and fit.train_rows==len(tr) and fit.test_rows==len(te)
            assert np.array_equal(ck['truth'],np.load(CACHE/f'test{n}.npy')[te])
            assert int((ck['truth']==ck['pred']).sum())==fit.correct
        checks[f'cifar{n}']=dict(unique_train=len(tr),disjoint_unique_test=len(te),variants=len(vs),image_hash_matches_official_archive=True,exact_duplicate_folds_disjoint=True,query_caps=True,error_accounting=True,ledger_reconciled=True,all_finetune_predictions_reconciled=True)
    ap=pd.read_csv(OUT/'apigen_mt_policy.csv')
    ai=json.loads((OUT/'apigen_mt_integrity.json').read_text())
    assert len(ap)==len(SEEDS)*len(BUDGETS)*6
    assert (ap.before_errors==ai['controlled_corruptions']).all()
    assert (ap.rows==ai['eligible_unique_first_prompts']).all()
    assert (ap.fixed-ap.injected==ap.before_errors-ap.residual_errors).all()
    assert (ap.audit_queries+ap.review_queries<=np.rint(ap.rows*ap.budget)).all()
    ss=pd.read_csv(OUT/'sensitivity.csv')
    assert (ss.audit_queries+ss.review_queries+ss.external_audit_cost==np.rint(ss.rows*ss.budget)).all()
    checks['apigen_mt']=dict(dialogues=ai['dialogues'],eligible=ai['eligible_unique_first_prompts'],policy_rows=len(ap),query_caps=True,error_accounting=True)
    checks['summary']=dict(label_policy_rows=sum(len(pd.read_csv(p)) for p in OUT.glob('policy_*.csv')),downstream_head_fits=sum(len(pd.read_csv(p)) for k in ('r18','wide') for p in OUT.glob(f'downstream_{k}_*.csv')),full_parameter_fits=len(list(OUT.glob('finetune_*.csv'))),sensitivity_rows=len(ss))
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
def down_ci():
    result=[]
    for n,v in ((100,'noisy_label'),(10,'random_label1')):
        for k in ('r18','wide'):
            data=np.load(CACHE/f'testpred_{k}_{n}_{v}.npz');truth=data['truth']
            for comp in ('raw','two_stage','cl_full_budget','high_loss_full_budget','aum_full_budget','untrained_posterior','joint_review_only'):
                effects=[]
                for seed in SEEDS:
                    suff=f'__{seed}_5'
                    correct=(data['joint'+suff]==truth).astype(int)
                    other=data['raw' if comp=='raw' else comp+suff]==truth
                    effects.append(correct-other)
                effect,lo,hi=paired_boot(np.mean(effects,axis=0))
                result.append(dict(n=n,variant=v,backbone=k,comparator=comp,delta_accuracy_pp=effect,lo=lo,hi=hi,policy_seeds=3,test_rows=len(truth)))
        for comp in ('raw','two_stage__17_5','cl_full_budget__17_5'):
            proposed=np.load(CACHE/f'fullpred_{n}_joint__17_5.npz');baseline=np.load(CACHE/f'fullpred_{n}_{comp}.npz')
            assert np.array_equal(proposed['truth'],baseline['truth'])
            d=(proposed['pred']==proposed['truth']).astype(int)-(baseline['pred']==baseline['truth'])
            effect,lo,hi=paired_boot(d)
            result.append(dict(n=n,variant=v,backbone='end_to_end_r18',comparator=comp.split('__')[0],delta_accuracy_pp=effect,lo=lo,hi=hi,policy_seeds=1,test_rows=len(d)))
    pd.DataFrame(result).to_csv(OUT/'downstream_paired_ci.csv',index=False)
if __name__=='__main__':
    for n,v in ((100,'noisy_label'),(10,'random_label1')):ledger(n,v)
    validate();down_ci()
