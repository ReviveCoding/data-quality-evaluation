"""Independent bookkeeping and no-lookahead checks; power and diagnostic calibration."""
import json,hashlib,zipfile
import numpy as np,pandas as pd,duckdb
from scipy.stats import norm
from development import *
def run():
    checks={}; power=[]; bins=[]
    alpha=json.loads((OUT/'selected_alpha.json').read_text())['alpha']
    p=ROOT/'deliverables'/'Data_Quality_Audit_Experiments_and_Results.zip'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='78b36a5a7cb347e7a11f16e25a64a95ee686c62ec92a71c71c0e3c13e2343eec'
    with zipfile.ZipFile(p) as z:
        dig=json.loads(z.read('SHA256SUMS.json'));assert all(hashlib.sha256(z.read(k)).hexdigest()==h for k,h in dig.items())
        checks['baseline_digests']=len(dig)
    for n in (10,100):
        d,g=load_cifar(n);N=len(d['y']);ix=np.arange(N);initial=g.at(ix,d['y']);rng=np.random.default_rng(321)
        pth=str(OUT/f'ledger_{n}.parquet')
        con=duckdb.connect();table=con.execute('''SELECT seed, method, count(*) N, count(distinct id) ids,
            count(*) filter(where action in (2,3)) H, sum(model_used::int) M,
            count(*) filter(where final_correct and not initial_correct) fixed,
            count(*) filter(where initial_correct and not final_correct) harmed from read_parquet(?) group by 1,2''',[pth]).fetchdf()
        assert np.all(table.N==N) and np.all(table.ids==N) and np.all(table.H==round(.05*N)) and np.all(table.M==round(.10*N))
        summarytable=pd.read_csv(OUT/'routing_primary.csv');summarytable=summarytable[summarytable.classes==n].copy();summarytable['method']=summarytable.route+'_'+summarytable['head']
        check=table.merge(summarytable,on=['method','seed']);assert len(check)==18 and np.all(check.fixed_x==check.fixed_y) and np.all(check.harmed_x==check.harmed_y)
        checks[f'ledger_{n}']=dict(rows=int(table.N.sum()),policies=18,exact_costs=True)
        df=pd.read_parquet(pth)
        for seed in SEEDS:
            w=prepare(d,g,seed);sel,pred=acquire(d,w,'gain',alpha);rr=decide(d,g,w,sel)
            shuf=d.copy();shuf['high']=rng.normal(size=d['high'].shape).astype('float32');shuf['high'][w['a']]=d['high'][w['a']]
            w2=prepare(shuf,g,seed);same,_=acquire(shuf,w2,'gain',alpha);assert np.array_equal(sel,same)
            # Reorder hidden truth everywhere outside this policy's paid reference rows and replay.
            gh=Gold(g.members.copy());unpaid=np.flatnonzero(rr['act']<2);gh.members[unpaid]=gh.members[rng.permutation(unpaid)]
            wx=prepare(d,gh,seed);tx,_=acquire(d,wx,'gain',alpha);rx=decide(d,gh,wx,tx)
            assert np.array_equal(tx,sel) and np.array_equal(rx['out'],rr['out'])
            # Offline diagnostic of value calibration, independent of deployment policy inputs.
            af=w['af'];hx=np.column_stack([d['x'],d['high']]);post=posterior(hx[af],hx,w['st'],False,'joint')
            u1,r1=action_values(post,1.);st=states(g.members,d['y'],d['c']);cut=w['cutoff'];pool=w['pool']
            def util(u,r):
                val=np.where(u>0,np.where(st==1,1.,np.where(st==0,-1.,0.)),0.)
                rev=r>cut;val[rev]=np.isin(st[rev],(1,2)).astype(float)-cut;return val
            target=util(u1,r1)-util(w['u'],w['r'])
            for b,part in enumerate(np.array_split(pool[np.argsort(pred[pool],kind='stable')],10)):
                bins.append(dict(classes=n,seed=seed,decile=b+1,N=len(part),predicted=pred[part].mean(),realized=target[part].mean(),changed=(target[part]!=0).mean()))
            a=df[(df.seed==seed)&(df.method=='gain_joint')].sort_values('id');b=df[(df.seed==seed)&(df.method=='uncertain_joint')].sort_values('id')
            diff=a.final_correct.to_numpy().astype(int)-b.final_correct.to_numpy().astype(int)
            share=initial.mean();pairs=np.column_stack((diff,-initial.astype(int)*diff/share))
            _,inv=np.unique(d['groups'],return_inverse=True);gr=np.column_stack([np.bincount(inv,weights=col-col.mean()) for col in pairs.T])
            cov=gr.T@gr/N
            for size in (25000,40000,50000):
                err=np.sqrt(np.diag(cov)/size)*1000
                for delta in (2,4):
                    sim=rng.multivariate_normal([delta,0.],cov/size*1e6,6000)
                    good=(sim[:,0]>=2)&(sim[:,0]-1.96*err[0]>0)&(sim[:,1]+1.96*err[1]<=1.)
                    power.append(dict(classes=n,seed=seed,external_rows_assumed=size,assumed_net_per_1000=delta,assumed_harm=0,paired_disagreement=np.mean(diff!=0),approx_joint_power=good.mean(),net_mde80=(1.96+.842)*err[0]))
        checks[f'no_lookahead_{n}']=dict(seeds=3,hidden_scores_randomized=True,unpaid_truth_permuted=True)
    # Four-state action sanity uses invented inputs and both-acceptable references only for unit checking.
    pack=np.array([[1,1],[1,0],[0,1],[0,0]],bool);assert np.array_equal(states(pack,np.zeros(4,int),np.ones(4,int)),[3,0,1,2])
    assert np.array_equal(Gold(pack).reply(np.arange(4),np.zeros(4,int)),[0,0,1,0])
    q=pd.read_csv(OUT/'tool_fixture_rows.csv');counts=q.groupby(['family','condition']).case_hash.nunique()
    assert len(counts)==60 and (counts==10).all() and q.case_hash.nunique()==600
    checks['tool_fixtures']={'unique_cases':600,'families':12,'balanced_types_per_family':5,'new_independent_human_reviews_performed':False}
    checks['reference_set_tests']=True
    pd.DataFrame(bins).to_csv(OUT/'gain_calibration.csv',index=False);pd.DataFrame(power).to_csv(OUT/'power_sensitivity.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':run()
