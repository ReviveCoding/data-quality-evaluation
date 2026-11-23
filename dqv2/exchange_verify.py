"""Independently verify row-level budgets, outcomes, paired intervals and historical controls."""
import numpy as np
import pandas as pd

from development import load_cifar
from exchange_common import BASE, OUT, OLD, NEW, check_protocol, write_rows, write_json
from exchange_policy import fit_exchanges, ranked_swaps
from openimages_policy import BudgetedReference
from routing import decide, prepare


def direct_boot(group_delta, totals, originals, seed=72839, repeats=2000):
    """Draw group IDs directly and give each sampled seed its bootstrap multiplicity."""
    n,_,s,arms=group_delta.shape
    active=np.flatnonzero(np.any(group_delta,axis=(1,2,3)))
    signal=group_delta[active].reshape(len(active),-1)
    rng=np.random.default_rng(seed)
    draws=np.empty((repeats,2,arms))
    for j in range(repeats):
        g=np.bincount(rng.integers(n,size=n),minlength=n)
        seeds=rng.integers(s,size=s)
        diff=(g[active]@signal).reshape(2,s,arms)[:,seeds].sum(axis=1)
        den=np.array([g@totals, g@originals])
        draws[j]=1000*diff/(s*den[:,None])
    return np.quantile(draws,[.025,.975],axis=0)


def policy_check(n,counts,paired):
    data,gold=load_cifar(n)
    pos=np.arange(len(data['y']))
    original=gold.at(pos,data['y'])
    pairs=[('B','A'),('C','A'),('C','B')]
    numbers=[]
    with np.load(OUT/f'exchange_decisions_{n}.npz') as z:
        assert np.array_equal(z['id'],data['ids']) and np.array_equal(original,z['initial_correct'])
        for row in counts[counts.classes.eq(n)].itertuples(index=False):
            prefix=f's{row.seed}_{row.arm}'
            out,used,act=z[prefix+'_out'],z[prefix+'_used'],z[prefix+'_act']
            correct=gold.at(pos,out)
            assert np.array_equal(np.flatnonzero(act==2),np.sort(np.random.default_rng(row.seed).choice(
                len(pos),250,replace=False)))
            assert int((act>=2).sum())==round(.05*len(pos)) and used.sum()==round(.1*len(pos))
            assert np.count_nonzero(original & ~correct)==row.harmed
            assert np.count_nonzero(~original & correct)==row.fixed
            assert np.isclose((correct.sum()-original.sum())*1000/len(correct),row.net)
            assert np.isclose(1000*row.harmed/original.sum(),row.damage)
            if row.arm in ('B','C'):
                assert row.exchanges<=row.swap_cap
            if row.arm=='B_matched':
                assert ((used & ~z[f's{row.seed}_A_used']).sum()==
                        (z[f's{row.seed}_C_matched_used'] & ~z[f's{row.seed}_A_used']).sum())
        # Replay with arbitrary values in all unpurchased feature rows and permuted unpaid labels.
        seed=NEW[0]
        audit=np.flatnonzero(z[f's{seed}_A_act']==2)
        rng=np.random.default_rng(9503)
        fake=rng.normal(size=data['high'].shape).astype(data['high'].dtype)
        fake[audit]=data['high'][audit]
        gold_audited=BudgetedReference(gold,audit,round(.05*len(pos)))
        w=prepare(dict(data,high=fake),gold_audited,seed,damage=2 if n==10 else 1)
        fit=fit_exchanges(data['x'][audit],fake[audit],w['st'],data['groups'][audit],seed,w['damage'],
                          (w['H']-len(audit))/len(w['pool']),(w['M']-len(audit))/len(w['pool']))
        selections,_=ranked_swaps(w,data['x'],fit)
        for arm in ['A','B','C']:
            key=f's{seed}_{arm}'
            assert np.array_equal(np.sort(selections[arm]),np.flatnonzero(z[key+'_used']))
            unpaid=np.flatnonzero(z[key+'_act']<2)
            hidden=gold.members.copy();hidden[unpaid]=gold.members[rng.permutation(unpaid)]
            masked=fake.copy();masked[selections[arm]]=data['high'][selections[arm]]
            reference=BudgetedReference(type(gold)(hidden),audit,w['H'])
            replay=decide(dict(data,high=masked),reference,w,selections[arm])
            assert np.array_equal(replay['out'],z[key+'_out']) and np.array_equal(replay['act'],z[key+'_act'])
        # Group counts retain all eligible images, including those with no policy disagreement.
        _,inv=np.unique(data['groups'],return_inverse=True)
        totals=np.bincount(inv)
        originals=np.bincount(inv,weights=original).astype(int)
        grouped=np.zeros((len(totals),2,len(NEW),len(pairs)),np.int16)
        for j,s in enumerate(NEW):
            for k,(left,right) in enumerate(pairs):
                delta=(gold.at(pos,z[f's{s}_{left}_out']).astype(int)-
                       gold.at(pos,z[f's{s}_{right}_out']).astype(int))
                grouped[:,0,j,k]=np.bincount(inv,weights=delta)
                grouped[:,1,j,k]=np.bincount(inv,weights=-delta*original)
        ci=direct_boot(grouped,totals,originals)
        for k,(left,right) in enumerate(pairs):
            ref=paired[(paired.classes==n)&(paired.cohort=='new')&(paired.left==left)&(paired.right==right)].iloc[0]
            for m,measure in enumerate(['net','harm']):
                estimate=1000*grouped[:,m,:,k].sum()/(len(NEW)*(totals.sum() if m==0 else originals.sum()))
                assert np.isclose(estimate,ref[measure])
                numbers.append(dict(classes=n,left=left,right=right,measure=measure,estimate=estimate,
                                    low=ci[0,m,k],high=ci[1,m,k],published_low=ref[measure+'_lo'],
                                    published_high=ref[measure+'_hi']))
    return numbers


def historical_controls():
    root=BASE/'results'
    factorial=pd.read_csv(root/'factorial_effects.csv')
    randomized=pd.read_csv(root/'group_randomization.csv')
    rows=[]
    for n in (10,100):
        data=pd.read_parquet(root/f'factorial_rows_{n}.parquet')
        for mode,part in data[data.offer<2].groupby('review_mode'):
            means=part.groupby(['offer','signal']).ok.mean()
            score=(means[0,1]-means[0,0]+means[1,1]-means[1,0])/2
            offer=(means[1,0]-means[0,0]+means[1,1]-means[0,1])/2
            inter=means[1,1]-means[1,0]-means[0,1]+means[0,0]
            for condition,effect in [('score',score),('proposal',offer),('interaction',inter)]:
                ref=factorial[(factorial.classes==n)&(factorial.review_mode==mode)&(factorial.effect==condition)].iloc[0]
                assert np.isclose(1000*effect,ref.delta)
                rows.append(dict(classes=n,experiment='factorial',mode=mode,condition=condition,
                                 delta=1000*effect,low=ref.lo,high=ref.hi))
        data=pd.read_parquet(root/f'group_rows_{n}.parquet')
        unqueried=data.loc[~data.queried].copy()
        unqueried['change']=unqueried.after.astype(int)-unqueried.before.astype(int)
        rates=1000*unqueried.groupby(['seed','arm']).change.mean().unstack()
        for arm,condition in [(0,'off'),(1,'10_nearest'),(2,'hierarchical')]:
            delta=rates[arm]-rates[0]
            if arm:
                prior=randomized[(randomized.classes==n)&(randomized.arm==arm)].set_index('seed').sort_index()
                np.testing.assert_allclose(delta,prior.delta_net)
            rows.append(dict(classes=n,experiment='propagation',mode='unqueried',condition=condition,
                             delta=delta.mean(),seed_min=delta.min(),seed_max=delta.max()))
    return rows


def other_outputs():
    table=pd.read_csv(OUT/'rare_counts.csv')
    for dataset,path in [('cifar10h','alternative_datasets/cifar10h_decisions.npz'),
                         ('openimages','openimages_policy/decisions.npz')]:
        with np.load(BASE/'results'/path) as src, np.load(OUT/f'rare_decisions_{dataset}.npz') as z:
            original=z['original']
            for row in table[table.dataset==dataset].itertuples(index=False):
                key=f's{row.seed}_{row.audit_design}'
                out,act,used=z[key+'_out'],z[key+'_act'],z[key+'_used']
                correct=(src['accepted'][np.arange(len(out)),out] if dataset=='cifar10h' else out==src['labels'])
                assert row.fixed==np.count_nonzero(~original & correct)
                assert row.harmed==np.count_nonzero(original & ~correct)
                assert int((act>=2).sum())==round(.05*len(out)) and used.sum()==round(.1*len(out))
                assert row.initial_errors_found==np.count_nonzero((act==2)&~original)
    cases=pd.read_csv(OUT/'tool_guard_rows.csv',dtype={'source_id':str})
    seen=[set(x.case_hash) for _,x in cases.groupby('cohort')]
    sources=[set(zip(x.source,x.source_id)) for _,x in cases.groupby('cohort')]
    assert len(seen)==2 and not seen[0]&seen[1] and not sources[0]&sources[1]
    assert not (cases.correct&~cases.executed).any()
    probe=pd.read_csv(OUT/'probe_fits.csv')
    assert len(probe)==66
    return dict(rare_policy_runs=len(table),tool_case_methods=len(cases),probe_conditions=len(probe),
                probe_distinct_training_label_sets=len(probe[['classes','label_sha256']].drop_duplicates()))


if __name__=='__main__':
    check_protocol()
    counts=pd.read_csv(OUT/'exchange_counts.csv')
    contrasts=pd.read_csv(OUT/'exchange_contrasts.csv')
    rows=policy_check(10,counts,contrasts)+policy_check(100,counts,contrasts)
    write_rows('exchange_interval_recheck.csv',rows)
    write_rows('structural_controls.csv',historical_controls())
    gap=max(abs(r[a]-r['published_'+a]) for r in rows for a in ['low','high'])
    result=dict(routing_budget_and_outcome_replays=len(counts),policy_input_permutation_checks=6,
                rebootstrap_seed=72839,rebootstrap_replicates=2000,max_ci_endpoint_difference=gap,
                **other_outputs())
    write_json('verification.json',result)
    print(result,flush=True)
