"""Family-held-out semantic verification with unchanged, source-disjoint challenge cases."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from exchange_common import BASE, check_protocol, write_json, write_rows
from function_semantics import FAMILIES, candidates, clean, collect, digest, execute

KINDS = ('amount', 'entity', 'read_write', 'equivalent', 'original')


def fixture(family, key, record, domain, serial):
    source, source_id, request, _, target, op, template = record
    alternatives = [v for v in domain if v!=target and v not in clean(request)]
    if not alternatives:
        return None
    rng = np.random.default_rng(int(key[:12],16))
    decoy = alternatives[rng.integers(len(alternatives))]
    state = {item:int(digest(item)[:6],16)%30+5 for item in sorted([target,decoy])}
    qty = int(rng.integers(1,4))
    gold = (op,target,qty)
    kind = KINDS[serial%5]
    versions = dict(amount=(op,target,qty+1), entity=(op,decoy,qty),
                    read_write=('read' if op=='write' else 'write',target,qty),
                    equivalent=(op.upper(),' '+target.upper()+' ',qty), original=gold)
    visible = dict(text=request+f' Requested fixture units: {qty}.', state=state, obs=versions[kind], qty=qty)
    menu, X = candidates(visible)
    expected = execute(state,gold)
    executions = [execute(state,entry) for entry in menu]
    return dict(family=family, key=key, source=source, source_id=source_id, template=template,
                kind=kind, X=X, ok=np.array([entry==expected for entry in executions]),
                unexpected=np.array([s!=expected[1] for _,s in executions]), hold_unexpected=state!=expected[1])


def build_cases():
    banks = collect()
    seen = set()
    old, available = [], {}
    for family in FAMILIES:
        bank = banks[family]
        domain = sorted({v[4] for v in bank.values()})
        ranked = sorted(bank, key=lambda key:digest(family+key))
        first = [k for k in ranked if k not in seen][:50]
        for j,key in enumerate(first):
            seen.add(key)
            case = fixture(family,key,bank[key],domain,j)
            if case is not None:
                old.append(case)
        available[family] = (domain,ranked)
    assert len(old)==600
    seen_sources = {(c['source'],c['source_id']) for c in old}
    new = {}
    for family in FAMILIES:
        bank = banks[family]
        domain,ranked = available[family]
        new[family] = []
        for key in ranked:
            record=bank[key]
            if key in seen or record[:2] in seen_sources:
                continue
            case = fixture(family,key,record,domain,len(new[family]))
            if case is not None:
                new[family].append(case)
                seen.add(key)
                seen_sources.add(record[:2])
            if len(new[family])==15:
                break
    per_family = 5*(min(len(v) for v in new.values())//5)
    assert per_family>=5
    fresh = [c for cases in new.values() for c in cases[:per_family]]
    assert not ({(c['source'],c['source_id']) for c in fresh} &
                {(c['source'],c['source_id']) for c in old})
    return old, fresh


def evaluate(old, evaluation, cohort):
    rows = []
    for family in FAMILIES:
        tests = [c for c in evaluation if c['family']==family]
        templates = {c['template'] for c in tests}
        train = [c for c in old if c['family']!=family and c['template'] not in templates]
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1,max_iter=400))
        estimator.fit(np.concatenate([c['X'] for c in train]), np.concatenate([c['ok'] for c in train]))
        for case in tests:
            x = case['X']
            rule = int(np.argmax(3*x[:,1]+3*x[:,2]+1.2*x[:,3]+x[:,4]+.1*x[:,9]))
            learned = int(np.argmax(estimator.predict_proba(x)[:,1]))
            # Candidate features expose entity, quantity, requested operation and successful local execution.
            valid = (x[:,1:5]==1).all(axis=1)
            fallback = learned if valid[learned] else (rule if valid[rule] else None)
            plans = {'context_rule':rule,'learned':learned,'verified_fallback':fallback,
                     'verified_abstain':learned if valid[learned] else None}
            for arm, selection in plans.items():
                executed = selection is not None
                correct = bool(case['ok'][selection]) if executed else False
                unexpected = bool(case['unexpected'][selection]) if executed else bool(case['hold_unexpected'])
                rows.append(dict(cohort=cohort,family=family,case_hash=case['key'],source=case['source'],
                                 source_id=case['source_id'],kind=case['kind'],arm=arm,train_cases=len(train),
                                 original=bool(case['ok'][0]),correct=correct,executed=executed,
                                 unexpected=unexpected,
                                 harmed=bool(case['ok'][0]) and not correct,
                                 held_valid=bool(case['ok'][0]) and not executed,
                                 unsafe_edit=bool(case['ok'][0]) and executed and not correct))
    return rows


def main():
    check_protocol()
    old, new = build_cases()
    df = pd.DataFrame(evaluate(old,old,'diagnostic_600')+evaluate(old,new,'fresh'))
    previous = pd.read_csv(BASE/'results/tool_fixture_rows.csv')
    labels = {'learned':'learned_same_signals','context_rule':'context_and_execution_rule'}
    for arm, old_arm in labels.items():
        check = df[(df.cohort=='diagnostic_600') & (df.arm==arm)].set_index('case_hash').sort_index()
        truth = previous[previous.method==old_arm].set_index('case_hash').sort_index()
        assert check.index.equals(truth.index)
        assert np.array_equal(check.correct,truth.final_ok) and np.array_equal(check.unexpected,truth.unexpected_state)
    write_rows('tool_guard_rows.csv',df)
    columns = ['correct','executed','unexpected','harmed','held_valid','unsafe_edit']
    table = df.groupby(['cohort','family','arm'])[columns].sum()
    table['N'] = df.groupby(['cohort','family','arm']).size()
    write_rows('tool_guard_families.csv',table.reset_index())
    totals = df.groupby(['cohort','arm'])[columns].sum()
    totals['N'] = df.groupby(['cohort','arm']).size()
    totals['coverage'] = totals.executed/totals.N
    totals['accuracy_all'] = totals.correct/totals.N
    totals['accuracy_executed'] = totals.correct/totals.executed.clip(lower=1)
    write_rows('tool_guard_totals.csv',totals.reset_index())
    contrasts=[]
    for cohort in df.cohort.unique():
        families=table.loc[cohort]
        base=families.xs('learned',level='arm')
        for arm in ['context_rule','verified_fallback','verified_abstain']:
            candidate=families.xs(arm,level='arm')
            differences=(candidate.correct/candidate.N-base.correct/base.N).to_numpy()
            rng=np.random.default_rng(12433)
            boot=differences[rng.integers(len(base),size=(10000,len(base)))].mean(1)*100
            lo,hi=np.quantile(boot,[.025,.975])
            contrasts.append(dict(cohort=cohort,arm=arm,accuracy_delta_pp=100*differences.mean(),
                                  family_low=lo,family_high=hi))
    write_rows('tool_guard_contrasts.csv',contrasts)
    write_json('tool_guard_verification.json',dict(archived=len(old),source_disjoint=len(new),
               old_replayed_case_method_pairs=1200,heldout_families=len(FAMILIES),
               joint_training_and_test_source_ids=0))
    print('Tool experiments finished',len(old),len(new))


if __name__=='__main__':
    main()
