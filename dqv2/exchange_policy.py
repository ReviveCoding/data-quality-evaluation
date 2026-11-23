"""Evaluate local and batch-valued one-for-one exchanges at fixed audit and inference budgets."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from development import load_cifar
from exchange_common import BASE, OUT, OLD, NEW, check_protocol, paired_interval, write_rows
from openimages_policy import BudgetedReference
from routing import acquire, action_values, decide, posterior, prepare, select, summary


def automatic(gain, state, damage):
    return np.where(gain > 0, (state == 1).astype(float) - damage*(state == 0), 0.)


def fold_examples(cheap, costly, state, train, test, damage, n_review, n_model):
    x0, x1 = cheap[test], costly[test]
    p0 = posterior(cheap[train], x0, state[train], False, 'joint')
    p1 = posterior(costly[train], x1, state[train], False, 'joint')
    u0, r0 = action_values(p0, damage)
    u1, r1 = action_values(p1, damage)
    order = np.argsort(-r0, kind='stable')
    chosen = order[:n_model]
    use = np.zeros(len(test), dtype=bool)
    use[chosen] = True
    paid = np.isin(state[test], [1, 2]).astype(float)
    auto0 = automatic(u0, state[test], damage)
    auto1 = automatic(u1, state[test], damage)
    base_auto = np.where(use, auto1, auto0)
    base_rank = np.where(use, r1, r0)
    review = np.argsort(-base_rank, kind='stable')[:n_review]
    boundary_id = review[-1]
    price = base_rank[boundary_id]
    base_total = base_auto.sum() + (paid[review]-base_auto[review]).sum()
    i = np.arange(len(test))
    def local_values(rank, auto):
        reviewed = (rank > price) | ((rank == price) & (i <= boundary_id))
        return np.where(reviewed, paid-price, auto)
    margin = local_values(r1, auto1)-local_values(r0, auto0)
    width = min(4, n_model, len(test)-n_model)
    rows, local, batch = [], [], []
    for outgoing in order[n_model-width:n_model]:
        for incoming in order[n_model:n_model+width]:
            updated_rank, updated_auto = base_rank.copy(), base_auto.copy()
            updated_rank[outgoing], updated_rank[incoming] = r0[outgoing], r1[incoming]
            updated_auto[outgoing], updated_auto[incoming] = auto0[outgoing], auto1[incoming]
            selected = np.argsort(-updated_rank, kind='stable')[:n_review]
            total = updated_auto.sum() + (paid[selected]-updated_auto[selected]).sum()
            rows.append(x0[incoming]-x0[outgoing])
            local.append(margin[incoming]-margin[outgoing])
            batch.append(total-base_total)
    return np.asarray(rows), np.column_stack([local, batch])


def fit_exchanges(x, high, state, groups, seed, damage, review_rate, model_rate):
    scaler = StandardScaler().fit(x)
    inputs = np.column_stack([x, high])
    splits = GroupKFold(5, shuffle=True, random_state=202+seed)
    features, labels = [], []
    positive_folds = np.zeros(2, int)
    for train, test in splits.split(x, groups=groups):
        n_review = max(1, round(review_rate*len(test)))
        n_model = max(1, round(model_rate*len(test)))
        differences, target = fold_examples(x, inputs, state, train, test, damage, n_review, n_model)
        features.append(differences/scaler.scale_)
        labels.append(target)
        positive_folds += (target>1e-10).any(axis=0)
    target = np.vstack(labels)
    model = Ridge(alpha=100., fit_intercept=False).fit(np.vstack(features), target)
    return scaler, model.coef_, positive_folds, (target>1e-10).sum(axis=0), len(target)


def ranked_swaps(w, x, models):
    scaler, coefficients, support, positives, num_pairs = models
    initial = np.r_[w['a'], w['explore']]
    candidate = np.setdiff1d(w['pool'], w['explore'])
    ranked = select(candidate, w['r'], len(candidate))
    k = w['M']-len(initial)
    width = min(round(.25*k), k, len(ranked)-k)
    maximum = max(1, round(.10*k))
    before, after = ranked[k-width:k], ranked[k:k+width]
    base = np.r_[initial, ranked[:k]]
    features = scaler.transform(x)
    swaps = {}
    info = {}
    for j, arm in enumerate(['B', 'C']):
        score = features @ coefficients[j]
        drop = before[np.argsort(score[before], kind='stable')[:maximum]]
        add = after[np.argsort(-score[after], kind='stable')[:maximum]]
        count = int((score[add]-score[drop]>1e-10).sum()) if support[j]>=2 else 0
        swaps[arm] = drop, add, count
        info[arm] = dict(positive_folds=int(support[j]), positive_training_pairs=int(positives[j]),
                         training_pairs=num_pairs, ranked_slots=k, swap_cap=maximum)
    plans = {'A': base}
    matched = min(swaps['B'][2], swaps['C'][2])
    for arm,(drop, add, count) in swaps.items():
        for suffix, limit in [('',count), ('_matched',matched), ('_forced',maximum)]:
            plans[arm+suffix] = np.r_[base[~np.isin(base, drop[:limit])], add[:limit]]
    assert all(len(np.unique(v))==w['M'] and np.isin(initial,v).all() for v in plans.values())
    return plans, info


def evaluate_cohort(n):
    data, reference = load_cifar(n)
    size = len(data['y'])
    ids = np.arange(size)
    initial = reference.at(ids, data['y'])
    damage = 2. if n==10 else 1.
    saved = dict(id=data['ids'], group=data['groups'], initial_correct=initial)
    counts, logits = [], {}
    for seed in OLD+NEW:
        audit = np.sort(np.random.default_rng(seed).choice(size, 250, replace=False))
        scoped = dict(data, high=np.full_like(data['high'], np.nan))
        scoped['high'][audit] = data['high'][audit]
        paid = BudgetedReference(reference, audit, round(.05*size))
        w = prepare(scoped, paid, seed, damage=damage)
        af = w['af']
        fits = fit_exchanges(data['x'][af], scoped['high'][af], w['st'], data['groups'][af],
                             seed, damage, (w['H']-len(audit))/len(w['pool']),
                             (w['M']-len(audit))/len(w['pool']))
        plans, details = ranked_swaps(w, data['x'], fits)
        baseline, _ = acquire(scoped, w, 'uncertain', 100)
        assert np.array_equal(plans['A'], baseline)
        plans['G'], _ = acquire(scoped, w, 'gain', 100)
        alt_damage = 1. if damage == 2. else 2.
        alt = prepare(scoped, paid, seed, damage=alt_damage, compute_gain=False)
        plans['A_other_cost'], _ = acquire(scoped, alt, 'uncertain', 100)
        for arm, selection in plans.items():
            weights = alt if arm=='A_other_cost' else w
            scoped = dict(data, high=np.full_like(data['high'], np.nan))
            scoped['high'][selection] = data['high'][selection]
            ledger = BudgetedReference(reference, audit, w['H'])
            run = decide(scoped, ledger, weights, selection)
            measure = summary(data, reference, run)
            assert len(ledger.reviewed)==w['H'] and measure['extra']==w['M']
            assert np.flatnonzero(run['act']>=2).tolist()==sorted(ledger.reviewed)
            correct = reference.at(ids, run['out'])
            key = f's{seed}_{arm}'
            saved[key+'_out'] = run['out'].astype(np.uint8)
            saved[key+'_used'] = run['used']
            saved[key+'_act'] = run['act']
            logits[(seed, arm)] = correct.astype(np.int8)
            main_arm = arm.split('_')[0]
            counts.append(dict(classes=n, seed=seed, cohort='new' if seed in NEW else 'archived_seed',
                               arm=arm, damage_weight=weights['damage'],
                               exchanges=int(np.sum(run['used'] & ~np.isin(ids,baseline))),
                               **details.get(main_arm, {}), **measure))
            if seed in OLD and weights['damage']==1 and arm in ('A','A_other_cost','G'):
                old_name = 'gain' if arm=='G' else 'uncertain'
                expected = np.load(BASE/'cache'/f'trainlabels_{n}_{old_name}_{seed}.npy')
                assert np.array_equal(expected, run['out'])
            if seed==NEW[0] and arm in ('A','B','C'):
                shuffled = reference.members.copy()
                hidden = np.flatnonzero(run['act']<2)
                shuffled[hidden] = shuffled[np.random.default_rng(41).permutation(hidden)]
                hidden_ref = type(reference)(shuffled)
                duplicate = decide(scoped, BudgetedReference(hidden_ref, audit, w['H']), weights, selection)
                assert np.array_equal(duplicate['out'],run['out'])
        assert len(paid.reviewed)==0
    np.savez_compressed(OUT/f'exchange_decisions_{n}.npz', **saved)
    pairs = [('B','A'),('C','A'),('C','B'),('C_matched','B_matched'),('C_forced','B_forced'),
             ('G','A'),('A_other_cost','A')]
    estimates = []
    for label, seeds in [('new',NEW),('archived_seed',OLD)]:
        for left,right in pairs:
            delta = np.stack([logits[s,left]-logits[s,right] for s in seeds])
            estimates.append(dict(classes=n, cohort=label, left=left, right=right, seeds=len(seeds),
                                  **paired_interval(delta, initial, data['groups'])))
    return counts, estimates


if __name__ == '__main__':
    check_protocol()
    rows, pairs = [], []
    for classes in (10,100):
        records, contrasts = evaluate_cohort(classes)
        print(f'CIFAR-{classes}N finished, {len(records)} policy replays', flush=True)
        rows.extend(records)
        pairs.extend(contrasts)
    write_rows('exchange_counts.csv', rows)
    write_rows('exchange_contrasts.csv', pairs)
