"""Replay two exploratory comparisons on the eight archived CIFAR audit samples."""
import pickle
from zipfile import ZipFile

import numpy as np
import pandas as pd

from exchange_common import BASE, NEW, OUT, check_protocol, paired_interval, write_rows
from routing import Gold, acquire, decide, prepare, select


def match_edit_volume(data, archive, seed, original_key, target_count, classes):
    """Keep the highest gain edits from the unit-penalty policy at the alternative's volume."""
    actions = archive[original_key + '_act']
    prior = archive[original_key + '_out']
    paid = np.flatnonzero(actions >= 2)
    # The archived policy saw the reference only on audited or reviewed rows.
    members = np.zeros((len(prior), classes), dtype=bool)
    members[paid, prior[paid]] = True
    reference = Gold(members)
    used = archive[original_key + '_used']
    extra = np.full_like(data['high'], np.nan)
    extra[used] = data['high'][used]
    visible = dict(data, high=extra)
    policy = prepare(visible, reference, seed, damage=1., compute_gain=False)
    np.testing.assert_array_equal(policy['a'], np.flatnonzero(actions == 2))
    selected, _ = acquire(visible, policy, 'uncertain', 100)
    np.testing.assert_array_equal(np.sort(selected), np.flatnonzero(used))
    replay = decide(visible, reference, policy, selected)
    np.testing.assert_array_equal(replay['act'], actions)
    np.testing.assert_array_equal(replay['out'], prior)
    automatic = np.flatnonzero(actions == 1)
    assert target_count <= len(automatic)
    retained = select(automatic, replay['u'], target_count)
    matched = prior.copy()
    matched[automatic] = data['y'][automatic]
    matched[retained] = prior[retained]
    assert np.count_nonzero((matched != data['y']) & (actions < 2)) == target_count
    return matched


def evaluate(classes, original_counts):
    with np.load(BASE / 'cache' / f'v2_{classes}.npz') as source:
        data = {k: source[k] for k in ('ids', 'x', 'y', 'c', 'groups', 'high')}
    with ZipFile(BASE.parent / 'audit' / 'data' / f'CIFAR-{classes}_human.pt') as source:
        item, = (name for name in source.namelist() if name.endswith('/data.pkl'))
        annotations = pickle.loads(source.read(item))
    truth = np.asarray(annotations['clean_label'])[data['ids']]
    initial = data['y'] == truth
    contrasts = [('weight_2', 'matched_weight_1'), ('review_reallocation', 'global_gain')]
    deltas = {pair: [] for pair in contrasts}
    rows = []
    unit, double = ('A_other_cost', 'A') if classes == 10 else ('A', 'A_other_cost')
    arms = {'weight_1': unit, 'weight_2': double, 'review_reallocation': 'C', 'global_gain': 'G'}
    with np.load(OUT / f'exchange_decisions_{classes}.npz') as archive:
        np.testing.assert_array_equal(archive['initial_correct'], initial)
        np.testing.assert_array_equal(archive['group'], data['groups'])
        for seed in NEW:
            outputs, auto_counts, budgets = {}, {}, {}
            for name, arm in arms.items():
                key = f's{seed}_{arm}'
                actions = archive[key + '_act']
                outputs[name] = archive[key + '_out']
                auto_counts[name] = int((actions == 1).sum())
                budgets[name] = (int((actions >= 2).sum()), int(archive[key + '_used'].sum()))
            assert len(set(budgets.values())) == 1
            reviews, calls = budgets['weight_1']
            count = auto_counts['weight_2']
            outputs['matched_weight_1'] = match_edit_volume(
                data, archive, seed, f's{seed}_{unit}', count, classes)
            auto_counts['matched_weight_1'] = count
            correct = {name: labels == truth for name, labels in outputs.items()}
            for name, ok in correct.items():
                fixed = int((~initial & ok).sum())
                harmed = int((initial & ~ok).sum())
                if name in arms:
                    previous = original_counts.loc[(classes, seed, arms[name])]
                    assert (fixed, harmed) == (previous.fixed, previous.harmed)
                rows.append(dict(classes=classes, seed=seed, policy=name, images=len(truth),
                                 initial_correct=int(initial.sum()), review_queries=reviews,
                                 model_calls=calls, automatic_edits=auto_counts[name], fixed=fixed,
                                 harmed=harmed, net_per_1000=1000*(fixed-harmed)/len(truth),
                                 harm_per_1000=1000*harmed/initial.sum()))
            for left, right in contrasts:
                deltas[left, right].append(correct[left].astype('i1') - correct[right].astype('i1'))
    summary = []
    for (left, right), differences in deltas.items():
        result = paired_interval(differences, initial, data['groups'])
        summary.append(dict(classes=classes, left=left, right=right, seeds=len(NEW),
                            **{k: result[k] for k in ('net', 'net_lo', 'net_hi', 'harm', 'harm_lo', 'harm_hi')}))
    return rows, summary


if __name__ == '__main__':
    check_protocol()
    original = pd.read_csv(OUT / 'exchange_counts.csv').set_index(['classes', 'seed', 'arm'])
    counts, summaries = [], []
    for classes in (10, 100):
        rows, summary = evaluate(classes, original)
        counts.extend(rows)
        summaries.extend(summary)
    write_rows('posthoc_policy_counts.csv', counts)
    write_rows('posthoc_contrasts.csv', summaries)
