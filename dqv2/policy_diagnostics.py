"""Recount the frozen policy disagreements and the first matched 30-epoch fits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import hypergeom


BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'
ARMS = ['gain_joint', 'uncertain_joint']


def routing_counts(classes):
    ledger = pd.read_parquet(RESULTS / f'ledger_{classes}.parquet',
                             filters=[('method', 'in', ARMS)])
    result = []
    for seed, records in ledger.groupby('seed'):
        gain, baseline = [records.loc[records.method == arm].set_index('id').sort_index()
                          for arm in ARMS]
        assert gain.index.is_unique and gain.index.equals(baseline.index)
        assert gain.eligible.all() and baseline.eligible.all()
        wrong = ~gain.initial_correct
        assert wrong.equals(~baseline.initial_correct)
        audit = gain.action == 2
        assert audit.equals(baseline.action == 2)
        assert gain.random_exploration.equals(baseline.random_exploration)
        shared_by_design = audit | gain.random_exploration
        g, b = gain.model_used, baseline.model_used
        assert (g & b)[shared_by_design].all() and g.sum() == b.sum()
        review_delta = (wrong & (gain.action == 3)).sum() - (wrong & (baseline.action == 3)).sum()
        auto_delta = (wrong & gain.final_correct & (gain.action == 1)).sum() - (
            wrong & baseline.final_correct & (baseline.action == 1)).sum()
        harm_delta = (~wrong & ~gain.final_correct).sum() - (~wrong & ~baseline.final_correct).sum()
        net_delta = gain.final_correct.sum() - baseline.final_correct.sum()
        assert review_delta + auto_delta - harm_delta == net_delta
        row = dict(classes=classes, seed=seed, images=len(gain), purchased=g.sum(),
                   shared_by_design=shared_by_design.sum(), ranked_budget=(g & ~shared_by_design).sum(),
                   ranked_overlap=(g & b & ~shared_by_design).sum(), only_gain=(g & ~b).sum(),
                   only_baseline=(b & ~g).sum(), wrong_only_gain=(wrong & g & ~b).sum(),
                   wrong_only_baseline=(wrong & b & ~g).sum(), review_fixes_delta=review_delta,
                   auto_fixes_delta=auto_delta, harms_delta=harm_delta, net_count_delta=net_delta)
        result.append({key: int(value) for key, value in row.items()})
    return result


def budget_checks():
    grid = pd.read_csv(RESULTS / 'budget_risk_grid.csv')
    matched = grid[(grid['head'] == 'joint') & (grid.lambda_harm == 1) &
                   grid.route.isin(['gain', 'uncertain'])]
    columns = ['classes', 'hr', 'mr']
    pairs = matched.pivot(index=columns + ['seed'], columns='route', values='net')
    assert pairs.notna().all().all() and (pairs.groupby(columns).size() == 3).all()
    delta = (pairs.gain - pairs.uncertain).groupby(columns).mean().rename('gain_minus_uncertain')
    return delta.reset_index().to_dict('records')


def check_intervals(classes):
    columns = ['id', 'group', 'seed', 'initial_correct', 'final_correct', 'method']
    ledger = pd.read_parquet(RESULTS/f'ledger_{classes}.parquet', columns=columns,
                             filters=[('method', 'in', ARMS)])
    paired = ledger.pivot(index=['group', 'id', 'initial_correct', 'seed'],
                          columns='method', values='final_correct').astype(int)
    by_image = (paired.gain_joint-paired.uncertain_joint).groupby(['group', 'id', 'initial_correct'])
    assert (by_image.size() == 3).all()
    data = by_image.sum().rename('difference').reset_index()
    archived = pd.read_csv(RESULTS/'paired_cifar.csv')
    archived = archived[(archived.classes == classes) &
                        (archived.comparison == 'gain_joint vs uncertain_joint')].set_index('measure')
    checks = []
    for measure in ['net', 'harm']:
        weight = np.ones(len(data), dtype=int) if measure == 'net' else data.initial_correct.astype(int)
        numerator = data.difference if measure == 'net' else -data.difference*weight
        grouped = pd.DataFrame(dict(numerator=numerator, denominator=3*weight)).groupby(data.group).sum()
        pairs, frequencies = np.unique(grouped.to_numpy(), axis=0, return_counts=True)
        draws = np.random.default_rng(20261121).multinomial(len(grouped), frequencies/len(grouped), size=10000)
        totals = draws @ pairs
        low, high = np.quantile(1000*totals[:, 0]/totals[:, 1], [.025, .975])
        point = 1000*grouped.numerator.sum()/grouped.denominator.sum()
        ref = archived.loc[measure]
        assert np.isclose(point, ref.delta)
        checks.append(dict(classes=classes, measure=measure, estimate=float(point),
                           new_low=float(low), new_high=float(high),
                           recorded_low=float(ref.lo), recorded_high=float(ref.hi)))
    return checks


def classification_case():
    fits = {'raw': '10_raw_0_11', 'uncertain': '10_uncertain_17_11', 'gain': '10_gain_17_11'}
    train = RESULTS / 'training'
    calibration, contrasts = [], []
    for split, suffix, key, reference, eligible in [
        ('CIFAR-10', '.npz', 'test', BASE.parent/'audit/cache/test10.npy', 'eligible_test_10.npy'),
        ('CIFAR-10.1', '.cifar101.npz', 'logits', BASE/'cache/cifar10.1_v6_labels.npy', 'cifar101_eligible.npy')
    ]:
        correct = {}
        ids = np.load(BASE/'cache'/eligible)
        assert len(ids) == len(np.unique(ids))
        labels = np.load(reference)[ids]
        for name, tag in fits.items():
            assert json.loads((train/(tag+'.json')).read_text())['epochs'] == 30
            with np.load(train/(tag+suffix)) as z:
                assert np.array_equal(ids, z['idx'])
                probabilities = softmax(z[key].astype(np.float64), axis=1)
            confidence = probabilities.max(axis=1)
            ok = probabilities.argmax(axis=1) == labels
            correct[name] = ok
            bins = np.minimum((15 * confidence).astype(int), 14)
            gaps = np.bincount(bins, weights=confidence-ok, minlength=15)
            calibration.append(dict(split=split, fit=tag, images=len(ok), correct=int(ok.sum()),
                                    mean_confidence=float(confidence.mean()),
                                    ece_15=float(abs(gaps).sum()/len(ok)),
                                    errors_at_least_90_confidence=int((~ok & (confidence >= .9)).sum())))
        for left, right in [('uncertain', 'raw'), ('gain', 'raw'), ('gain', 'uncertain')]:
            a, b = correct[left], correct[right]
            values, counts = np.unique(a.astype(int)-b.astype(int), return_counts=True)
            rng = np.random.default_rng(1317)
            samples = rng.multinomial(len(a), counts/len(a), size=10000) @ values
            low, high = np.quantile(100*samples/len(a), [.025, .975])
            contrasts.append(dict(split=split, left=left, right=right, left_only=int((a & ~b).sum()),
                                  right_only=int((b & ~a).sum()), delta_pp=float(100*(a.mean()-b.mean())),
                                  image_low_pp=float(low), image_high_pp=float(high)))
    return calibration, contrasts


def rare_error_audits():
    rows = []
    for dataset, path in [('CIFAR-10H', 'alternative_datasets/cifar10h_policy_counts.csv'),
                          ('Open Images', 'openimages_policy/policy_counts.csv')]:
        counts = pd.read_csv(RESULTS / path)
        params = counts[['N', 'initial_correct', 'audit']].drop_duplicates()
        assert len(params) == 1
        n, initial_correct, audit = map(int, params.iloc[0])
        errors = n-initial_correct
        rows.append(dict(dataset=dataset, images=n, errors=errors, audit=audit,
                         probability_zero=float(hypergeom.pmf(0, n, errors, audit))))
    return rows


def tool_harm():
    data = pd.read_csv(RESULTS / 'tool_fixture_rows.csv')
    learned = data[data.method == 'learned_same_signals'].copy()
    learned['harm'] = learned.original_ok & ~learned.final_ok
    totals = learned.groupby('family')[['original_ok', 'final_ok', 'harm', 'unexpected_state']].sum()
    return totals.reset_index().to_dict('records')


def main():
    calibration, contrasts = classification_case()
    counts = routing_counts(10) + routing_counts(100)
    for n in (10, 100):
        subset = [r for r in counts if r['classes'] == n]
        row = pd.read_csv(RESULTS/'paired_outcomes.csv').query(
            'classes == @n and left == "gain_joint" and right == "uncertain_joint"').iloc[0]
        assert np.isclose(np.mean([1000*r['net_count_delta']/r['images'] for r in subset]), row.net)
    result = dict(routing=counts, budgets=budget_checks(), calibration=calibration, pairs=contrasts,
                  interval_recheck=check_intervals(10)+check_intervals(100),
                  rare_audits=rare_error_audits(), tool_families=tool_harm())
    folder = RESULTS/'failure_analysis'
    folder.mkdir(exist_ok=True)
    destination = folder/'recounts.json'
    temp = destination.with_suffix('.pending')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temp.replace(destination)


if __name__ == '__main__':
    main()
