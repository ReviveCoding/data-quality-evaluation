"""Count help and harm on the same rows for the frozen development policies."""
import pandas as pd
import numpy as np
from inference import cluster_interval
from development import OUT, SEEDS, load_cifar

def analyze():
    rows = []
    for n in (10, 100):
        data, gold = load_cifar(n)
        initial = gold.at(np.arange(len(data['ids'])), data['y'])
        ledger = pd.read_parquet(OUT / f'ledger_{n}.parquet')
        for left, right in [('uncertain_joint', 'random_joint'), ('gain_joint', 'uncertain_joint')]:
            def correct(arm):
                frame = ledger[ledger.method == arm].sort_values(['seed', 'id'])
                assert list(frame.seed.unique()) == list(SEEDS)
                return frame.final_correct.to_numpy().reshape(len(SEEDS), -1)
            a, b = correct(left), correct(right)
            wins, losses = a & ~b, b & ~a
            delta = wins.mean(0) - losses.mean(0)
            point, lo, hi = cluster_interval(delta, np.ones(len(initial)), data['groups'])
            rows.append(dict(classes=n,left=left,right=right,net=point,ci_low=lo,ci_high=hi,
                only_left_correct=wins.sum(1).mean(), only_right_correct=losses.sum(1).mean(),
                extra_corrections=((wins & ~initial).sum(1)-(losses & ~initial).sum(1)).mean(),
                extra_damage=((losses & initial).sum(1)-(wins & initial).sum(1)).mean()))
    pd.DataFrame(rows).to_csv(OUT / 'paired_outcomes.csv', index=False)

if __name__ == '__main__':
    analyze()
