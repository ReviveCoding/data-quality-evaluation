"""Reconcile the 5% operating point from saved per-prompt decisions."""
import json
import numpy as np
import pandas as pd
from images import OUT
from policy import SEEDS

def check():
    rows=pd.read_csv(OUT/'xlam_60k_ledger_budget5.csv.gz')
    scores=pd.read_csv(OUT/'xlam_60k_policy.csv')
    stats=json.loads((OUT/'xlam_60k_integrity.json').read_text())
    slices=pd.read_csv(OUT/'xlam_60k_slices.csv')
    assert stats['source_rows']==stats['unique_source_ids']==60000
    assert len(scores)==144 and not scores.duplicated(['cohort','budget','seed','method']).any()
    reviewed=0
    for group,data in rows.groupby('cohort'):
        assert data.prompt_sha256.is_unique
        before=data.initial_error.to_numpy()
        assert before.sum()==stats[group+'_injected']
        for seed in SEEDS:
            for method in ['joint','two_stage','random_full_budget','uncertainty_full_budget','joint_review_only']:
                z=scores.query('cohort==@group and seed==@seed and method==@method and budget==0.05').iloc[0]
                after=data[f'{method}_{seed}_final_error'].to_numpy()
                act=data[f'{method}_{seed}_action'].to_numpy()
                assert int((before&~after).sum())==z.fixed
                assert int((~before&after).sum())==z.injected
                assert int(after.sum())==z.residual_errors
                assert (act==2).sum()==z.audit_queries and (act==3).sum()==z.review_queries
                assert int((act>=2).sum())==round(.05*len(data))
                cuts=slices.query('cohort==@group and seed==@seed and method==@method')
                assert cuts.rows.sum()==len(data) and cuts.after.sum()==after.sum()
                reviewed+=1
    assert stats['one_changed_typos']==stats['one_schema_rule_fixed']
    summary=dict(source_rows=stats['source_rows'],policy_conditions=len(scores),ledger_conditions_reconciled=reviewed,ledger_rows=len(rows),reference_budget_and_error_identity=True,source_pointer_verified=True)
    (OUT/'xlam_60k_verification.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':check()
