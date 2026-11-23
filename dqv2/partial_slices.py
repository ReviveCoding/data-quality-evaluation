"""Post-commit reliability and randomized purchase diagnostics. No results are used for fitting."""
import json
import numpy as np
import pandas as pd
from partial_targets import OUT, DIGEST, PLAN, bank, outcome_value, target_path, atomic_json
from images import human


def ratio_draw(numerator,denominator,groups,seed):
    # Joint multinomial group resampling and independent matched audit-seed resampling.
    x=np.asarray(numerator).T
    y=np.asarray(denominator).T
    _,inv=np.unique(groups,return_inverse=True)
    k=x.shape[1]
    table=np.zeros((inv.max()+1,2*k))
    np.add.at(table,inv,np.column_stack((x,y)))
    patterns,counts=np.unique(table,axis=0,return_counts=True)
    rng=np.random.default_rng(seed)
    reps=PLAN["paired_reps"]
    estimates=[]
    for start in range(0,reps,100):
        b=min(100,reps-start)
        weights=rng.multinomial(k,np.full(k,1/k),size=b)
        drawn=rng.multinomial(len(table),counts/len(table),size=b)@patterns
        denom=(drawn[:,k:]*weights).sum(1)
        estimates.extend(((drawn[:,:k]*weights).sum(1)/np.maximum(1,denom))[denom>0])
    return dict(value=float(x.sum()/y.sum()),low=float(np.quantile(estimates,.025)),high=float(np.quantile(estimates,.975)))


def score():
    tables=[]
    summary={}
    for n in PLAN["datasets"]:
        d=bank(n)
        ids=d["ids"]
        truth=human(n)["clean_label"][ids]
        states=np.column_stack([d[k]==truth for k in ("y","c","next1","next2")])
        events=np.column_stack((states[:,1]|states[:,2],states[:,1:].any(1),states[:,:3].any(1),~states[:,0]))
        no=np.zeros(len(ids),bool)
        numerator=[]; denom=[]; gain_rows=[]; random_rows=[]
        swap_records=[]
        for a in PLAN["audits"]:
            with np.load(target_path(n,a,"uncertainty")) as p:
                assert p["protocol"].item()==DIGEST
                focus=p["focal"];sel=p["choice"];r=p["r"];initial=p["audit"];explore=p["explore"]
            valid=focus&(sel<4)
            hit=np.column_stack((events,no))[np.arange(len(sel)),sel]
            numerator.append(hit&valid);denom.append(valid)
            for j in range(4):
                active=focus&(sel==j)
                tables.append(dict(classes=n,audit=a,axis="set",bin=j,rows=int(active.sum()),
                    hits=int(hit[active].sum()),expected=float(r[active].sum())))
            quartile=np.digitize(d["x"][:,3],np.quantile(d["x"][focus,3],[.25,.5,.75]))
            for j in range(4):
                active=valid&(quartile==j)
                tables.append(dict(classes=n,audit=a,axis="focal_margin_quartile",bin=j,
                    rows=int(active.sum()),hits=int(hit[active].sum()),expected=float(r[active].sum())))
            with np.load(OUT/f"purchased_{n}_{a}.npz") as p:
                assert p["protocol"].item()==DIGEST and p["probability"].item()==len(explore)/(len(ids)-len(initial))
                np.testing.assert_array_equal(p["explore"],explore)
                before,after=p["before"],p["after"]
                np.testing.assert_array_equal(p["after"],sel[explore])
                np.testing.assert_allclose(p["r_after"],r[explore])
                realized=outcome_value(after,events[explore],n)-outcome_value(before,events[explore],n)
                audit_obs=outcome_value(p["audit_after"],events[initial],n)-outcome_value(p["audit_before"],events[initial],n)
                np.testing.assert_allclose(audit_obs,p["audit_realized_gain"])
            changed=before!=after
            sizes=np.array([2,3,3,n-1,n])
            widths=sizes[after]-sizes[before]
            gain=np.zeros(len(ids));gain[explore]=realized
            observed=no.copy();observed[explore]=True
            gain_rows.append(gain);random_rows.append(observed)
            swap_records.append(dict(classes=n,audit=a,n=len(explore),eligible=len(ids)-len(initial),
                conditional_inclusion=len(explore)/(len(ids)-len(initial)),positive=int((realized>0).sum()),
                negative=int((realized<0).sum()),changed=int(changed.sum()),smaller=int((widths<0).sum()),
                larger=int((widths>0).sum()),equal_size_better=int(((widths==0)&(realized>0)).sum()),
                equal_size_worse=int(((widths==0)&(realized<0)).sum()),realized_gain=float(realized.sum()),
                oof_audit_gain=float(audit_obs.mean())))
        item=dict(focal_coverage=ratio_draw(numerator,denom,d["groups"],232024),
            random_explore_gain=ratio_draw(gain_rows,random_rows,d["groups"],232025),
            unique_supervised=int(np.any(denom,axis=0).sum()),random_exploration=swap_records)
        summary[str(n)]=item
    pdf=OUT/"calibration_slices.csv"
    tmp=pdf.with_suffix(".pending")
    pd.DataFrame(tables).to_csv(tmp,index=False);tmp.replace(pdf)
    atomic_json(OUT/"purchased_diagnostics.json",dict(protocol=DIGEST,results=summary))
    print(json.dumps(summary))


if __name__=="__main__": score()
