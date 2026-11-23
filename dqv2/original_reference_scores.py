"""Compare completed v1 controls to both acquisition policies on identical archived predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from exchange_calibration import group_split

BASE=Path(__file__).resolve().parent
RESULTS=BASE/"results"
TR=RESULTS/"training"
RAW=BASE.parent/"audit/cache"


def statistics(za,zb,y,groups):
    assert za.shape==zb.shape and za.shape[0]==len(groups)==len(y)
    a=za.argmax(1)==y
    b=zb.argmax(1)==y
    delta=a.astype("int8")-b.astype("int8")
    _,inv,count=np.unique(groups,return_inverse=True,return_counts=True)
    grouped=np.column_stack((np.bincount(inv,weights=delta),count))
    cells,frequency=np.unique(grouped,axis=0,return_counts=True)
    rng=np.random.default_rng(7311)
    w=rng.multinomial(len(count),frequency/len(count),size=5000)@cells
    lo,hi=np.quantile(100*w[:,0]/w[:,1],[.025,.975])
    def nll(z):
        z=z.astype("float64")
        return float((logsumexp(z,axis=1)-z[np.arange(len(z)),y]).mean())
    return dict(N=len(y),reference_correct=int(b.sum()),policy_correct=int(a.sum()),
        policy_only=int(((a)&(~b)).sum()),reference_only=int(((b)&(~a)).sum()),
        delta_pp=float(delta.mean()*100),lo=float(lo),hi=float(hi),delta_nll=nll(za)-nll(zb))


def run(reference="v1"):
    rows=[]
    controls = ("uncertain", "gain") if reference == "v1" else ("v1", "uncertain", "gain")
    for p in sorted(TR.glob(f"*_{reference}_*.json")):
        ref=json.loads(p.read_text());n=ref["classes"]
        for arm in controls:
            opt = ref["optimization_seed"]
            candidates = (TR.glob(f"{n}_{arm}_*_{opt}.json") if reference == "raw"
                          else [TR/f"{n}_{arm}_{ref['audit']}_{opt}.json"])
            for other in sorted(candidates):
                if not other.exists(): continue
                meta=json.loads(other.read_text())
                assert ref["epochs"]==meta["epochs"]==30
                for split,suffix in [(f"CIFAR-{n}",".npz")]+([("CIFAR-10.1",".cifar101.npz")] if n==10 else []):
                    xp=TR/(other.stem+suffix);bp=TR/(p.stem+suffix)
                    if not xp.exists() or not bp.exists():continue
                    ext=split=="CIFAR-10.1"
                    with np.load(xp) as x,np.load(bp) as y:
                        ix=x["idx"];np.testing.assert_array_equal(ix,y["idx"])
                        dims="logits" if ext else "test"
                        target=np.load(BASE/"cache/cifar10.1_v6_labels.npy" if ext else RAW/f"test{n}.npy")[ix]
                        groups=ix if ext else group_split(n)[0]
                        stat=statistics(x[dims],y[dims],target,groups)
                    np.testing.assert_allclose(stat["delta_pp"],100*(stat["policy_only"]-stat["reference_only"])/stat["N"],atol=1e-10)
                    rows.append(dict(split=split,classes=n,audit=meta["audit"],opt=opt,
                        policy=arm,reference=reference,**stat))
    dest=RESULTS/f"original_{reference}_paired_checks.csv"
    if rows:
        tmp=dest.with_suffix(".pending")
        pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(dest)
    return len(rows)


def verify_first_raw_intervals():
    source=RESULTS/"original_raw_paired_checks.csv"
    if not source.exists():
        return
    table=pd.read_csv(source)
    checks=[]
    for r in table[(table.audit==17)&(table.opt==11)].itertuples(index=False):
        external=r.split=="CIFAR-10.1"
        suffix=".cifar101.npz" if external else ".npz"
        key="logits" if external else "test"
        with np.load(TR/(f"{r.classes}_raw_0_11"+suffix)) as base, np.load(TR/(f"{r.classes}_{r.policy}_17_11"+suffix)) as arm:
            ids=base["idx"]
            np.testing.assert_array_equal(ids,arm["idx"])
            y=np.load(BASE/"cache/cifar10.1_v6_labels.npy" if external else RAW/f"test{r.classes}.npy")[ids]
            difference=(arm[key].argmax(1)==y).astype(int)-(base[key].argmax(1)==y).astype(int)
        groups=ids if external else group_split(r.classes)[0]
        _,membership=np.unique(groups,return_inverse=True)
        totals=np.bincount(membership,weights=difference)
        sizes=np.bincount(membership)
        np.testing.assert_allclose(100*totals.sum()/sizes.sum(),r.delta_pp,atol=1e-12)
        rng=np.random.default_rng(26911)
        draws=[]
        for _ in range(100):
            sample=rng.integers(len(sizes),size=(40,len(sizes)))
            draws.extend(100*totals[sample].sum(1)/sizes[sample].sum(1))
        low,high=np.quantile(draws,[.025,.975])
        checks.append(dict(split=r.split,policy=r.policy,replicates=len(draws),low=low,high=high,
                           max_endpoint_difference_pp=max(abs(low-r.lo),abs(high-r.hi))))
    if checks:
        path=RESULTS/"original_raw_interval_verification.csv"
        temp=path.with_suffix(".pending")
        pd.DataFrame(checks).to_csv(temp,index=False)
        temp.replace(path)


if __name__=="__main__":
    for reference in ("v1", "raw"):
        print("Matched comparisons",reference,run(reference))
    verify_first_raw_intervals()
