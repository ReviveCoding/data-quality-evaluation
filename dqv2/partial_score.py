"""Independent hard-label and classification scoring after immutable policy / prediction commits."""
import argparse
import fcntl
import hashlib
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from contrast_index import index_outputs
from exchange_calibration import group_split
from exchange_common import paired_interval
from partial_fit import expected_prediction, grid, stage
from partial_models import CACHE, RAW, filesha
from partial_targets import BASE, OUT, DIGEST, PLAN, ROUTES, atomic_json, bank, target_path
from images import human


def csv(name,rows):
    dest=OUT/name
    tmp=dest.with_suffix(".pending")
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest)


def score_routes():
    records=[]
    contrasts=[]
    for n in PLAN["datasets"]:
        d=bank(n)
        truth=human(n)["clean_label"][d["ids"]]
        correct=d["y"]==truth
        diffs={r:[] for r in ROUTES[1:]}
        for a in PLAN["audits"]:
            with np.load(target_path(n,a,"uncertainty")) as b:
                base_ok=b["out"]==truth
                base_paid=b["used"]
                base_reviews=b["act"]>=2
            for route in ROUTES:
                with np.load(target_path(n,a,route)) as p:
                    assert p["protocol"].item()==DIGEST
                    np.testing.assert_array_equal(p["ids"],d["ids"])
                    act,out,used,focal,choice,r=(p[k] for k in ("act","out","used","focal","choice","r"))
                reviewed=act>=2
                assert reviewed.sum()==round(.05*len(correct)) and used.sum()==round(.10*len(correct))
                ok=out==truth
                fix=(~correct)&ok
                harm=correct&(~ok)
                assert np.array_equal(ok.astype(int)-correct.astype(int),fix.astype(int)-harm.astype(int))
                events=np.column_stack((
                    (truth==d["c"])|(truth==d["next1"]),
                    (truth==d["c"])|(truth==d["next1"])|(truth==d["next2"]),
                    (truth==d["y"])|(truth==d["c"])|(truth==d["next1"]),truth!=d["y"],
                    np.zeros(len(truth),bool)))
                valid=focal&(choice<4)
                hits=events[np.arange(len(truth)),choice]
                sizes=np.array([2,3,3,n-1,0])[choice]
                row=dict(classes=n,audit=a,route=route,N=len(correct),reviewed=int(reviewed.sum()),
                    used=int(used.sum()),swaps=int((used&~base_paid).sum()),review_swaps=int((reviewed&~base_reviews).sum()),
                    auto=int((act==1).sum()),fixes=int(fix.sum()),harms=int(harm.sum()),net=int(fix.sum()-harm.sum()),
                    focal=int(focal.sum()),active=int(valid.sum()),covered=int((hits&valid).sum()),
                    coverage=float(hits[valid].mean()) if valid.any() else None,
                    predicted=float(r[valid].mean()) if valid.any() else None,
                    mean_set_size=float(sizes[valid].mean()) if valid.any() else None,
                    coverage_fixed3=int(events[focal,1].sum()))
                row.update({f"choice_{i}":int((focal&(choice==i)).sum()) for i in range(5)})
                records.append(row)
                if route!="uncertainty": diffs[route].append(ok.astype("int8")-base_ok.astype("int8"))
        for route,diff in diffs.items():
            m=paired_interval(diff,correct,d["groups"])
            contrasts.append(dict(classes=n,route=route,**{k:float(m[k]) for k in
                ("net","net_lo","net_hi","harm","harm_lo","harm_hi")}))
    csv("route_scores.csv",records)
    csv("route_paired.csv",contrasts)


def measure(raw,y,T):
    scaled=raw.astype("float64")/T
    logp=scaled-logsumexp(scaled,axis=1,keepdims=True)
    probs=np.exp(logp)
    pos=np.arange(len(y))
    pred=raw.argmax(1)
    ok=(pred==y)
    nll=-logp[pos,y]
    brier=(probs*probs).sum(1)-2*probs[pos,y]+1
    assert np.array_equal(pred,probs.argmax(1))
    auc_check=-np.log(probs[pos,y].clip(1e-295)).mean()
    assert np.abs(auc_check-nll.mean())<1e-8
    return ok,nll,brier


def score_one(kind,meta):
    item=expected_prediction(kind,meta)
    assert meta["protocol"]==DIGEST and meta["epochs"]==(8 if kind=="frozen" else 30)
    assert filesha(item)==meta["prediction_sha256"]
    n=meta["classes"]
    g,cal=group_split(n)
    with np.load(item) as z:
        idx,logits=z["idx"],z["test"]
        np.testing.assert_array_equal(idx,np.load(CACHE/f"eligible_test_{n}.npy"))
        assert logits.shape==(len(idx),n) and np.isfinite(logits).all()
        y=np.load(RAW/f"test{n}.npy")[idx]
        hold=logits[cal].astype("float64")
        def objective(t):
            values=hold/np.exp(t)
            return float(np.mean(logsumexp(values,axis=1)-values[np.arange(len(hold)),y[cal]]))
        ft=minimize_scalar(objective,bounds=(np.log(.05),np.log(30)),method="bounded")
        assert ft.success and ft.fun<=objective(0)+1e-8
        T=float(np.exp(ft.x))
        tables=[(f"CIFAR-{n}",logits,y,g,~cal)]
        if n==10:
            ext=z["extidx"]
            np.testing.assert_array_equal(ext,np.load(CACHE/"cifar101_eligible.npy"))
            assert z["ext"].shape==(len(ext),n)
            tables.append(("CIFAR-10.1",z["ext"],np.load(CACHE/"cifar10.1_v6_labels.npy")[ext],
                ext,np.ones(len(ext),bool)))
        rows=[]
        outputs={}
        for label,raw,target,groups,evaluate in tables:
            ok,n0,b0=measure(raw,target,1.)
            ok_t,n1,b1=measure(raw[evaluate],target[evaluate],T)
            assert np.array_equal(ok[evaluate],ok_t)
            recalls=[float(ok[target==cl].mean()) for cl in np.unique(target)]
            rows.append(dict(kind=kind,classes=n,audit=meta["audit"],arm=meta["arm"],opt=meta["opt"],
                split=label,N=len(ok),correct=int(ok.sum()),accuracy=float(ok.mean()),macro_recall=np.mean(recalls),
                calibration=int(cal.sum()),evaluation_nll=int(evaluate.sum()),temperature=T,
                nll_raw=float(n0[evaluate].mean()),nll_scaled=float(n1.mean()),
                brier_raw=float(b0[evaluate].mean()),brier_scaled=float(b1.mean()),
                prediction=meta["prediction"],shared=meta["shared_from"]))
            outputs[label]=(ok,groups,groups[evaluate],n0[evaluate],n1)
    return rows,outputs


def crossed(delta,keys,groups,seed):
    """Crossed optimizer / audit / image group bootstrap within a rectangular paired grid."""
    all_a,all_o=sorted({k[0] for k in keys}),sorted({k[1] for k in keys})
    if len(keys)!=len(all_a)*len(all_o):
        return None
    D=np.stack([delta[(a,o)] for a in all_a for o in all_o]).astype(np.int16)
    _,inv=np.unique(groups,return_inverse=True)
    grouped=np.zeros((inv.max()+1,len(keys)+1),dtype=np.int32)
    np.add.at(grouped,inv,np.column_stack((D.T,np.ones(len(inv),np.int16))))
    cells,counts=np.unique(grouped,axis=0,return_counts=True)
    denominator=len(grouped)
    reps=PLAN["paired_reps"]
    A,O=len(all_a),len(all_o)
    out=np.empty(reps)
    rng=np.random.default_rng(seed)
    for i in range(0,reps,100):
        size=min(100,reps-i)
        s=rng.multinomial(denominator,counts/denominator,size=size)@cells
        wa=rng.multinomial(A,np.full(A,1/A),size=size)
        wo=rng.multinomial(O,np.full(O,1/O),size=size)
        out[i:i+size]=100*np.einsum("bao,ba,bo->b",s[:,:-1].reshape(size,A,O),wa,wo)/(A*O*s[:,-1])
    mean=D.mean()*100
    np.testing.assert_allclose(mean,np.mean([v.mean() for v in delta.values()])*100,atol=1e-9)
    return dict(diff_pp=float(mean),lo=float(np.quantile(out,.025)),hi=float(np.quantile(out,.975)),
        pairs=len(keys),audits=A,opts=O)


def contrasts(outputs, *, index=None):
    index = index_outputs(outputs) if index is None else index
    rows=[]
    for kind in ("frozen","resnet30"):
        for n in PLAN["datasets"]:
            for split in ([f"CIFAR-{n}","CIFAR-10.1"] if n==10 else [f"CIFAR-{n}"]):
                def compare(left,right):
                    L=index.get((kind,n,split,left), {})
                    R=index.get((kind,n,split,right), {})
                    keys=sorted(set(L)&set(R))
                    if not keys: return
                    delta={}
                    for key in keys:
                        np.testing.assert_array_equal(L[key][1],R[key][1])
                        delta[key]=L[key][0].astype("int8")-R[key][0].astype("int8")
                    m=crossed(delta,keys,L[keys[0]][1],PLAN["paired_seed"])
                    if m is None:
                        return
                    critical=kind=="resnet30" and n==100 and left=="adaptive" and right=="drop"
                    panel=set(keys)=={(a,o) for a in PLAN["deep_primary_audits"][str(n)] for o in PLAN["deep_primary_opts"]}
                    verdict=("pass" if m["diff_pp"]>=PLAN["practical_pp"] and m["lo"]>0 else "fail") if critical and panel else "pending" if critical else "exploratory"
                    rows.append(dict(kind=kind,classes=n,split=split,left=left,right=right,**m,decision=verdict))
                for right in ("drop","hard","teacher","fixed","set_one","apl_mae"):
                    compare("adaptive",right)
                compare("size_route","adaptive")
                compare("value_route","adaptive")
                compare("value_route","size_route")
    return rows


def likelihood_contrasts(outputs,pairs, *, index=None):
    index = index_outputs(outputs) if index is None else index
    rows=[]
    for contrast in pairs:
        if contrast["left"]!="adaptive" or contrast["right"] not in ("drop","hard"):
            continue
        prefix=contrast["kind"],contrast["classes"],contrast["split"]
        left=index[(*prefix, "adaptive")]
        right=index[(*prefix, contrast["right"])]
        keys=sorted(left.keys()&right.keys())
        axes=sorted({i for i,_ in keys}),sorted({i for _,i in keys})
        A,O=map(len,axes)
        groups=left[keys[0]][2]
        _,inv,count=np.unique(groups,return_inverse=True,return_counts=True)
        values=[]
        for key in keys:
            np.testing.assert_array_equal(left[key][2],right[key][2])
            values.extend([left[key][j]-right[key][j] for j in (3,4)])
        differences=np.stack(values)
        grouped=np.column_stack([np.bincount(inv,weights=x) for x in differences])
        rng=np.random.default_rng(PLAN["paired_seed"])
        draws=[]
        for start in range(0,PLAN["paired_reps"],64):
            b=min(64,PLAN["paired_reps"]-start)
            # Image groups, audit seeds, and optimizers are resampled on independent axes.
            w=rng.multinomial(len(count),np.full(len(count),1/len(count)),size=b).astype("float64")
            wa=rng.multinomial(A,np.full(A,1/A),size=b)
            wo=rng.multinomial(O,np.full(O,1/O),size=b)
            aggregate=(w@grouped).reshape(b,A,O,2)
            draws.append(np.einsum("baoj,ba,bo->bj",aggregate,wa,wo)/((w@count)*A*O)[:,None])
        highlow=np.quantile(np.vstack(draws),[.025,.975],axis=0)
        for j,scale in enumerate(("raw","scaled")):
            point=float(differences[j::2].mean())
            independent=np.mean([left[k][j+3].mean()-right[k][j+3].mean() for k in keys])
            np.testing.assert_allclose(point,independent,atol=1e-12)
            rows.append(dict(kind=prefix[0],classes=prefix[1],split=prefix[2],
                left="adaptive",right=contrast["right"],scale=scale,delta=point,
                lo=highlow[0,j],hi=highlow[1,j],N=len(groups),pairs=len(keys)))
    return rows


def run(force=False):
    assert (BASE/"results/external_lock.json").is_file()
    from frozen_archive import restore
    if not (OUT/"frozen").exists() or any(not expected_prediction("frozen",json.loads(p.read_text())).is_file() for p in stage("frozen").glob("*.json")):
        restore()
    if not (OUT/"route_paired.csv").exists(): score_routes()
    markers={kind:sorted(stage(kind).glob("*.json")) for kind in ("frozen","resnet30")}
    old=OUT/"score_status.json"
    inventory={kind:[p.stem for p in files] for kind,files in markers.items()}
    if not force and old.exists() and json.loads(old.read_text())["inventory"]==inventory and (OUT/"Results_KO.md").exists(): return
    rows,outputs=[],{}
    for kind,files in markers.items():
        cache={}
        for p in files:
            meta=json.loads(p.read_text())
            ident=(meta["prediction"],meta["prediction_sha256"])
            if ident not in cache: cache[ident]=score_one(kind,meta)
            base,items=cache[ident]
            for record in base: rows.append(dict(record,audit=meta["audit"],arm=meta["arm"],opt=meta["opt"],shared=meta["shared_from"]))
            for label,vals in items.items(): outputs[(kind,meta["classes"],label,meta["arm"],meta["audit"],meta["opt"])]=vals
    index=index_outputs(outputs)
    pairs=contrasts(outputs, index=index)
    likelihood=likelihood_contrasts(outputs,pairs, index=index)
    csv("classification_scores.csv",rows)
    csv("classification_paired.csv",pairs)
    csv("likelihood_paired.csv",likelihood)
    status=dict(protocol=DIGEST,as_of=datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
                inventory=inventory,conditions={k:len(v) for k,v in markers.items()},
                fits={k:sum(json.loads(p.read_text())["shared_from"] is None for p in v) for k,v in markers.items()},
                planned={k:len(grid(k)) for k in markers},
                external_scored=sum(r["split"]=="CIFAR-10.1" for r in rows))
    if rows and pairs:
        from partial_verify import verify
        verify()
    from partial_report import render
    rendered=render(status,rows,pairs)
    temp=OUT/"Results_KO.pending"
    temp.write_text(rendered,encoding="utf-8")
    temp.replace(OUT/"Results_KO.md")
    atomic_json(old,status)
    print("Independently scored",status["conditions"],status["as_of"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--refresh",action="store_true")
    args=parser.parse_args()
    import sys
    with (BASE/"logs/partial_score.process.lock").open("a") as supervisor:
        if args.watch:
            try: fcntl.flock(supervisor,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: sys.exit(0)
        force=args.refresh
        while True:
            with (BASE/"logs/partial_score.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                run(force=force)
            force=False
            if not args.watch or all(len(list(stage(k).glob("*.json")))==len(grid(k)) for k in ("frozen","resnet30")): break
            time.sleep(90)
