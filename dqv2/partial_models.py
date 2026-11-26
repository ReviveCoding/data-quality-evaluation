"""Fixed features and loss functions for the locked section 9.8 comparisons."""
import hashlib
import json
import os

import numpy as np
import torch
from scipy.special import softmax
from torch.nn import functional as F

from partial_targets import BASE, DIGEST, OUT, PLAN, atomic_json, atomic_npz, bank, target_path

CACHE = BASE / "cache"
RAW = BASE.parent / "audit" / "cache"


def filesha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def materialize(n):
    path = CACHE / f"partial_features_{n}.npz"
    teacher_path = CACHE / f"partial_teacher_{n}.npy"
    marker = OUT / f"input_check_{n}.json"
    if all(p.is_file() for p in (path, teacher_path, marker)):
        return
    d = bank(n)
    feature = np.load(RAW/f"r18_{n}.npy", mmap_mode="r")
    ids = d["ids"]
    test_ids = np.load(CACHE/f"eligible_test_{n}.npy")
    raw = feature[ids]
    avg = raw.mean(0, dtype=np.float64).astype("float32")
    scale = np.maximum(raw.std(0,dtype=np.float64),.12).astype("float32")
    z = (raw-avg)/scale
    gram = (z.T@z).astype("float64")
    eigen, basis = np.linalg.eigh(gram)
    basis = basis[:,-PLAN["frozen_pcs"]:][:,::-1]
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0),np.arange(basis.shape[1])])
    # Unit variance along each train-only principal component.
    basis = (basis/np.sqrt(eigen[-basis.shape[1]:][::-1]/len(z))).astype("float32")
    train = z@basis
    arrays = dict(train=train, test=((feature[50000+test_ids]-avg)/scale)@basis, idx=test_ids,
                  mean=avg, scale=scale, basis=basis, ids=ids)
    if n == 10:
        with np.load(BASE/"results/structural_revision/probe_cifar101_features.npz") as ext:
            extidx = np.load(CACHE/"cifar101_eligible.npy")
            np.testing.assert_array_equal(extidx,ext["ids"])
            arrays.update(ext=((ext["features"]-avg)/scale)@basis,extidx=extidx)
    teacher = np.empty((len(ids),n),"float32")
    for fold in np.unique(d["fold"]):
        rows = d["fold"] == fold
        with np.load(CACHE/f"head_{n}_{fold}.npz") as h:
            teacher[rows] = softmax(((raw[rows]-h["lo_mean"])/h["lo_sd"])@h["weight"].T+h["bias"],axis=1)
    np.testing.assert_allclose(teacher.sum(1),1,atol=1e-5)
    temp = teacher.copy()
    row = np.arange(len(ids))
    temp[row,d["y"]] = -1
    ranks = []
    for field in ("c","next1","next2"):
        best = temp.argmax(1)
        ranks.append(int((best!=d[field]).sum()))
        temp[row,best] = -1
    # Archived candidate sets are always authoritative; regenerated logits can tie at float32 precision.
    err = float(np.max(np.abs(teacher[row,d["y"]]-d["x"][:,0])))
    if err > 0.002 or max(ranks) > .001*len(ids):
        raise ValueError(f"OOF source disagrees with archive: {err=}, {ranks=}")
    atomic_npz(path,**arrays)
    tmp = teacher_path.with_name(teacher_path.name+".pending")
    with tmp.open("wb") as stream:
        np.save(stream,teacher)
    tmp.replace(teacher_path)
    atomic_json(marker,dict(protocol=DIGEST,classes=n,train=len(ids),test=len(test_ids),
        dimensions=train.shape[1],teacher_rows=len(teacher),max_original_prob_error=err,
        alternative_rank_mismatch=ranks,teacher_sha256=filesha(teacher_path),pca_path_sha256=filesha(path)))


class Supervision:
    def __init__(self,n,audit,arm):
        self.n,self.arm = n,arm
        route = {"size_route":"size","value_route":"value"}.get(arm,"uncertainty")
        with np.load(target_path(n,audit,route)) as z:
            assert z["protocol"].item()==DIGEST
            self.ids=z["ids"]
            out, focal, choice, r = (z[k] for k in ("out","focal","choice","r"))
        d=bank(n)
        np.testing.assert_array_equal(self.ids,d["ids"])
        self.out=torch.from_numpy(out.astype("int64"))
        self.focal=torch.from_numpy(focal)
        self.teacher=None
        self.mask=None
        mode=np.full(len(out),0,"uint8")  # Hard=0, skipped=1, teacher=2, event=3, averaged MAE=4.
        weights=np.zeros(len(out),"float32")
        has_set = np.zeros(len(out),bool)
        if arm == "drop":
            mode[focal]=1
        elif arm == "teacher":
            self.teacher=torch.from_numpy(np.load(CACHE/f"partial_teacher_{n}.npy",mmap_mode="c"))
            mode[focal]=2
        elif arm != "hard":
            pick = np.full(len(out),1,"uint8") if arm=="fixed" else choice
            has_set = focal & (pick!=4)
            mode[focal]=1
            mode[has_set]=4 if arm=="apl_mae" else 3
            weights[has_set]=1 if arm in ("fixed","set_one") else r[has_set]
            if arm=="apl_mae": weights[:]=0
            mask=np.zeros((len(out),n),bool)
            for code, fields in enumerate((("c","next1"), ("c","next1","next2"), ("y","c","next1"))):
                rows = np.flatnonzero(has_set & (pick == code))
                for field in fields:
                    mask[rows, d[field][rows]] = True
            complement = np.flatnonzero(has_set & (pick == 3))
            mask[complement] = True
            mask[complement, d["y"][complement]] = False
            sizes = mask[has_set].sum(1)
            assert ((sizes > 0) & (sizes < n)).all()
            self.mask=torch.from_numpy(mask)
        self.mode=torch.from_numpy(mode)
        self.weights=torch.from_numpy(weights)
        content=hashlib.sha256()
        for array in (self.ids,mode,out[mode==0],weights[has_set]):
            content.update(np.ascontiguousarray(array).tobytes())
        if has_set.any(): content.update(self.mask[has_set].numpy().tobytes())
        if self.teacher is not None: content.update(self.teacher[focal].numpy().tobytes())
        self.signature=content.hexdigest()

    def loss(self,logits,indices):
        if self.arm == "hard":
            return (logits.sum()*0 + F.cross_entropy(logits, self.out[indices], reduction="sum")) / len(indices)
        mode=self.mode[indices]
        hard=mode==0
        total=logits.sum()*0
        if hard.any(): total=total+F.cross_entropy(logits[hard],self.out[indices][hard],reduction="sum")
        if self.teacher is not None:
            soft=mode==2
            if soft.any():
                total=total-(self.teacher[indices][soft]*F.log_softmax(logits[soft],1)).sum()
        if self.mask is not None:
            active=mode>=3
            if active.any():
                masks=self.mask[indices][active]
                z=F.log_softmax(logits[active],1)
                if self.arm=="apl_mae":
                    total=total+2*(1-(z.exp()*masks).sum(1)/masks.sum(1)).sum()
                else:
                    inside=torch.logsumexp(z.masked_fill(~masks,-torch.inf),1)
                    outside=torch.logsumexp(z.masked_fill(masks,-torch.inf),1)
                    r=self.weights[indices][active]
                    total=total-(r*inside+(1-r)*outside).sum()
        return total/len(indices)


if __name__=="__main__":
    torch.set_num_threads(1)
    for classes in PLAN["datasets"]:
        materialize(classes)
        print("Verified frozen features and OOF teacher",classes,flush=True)
