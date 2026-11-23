"""Reversible integer prediction of frozen-head float bits, with exact NPZ round-trip checks."""
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
CACHE=BASE/"cache"
FROZEN=BASE/"results/partial_training/frozen"
PACKED=CACHE/"frozen_prediction_archive"
INDEX=BASE/"results/partial_training/frozen_archive_index.json"


def sha(path):
    with path.open("rb") as s: return hashlib.file_digest(s,"sha256").hexdigest()


class Layout:
    def __init__(self,n,*,encoding):
        with np.load(CACHE/f"partial_features_{n}.npz") as z:
            self.ids=z["idx"]
            self.extids=z["extidx"] if n==10 else None
            x=np.vstack((z["test"],z["ext"])) if n==10 else z["test"]
        design=np.column_stack((x,np.ones(len(x),np.float32))).astype("float64")
        self.integer=np.rint(design*2**22).astype("int64")
        self.project=np.linalg.solve(design.T@design,design.T) if encoding else None

    def approximate(self,w):
        bound=float(np.abs(self.integer).sum(1).max())*float(np.abs(w).max())
        if bound>=2**62: raise OverflowError("Unsafe integer accumulator")
        return ((self.integer@w).astype("float64")*2.**-48).astype("<f4")

    def encode(self,raw,packed):
        with np.load(raw) as z:
            y=np.vstack((z["test"],z["ext"])) if self.extids is not None else z["test"]
            assert y.dtype==np.float32 and np.isfinite(y).all()
        # This predicts stored numeric bytes for compression. No labels or model decisions enter here.
        weights=np.rint((self.project@y.astype("float64"))*2**26).astype("int64")
        approx=self.approximate(weights)
        xor=np.bitwise_xor(y.view("<u4"),approx.view("<u4"))
        # Byte planes make the exactly stored bit corrections compressible.
        planes=np.stack([(xor>>s).astype("uint8") for s in (0,8,16,24)])
        tmp=packed.with_name(packed.name+f".{os.getpid()}.pending")
        with tmp.open("wb") as f: np.savez_compressed(f,weights=weights,corrections=planes)
        tmp.replace(packed)

    def decode_bytes(self,path):
        with np.load(path) as z:
            approx=self.approximate(z["weights"])
            planes=z["corrections"]
        bits=approx.view("<u4")
        for i,shift in enumerate((0,8,16,24)):
            bits^=planes[i].astype("<u4")<<shift
        arrays=dict(test=approx[:len(self.ids)],idx=self.ids)
        if self.extids is not None:
            arrays.update(ext=approx[len(self.ids):],extidx=self.extids)
        target=io.BytesIO()
        np.savez_compressed(target,**arrays)
        return target.getvalue()


def build():
    PACKED.mkdir(exist_ok=True)
    catalog=json.loads(INDEX.read_text())["files"] if INDEX.exists() else {}
    for n in (100,10):
        layout=None
        for raw in sorted(FROZEN.glob(f"{n}_*.npz")):
            src=str(raw.relative_to(ROOT))
            dst=PACKED/raw.name
            if src in catalog and dst.exists() and sha(dst)==catalog[src]["packed_sha256"] and sha(raw)==catalog[src]["original_sha256"]:
                continue
            if layout is None: layout=Layout(n,encoding=True)
            layout.encode(raw,dst)
            restored=layout.decode_bytes(dst)
            sh=sha(raw)
            if hashlib.sha256(restored).hexdigest()!=sh:
                raise ValueError(f"Archive would change {raw.name}")
            catalog[src]=dict(path=str(dst.relative_to(ROOT)),classes=n,packed_sha256=sha(dst),
                              original_sha256=sh,original_bytes=len(restored),packed_bytes=dst.stat().st_size)
    tmp=INDEX.with_suffix(".pending")
    tmp.write_text(json.dumps(dict(version=1,method="int64 fixed-point predictor and exact float32 XOR",
        files=catalog),indent=2,sort_keys=True))
    tmp.replace(INDEX)
    return catalog


def restore():
    if not INDEX.exists(): return 0
    byclass={}
    restored=0
    for original,r in json.loads(INDEX.read_text())["files"].items():
        dest=ROOT/original
        if dest.exists():
            if sha(dest)!=r["original_sha256"]: raise ValueError(f"Existing prediction differs: {dest}")
            continue
        packed=ROOT/r["path"]
        if sha(packed)!=r["packed_sha256"]: raise ValueError(f"Bad package: {packed}")
        n=r["classes"]
        if n not in byclass: byclass[n]=Layout(n,encoding=False)
        data=byclass[n].decode_bytes(packed)
        if hashlib.sha256(data).hexdigest()!=r["original_sha256"]: raise ValueError(f"Incorrect restored bytes: {dest}")
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp=dest.with_name(dest.name+f".{os.getpid()}.pending")
        tmp.write_bytes(data);tmp.replace(dest)
        restored+=1
    return restored


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("build","restore"))
    cmd=parser.parse_args()
    if cmd.action=="build":
        rows=build()
        print(len(rows),sum(x["packed_bytes"] for x in rows.values()),"all NPZ hashes checked")
    else: print("Restored",restore(),"prediction NPZs")
