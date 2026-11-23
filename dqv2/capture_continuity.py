"""Check completed-file unions, and saved epoch loss / sampler continuity across ZIP captures."""
import hashlib
import json
import pickle
from collections import OrderedDict
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def tensor_reference(storage,offset,size,stride,*unused):
    return storage,offset,tuple(size),tuple(stride)


class Trace(pickle.Unpickler):
    def persistent_load(self,ref):
        if ref[0]!="storage": raise ValueError("unsupported checkpoint")
        return ref[2]

    def find_class(self,module,name):
        if (module,name)==("collections","OrderedDict"): return OrderedDict
        if module=="torch" and name in {"FloatStorage","LongStorage"}: return str
        if (module,name)==("torch._utils","_rebuild_tensor_v2"): return tensor_reference
        raise ValueError(f"Unexpected checkpoint type {module}.{name}")


def checkpoint_info(source,key):
    with ZipFile(source) as c:
        entry,= (p for p in c.namelist() if p.endswith("/data.pkl"))
        with c.open(entry) as stream: meta=Trace(stream).load()
        assert meta["opt"]["state"] and meta["rng"] and np.isfinite(meta["loss"]).all()
        progress=meta.get("progress")
        expected=49986 if key.startswith("100_") else 50000
        rng=np.random.default_rng(int(key.rsplit("_",1)[1]))
        for _ in meta["loss"]:
            rng.permutation(expected)
            rng.random(expected)
        res={"loss":meta["loss"],"epochs":len(meta["loss"]),"batch":0,"training_seconds":meta["elapsed"]}
        if progress is not None:
            storage,offset,shape,stride=progress["order"]
            assert len(shape)==1 and stride==(1,)
            buf=c.read(entry.rsplit("/",1)[0]+"/data/"+storage)
            order=np.frombuffer(buf,"<i8",count=shape[0],offset=8*offset)
            assert len(order)==expected and np.array_equal(np.sort(order),np.arange(expected))
            assert 0<progress["next_batch"]<progress["total_batches"]==(expected+127)//128
            np.testing.assert_array_equal(order,rng.permutation(expected))
            quotient,remainder=divmod(expected,progress["total_batches"])
            consumed=quotient*progress["next_batch"]+min(remainder,progress["next_batch"])
            rng.random(consumed)
            res.update(batch=progress["next_batch"],batches=progress["total_batches"],order_length=expected,
                       order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                       training_seconds=res["training_seconds"]+progress["seconds"])
        if rng.bit_generator.state!=meta["rng"]:
            raise ValueError(f"Random state does not replay at the captured epoch and batch: {key}")
        res["sampler_and_augmentation_rng_replayed"]=True
        return res


def partial_key(name):
    p=Path(name)
    if not name.endswith(".pt") or name.endswith(".final.pt"): return None
    if p.parent.as_posix() in ("dqv2/cache/checkpoints","dqv2/cache/batch_checkpoints"):
        return "original",p.stem
    if p.parent.as_posix()=="dqv2/cache/partial_full":
        return "resnet30",p.stem.rsplit(".",1)[0]
    return None


def check_capture(files,checkpoints,status,previous):
    histories={}
    for name,path in checkpoints.items():
        key=partial_key(name)
        if key and name in files:
            rec=checkpoint_info(path,key[1])
            histories.setdefault(key,[]).append(rec)
    for key,history in histories.items():
        history.sort(key=lambda h:(h["epochs"],h["batch"]))
        assert history[-1]["loss"][:len(history[0]["loss"])]==history[0]["loss"]
    done={}
    for name,file in files.items():
        p=Path(name)
        if p.suffix!=".json": continue
        if p.parent.as_posix()=="dqv2/results/training": done[("original",p.stem)]=json.loads(file.read_text())
        if p.parent.as_posix()=="dqv2/results/partial_training/resnet30": done[("resnet30",p.stem)]=json.loads(file.read_text())
    totals={}
    for k in ("frozen","resnet30"):
        folder=f"dqv2/results/partial_training/{k}/"
        sources=[(Path(name),p) for name,p in files.items() if Path(name).parent.as_posix()+"/"==folder and name.endswith(".json")]
        for _,p in sources:
            r=json.loads(p.read_text()); assert folder+r["prediction"] in files
        totals[k]=len(sources)
    continuity=[]
    preserved=0
    if previous and previous.exists():
        with ZipFile(previous) as archive:
            prior=json.loads(archive.read("SHA256SUMS.json"))
            coding="dqv2/results/partial_training/frozen_archive_index.json"
            if coding in prior:
                for name,entry in json.loads(archive.read(coding))["files"].items():
                    if prior.get(entry["path"])!=entry["packed_sha256"]:
                        raise ValueError(f"Prior archive cannot restore {name}")
                    prior[name]=entry["original_sha256"]
            frozen=("dqv2/results/training/","dqv2/results/partial_training/frozen/","dqv2/results/partial_training/resnet30/")
            fixed={"dqv2/results/measured_timing.csv"} if status["live_timing_done"]==20 and json.loads(archive.read("dqv2/results/execution_status.json"))["live_timing_done"]==20 else set()
            for name,expected in prior.items():
                if name.startswith(frozen) or name in fixed or name.startswith("dqv2/results/partial_training/targets_"):
                    if name not in files: raise ValueError(f"Previously completed evidence missing: {name}")
                    with files[name].open("rb") as stream: got=hashlib.file_digest(stream,"sha256").hexdigest()
                    if got!=expected: raise ValueError(f"Previously completed evidence differs: {name}")
                    preserved+=1
            for name in prior:
                key=partial_key(name)
                if key is None: continue
                with archive.open(name) as stream: old=checkpoint_info(stream,key[1])
                if key in done:
                    new={"epochs":done[key]["epochs"],"batch":0,"loss":done[key]["loss"]}
                elif key in histories:
                    new=histories[key][-1]
                else: raise ValueError(f"Previous active checkpoint absent: {key}")
                if (new["epochs"],new["batch"])<(old["epochs"],old["batch"]) or new["loss"][:old["epochs"]]!=old["loss"]:
                    raise ValueError(f"Earlier captured progress would be lost: {key}")
                if new["epochs"]==old["epochs"] and old["batch"] and new["order_sha256"]!=old["order_sha256"]:
                    raise ValueError(f"Within-epoch sample order differs: {key}")
                continuity.append(dict(kind=key[0],tag=key[1],old_epoch=old["epochs"],old_batch=old["batch"],
                                       epoch=new["epochs"],batch=new["batch"],prior_loss_prefix_identical=True,
                                       prior_sampler_rng_replayed=old["sampler_and_augmentation_rng_replayed"]))
    return dict(as_of_et=status["as_of_et"],previous_archive=previous.name if previous and previous.exists() else None,
                preserved_results=preserved,original_complete=status["training_complete"],sections_9_8=totals,
                previous_partials=continuity,active={f"{k}/{t}":v[-1] for (k,t),v in histories.items()})
