"""Train the locked frozen heads and full ResNets, with the same loss implementation."""
import argparse
import fcntl
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from torchvision.models import resnet18

from partial_models import CACHE, RAW, Supervision, filesha, materialize
from partial_targets import BASE, DIGEST, OUT, PLAN, atomic_json, atomic_npz


def grid(kind):
    audits, arms = PLAN["audits"], PLAN["arms"]
    if kind=="frozen":
        return [(n,a,arm,PLAN["frozen_seed"]) for a in audits for n in PLAN["datasets"] for arm in arms]
    first, opt=PLAN["full_first_audit"],PLAN["full_first_opt"]
    result=[(n,first,arm,opt) for n in PLAN["datasets"] for arm in arms]
    for n in PLAN["datasets"]:
        for a in PLAN["deep_primary_audits"][str(n)]:
            for s in PLAN["deep_primary_opts"]:
                for arm in PLAN["deep_primary_arms"]:
                    if (n,a,arm,s) not in result: result.append((n,a,arm,s))
    return result


def stage(kind):
    path=OUT/kind
    path.mkdir(exist_ok=True)
    return path


def tag(n,a,arm,opt):
    return f"{n}_{a}_{arm}_{opt}"


def expected_prediction(kind,meta):
    return stage(kind)/meta["prediction"]


def present(kind,key):
    n,a,arm,opt=key
    path=stage(kind)/(tag(n,a,arm,opt)+".json")
    if not path.exists(): return False
    meta=json.loads(path.read_text())
    if meta["protocol"]!=DIGEST or not expected_prediction(kind,meta).exists():
        raise ValueError(f"Invalid completed result {path}")
    return True


def new_meta(kind,n,a,arm,opt,supervision):
    return dict(kind=kind,classes=n,audit=a,arm=arm,opt=opt,protocol=DIGEST,
        input_signature=supervision.signature,software=torch.__version__,
        architecture=platform.machine(),hardware=next((s.split(":",1)[1].strip() for s in
        open("/proc/cpuinfo") if s.startswith("model name")),"CPU"),device="cpu")


def complete(kind,meta,arrays,losses,seconds):
    path=stage(kind)/tag(meta["classes"],meta["audit"],meta["arm"],meta["opt"])
    destination=path.with_suffix(".npz")
    atomic_npz(destination,**arrays)
    meta.update(prediction=destination.name,prediction_sha256=filesha(destination),loss=list(losses),
                epochs=len(losses),training_seconds=float(seconds),shared_from=None)
    atomic_json(path.with_suffix(".json"),meta)


def reuse(kind,meta):
    """Equivalent objectives share logits only with identical audit, optimizer and train recipe."""
    for p in stage(kind).glob(f'{meta["classes"]}_{meta["audit"]}_*_{meta["opt"]}.json'):
        other=json.loads(p.read_text())
        if (other["protocol"],other["input_signature"])!=(DIGEST,meta["input_signature"]): continue
        dst=expected_prediction(kind,other)
        assert dst.is_file() and filesha(dst)==other["prediction_sha256"]
        updated={**other,**meta,"shared_from":other["shared_from"] or p.stem,"training_seconds":0.}
        atomic_json(stage(kind)/(tag(meta["classes"],meta["audit"],meta["arm"],meta["opt"])+".json"),updated)
        return True
    return False


def frozen_fit(n,a,arm,opt,data):
    sup=Supervision(n,a,arm)
    meta=new_meta("frozen",n,a,arm,opt,sup)
    if reuse("frozen",meta): return
    torch.manual_seed(opt)
    shuffle=np.random.default_rng(opt)
    dim=PLAN["frozen_pcs"]
    model=torch.nn.Linear(dim,n)
    optimizer=torch.optim.SGD(model.parameters(),lr=.10,momentum=.9,weight_decay=.0002)
    source=data["train"]
    np.testing.assert_array_equal(data["ids"],sup.ids)
    start=time.monotonic()
    trace=[]
    for ep in range(PLAN["frozen_epochs"]):
        optimizer.param_groups[0]["lr"]=.02+.08*(1+math.cos(math.pi*ep/(PLAN["frozen_epochs"]-1)))/2
        summed=0.
        for ids in np.array_split(shuffle.permutation(len(source)),math.ceil(len(source)/PLAN["frozen_batch"])):
            optimizer.zero_grad(set_to_none=True)
            loss=sup.loss(model(source[ids]),ids)
            loss.backward()
            optimizer.step()
            summed+=float(loss.detach())*len(ids)
        trace.append(summed/len(source))
    seconds=time.monotonic()-start
    with torch.inference_mode():
        arrays=dict(test=model(data["test"]).numpy(),idx=data["idx"])
        if n==10: arrays.update(ext=model(data["ext"]).numpy(),extidx=data["extidx"])
    assert all(np.isfinite(v).all() for v in arrays.values())
    complete("frozen",meta,arrays,trace,seconds)


def run_frozen():
    torch.set_num_threads(1)
    datasets={}
    for key in grid("frozen"):
        if present("frozen",key): continue
        n,a,arm,opt=key
        if n not in datasets:
            materialize(n)
            with np.load(CACHE/f"partial_features_{n}.npz") as z:
                datasets[n]={k:torch.from_numpy(z[k]) if k in ("train","test","ext") else z[k]
                    for k in ("train","test","idx","ids","ext","extidx") if k in z}
        frozen_fit(n,a,arm,opt,datasets[n])
        print("Completed frozen condition",*key,flush=True)


def run_deep(n,a,arm,opt):
    import downstream
    from downstream_resumable import _fit_epochs
    from images import transform
    if present("resnet30",(n,a,arm,opt)): return
    torch.set_num_threads(2)
    materialize(n)
    sup=Supervision(n,a,arm)
    meta=new_meta("resnet30",n,a,arm,opt,sup)
    if reuse("resnet30",meta): return
    name=tag(n,a,arm,opt)
    checkpoints=CACHE/"partial_full"
    checkpoints.mkdir(exist_ok=True)
    sup.epoch_file=checkpoints/(name+".epoch.pt")
    sup.batch_file=checkpoints/(name+".batch.pt")
    sup.marker=stage("resnet30")/(name+".json")
    sup.checkpoint_spec=f"{DIGEST}/{sup.signature}/{opt}/{n}"
    _fit_epochs(n,arm,a,opt,"cpu",2,32,None,experiment=sup)
    record=torch.load(sup.epoch_file,mmap=True,weights_only=False,map_location="cpu")
    assert len(record["loss"])==PLAN["full_epochs"] and record["experiment"]==sup.checkpoint_spec
    model=resnet18(num_classes=n)
    model.load_state_dict(record["state"])
    model.to(memory_format=torch.channels_last).eval()
    idx=np.load(CACHE/f"eligible_test_{n}.npy")
    def predict(images):
        with torch.inference_mode():
            return np.concatenate([model(transform(torch.from_numpy(chunk),32)).numpy()
                for chunk in np.array_split(images,math.ceil(len(images)/128))])
    images=np.load(RAW/f"images{n}.npy",mmap_mode="r")
    arrays=dict(test=predict(images[50000+idx]),idx=idx)
    if n==10:
        ix=np.load(CACHE/"cifar101_eligible.npy")
        arrays.update(ext=predict(np.load(CACHE/"cifar10.1_v6_data.npy",mmap_mode="r")[ix].transpose(0,3,1,2)),extidx=ix)
    assert all(np.isfinite(v).all() for v in arrays.values())
    # Keep the latest trained network per dataset and uninterrupted in-progress states.
    downstream.atomic_save(dict(state=model.state_dict(),tag=name,experiment=sup.checkpoint_spec),
                           checkpoints/f"latest_{n}.final.pt")
    complete("resnet30",meta,arrays,record["loss"],record["elapsed"])
    sup.epoch_file.unlink(missing_ok=True)
    sup.batch_file.unlink(missing_ok=True)


def deep_queue():
    for key in grid("resnet30"):
        if present("resnet30",key): continue
        n,a,arm,opt=key
        command=["flock","--no-fork",str(BASE/"logs/resnet_cpu.lock"),sys.executable,"-u",
                 str(BASE/"partial_fit.py"),"--one",str(n),str(a),arm,str(opt)]
        retries=0
        while not present("resnet30",key):
            print("Shared ResNet CPU requested",*key,flush=True)
            rc=subprocess.run(command,check=False).returncode
            if rc==0 and present("resnet30",key): break
            if rc not in (-9,137): raise RuntimeError(f"Deep worker {key} exit {rc}")
            retries+=1
            time.sleep(min(300,10*2**min(retries,5)))
        print("Completed full condition",*key,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    command=parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--frozen",action="store_true")
    command.add_argument("--deep-queue",action="store_true")
    command.add_argument("--one",nargs=4,metavar=("CLASSES","AUDIT","ARM","OPT"))
    args=parser.parse_args()
    if args.frozen:
        from frozen_archive import restore
        restore()
    if args.one:
        n,a,arm,opt=args.one
        key=(int(n),int(a),arm,int(opt))
        if key not in grid("resnet30"): raise ValueError(key)
        run_deep(*key)
    else:
        mode="partial_frozen" if args.frozen else "partial_full"
        with (BASE/"logs"/(mode+".process.lock")).open("a") as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: sys.exit(0)
            if args.frozen: run_frozen()
            else: deep_queue()
