"""Official ImageNet val images, locked blind inference and ReaL scoring; accepts a canonical .tar."""
import argparse,hashlib,io,json,os,re,tarfile,urllib.request
from pathlib import Path
import numpy as np,pandas as pd
import torch
from PIL import Image
from torchvision.transforms import v2 as T
from scipy.stats import t
from features import summarize,near_groups
from inference import paired_predictions
from development import *
from images import encoder

MAPPING='https://raw.githubusercontent.com/soumith/imagenetloader.torch/b81dbb17ebe5a09d91517b979a29e4d8183b7b9d/valprep.sh'
REAL='https://raw.githubusercontent.com/google-research/reassessed-imagenet/bcd006fe12e929f055e0ec7fe39dbf4d64a6881a/real.json'
RATINGS='https://raw.githubusercontent.com/google-research/reassessed-imagenet/bcd006fe12e929f055e0ec7fe39dbf4d64a6881a/scores.npz'
def read_url(url,p):
    if not p.exists():
        with urllib.request.urlopen(url,timeout=90) as src:p.write_bytes(src.read())
    return p
def archive_digest(p):
    h=hashlib.md5()
    with p.open('rb') as fp:
        for b in iter(lambda:fp.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def extract(tarpath,device,threads):
    assert archive_digest(tarpath)=='29b22e2961454d5413ddabcf34fc5622'
    raw_map=read_url(MAPPING,CACHE/'external_valprep.sh').read_text()
    matches=re.findall(r'mv\s+(ILSVRC2012_val_\d{8}\.JPEG)\s+(n\d{8})/?',raw_map)
    synsets=sorted({name for _,name in matches});cid={s:k for k,s in enumerate(synsets)}
    assert len(matches)==50000 and len(synsets)==1000
    y=np.full(50000,-1,int)
    for filename,syn in matches:y[int(filename[-13:-5])-1]=cid[syn]
    assert y.min()==0
    torch.set_num_threads(threads);nets=[encoder('r18').eval().to(device),encoder('wide').eval().to(device)]
    transform=T.Compose([T.ToImage(),T.Resize(256,antialias=True),T.CenterCrop(224),T.ToDtype(torch.float32,scale=True),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    cheap=np.lib.format.open_memmap(CACHE/'imagenet_r18_probs.tmp.npy',mode='w+',dtype='float32',shape=(50000,1000))
    wide=np.lib.format.open_memmap(CACHE/'imagenet_wide_probs.tmp.npy',mode='w+',dtype='float32',shape=(50000,1000))
    feats=np.lib.format.open_memmap(CACHE/'imagenet_base_emb.tmp.npy',mode='w+',dtype='float32',shape=(50000,512))
    thumbs=np.empty((50000,3,32,32),np.uint8);exact=np.empty(50000,'U64');seen=np.zeros(50000,bool)
    captured=[];hook=nets[0].fc.register_forward_pre_hook(lambda m,x:captured.append(x[0].detach()))
    batch=[];ids=[]
    def flush():
        if not batch:return
        x=torch.stack(batch).to(device)
        with torch.inference_mode():
            cheap[ids]=torch.softmax(nets[0](x),1).cpu().numpy()
            wide[ids]=torch.softmax(nets[1](x),1).cpu().numpy()
            feats[ids]=captured.pop().cpu().numpy()
        seen[ids]=True;batch.clear();ids.clear()
    with tarfile.open(tarpath,mode='r|') as arc:
        for item in arc:
            if not item.isfile():continue
            idx=int(Path(item.name).name[-13:-5])-1
            b=arc.extractfile(item).read();im=Image.open(io.BytesIO(b)).convert('RGB')
            exact[idx]=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            thumbs[idx]=np.asarray(im.resize((32,32),Image.Resampling.BILINEAR)).transpose(2,0,1)
            batch.append(transform(im));ids.append(idx)
            if len(batch)==32:flush()
    flush();hook.remove();assert seen.all()
    groups,added,phash=near_groups(thumbs,feats,exact);br=summarize(cheap,wide,y)
    br.update(y=y,ids=np.arange(len(y)),groups=groups,phash=phash,fold=np.full(len(y),-1,int))
    np.savez_compressed(CACHE/'external_features.npz',**br)
    (OUT/'external_features_manifest.json').write_text(json.dumps(dict(original_archive_md5=archive_digest(tarpath),canonical_inputs=len(y),near_merges=added,mapping_sha256=hashlib.sha256(raw_map.encode()).hexdigest(),backend=device)))
def runs(d,g,alpha):
    out={}
    for seed in SEEDS:
        w=prepare(d,g,seed,multi=True)
        for route in ('gain','uncertain','random','all'):
            mask=acquire(d,w,route,alpha)[0] if route!='all' else np.arange(len(d['y']))
            for head in (('joint','two_stage') if route in ('gain','uncertain') else ('joint',)):
                out[seed,route,head]=decide(d,g,w,mask,head=head)
    return out
def lock():
    files=['routing.py','features.py','development.py','inference.py','external.py','extensions.py','function_semantics.py','sensitivity.py','downstream.py','score_downstream.py','timing.py']
    hs={f:hashlib.sha256((BASE/f).read_bytes()).hexdigest() for f in files}
    rec=dict(files=hs,design_sha256='def6eb5c3cc37887fe15e5db9c3f05a58782625daad6fe1a3697e7e6fdec9ded',alpha=json.loads((OUT/'selected_alpha.json').read_text())['alpha'],seeds=SEEDS,reference_budget=.05,second_model_budget=.10,exploration=.10,minimum_delta_net=2,maximum_delta_harm=1,bootstrap=10000,jackknife=50)
    dest=OUT/'external_lock.json'
    serialized=json.dumps(rec,sort_keys=True,indent=2)
    if dest.exists():
        assert dest.read_text()==serialized,'Configuration changed after external lock'
    else:dest.write_text(serialized)
def score():
    lock()
    if not (CACHE/'external_features.npz').exists():raise FileNotFoundError('Verified canonical external features required before reading ReaL references')
    alpha=json.loads((OUT/'selected_alpha.json').read_text())['alpha'];z=np.load(CACHE/'external_features.npz');d={k:z[k] for k in z.files}
    p=read_url(REAL,CACHE/'real.json');sets=json.loads(p.read_bytes());assert len(sets)==len(d['ids'])==50000
    members=np.zeros((len(sets),1000),bool)
    for i,vals in enumerate(sets):members[i,vals]=True
    g=Gold(members);results=runs(d,g,alpha);led=[];rows=[]
    for (seed,policy,head),resp in results.items():
        rows.append(dict(seed=seed,route=policy,head=head,**summary(d,g,resp)))
        id=np.arange(len(sets));led.append(pd.DataFrame(dict(id=id,group=d['groups'],seed=seed,route=policy,head=head,observed=d['y'],candidate=d['c'],final=resp['out'],action=resp['act'],model_used=resp['used'],eligible=g.valid,initial_valid=g.at(id,d['y']),final_valid=g.at(id,resp['out']),valid_count=members.sum(1))))
    pd.DataFrame(rows).to_csv(OUT/'external_operating_point.csv',index=False);l=pd.concat(led);l.to_parquet(OUT/'external_ledger.parquet',index=False,compression='zstd')
    # Sensitivity restricted to alternatives actually rated by ReaL.
    rated=read_url(RATINGS,CACHE/'real_scores.npz');item=np.load(rated,allow_pickle=False)['info']
    reviewed=np.zeros_like(members)
    for fname,lab in item:
        if isinstance(fname,bytes):fname=fname.decode()
        ix=int(re.search(r'(\d{8})',str(fname))[1])-1;reviewed[ix,int(lab)]=True
    rr=[]
    for (seed,route,head),resp in results.items():
        ii=np.arange(len(sets));ok=reviewed[ii,d['y']]&reviewed[ii,resp['out']]&g.valid
        gain=g.at(ii,resp['out']).astype(int)-g.at(ii,d['y']).astype(int)
        rr.append(dict(seed=seed,route=route,head=head,judged_rows=ok.sum(),net=1000*gain[ok].mean()))
    pd.DataFrame(rr).to_csv(OUT/'external_actually_rated.csv',index=False)
    pairs=paired_predictions(d,g,[results[s,'gain','joint'] for s in SEEDS],[results[s,'uncertain','joint'] for s in SEEDS])
    blocks=np.array([int.from_bytes(hashlib.sha256(str(i).encode()).digest()[:4],'big')%50 for i in d['groups']])
    jk=[]
    for block in range(50):
        ids=np.flatnonzero(blocks!=block);sub=take_data(d,ids);gold=g.subset(ids);r=runs(sub,gold,alpha);dd=[]
        for s in SEEDS:
            a=summary(sub,gold,r[s,'gain','joint']);b=summary(sub,gold,r[s,'uncertain','joint'])
            dd.append([a['net']-b['net'],a['damage']-b['damage']])
        jk.append(np.mean(dd,0))
    jk=np.array(jk);se=np.sqrt(49/50*((jk-jk.mean(0))**2).sum(0))
    pd.DataFrame(jk,columns=['delta_net','delta_harm']).to_csv(OUT/'external_jackknife.csv',index=False)
    gated={}
    for i,key in enumerate(('net','harm')):
        pt,lo,hi=pairs[key];bound=t.ppf(.975,49)*se[i]
        gated[key]=dict(point=pt,boot_lower=lo,boot_upper=hi,jk_lower=pt-bound,jk_upper=pt+bound,lower=min(lo,pt-bound),upper=max(hi,pt+bound))
    gated['pass']=bool(gated['net']['point']>=2 and gated['net']['lower']>0 and gated['harm']['upper']<=1)
    (OUT/'external_primary_decision.json').write_text(json.dumps(gated,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['lock','extract','score']);ap.add_argument('--tar',type=Path);ap.add_argument('--device',default='cpu');ap.add_argument('--threads',type=int,default=4);a=ap.parse_args()
    if a.action=='lock':lock()
    elif a.action=='extract':extract(a.tar,a.device,a.threads)
    else:score()
