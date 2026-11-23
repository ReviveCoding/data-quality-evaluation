"""Build the locked Open Images test cohort using annotation availability only."""
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from urllib.request import urlopen
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
CACHE = BASE / 'cache' / 'openimages_policy'
OUT = BASE / 'results' / 'openimages_policy'
LOCK = OUT / 'protocol.json'
PROTO = json.loads(LOCK.read_text())

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def download_sources():
    paths = {kind:CACHE/(kind+'_test.csv') for kind in ('machine','human')}
    previous_path = OUT/'sources.json'
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    def fetch(item):
        kind,path = item
        url = PROTO['official_base']+'test-annotations-'+kind+'-imagelabels.csv'
        if not path.exists():
            partial=path.with_suffix('.partial')
            for attempt in range(3):
                try:
                    with urlopen(url,timeout=90) as response:
                        with partial.open('wb') as f:
                            shutil.copyfileobj(response,f)
                        total=response.headers.get('x-goog-stored-content-length') or response.headers.get('content-length')
                        if total and partial.stat().st_size!=int(total):
                            raise OSError('Incomplete CSV')
                    partial.replace(path)
                    break
                except OSError:
                    if attempt==2: raise
                    time.sleep(1+attempt)
        h=digest(path)
        if kind in previous and previous[kind]['sha256']!=h:
            raise ValueError('Source differs from archived digest: '+kind)
        return kind,dict(url=url,size=path.stat().st_size,sha256=h)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sources=dict(pool.map(fetch,paths.items()))
    previous_path.write_text(json.dumps(sources,indent=2)+'\n')
    return paths

def eligible(paths):
    keys=['ImageID','LabelName']
    types={'ImageID':str,'LabelName':str}
    pieces=[]
    for frame in pd.read_csv(paths['machine'],usecols=keys+['Confidence'],dtype=types,chunksize=200000):
        pieces.append(frame[frame.LabelName.isin(PROTO['mapping'])].copy())
    machine=pd.concat(pieces,ignore_index=True).groupby(keys,as_index=False).Confidence.max()
    pieces=[]
    for frame in pd.read_csv(paths['human'],usecols=keys,dtype=types,chunksize=200000):
        pieces.append(frame[frame.LabelName.isin(PROTO['mapping'])].copy())
    verified=pd.concat(pieces,ignore_index=True).drop_duplicates()
    joined=machine.merge(verified,on=keys,validate='one_to_one')
    ordered=joined.sort_values(['ImageID','Confidence','LabelName'],kind='stable').drop_duplicates('ImageID').copy()
    prefix=PROTO['seed_prefix']
    ordered['ordering']=ordered.ImageID.map(lambda i: hashlib.sha256((prefix+i).encode('ascii')).hexdigest())
    ordered.sort_values('ordering',inplace=True)
    return ordered,dict(mapped_machine_pairs=len(machine),mapped_verified_pairs=len(joined),unique_eligible_images=len(ordered))

def get_crop(image_id):
    path=CACHE/'crops'/(image_id+'.npy')
    url=PROTO['image_base']+image_id+'.jpg'
    if path.exists():
        x=np.load(path,allow_pickle=False)
        assert x.shape==(224,224,3) and x.dtype==np.uint8
        return hashlib.sha256(x.tobytes()).hexdigest(),''
    for attempt in range(3):
        try:
            with urlopen(url,timeout=20) as rsp:
                raw=rsp.read()
            with Image.open(BytesIO(raw)) as source:
                im=ImageOps.exif_transpose(source).convert('RGB')
                w,h=im.size
                size=(256, int(256*h/w)) if w<=h else (int(256*w/h),256)
                im=im.resize(size,Image.Resampling.BILINEAR)
                left,top=round((size[0]-224)/2),round((size[1]-224)/2)
                pix=np.array(im.crop((left,top,left+224,top+224)),dtype=np.uint8)
            pending=path.with_suffix('.partial')
            with pending.open('wb') as f: np.save(f,pix,allow_pickle=False)
            pending.replace(path)
            return hashlib.sha256(pix.tobytes()).hexdigest(),''
        except (OSError,ValueError) as exc:
            last=type(exc).__name__+': '+str(exc)[:160]
            if attempt<2:
                time.sleep(.3*(attempt+1))
    return None,last

def build():
    CACHE.mkdir(parents=True,exist_ok=True)
    (CACHE/'crops').mkdir(exist_ok=True)
    paths=download_sources()
    dest=OUT/'cohort.csv'
    if dest.exists() and (OUT/'cohort_counts.json').exists():
        published=pd.read_csv(dest,dtype={'ImageID':str})
        if json.loads((OUT/'cohort_counts.json').read_text())['protocol_sha256'] != digest(LOCK):
            raise ValueError('The archived cohort belongs to a different protocol')
        if len(published)!=PROTO['target_images'] or not published.ImageID.is_unique:
            raise ValueError('Invalid archived cohort')
        with ThreadPoolExecutor(max_workers=12) as pool:
            for row,(h,error) in zip(published.itertuples(index=False),pool.map(get_crop,published.ImageID)):
                if error or h!=row.crop_sha256:
                    raise ValueError(f'Could not reproduce archived crop {row.ImageID}: {error or h}')
        print('Restored archived cohort and verified all crop hashes.',flush=True)
        return
    rows,counts=eligible(paths)
    print('Eligible cohort:',counts,flush=True)
    kept=[]; excluded=[]; seen=set(); position=0
    target=PROTO['target_images']
    with ThreadPoolExecutor(max_workers=12) as pool:
        while len(kept)<target and position<len(rows):
            step=min(100,target-len(kept))
            block=rows.iloc[position:position+step]
            for row,(h,error) in zip(block.itertuples(index=False),pool.map(get_crop,block.ImageID)):
                if h is None or h in seen:
                    excluded.append(dict(image=row.ImageID,reason=error or 'duplicate normalized crop'))
                    continue
                kept.append(dict(ImageID=row.ImageID,LabelName=row.LabelName,Confidence=row.Confidence,ordering=row.ordering,crop_sha256=h))
                seen.add(h)
            position+=len(block)
            print('Decoded',len(kept),'of',target,'examined',position,flush=True)
    if len(kept)!=target: raise RuntimeError('Insufficient decodable eligible test images')
    frame=pd.DataFrame(kept)
    if dest.exists():
        old=pd.read_csv(dest,dtype={'ImageID':str})
        assert np.array_equal(old.ImageID,frame.ImageID) and np.array_equal(old.crop_sha256,frame.crop_sha256)
    frame.to_csv(dest,index=False)
    pd.DataFrame(excluded,columns=['image','reason']).to_csv(OUT/'exclusions.csv',index=False)
    counts.update(examined=position,kept=len(kept),excluded=len(excluded),represented_tags=int(frame.LabelName.nunique()),protocol_sha256=digest(LOCK))
    (OUT/'cohort_counts.json').write_text(json.dumps(counts,indent=2)+'\n')

if __name__=='__main__': build()
