"""Prepare canonical image order and compute ImageNet features once per backbone."""
import hashlib
import io
import json
import pickle
import tarfile
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, CACHE, OUT = (ROOT / k for k in ('data','cache','results'))
for directory in (DATA,CACHE,OUT): directory.mkdir(exist_ok=True)
def human(n):
    with zipfile.ZipFile(DATA / f'CIFAR-{n}_human.pt') as z:
        return pickle.loads(z.read(next(k for k in z.namelist() if k.endswith('/data.pkl'))))
def original(n, split):
    tar = DATA / f'cifar-{n}-python.tar.gz'
    if tar.exists():
        files = (['data_batch_'+str(i) for i in range(1,6)] if split=='train' else ['test_batch']) if n==10 else [split]
        prefix = 'cifar-10-batches-py/' if n==10 else 'cifar-100-python/'
        with tarfile.open(tar) as f:
            tables = [pickle.load(f.extractfile(prefix+s), encoding='bytes') for s in files]
        return np.concatenate([t[b'data'].reshape(-1,3,32,32) for t in tables]), np.concatenate([t[b'labels' if n==10 else b'fine_labels'] for t in tables])
    import pyarrow.parquet as pq
    from PIL import Image
    p = CACHE / f'cifar{n}_{split}.parquet'
    imgs, labels = [], []
    for batch in pq.ParquetFile(p).iter_batches(batch_size=256):
        d = batch.to_pydict()
        imgkey = 'img' if 'img' in d else 'image'
        imgs.append(np.stack([np.asarray(Image.open(io.BytesIO(im['bytes'])).convert('RGB')).transpose(2,0,1) for im in d[imgkey]]))
        labels.extend(d['label' if n==10 else 'fine_label'])
    return np.concatenate(imgs), np.array(labels)
def prep(n):
    if (CACHE/f'images{n}.npy').exists(): return
    x,y=original(n,'train')
    xte,yte=original(n,'test')
    if not np.array_equal(human(n)['clean_label'],y): raise ValueError('Reference labels do not match image order')
    assert x.shape==(50000,3,32,32) and xte.shape==(10000,3,32,32)
    allx=np.concatenate((x,xte))
    digests=np.array([hashlib.sha256(im.tobytes()).hexdigest() for im in allx])
    np.save(CACHE/f'groups{n}.npy',digests)
    np.save(CACHE/f'test{n}.npy',yte)
    np.save(CACHE/f'images{n}.npy',allx)
    (OUT/f'integrity{n}.json').write_text(json.dumps(dict(train=len(x),test=len(xte),train_unique=len(set(digests[:50000])),test_unique=len(set(digests[50000:])),overlap=len(set(digests[:50000])&set(digests[50000:])),image_sha256=hashlib.sha256(allx.tobytes()).hexdigest(),labels_aligned=True)))
def canonical_manifest(n):
    from fetch import SOURCES
    archive=DATA/f'cifar-{n}-python.tar.gz'
    md5=hashlib.md5(archive.read_bytes()).hexdigest()
    assert md5==SOURCES[archive.name][1]
    x,y=original(n,'train');te,_=original(n,'test')
    assert np.array_equal(y,human(n)['clean_label'])
    dig=hashlib.sha256();dig.update(x);dig.update(te)
    record=dict(archive_md5=md5,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),human_sha256=hashlib.sha256((DATA/f'CIFAR-{n}_human.pt').read_bytes()).hexdigest(),all_rows_label_aligned=True,canonical_image_sha256=dig.hexdigest())
    (OUT/f'source_{n}.json').write_text(json.dumps(record,indent=2))

def encoder(kind):
    from torchvision.models import resnet18,wide_resnet50_2
    import torch
    model, name=(resnet18(),'resnet18-f37072fd.pth') if kind=='r18' else (wide_resnet50_2(),'wide_resnet50_2-95faca4d.pth')
    path=CACHE/'weights'/name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file('https://download.pytorch.org/models/'+name,str(path),hash_prefix=name.split('-')[1].split('.')[0])
    if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(name.split('-')[1].split('.')[0]): raise ValueError('weight hash')
    model.load_state_dict(torch.load(path,weights_only=True))
    return model
def transform(x,side):
    import torch
    x=x.float().mul_(1/255)
    if side!=32: x=torch.nn.functional.interpolate(x,size=(side,side),mode='bilinear',align_corners=False)
    x.sub_(x.new_tensor([.485,.456,.406]).view(1,3,1,1)).div_(x.new_tensor([.229,.224,.225]).view(1,3,1,1))
    return x.contiguous(memory_format=torch.channels_last)
def features(n,kind,threads=4):
    import torch,time
    torch.set_num_threads(threads)
    path=CACHE/f'{kind}_{n}.npy'
    if path.exists():return
    model=encoder(kind).eval().to(memory_format=torch.channels_last)
    model.fc=torch.nn.Identity()
    x=np.load(CACHE/f'images{n}.npy',mmap_mode='c')
    # Full features are retained. WideResNet uses original image size.
    side=64 if kind=='r18' else 32
    dim=512 if kind=='r18' else 2048
    target=np.lib.format.open_memmap(str(path)+'.tmp',mode='w+',dtype='float32',shape=(len(x),dim))
    start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(x),128):
            z=transform(torch.from_numpy(x[i:i+128]),side)
            target[i:i+len(z)]=model(z).float().numpy()
            if i%8192==0:print(kind,n,i,round(time.monotonic()-start,1),flush=True)
    target.flush()
    Path(str(path)+'.tmp').replace(path)
if __name__=='__main__':
    import sys
    for n in (100,10):
        prep(n);canonical_manifest(n)
    for kind in (sys.argv[1:] or ['r18','wide']):
        for n in (100,10):features(n,kind)
