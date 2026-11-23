"""Capture atomic experiment outputs, resumable weights and verified baseline in one archive."""
import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
from report_status import BASE, ROOT, OUTPUT, RESULTS, write_report

def digest(stream):
    h = hashlib.sha256()
    for part in iter(lambda: stream.read(1 << 20), b''):
        h.update(part)
    return h.hexdigest()

def collect():
    assets = set(BASE.glob('*.py')) | {BASE/'requirements.txt', BASE/'REPRODUCE.md'}
    supplement = RESULTS / 'alternative_datasets'
    downloaded = supplement / 'data'
    assets.update(p for p in RESULTS.rglob('*') if p.is_file() and downloaded not in p.parents
                  and p.suffix in {'.json','.csv','.parquet','.npz'})
    assets.update(supplement.glob('*.py'))
    assets.update(supplement.glob('*.md'))
    assets.update((RESULTS/'failure_analysis').glob('*.md'))
    assets.update((RESULTS/'structural_revision').glob('*.md'))
    assets.update((RESULTS/'partial_training').glob('*.md'))
    exchange_design=OUTPUT/'Data_Quality_Budgeted_Exchange_Design_KO.md'
    if exchange_design.is_file():
        assets.add(exchange_design)
    for pattern in ('head_*.npz','eligible_test_*.npy','cifar101_eligible.npy','v2_*.npz','replica_*.npz','trainlabels*.npy','partial_features_*.npz','partial_teacher_*.npy'):
        assets.update((BASE/'cache').glob(pattern))
    assets.update((BASE/'logs').glob('*.log'))
    assets.update(ROOT/name for name in ('features10.log','features100.log') if (ROOT/name).exists())
    assets.update((ROOT/'audit').glob('*.py'))
    from audit_archive import diagnostic_hashes
    embedded = diagnostic_hashes()
    assets.update(p for p in (ROOT/'audit'/'cache').glob('diag_*.npz')
                  if str(p.relative_to(ROOT)) not in embedded)
    for k in ('labels_10_random_label1.npz','labels_100_noisy_label.npz'):
        assets.add(ROOT/'audit'/'cache'/k)
    for k in ('source_10.json','source_100.json','runtime.json'):
        assets.add(ROOT/'audit'/'results'/k)
    assets.update(ROOT/'deliverables'/name for name in (
        'Data_Quality_Audit_Experiments_and_Results.zip',
        'Data_Quality_Evaluation_v2_Final_Design_KO.md','Data_Quality_Evaluation_v2_Results_KO.md'))
    return assets

def write_archive(previous=None):
    path = OUTPUT/'Data_Quality_Evaluation_v2_Experiments.zip'
    if previous is None and path.is_file():
        previous=path
    partial = path.with_suffix('.zip.partial')
    hashes = {}
    with tempfile.TemporaryDirectory(dir=BASE) as staging:
        stage = Path(staging)
        checkpoint_files = {}
        checkpoints = BASE/'cache'/'checkpoints'
        recent_finished = {}
        for p in sorted(checkpoints.glob('*.final.pt'), key=lambda q:q.stat().st_mtime_ns):
            tag = p.name.removesuffix('.final.pt')
            if (RESULTS/'training'/(tag+'.json')).exists():
                recent_finished[tag.split('_',1)[0]] = p
        for p in checkpoints.glob('*.pt'):
            if p.name.endswith('.final.pt'):
                tag = p.name.removesuffix('.final.pt')
                pending = not (RESULTS/'training'/(tag+'.json')).exists() or (
                    tag.startswith('10_') and not (RESULTS/'training'/(tag+'.cifar101.npz')).exists())
                if not pending and p not in recent_finished.values():
                    continue
            snap = stage/p.name
            try:
                os.link(p,snap)
            except FileNotFoundError:
                continue
            checkpoint_files[str(p.relative_to(ROOT))] = snap
        batch_dir = stage/'batch_checkpoints'
        batch_dir.mkdir()
        for p in (BASE/'cache/batch_checkpoints').glob('*.pt'):
            snap = batch_dir/p.name
            try:
                os.link(p,snap)
            except FileNotFoundError:
                continue
            checkpoint_files[str(p.relative_to(ROOT))] = snap
        extra_dir=stage/'partial_full'
        extra_dir.mkdir()
        for p in (BASE/'cache/partial_full').glob('*.pt'):
            snap=extra_dir/p.name
            try:
                os.link(p,snap)
            except FileNotFoundError:
                continue
            checkpoint_files[str(p.relative_to(ROOT))]=snap
        status = write_report(checkpoint_dir=stage, batch_dir=batch_dir)
        from frozen_archive import build as build_frozen_archive, restore as restore_frozen
        if (RESULTS/'partial_training/frozen_archive_index.json').is_file():
            restore_frozen()
        coding=build_frozen_archive() if (RESULTS/'partial_training/frozen').is_dir() else {}
        files = {str(p.relative_to(ROOT)):p for p in collect()}
        finished = {p.stem for p in files.values()
                    if p.parent == RESULTS/'training' and p.suffix == '.json'}
        if len(finished) != status['training_complete']:
            raise RuntimeError('A model finished during capture. Retry the snapshot.')
        for name, snap in checkpoint_files.items():
            if snap.parent == batch_dir and snap.stem not in status['batch_at_capture']:
                continue
            if snap.parent==extra_dir and not snap.name.endswith('.final.pt'):
                tag=snap.stem.rsplit('.',1)[0]
                if (RESULTS/'partial_training/resnet30'/(tag+'.json')).exists():
                    continue
            if snap.name.endswith('.final.pt') or snap.stem not in finished:
                files[name] = snap
        from capture_continuity import check_capture
        capture=check_capture(files,checkpoint_files,status,previous)
        section_full={tag.removeprefix('resnet30/'):record for tag,record in capture['active'].items() if tag.startswith('resnet30/')}
        if section_full:
            report=OUTPUT/'Data_Quality_Evaluation_v2_Results_KO.md'
            lines=['','#### 보관 시점의 후속 전체 학습','']
            for tag,record in section_full.items():
                line=f"{status['as_of_et']} 기준 {tag}의 저장된 전체 에포크는 {record['epochs']}/30이다."
                if record['batch']:
                    line+=f" 다음 에포크의 {record['batch']}/{record['batches']}배치와 순열을 함께 보관했다."
                lines.append(line)
            report.write_text(report.read_text(encoding='utf-8').rstrip()+'\n'+'\n'.join(lines)+'\n',encoding='utf-8')
        newest=RESULTS/'partial_training'/'score_status.json'
        if newest.exists() and capture['sections_9_8']!=json.loads(newest.read_text())['conditions']:
            raise RuntimeError('New predictions still await independent scoring. Retry after scoring.')
        continuity=RESULTS/'capture_continuity.json'
        ct=continuity.with_suffix('.pending')
        ct.write_text(json.dumps(capture,indent=2,ensure_ascii=False))
        ct.replace(continuity)
        files[str(continuity.relative_to(ROOT))]=continuity
        for raw, encoded in coding.items():
            with files[raw].open('rb') as stream:
                if digest(stream)!=encoded['original_sha256']:
                    raise ValueError(f'Frozen predictions changed during packaging: {raw}')
            files.pop(raw)
            files[encoded['path']]=ROOT/encoded['path']
        with ZipFile(partial,'w',allowZip64=True) as archive:
            for name,p in sorted(files.items()):
                info=ZipInfo.from_file(p,name)
                # torch.save stores raw tensor bytes inside its ZIP container.
                compressed=p.suffix in {'.zip','.npz','.parquet'}
                info.compress_type=ZIP_STORED if compressed else ZIP_DEFLATED
                h=hashlib.sha256()
                with p.open('rb') as src, archive.open(info,'w') as target:
                    for part in iter(lambda:src.read(1<<20),b''):
                        target.write(part);h.update(part)
                hashes[name]=h.hexdigest()
            archive.writestr('SHA256SUMS.json',json.dumps(hashes,indent=2,sort_keys=True),compress_type=ZIP_DEFLATED)
    with ZipFile(partial) as archive:
        index=json.loads(archive.read('SHA256SUMS.json'))
        assert set(index)|{'SHA256SUMS.json'}==set(archive.namelist())
        for key, expected in index.items():
            with archive.open(key) as f:
                assert digest(f)==expected, key
    partial.replace(path)
    return dict(files=len(hashes),bytes=path.stat().st_size,path=str(path))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--previous',type=Path)
    args=parser.parse_args()
    with (BASE/'logs/package_results.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        with (BASE/'logs/partial_score.lock').open('a') as scores:
            fcntl.flock(scores,fcntl.LOCK_EX)
            print(json.dumps(write_archive(args.previous)))
