"""Reuse the byte-identical diagnostic tables embedded in the original audit ZIP."""
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = Path('deliverables/Data_Quality_Audit_Experiments_and_Results.zip')


def diagnostic_hashes(root=ROOT, *, restore=False):
    hashes = {}
    with ZipFile(root / ARCHIVE) as archive:
        for member in archive.namelist():
            path = Path(member)
            if path.parent != Path('cache') or not path.match('diag_*.npz'):
                continue
            data = archive.read(member)
            expected = hashlib.sha256(data).hexdigest()
            name = 'audit/' + member
            target = root / name
            if restore and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    tmp.write(data)
                Path(tmp.name).replace(target)
            if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Audit diagnostic differs from embedded archive: {name}')
            hashes[name] = expected
    return hashes
