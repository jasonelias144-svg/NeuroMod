"""Bundle the reviewed Git sources and seven explicitly populated SQLite weight stores."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT/'reference/python'
DIRECT = ROOT/'neuromod2/src/neuromod2/judan'


def archive_member(out,name,content):
    info=zipfile.ZipInfo(name,date_time=(2026,12,9,0,0,0))
    info.compress_type=zipfile.ZIP_STORED if name.endswith('.zip') else zipfile.ZIP_DEFLATED
    info.external_attr=0o100644<<16
    out.writestr(info,content,compresslevel=1)


def build(target):
    emitted=set()
    with zipfile.ZipFile(target,'x',allowZip64=True) as out:
        def put(name,raw):
            if name in emitted:
                return
            archive_member(out,name,raw)
            emitted.add(name)
        for stage in range(7):
            label=f'r{stage:02}'
            inventory_path=REFERENCE/'judan'/label/'inventory.json'
            put(str(inventory_path.relative_to(ROOT)),inventory_path.read_bytes())
            inventory=json.loads(inventory_path.read_text())
            with closing(sqlite3.connect(':memory:')) as db:
                db.execute('CREATE TABLE files(name TEXT PRIMARY KEY, sha256 TEXT NOT NULL, payload BLOB NOT NULL)')
                for name,(sha,size,loc) in inventory.items():
                    if loc.startswith('weights/'):
                        directory=REFERENCE/'judan'/label/'weights'
                        raw=b''.join(p.read_bytes() for p in sorted(directory.glob(Path(name).name+'.part*')))
                    else:
                        raw=(REFERENCE/loc).read_bytes()
                    if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=sha:
                        raise ValueError(f'Original member changed: {label} / {name}')
                    round_head = Path(name).name.startswith('inside_r0') and name.endswith('.npz')
                    if loc.startswith('weights/') or round_head:
                        db.execute('INSERT INTO files VALUES(?,?,?)',(name,sha,raw))
                    if not loc.startswith('weights/'):
                        put('reference/python/'+loc,raw)
                db.commit()
                put(f'weights/{label}.sqlite3',db.serialize())
        for path in sorted(DIRECT.glob('*.py')):
            put(str(path.relative_to(ROOT)),path.read_bytes())
        for path in sorted(Path(__file__).parent.glob('*')):
            if path.is_file() and path.suffix in ('.py','.json','.md'):
                put(str(path.relative_to(ROOT)),path.read_bytes())
        put('README.md',(Path(__file__).parent/'README.md').read_bytes())
        put('run.py',b"from pathlib import Path\nimport sys\nroot=Path(__file__).resolve().parent\nsys.path.insert(0,str(root/'neuromod2/src/neuromod2'))\nfrom judan.__main__ import main\nif __name__=='__main__':\n    sys.argv[1:1]=['--root',str(root)]\n    main()\n")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    build(p.parse_args().output)
