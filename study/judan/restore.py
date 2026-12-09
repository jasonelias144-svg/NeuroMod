"""Restore one edition's publicly distributable historical files at their exact original paths."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'neuromod2/src/neuromod2'))
from judan import Edition

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',type=int,choices=range(7))
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    if args.destination.exists():
        p.error('Choose a new directory for this edition')
    edition=Edition(ROOT,args.stage)
    # Only locally distributed inventory names are accepted. Refuse mapped absolute/traversal paths.
    for name in edition.inventory:
        if Path(name).is_absolute() or '..' in Path(name).parts:
            p.error('Invalid member path')
    args.destination.mkdir(parents=True)
    for name in edition.inventory:
        target=args.destination/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(edition.read(name))
    print(f'Restored {len(edition.inventory)} SHA-256-verified files')
