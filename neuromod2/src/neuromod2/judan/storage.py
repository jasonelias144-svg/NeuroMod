"""Read an edition from the full offline ZIP or its unpacked Git source."""
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import numpy as np
from .models import Coder, DecisionHead, SparseTransformer


class Edition:
    def __init__(self, root, stage):
        if not 0 <= stage <= 6:
            raise ValueError('Choose stage 0 (prelude) through 6')
        self.stage = stage
        self.root = Path(root).resolve()
        self.label = f'r{stage:02}'
        self.reference = self.root/'reference/python'
        self.inventory = json.loads((self.reference/'judan'/self.label/'inventory.json').read_text())

    def read(self, name):
        expected, size, locator = self.inventory[name]
        db = self.root/'weights'/f'{self.label}.sqlite3'
        round_head = Path(name).name.startswith('inside_r0') and name.endswith('.npz')
        if db.is_file() and (locator.startswith('weights/') or round_head):
            with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as con:
                row = con.execute('SELECT payload FROM files WHERE name=?',(name,)).fetchone()
                if row is None:
                    raise ValueError(f'Missing stored weight {name}')
                data = row[0]
        elif locator.startswith('weights/'):
            directory = self.reference/'judan'/self.label/'weights'
            parts = sorted(directory.glob(Path(name).name+'.part*'))
            data = b''.join(p.read_bytes() for p in parts)
        else:
            data = (self.reference/locator).read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Incomplete or changed original member: {name}')
        return data

    def arrays(self,name):
        return np.load(io.BytesIO(self.read(name)),allow_pickle=False)

    def transformer(self):
        name = next(n for n in self.inventory if n.endswith('sparse_patch.npz'))
        with self.arrays(name) as patch:
            return SparseTransformer(patch,prelude=self.stage == 0)

    def head(self, number):
        name = next((n for n in self.inventory if Path(n).name.startswith(f'inside_r{number-86:02}_') and n.endswith('.npz')),None)
        if name is None:
            raise ValueError(f'Head {number} was not present in {self.label}')
        with self.arrays(name) as payload:
            return DecisionHead(payload)

    def coder(self, parent_npz):
        """Load supplied parent weights for the historical coder, applying the R6 delta when present.

        Width and interface checks do not authenticate a privately supplied parent.
        """
        with np.load(parent_npz,allow_pickle=False) as parent:
            if parent['b1'].shape != (14784,):
                raise ValueError('The historical Judan coder needs its 14,784-wide parent')
            if self.stage < 6:
                return Coder(parent)
            name = next(n for n in self.inventory if n.endswith('coder_r06_neurogenic_delta.npz'))
            with self.arrays(name) as delta:
                return Coder(parent,delta)
