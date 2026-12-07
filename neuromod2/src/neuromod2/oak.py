"""Year-sized immutable SQLite shards with verified local recovery and streamed recall."""

import hashlib
import os
import shutil
import sqlite3
import tempfile
from collections import deque
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def copy_atomic(source, destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        shutil.copyfile(source, name)
        os.replace(name, destination)
    finally:
        name.unlink(missing_ok=True)


class OakArchive:
    """Each year is published once. Open shards can be read concurrently."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        with closing(self.catalog()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS years(year INTEGER PRIMARY KEY, digest TEXT NOT NULL)"
            )

    @classmethod
    def restore(cls, folder, years):
        """Materialize the published exemplar values as database files without fitting."""
        store = cls(folder)
        for year, samples in enumerate(years):
            store.save_year(year, samples)
        return store

    def catalog(self):
        return sqlite3.connect(self.folder / "catalog.sqlite")

    def save_year(self, year, rows):
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            path = Path(tmp) / "snapshot.sqlite"
            with closing(sqlite3.connect(Path(tmp) / "draft.sqlite")) as draft:
                draft.execute(
                    "CREATE TABLE samples(level INTEGER, domain INTEGER, cue BLOB, response BLOB)"
                )
                draft.execute("CREATE INDEX topic ON samples(level,domain)")
                draft.executemany(
                    "INSERT INTO samples VALUES(?,?,?,?)",
                    (
                        (
                            lvl,
                            domain,
                            np.asarray(x, dtype="<f8").tobytes(),
                            np.asarray(y, dtype="<f8").tobytes(),
                        )
                        for lvl, domain, x, y in rows
                    ),
                )
                draft.commit()
                with closing(sqlite3.connect(path)) as snapshot:
                    draft.backup(snapshot)
            sig = checksum(path)
            with closing(self.catalog()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                existing = db.execute(
                    "SELECT digest FROM years WHERE year=?", (year,)
                ).fetchone()
                if existing and existing[0] != sig:
                    raise ValueError("this year already has a different snapshot")
                for ext in (".backup", ".sqlite"):
                    copy_atomic(path, self.folder / (sig + ext))
                db.execute("INSERT OR IGNORE INTO years VALUES(?,?)", (year, sig))

    def open_year(self, year):
        with closing(self.catalog()) as db:
            row = db.execute(
                "SELECT digest FROM years WHERE year=?", (year,)
            ).fetchone()
        if row is None:
            raise KeyError(year)
        sig = row[0]
        primary, backup = (self.folder / (sig + ext) for ext in (".sqlite", ".backup"))
        if not primary.exists() or checksum(primary) != sig:
            if not backup.exists() or checksum(backup) != sig:
                raise ValueError("neither copy of the year verifies")
            copy_atomic(backup, primary)
        return sqlite3.connect(
            primary.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )


class OakRecall:
    """Rank same-level exemplars, or use the best known child in that domain."""

    def __init__(self, archive, sealed_years):
        self.hot = deque(maxlen=24)
        self.handles = ExitStack()
        self.years = []
        try:
            for year in sealed_years:
                self.years.append(
                    self.handles.enter_context(closing(archive.open_year(year)))
                )
        except BaseException:
            self.handles.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.handles.close()

    def learn(self, level, domain, cue, answer):
        self.hot.append((level, domain, np.asarray(cue), answer))

    def candidates(self, level, domain):
        for lvl, dom, x, y in self.hot:
            if lvl == level and dom == domain:
                yield x, y
        for db in self.years:
            for x, y in db.execute(
                "SELECT cue,response FROM samples WHERE level=? AND domain=? ORDER BY rowid",
                (level, domain),
            ):
                yield np.frombuffer(x, dtype="<f8"), np.frombuffer(y, dtype="<f8")

    def predict(self, level, domain, cue):
        q = np.asarray(cue)
        for layer in range(level, -1, -1):
            best, score = None, -float("inf")
            for x, y in self.candidates(layer, domain):
                match = float(q @ x)
                if match > score:
                    best, score = y, match
            if best is not None:
                return list(best)
        return [0.0] * 6
