import itertools
import sqlite3

import pytest
from neuromod2.coding_studio import initialize, recall, review
from neuromod2.growing_coder import GrowingCoder
from neuromod2.studio_coder import StudioCoder


def test_filing_and_reopening(tmp_path):
    model = StudioCoder(GrowingCoder(16, 8), {})
    feedback = [[*x, int(all(x))] for x in itertools.product(range(2), repeat=3)]
    model.teach_memory(feedback)
    path = tmp_path / "notes.db"
    with sqlite3.connect(path) as db:
        initialize(db)
        for revision, bits, wanted, publish, filed in [
            (3, "0011", "0011", True, True),
            (2, "1100", "1100", True, False),
            (5, "0001", "1110", True, False),
            (6, "1010", "1010", False, False),
            (3, "1110", "1110", True, False),
        ]:
            assert (
                review(db, model, 7, "gallery", bits, wanted, publish, revision)[
                    "filed"
                ]
                == filed
            )
    with sqlite3.connect(path) as db:
        assert recall(db, 7, "gallery") == {"revision": 3, "bits": "0011"}
        assert recall(db, 19, "gallery") is None and recall(db, 7, "garden") is None
        assert review(db, model, 7, "gallery", "1100", "1100", True, 4)["filed"]


def test_malformed_commands_do_not_write():
    model = StudioCoder(GrowingCoder(16, 8), {})
    with sqlite3.connect(":memory:") as db:
        initialize(db)
        with pytest.raises(ValueError):
            review(db, model, 7, "garden", "1200", "1100", True, 1)
        with pytest.raises(ValueError):
            review(db, model, 7, "garden", "1100", "1100", True, -1)
        assert recall(db, 7, "garden") is None
