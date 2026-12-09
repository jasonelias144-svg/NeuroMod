import sqlite3
from contextlib import closing

import pytest
import torch
from neuromod2.growing_coder import record, sqlite_tensors
from neuromod2.origin import OriginResident, load_route


def test_restore_both_phases_and_reject_nonfinite():
    resident = OriginResident(torch.nn.Identity())
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table states(seed,role,data,sha256,primary key(seed,role))")
        for phase, bias in (("course", -1), ("commons", 1)):
            with torch.no_grad():
                for p in resident.router.parameters():
                    p.zero_()
                resident.router[-1].bias.fill_(bias)
            record(
                db,
                7,
                "origin." + phase,
                {"tensors": sqlite_tensors(db, resident.router)},
            )
        for phase, want in (("commons", True), ("course", False)):
            load_route(db, resident, 7, phase)
            assert bool(resident.trust([0.5] * 8) >= 0.5) == want
        with pytest.raises(ValueError):
            resident.trust([0] * 7 + [float("nan")])
        with pytest.raises(KeyError):
            load_route(db, resident, 99, "course")
