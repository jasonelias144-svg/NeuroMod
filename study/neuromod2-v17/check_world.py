"""Compare public rehearsal receipts with independently read state from the Wayfarer database."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def verify(store, receipts):
    entries=[json.loads(line) for line in receipts.read_text().splitlines()]
    expected={}
    clocks=set()
    for command,receipt in entries:
        edition=command["edition"]
        if command["op"] in ("begin","close"):
            if command["op"]=="close":clocks.add(edition)
            continue
        assert command["id"]==receipt["id"] and receipt["status"]==201 and receipt["readback"]==200
        key=edition,receipt["opening"]
        pair=expected.setdefault(key,{})
        assert command["op"] not in pair
        pair[command["op"]]=receipt
    with closing(sqlite3.connect(store.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
        actual={}
        for key,value in db.execute("SELECT key,value FROM objects WHERE key LIKE 'music/unfinished-duets/v1/%'"):
            edition,opening=key.split("/")[-2:]
            raw=json.loads(value)
            assert raw["id"]==opening
            actual[edition,opening]=raw
        assert actual.keys()==expected.keys()
        for key,pair in expected.items():
            raw=actual[key]
            assert raw["call"]["fingerprint"]!=raw["response"]["fingerprint"]
            for op,field in (("open","call"),("answer","response")):
                r=pair[op]
                assert raw[field]["id"]==r["id"]
                assert raw[field]["music"]["score"]==r["score"] and raw[field]["music"]["instrument"]==r["instrument"]
        closed={key.split("/")[-1] for key,value in db.execute("SELECT key,value FROM objects WHERE key LIKE 'community-watch/v1/%'") if json.loads(value)["closed"]}
        assert clocks==closed and len(closed)==15
    return {"completed_duets":len(actual),"closed_editions":len(clocks),"acknowledged_score_writes":sum(len(p) for p in expected.values())}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("store",type=Path)
    p.add_argument("--receipts",type=Path,default=Path(__file__).with_name("commons-receipts.jsonl"))
    a=p.parse_args()
    print(json.dumps(verify(a.store,a.receipts),sort_keys=True))
