"""Characterize the archived v1 SQLite behavior on disposable files."""

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REFERENCE = Path(__file__).resolve().parents[2] / "reference" / "python"
STORAGE_MODULES = (
    "sqlite_memory.py",
    "cls_module_memory.py",
    "bounded_memory.py",
    "fractal_registry.py",
    "order_promotion.py",
)


def main():
    for name in STORAGE_MODULES:
        copies = [REFERENCE / f"v{version}.0.0" / name for version in range(1, 5)]
        assert len({hashlib.sha256(p.read_bytes()).digest() for p in copies}) == 1, name

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REFERENCE / "v1.0.0"))
    from bounded_memory import BoundedModuleMemoryDB
    from cls_module_memory import ModuleMemoryDB
    from sqlite_memory import SQLiteTrustMatrix

    with TemporaryDirectory() as directory:
        root = Path(directory)
        bounded = BoundedModuleMemoryDB(str(root / "bounded.db"), 2, 0)
        try:
            for task in ("first", "second", "third"):
                bounded.store_experience(task, {"example": task}, verified=True)
            assert bounded.count() == 2
            assert bounded.retrieve_few_shot("first") == []
            assert len(bounded.retrieve_few_shot("third")) == 1
        finally:
            bounded.close()

        memory = ModuleMemoryDB(str(root / "consolidation.db"))
        try:
            for task in ("one", "two"):
                memory.store_experience(task, {"value": 1}, verified=True)
            dataset = str(root / "examples.jsonl")
            assert memory.export_lora_dataset(dataset, "test") == 2
            assert len(Path(dataset).read_text().splitlines()) == 2
            assert memory.export_lora_dataset(dataset, "test") == 0
        finally:
            memory.close()

        trust_args = (str(root / "trust.db"), "office", ["specialist"])
        first = SQLiteTrustMatrix(*trust_args)
        second = SQLiteTrustMatrix(*trust_args)
        try:
            first.update("domain", "specialist", 0.8, True)
            second.update("domain", "specialist", 0.8, True)
        finally:
            first.close()
            second.close()

        reopened = SQLiteTrustMatrix(*trust_args)
        try:
            assert reopened.records["domain", "specialist"].calls == 1
        finally:
            reopened.close()

    print("Five storage modules match across v1–v4.")
    print("Three pending verified episodes at cap two: first evicted.")
    print("Two verified examples exported without training: repeat export returns zero.")
    print("Two overlapping trust handles, one update each: reopened call count is one.")


if __name__ == "__main__":
    main()
