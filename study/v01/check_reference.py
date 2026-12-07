"""Run shared behavioral probes against the untouched v1.0.0 Python source."""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "reference/python/v1.0.0"))
from fractal_ummi_v2 import (
    Budget, DownwardPriors, Manifest, Order1Module, Order2PlasticCascade,
    PlasticTrustMatrix, Request, Scratchpad, UpwardErrorSignals,
)


def observe(row):
    pad = Scratchpad()
    target = int(row["target"])

    def leaf(name, operation):
        def call(request, board):
            return operation(request, board), 0.99, 1, UpwardErrorSignals()
        return Order1Module(Manifest(name, 1, [], 1, 1.0), pad, call)

    children = {
        "inc": leaf("inc", lambda r, _: {"value": r.payload["value"] + 1}),
        "double": leaf("double", lambda r, _: {"value": r.payload["value"] * 2}),
    }
    verifier = leaf("check", lambda r, b: {
        "passed": b.read(r.scratchpad_ref, "candidate")["value"] == target
    })
    cascade = Order2PlasticCascade(
        Manifest("root", 2, [], 1, 1.0), pad, children, verifier,
        PlasticTrustMatrix({"inc": 0.9, "double": 0.8}),
    )
    budget = Budget(*(int(row[key]) for key in ("depth", "ms", "tokens")))
    result = cascade.invoke(Request(
        "propose", {"value": int(row["input"])}, pad.create(), budget, DownwardPriors()
    ))
    return result.status, str(result.output["value"])


if __name__ == "__main__":
    with HERE.joinpath("cascade.tsv").open() as src:
        for row in csv.DictReader(src, delimiter="\t"):
            actual = observe(row)
            expected = row["python_status"], row["python_value"]
            if actual != expected:
                raise AssertionError((row["case"], expected, actual))
            print(row["case"], *actual)
    for parent, expected in [((3, 1000, 500), (2, 600, 300)), ((2, 20, 10), (1, 100, 64))]:
        child = Budget(*parent).slice_for_child()
        actual = child.remaining_depth, child.max_latency_ms, child.max_tokens
        if actual != expected:
            raise AssertionError((parent, expected, actual))
        print("slice", parent, actual)
