"""Reproduce the four fixed NM-564 candidates and score each in a limited worker."""

import argparse
import ast
import hashlib
import json
import pathlib
import resource
import subprocess
import sys

CASES = (
    (
        "bounded_moving_avg",
        "def bounded_moving_avg(values, window=4):\n    ",
        ([2, 4, 6, 8, 10], 2),
        [2.0, 3.0, 5.0, 7.0, 9.0],
    ),
    (
        "quicksort_pure",
        "def quicksort_pure(arr):\n    ",
        ([9, 3, 7, 1, 5, 3],),
        [1, 3, 3, 5, 7, 9],
    ),
)
SAFE = {b.__name__: b for b in (len, range, max, round, sum, list, float)}
ALLOWED = {
    "Module",
    "FunctionDef",
    "arguments",
    "arg",
    "Return",
    "Assign",
    "Name",
    "Load",
    "Store",
    "Constant",
    "List",
    "Tuple",
    "For",
    "While",
    "If",
    "IfExp",
    "Call",
    "Subscript",
    "Slice",
    "Attribute",
    "Expr",
    "BinOp",
    "Add",
    "Sub",
    "Mult",
    "FloorDiv",
    "Div",
    "UnaryOp",
    "USub",
    "Compare",
    "Lt",
    "LtE",
    "Gt",
    "GtE",
    "Eq",
    "ListComp",
    "comprehension",
}


def worker():
    resource.setrlimit(resource.RLIMIT_AS, (268435456, 268435456))
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    name, candidate, helper, args = json.load(sys.stdin)
    result = {"guard": "rejected", "calls": 0, "actual": None, "reason": None}
    try:
        tree = ast.parse(candidate + "\n" + helper)
        if len(tree.body) != 2 or any(
            type(n) != ast.FunctionDef or n.decorator_list for n in tree.body
        ):
            raise ValueError("expected two plain functions")
        names = {n.name for n in tree.body}
        if name not in names:
            raise ValueError("missing requested function")
        for n in ast.walk(tree):
            if type(n).__name__ not in ALLOWED:
                raise ValueError("outside admitted grammar")
            if isinstance(n, ast.Name) and n.id.startswith("_"):
                raise ValueError("outside admitted names")
            if isinstance(n, ast.Attribute) and n.attr != "append":
                raise ValueError("outside admitted methods")
            if isinstance(n, ast.Call) and not (
                (isinstance(n.func, ast.Name) and n.func.id in names | set(SAFE))
                or (isinstance(n.func, ast.Attribute) and n.func.attr == "append")
            ):
                raise ValueError("outside admitted calls")
        scope = {"__builtins__": SAFE}
        exec(compile(tree, "<fixed-kata>", "exec"), scope)  # noqa: S102 -- fixed, admitted kata in a resource-limited worker
        result.update(guard="admitted", calls=1)
        result["actual"] = scope[name](*args)
    except (
        SyntaxError,
        ValueError,
        ArithmeticError,
        LookupError,
        TypeError,
        NameError,
        RecursionError,
    ) as exc:
        result["reason"] = type(exc).__name__ + ": " + str(exc).splitlines()[0]
    print(json.dumps(result))


def run(orig, out):
    import time

    sys.path.insert(0, str(orig.resolve()))
    from judan_coder_dojo_sim import CODING_CURRICULUM
    from neurogenic_coder_weights import NeurogenicCoderNet, PythonCodeTokenizer

    root = orig / "models/neuromod-coder-neurogenic"
    weights = root / "weights_judan_10dan.npz"
    tok = root / "tokenizer.json"
    sha = lambda data: hashlib.sha256(data).hexdigest()
    assert (
        sha(weights.read_bytes())
        == "762898311a9fa5f487c1b8f591b31f81c524d686be7413a667478e735abc717f"
    )
    assert (
        sha(tok.read_bytes())
        == "80d760bbbe4d16fdd3d6d528abe4fe21964fdf5f5e56fec0fbcd068a55714e86"
    )
    results = []
    start = time.monotonic()
    for (name, prefix, arguments, expected), kata in zip(CASES, CODING_CURRICULUM):
        for source in ("curriculum", "checkpoint"):
            tokens = 0
            if source == "curriculum":
                candidate = kata.source_code
            else:
                net = NeurogenicCoderNet.load_checkpoint(str(root))
                model_tokenizer = PythonCodeTokenizer.load(str(tok))
                original_decode = model_tokenizer.decode

                def count(ids, original_decode=original_decode):
                    nonlocal tokens
                    tokens = len(ids)
                    return original_decode(ids)

                model_tokenizer.decode = count
                candidate = prefix + net.generate(
                    model_tokenizer, prefix, max_new_tokens=256, temperature=0.35
                )
                assert tokens == 256
            payload = json.dumps(
                [name, candidate, kata.created_utility_code, arguments]
            )
            try:
                sub = subprocess.run(
                    [sys.executable, "-I", "-S", __file__, "--worker"],
                    input=payload,
                    text=True,
                    capture_output=True,
                    timeout=2,
                    check=True,
                )
                score = json.loads(sub.stdout)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                score = {
                    "guard": "worker failed",
                    "calls": None,
                    "actual": None,
                    "reason": type(exc).__name__,
                }
            results.append(
                dict(
                    task=name,
                    producer=source,
                    prefix=prefix,
                    candidate_utf8=candidate,
                    sha256=sha(candidate.encode()),
                    helper_sha256=sha(kata.created_utility_code.encode()),
                    generated_tokens=tokens,
                    expected=expected,
                    passed=score["calls"] == 1 and score["actual"] == expected,
                    **score,
                )
            )
    assert time.monotonic() - start < 30
    data = (
        json.dumps(
            {
                "proposal": "NM-564",
                "checkpoint_sha256": sha(weights.read_bytes()),
                "tokenizer_sha256": sha(tok.read_bytes()),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    assert len(data.encode()) <= 131072
    out.write_text(data)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("original", type=pathlib.Path)
        p.add_argument("output", type=pathlib.Path)
        a = p.parse_args()
        run(a.original, a.output)
