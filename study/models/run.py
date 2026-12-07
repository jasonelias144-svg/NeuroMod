"""Launch two owned localhost inference servers and exercise the compiled Rust stage."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MODELS = [
    ("DEFAULT", "SmolLM2-135M-Instruct", "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"),
    ("LARGE", "Qwen2.5-3B-Instruct", "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"),
]
FIELDS = ["phase", "case", "order", "role", "model", "weight_bytes", "answer", "expected", "completion_tokens"]


def start(stack, directory, server, weights, name):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log = stack.enter_context((directory / f"{name}.log").open("w+"))
    worker = subprocess.Popen([server, "-m", weights, "--alias", name, "--host", "127.0.0.1",
                               "--port", str(port), "-c", "512", "-t", "2", "-np", "1",
                               "-ngl", "0"], stdout=log, stderr=log)
    def stop():
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    stack.callback(stop)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(180):
        if worker.poll() is not None:
            log.seek(0)
            raise RuntimeError(f"Server exited: {log.read()[-2400:]}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as reply:
                if any(row["id"] == name for row in json.load(reply)["data"]):
                    return port
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{name} did not become ready")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--small-weights", type=Path)
    parser.add_argument("--large-weights", type=Path)
    parser.add_argument("--mode", choices=["small", "large", "matrix"], default="small")
    args = parser.parse_args()
    selected = {"small": [0], "large": [1], "matrix": [0, 1]}[args.mode]
    phases = {"small": [0], "large": [3], "matrix": range(5)}[args.mode]
    weights_by_model = [args.small_weights, args.large_weights]
    for index in selected:
        if weights_by_model[index] is None:
            parser.error(f"Missing weights for {MODELS[index][1]}")
    env = dict(os.environ, NEUROMOD_MODE=args.mode)
    with ExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for index in selected:
            prefix, name, digest = MODELS[index]
            weights = weights_by_model[index]
            with weights.open("rb") as f:
                h = hashlib.sha256()
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError(f"Unexpected weights for {name}")
            port = start(stack, directory, args.server, weights, name)
            for key, value in dict(MODEL=name, PORT=port, BYTES=weights.stat().st_size).items():
                env[f"NEUROMOD_{prefix}_{key}"] = str(value)
        run = subprocess.run(["cargo", "run", "--quiet", "--offline", "--locked", "--manifest-path",
                              str(ROOT / "rust/Cargo.toml"), "--example", "model_switch"],
                             check=True, text=True, stdout=subprocess.PIPE, env=env, timeout=600)
    rows = list(csv.DictReader(io.StringIO(run.stdout), fieldnames=FIELDS, delimiter="\t"))
    cases = {r["case"] for r in rows}
    if len(cases) < 2:
        raise ValueError("Missing stage decisions")
    expected_keys = {(str(p), c, str(n)) for c in cases for p in phases for n in (1, 2, 3)}
    if len(rows) != len(expected_keys) or {(r["phase"], r["case"], r["order"]) for r in rows} != expected_keys:
        raise ValueError("Missing or duplicate inference")
    for r in rows:
        p, n = int(r["phase"]), int(r["order"])
        wanted = MODELS[int(n <= p < 4)][1]
        if r["model"] != wanted or r["role"] != ("specialist","reviewer","coordinator")[n-1]:
            raise ValueError("Wrong occupant or role")
        if int(r["completion_tokens"]) <= 0 or r["answer"] not in ("A", "B"):
            raise ValueError("Missing inference receipt")
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
