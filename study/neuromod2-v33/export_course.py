"""Export all five residents and compare live ONNX, HTTP and PyTorch predictions."""

import argparse
import json
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
from neuromod2.portable_coder import load_portable
from neuromod2.portable_graph import graph_bytes
from neuromod2.portable_studio import Studio, digest, server
from train import SEEDS, dump


def prepare(root):
    exports = root / "exports"
    exports.mkdir(exist_ok=True)
    graphs = {}
    for seed in SEEDS:
        m = load_portable(root / "model.sqlite", seed, after=False)
        vocab = json.dumps(
            sorted(m.tokens, key=m.tokens.get), ensure_ascii=False
        ).encode()
        raw = graph_bytes(m.coder, seed)
        (exports / f"coder-{seed}.onnx").write_bytes(raw)
        graphs[str(seed)] = digest(raw)
    (exports / "vocabulary.json").write_bytes(vocab)
    dump(
        exports / "index.json",
        {"release": "33.0.0", "vocabulary_sha256": digest(vocab), "residents": graphs},
    )


def exercise(root):
    service = Studio(root / "exports")
    held = np.load(root / "holdout.npy", allow_pickle=False)[:, :6]
    totals = {}
    with server(service) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{httpd.server_port}"
            with urlopen(base, timeout=10) as r:
                assert "Suggest next token" in r.read().decode()
            with urlopen(base + "/api/status", timeout=10) as r:
                assert json.load(r)["seeds"] == list(SEEDS)
            for seed in SEEDS:
                m = load_portable(root / "model.sqlite", seed, after=False)
                session = service.session(seed)
                rng = np.random.default_rng(330 + seed)
                peak = 0.0
                correct = 0
                total = 0
                for x in [
                    np.zeros((1, 6), np.int64),
                    np.full((1, 6), 1023, np.int64),
                    rng.integers(0, 1024, (37, 6)),
                    *np.array_split(held, 8),
                ]:
                    x = np.ascontiguousarray(x, dtype=np.int64)
                    with torch.no_grad():
                        expected = m.coder(torch.from_numpy(x)).numpy()
                    out = session.run(["logits"], {"ids": x})[0]
                    peak = max(peak, float(np.max(np.abs(expected - out))))
                    correct += int((expected.argmax(1) == out.argmax(1)).sum())
                    total += len(x)
                query = "def pulse(n):"
                req = Request(
                    base + "/api/complete",
                    data=json.dumps({"seed": seed, "prompt": query}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=10) as r:
                    top = json.load(r)["tokens"]
                with torch.no_grad():
                    prob = m.coder(m.encode(query)).softmax(-1)[0]
                vocab = service.vocab
                prob_5, inds = prob.topk(5)
                assert [t[0] for t in top] == [vocab[i] for i in inds]
                assert np.allclose([t[1] for t in top], prob_5.numpy(), atol=1e-5)
                assert peak < 1e-4 and correct == total
                totals[str(seed)] = {
                    "contexts": total,
                    "argmax_matches": correct,
                    "max_abs_logit_difference": round(peak, 8),
                    "http_top_five": [t[0] for t in top],
                    "graph_sha256": service.manifest["residents"][str(seed)],
                }
        finally:
            httpd.shutdown()
            worker.join()
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("edition", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.export:
        prepare(a.edition)
    dump(a.report, exercise(a.edition))
