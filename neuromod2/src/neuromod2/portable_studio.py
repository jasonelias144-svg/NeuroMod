"""Use a resident's exported ONNX coder from a loopback-only studio."""

import argparse
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .code_tokens import LEX


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Studio:
    def __init__(self, directory):
        self.root = Path(directory)
        self.manifest = json.loads((self.root / "index.json").read_bytes())
        self.residents = tuple(sorted(map(int, self.manifest["residents"])))
        raw = (self.root / "vocabulary.json").read_bytes()
        if digest(raw) != self.manifest["vocabulary_sha256"]:
            raise ValueError("Vocabulary checksum differs")
        self.vocab = json.loads(raw)
        self.ids = {v: i for i, v in enumerate(self.vocab)}
        self.sessions = {}
        self.lock = threading.Lock()

    def session(self, seed):
        if seed not in self.residents:
            raise ValueError("Unknown resident")
        with self.lock:
            if seed not in self.sessions:
                raw = (self.root / f"coder-{seed}.onnx").read_bytes()
                if digest(raw) != self.manifest["residents"][str(seed)]:
                    raise ValueError("Resident graph checksum differs")
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    raw, opts, providers=["CPUExecutionProvider"]
                )
                meta = session.get_modelmeta().custom_metadata_map
                if meta.get("resident") != str(seed) or meta.get("release") != "33.0.0":
                    raise ValueError("Graph belongs to a different resident or release")
                self.sessions[seed] = session
        return self.sessions[seed]

    def complete(self, seed, prompt):
        if not isinstance(prompt, str) or len(prompt) > 2048:
            raise ValueError("Use up to 2048 characters of code")
        tokens = [self.ids.get(t, self.ids["<UNK>"]) for t in LEX.findall(prompt)]
        x = np.array([([self.ids["<PAD>"]] * 6 + tokens)[-6:]], dtype=np.int64)
        logits = self.session(seed).run(["logits"], {"ids": x})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return {
            "seed": seed,
            "tokens": [
                [self.vocab[i], float(p[i])] for i in np.argsort(-p, kind="stable")[:5]
            ],
        }


def server(studio, port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, mime="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply(
                    200,
                    Path(__file__).with_name("portable_studio.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif self.path == "/api/status":
                self.reply(
                    200,
                    {
                        "runtime": "ONNX Runtime " + ort.__version__,
                        "seeds": studio.residents,
                        "release": "33.0.0",
                    },
                )
            else:
                self.reply(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path != "/api/complete":
                self.reply(404, {"error": "Unknown route"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("Invalid request size")
                obj = json.loads(self.rfile.read(size))
                if (
                    not isinstance(obj, dict)
                    or type(obj.get("seed")) is not int
                    or "prompt" not in obj
                ):
                    raise ValueError("Supply a resident number and a prompt")
                out = studio.complete(obj["seed"], obj["prompt"])
            except (ValueError, TypeError) as error:
                self.reply(400, {"error": str(error)})
                return
            self.reply(200, out)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exports", type=Path, default=Path("exports"))
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    with server(Studio(a.exports), a.port) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
