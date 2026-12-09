"""Record individual circuit measurements against the pinned Wayfarer worker."""

import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"


class Bench:
    def __init__(self, stack, receipts, world):
        self.worker = None
        if world:
            self.worker = stack.enter_context(
                subprocess.Popen(
                    ["node", HERE / "paired_workbench.mjs", world],
                    text=True,
                    bufsize=1,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
            stack.callback(self.worker.stdin.close)
            self.file = stack.enter_context(receipts.open("x"))
            header = json.loads(self.worker.stdout.readline())
            print(json.dumps(header), file=self.file)
        else:
            self.file = stack.enter_context(receipts.open())
            header = json.loads(next(self.file))
        if header != {"pin": PIN}:
            raise ValueError("Unexpected Wayfarer revision")

    def call(self, request):
        if self.worker:
            print(json.dumps(request), file=self.worker.stdin, flush=True)
            response = json.loads(self.worker.stdout.readline())
            print(
                json.dumps([request, response], separators=(",", ":")), file=self.file
            )
        else:
            req, response = json.loads(next(self.file))
            if req != request:
                raise ValueError("Replayed request differs")
        return response

    def finish(self):
        if self.worker:
            self.worker.stdin.close()
            if self.worker.wait():
                raise ValueError("World exited early")
        elif self.file.readline():
            raise ValueError("Unexpected trailing receipts")
