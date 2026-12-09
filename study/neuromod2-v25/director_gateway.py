"""Verify the learned native chooser through the original loopback-only gateway adapter."""

import json
from http.server import HTTPServer
from threading import Thread
from urllib.request import Request, urlopen

from fractal_ummi_v2 import Manifest, Response, Scratchpad
from neuromod2.director import DirectorSession, Offer
from neuromod2.storage import Memory
from ummi_gateway import make_gateway_handler


def probe(model, digest):
    class Endpoint:
        manifest = Manifest("native-director", 3, ["choose"], 10, 1.0)

        def invoke(self, request):
            # The request handles a purpose and a list of structured offers.
            msg = json.loads(request.task)
            with Memory(":memory:") as memory:
                session = DirectorSession(model, memory, digest, ("library", "garden"))
                if not session.direct(msg["source"], msg["purpose"]):
                    return Response(
                        "declined", {}, 0.0, 0, 0, "unrecognized course or purpose"
                    )
                key, reply = session.act([Offer(**v) for v in msg["offers"]])
                return Response(
                    reply.status, {"chosen": key}, 1.0, 0, 0, "/".join(reply.path)
                )

    with HTTPServer(
        ("127.0.0.1", 0), make_gateway_handler(Endpoint(), Scratchpad())
    ) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/"
            with urlopen(url + "models", timeout=5) as res:
                entry = json.load(res)["data"][0]
            msg = {
                "source": digest,
                "purpose": "garden",
                "offers": [
                    {"key": "book", "purpose": "library", "merit": 9},
                    {"key": "seed", "purpose": "garden", "merit": 2},
                ],
            }
            envelope = {"messages": [{"role": "user", "content": json.dumps(msg)}]}
            request = Request(
                url + "chat/completions",
                data=json.dumps(envelope).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=5) as res:
                reply = json.load(res)
            answer = json.loads(reply["choices"][0]["message"]["content"])
            assert (
                entry["id"] == reply["model"] == "native-director"
                and answer["chosen"] == "seed"
            )
            assert reply["ummi_trace"]["trace_summary"] == "order3/order2/order1"
            return {
                "model": entry["id"],
                "chosen": answer["chosen"],
                "route": reply["ummi_trace"]["trace_summary"],
            }
        finally:
            server.shutdown()
            thread.join()
