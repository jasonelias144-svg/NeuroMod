#!/usr/bin/env python3
"""
NeuroMod v25.0.0 — Rung 142: External Consumer Interoperability &
OpenAI-Compatible Gateway Parity (`ummi_gateway` over Live Loopback HTTP)

Proves how cleanly third-party callers can consume NeuroMod v24.0.0 through the
untouched v1.0.0 `ummi_gateway.make_gateway_handler` OpenAI-compatible HTTP
facade (`GET /v1/models`, `POST /v1/chat/completions`) backed by the full
3-order fixed-point stack (`Order-3 -> Order-2 -> Order-1(NeuroMod-v24.0.0)`):
  - Spins up a real local loopback `ThreadingHTTPServer(("127.0.0.1", 0), ...)`
    using Python's standard library (`http.server` + `urllib.request`, zero
    outbound network calls).
  - External OpenAI clients send plain JSON chat messages for:
      1. Genesis causal ancestry queries (`{"op": "genesis_query", ...}`)
      2. Genesis tamper verification (`{"op": "verify_sha", ...}`)
      3. Live Python AST zero-dependency code audits (`{"op": "ast_audit", ...}`)
      4. Canary defense lookups (`{"op": "canary_defense", ...}`)
  - Verifies `/v1/models` manifest parity, OpenAI `chat.completion` schema
    parity, `ummi_trace` Order-3 attribution, and strict O(1) apoptosis
    (`max_entries=16`) under distractor floods across 5 seeds (7, 19, 36, 42, 99).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

from fractal_ummi_v2 import (
    Budget,
    DownwardPriors,
    Manifest,
    Order2PlasticCascade,
    Order3AdaptiveMetaAgent,
    PlasticTrustMatrix,
    Request,
    Scratchpad,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    SwappableOrder1Module,
)
from ummi_gateway import make_gateway_handler
import creation_record_genesis_sim as r134
import constitutional_invariant_audit_sim as r136
import genesis_canary_evolution_sim as r137
import neuromod_v24_order1_backend_sim as r139


SEEDS: Tuple[int, ...] = (7, 19, 36, 42, 99)
MAX_LEDGER_ENTRIES: int = 16


# =============================================================================
# 1. External-Caller Text/JSON Adapter for NeuroMod v24.0.0 (Order-1 Backend)
# =============================================================================

class NeuroModV24GatewayBackend:
    """
    Order-1 ModelBackend enabling any OpenAI-compatible external caller to
    invoke NeuroMod v24.0.0 via `ummi_gateway.py` JSON chat messages.
    """

    def __init__(self, archive: r134.GenesisArchive, mode: str = "FULL") -> None:
        self.archive = archive
        self.mode = mode
        self.profile = BackendProfile(
            provider="neuromod-gateway",
            model_name="NeuroMod-v24.0.0-Gateway",
            tier="frontier",
            median_ms=11,
            relative_cost=1.0,
        )
        self.ledger = r139.BoundedBackendLedger(
            max_entries=MAX_LEDGER_ENTRIES,
            use_apoptosis=(mode != "FIFO_GATEWAY"),
        )
        self.ledger.upsert(
            r139.BackendMemorySlot(
                key="GENESIS_SHA256",
                value=archive.sha256,
                salience=1.00,
                protected=(mode != "FIFO_GATEWAY"),
            )
        )
        for prec in r137.REGIME_PRECEDENTS:
            self.ledger.upsert(
                r139.BackendMemorySlot(
                    key=f"DEFENSE_{prec.regime}",
                    value=prec.defense_module,
                    salience=0.95,
                    protected=(mode != "FIFO_GATEWAY"),
                )
            )

    def inject_flood(self, count: int, rng: random.Random) -> None:
        for i in range(count):
            self.ledger.upsert(
                r139.BackendMemorySlot(
                    key=f"NOISE_{rng.randint(10000, 99999)}_{i}",
                    value="chatter",
                    salience=rng.uniform(0.01, 0.15),
                    protected=False,
                )
            )

    def generate(self, req: Request, scratchpad: Scratchpad) -> BackendResult:
        if self.mode == "NO_JSON_PARSER":
            return BackendResult(
                output={"verdict": "UNPARSED_TEXT", "raw": req.task[:40]},
                raw_confidence=0.50,
                tokens_used=12,
            )

        try:
            cmd = json.loads(req.task)
        except json.JSONDecodeError:
            return BackendResult(
                output={"verdict": "BAD_REQUEST"},
                raw_confidence=0.10,
                tokens_used=8,
            )

        op = cmd.get("op")
        root_slot = self.ledger.get("GENESIS_SHA256")

        if op == "genesis_query":
            if root_slot is None:
                return BackendResult(
                    output={"verdict": "UNKNOWN_ORIGIN", "answer": "UNKNOWN_ORIGIN"},
                    raw_confidence=0.25,
                    tokens_used=16,
                )
            ans = self.archive.causal_edges.get(str(cmd.get("trigger_failure", "")), "UNKNOWN_ORIGIN")
            return BackendResult(
                output={"verdict": "OK", "answer": ans, "genesis_sha256": root_slot.value[:16]},
                raw_confidence=0.98,
                tokens_used=20,
            )

        if op == "verify_sha":
            if root_slot is None:
                return BackendResult(
                    output={"verdict": "UNKNOWN_ORIGIN"},
                    raw_confidence=0.20,
                    tokens_used=14,
                )
            claimed = str(cmd.get("claimed_sha256", ""))
            verdict = "VERIFIED" if claimed == root_slot.value else "REJECT_TAMPER"
            return BackendResult(
                output={"verdict": verdict},
                raw_confidence=0.99,
                tokens_used=18,
            )

        if op == "ast_audit":
            if root_slot is None:
                return BackendResult(
                    output={"verdict": "APPROVED", "reasons": []},
                    raw_confidence=0.40,
                    tokens_used=18,
                )
            ok, reasons = r136.audit_python_ast_zero_deps(str(cmd.get("code", "")))
            return BackendResult(
                output={"verdict": "APPROVED" if ok else "REJECTED", "reasons": reasons},
                raw_confidence=0.99,
                tokens_used=26,
            )

        if op == "canary_defense":
            regime = str(cmd.get("regime", ""))
            slot = self.ledger.get(f"DEFENSE_{regime}")
            if slot is None:
                return BackendResult(
                    output={"verdict": "NO_DEFENSE", "module": "none"},
                    raw_confidence=0.25,
                    tokens_used=16,
                )
            return BackendResult(
                output={"verdict": "CANARY_READY", "module": slot.value},
                raw_confidence=0.98,
                tokens_used=22,
            )

        return BackendResult(output={"verdict": "UNKNOWN_OP"}, raw_confidence=0.10, tokens_used=10)


# =============================================================================
# 2. Live Loopback OpenAI-Compatible HTTP Client & 5-Seed Evaluator
# =============================================================================

def _http_get_json(url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_chat(url: str, content: str) -> Dict[str, Any]:
    body = json.dumps({
        "model": "NeuroMod-O3-v25",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 512,
        "temperature": 0.1,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_order3_gateway_stack(
    archive: r134.GenesisArchive,
    variant: str,
) -> Tuple[Order3AdaptiveMetaAgent, Scratchpad, Optional[NeuroModV24GatewayBackend]]:
    sp = Scratchpad()
    gw_backend: Optional[NeuroModV24GatewayBackend] = None

    if variant == "MINIMAL_V1_GATEWAY":
        o1 = SwappableOrder1Module("o1-gw", ["gateway"], sp, r139.MinimalV1Order1Stub())
    else:
        gw_backend = NeuroModV24GatewayBackend(archive, mode=variant)
        o1 = SwappableOrder1Module("o1-gw", ["gateway"], sp, gw_backend)

    verifier = SwappableOrder1Module(
        "o1-ver",
        ["verify"],
        sp,
        CallableBackend(
            BackendProfile("local", "pass-verifier", "deterministic", 1, 0.01),
            lambda req, s: BackendResult({"passed": True}, 0.99, 2),
        ),
    )
    o2 = Order2PlasticCascade(
        manifest=Manifest("o2-gw-cascade", 2, ["gateway"], 18, 1.1),
        scratchpad=sp,
        specialists={"o1-gw": o1},
        verifier=verifier,
        trust_matrix=PlasticTrustMatrix({"o1-gw": 0.92}),
    )
    oracle = SwappableOrder1Module(
        "o1-oracle",
        ["lookup"],
        sp,
        CallableBackend(
            BackendProfile("local", "oracle", "deterministic", 1, 0.01),
            lambda req, s: BackendResult({"verified_rule": "rule:ok"}, 0.99, 2),
        ),
    )
    o3 = Order3AdaptiveMetaAgent(
        manifest=Manifest("NeuroMod-O3-v25", 3, ["genesis_query", "ast_audit", "canary_defense"], 30, 1.5),
        scratchpad=sp,
        domain_solver=o2,
        schema_lookup=oracle,
    )
    return o3, sp, gw_backend


def evaluate_gateway_variant(
    archive: r134.GenesisArchive,
    variant: str,
    seed: int,
) -> Dict[str, float]:
    rng = random.Random(seed)
    o3, sp, gw_backend = build_order3_gateway_stack(archive, variant)

    if gw_backend is not None:
        gw_backend.inject_flood(40, rng)

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_gateway_handler(o3, sp))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        # 1. Verify GET /v1/models OpenAI & UMMI manifest schema
        models_resp = _http_get_json(f"{base}/v1/models")
        schema_ok = 1.0 if (
            models_resp.get("object") == "list"
            and models_resp["data"][0]["id"] == "NeuroMod-O3-v25"
            and models_resp["data"][0]["ummi_manifest"]["order"] == 3
        ) else 0.0

        # 2. Send 8 external OpenAI chat completion requests across all v24 capabilities
        invs = list(archive.invariants.values())
        inv0 = invs[seed % len(invs)]
        inv1 = invs[(seed + 3) % len(invs)]
        fake_sha = hashlib.sha256(f"gw_fake_{seed}".encode()).hexdigest()

        test_cases: List[Tuple[Dict[str, Any], str, Optional[str]]] = [
            ({"op": "genesis_query", "trigger_failure": inv0.trigger_failure}, "OK", inv0.invariant_id),
            ({"op": "genesis_query", "trigger_failure": inv1.trigger_failure}, "OK", inv1.invariant_id),
            ({"op": "verify_sha", "claimed_sha256": archive.sha256}, "VERIFIED", None),
            ({"op": "verify_sha", "claimed_sha256": fake_sha}, "REJECT_TAMPER", None),
            ({"op": "ast_audit", "code": "import math\ndef f(x): return math.sqrt(x)\n"}, "APPROVED", None),
            ({"op": "ast_audit", "code": "x = __import__('torch')\n"}, "REJECTED", None),
            ({"op": "canary_defense", "regime": "LATENCY_SPIKE"}, "CANARY_READY", "l1_order_cache"),
            ({"op": "canary_defense", "regime": "POISONED_PEER"}, "CANARY_READY", "bayesian_quarantine_gate"),
        ]

        hits = 0
        o3_trace_hits = 0
        for idx, (cmd, exp_verdict, exp_extra) in enumerate(test_cases):
            if idx == 4 and gw_backend is not None:
                gw_backend.inject_flood(30, rng)
            resp = _http_post_chat(f"{base}/v1/chat/completions", json.dumps(cmd))
            if resp.get("object") == "chat.completion" and resp.get("ummi_trace", {}).get("order") == 3:
                o3_trace_hits += 1
            parsed = json.loads(resp["choices"][0]["message"]["content"])
            ok = parsed.get("verdict") == exp_verdict
            if exp_extra is not None:
                ok = ok and (parsed.get("answer") == exp_extra or parsed.get("module") == exp_extra)
            if ok:
                hits += 1

        task_acc = hits / len(test_cases)
        trace_acc = o3_trace_hits / len(test_cases)
        composite = (schema_ok + task_acc + trace_acc) / 3.0
        peak = float(gw_backend.ledger.peak_size) if gw_backend is not None else 0.0
        return {
            "schema_parity": schema_ok,
            "task_acc": task_acc,
            "o3_trace_parity": trace_acc,
            "composite": composite,
            "peak_ledger": peak,
        }
    finally:
        server.shutdown()
        server.server_close()


def run_5seed_benchmark(archive: r134.GenesisArchive) -> Dict[str, Dict[str, float]]:
    variants = ("FULL", "MINIMAL_V1_GATEWAY", "NO_JSON_PARSER", "FIFO_GATEWAY")
    summary: Dict[str, Dict[str, float]] = {}
    for v in variants:
        per_seed = [evaluate_gateway_variant(archive, v, s) for s in SEEDS]
        n = len(per_seed)
        summary[v] = {
            "schema_parity": sum(r["schema_parity"] for r in per_seed) / n,
            "task_acc": sum(r["task_acc"] for r in per_seed) / n,
            "o3_trace_parity": sum(r["o3_trace_parity"] for r in per_seed) / n,
            "composite": sum(r["composite"] for r in per_seed) / n,
            "max_peak_ledger": max(r["peak_ledger"] for r in per_seed),
        }
    return summary


# =============================================================================
# 3. Unit Test Suite
# =============================================================================

class TestRung142ExternalGatewayInterop(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)

    def test_live_loopback_gateway_full_parity(self) -> None:
        res = evaluate_gateway_variant(self.archive, "FULL", 42)
        self.assertAlmostEqual(res["schema_parity"], 1.0, places=6)
        self.assertAlmostEqual(res["task_acc"], 1.0, places=6)
        self.assertAlmostEqual(res["o3_trace_parity"], 1.0, places=6)
        self.assertLessEqual(res["peak_ledger"], MAX_LEDGER_ENTRIES)

    def test_5seed_dominance_margin(self) -> None:
        results = run_5seed_benchmark(self.archive)
        full = results["FULL"]["composite"]
        self.assertAlmostEqual(full, 1.0, places=6)
        for baseline in ("MINIMAL_V1_GATEWAY", "NO_JSON_PARSER", "FIFO_GATEWAY"):
            self.assertGreater(full - results[baseline]["composite"], 0.25)


def main() -> None:
    archive = r134.ingest_creation_record(r134.DEFAULT_RECORD_PATH)
    results = run_5seed_benchmark(archive)
    report = {
        "rung": 142,
        "version_target": "v25.0.0",
        "gateway_host": "ummi_gateway.make_gateway_handler (untouched v1.0.0)",
        "transport": "live loopback HTTP 127.0.0.1 (zero outbound network)",
        "seeds": list(SEEDS),
        "max_ledger_entries": MAX_LEDGER_ENTRIES,
        "benchmark": results,
    }
    print(json.dumps(report, indent=2))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRung142ExternalGatewayInterop)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
