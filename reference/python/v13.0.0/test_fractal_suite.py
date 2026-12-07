from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from fractal_ummi_v2 import (
    Assumption,
    AssumptionConflict,
    Budget,
    DownwardPriors,
    Manifest,
    Order1Module,
    Order2PlasticCascade,
    Order3AdaptiveMetaAgent,
    PlasticTrustMatrix,
    Request,
    Scratchpad,
    UpwardErrorSignals,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    CostAwareTrustMatrix,
    OpenAICompatibleBackend,
    SwappableOrder1Module,
)
from ummi_gateway import make_gateway_handler


class TestBudgetAndPriors(unittest.TestCase):
    def test_monotonic_budget_decay_and_floors(self) -> None:
        b = Budget(remaining_depth=2, max_latency_ms=1000, max_tokens=500)
        b1 = b.slice_for_child(0.5)
        self.assertEqual(b1.remaining_depth, 1)
        self.assertEqual(b1.max_latency_ms, 500)
        self.assertEqual(b1.max_tokens, 250)

        # Repeated slicing must never go negative or below safe floors
        cur = b1
        for _ in range(10):
            cur = cur.slice_for_child(0.1)
        self.assertEqual(cur.remaining_depth, 0)
        self.assertEqual(cur.max_latency_ms, 100)
        self.assertEqual(cur.max_tokens, 64)

    def test_downward_priors_attenuation_and_hard_constraints(self) -> None:
        priors = DownwardPriors(
            risk_posture="strict_verified",
            min_confidence=0.90,
            assumptions=[
                Assumption("hard guardrail", weight=1.0, source_order=3),
                Assumption("strong soft prior", weight=0.6, source_order=3),
                Assumption("weak noise prior", weight=0.2, source_order=3),
            ],
            focus_tags=["sql"],
            exploration_temp=0.25,
        )
        child = priors.for_child(local_min_conf=0.75, temp_decay=0.8)
        self.assertEqual(child.min_confidence, 0.90)  # Never weakens parent's gate
        self.assertEqual([a.claim for a in child.assumptions], ["hard guardrail", "strong soft prior"])
        self.assertAlmostEqual(child.exploration_temp, 0.20)


class TestUpwardErrorSignals(unittest.TestCase):
    def test_coarse_grain_empty_list_safe(self) -> None:
        res = UpwardErrorSignals.coarse_grain([], resolved_claims=set())
        self.assertEqual(res.assumption_conflicts, [])
        self.assertEqual(res.calibration_delta, 0.0)
        self.assertEqual(res.novelty_score, 0.0)

    def test_coarse_grain_filters_resolved_and_low_severity(self) -> None:
        s1 = UpwardErrorSignals(
            assumption_conflicts=[
                AssumptionConflict("resolved_claim", "fixed locally", 0.95),
                AssumptionConflict("minor_glitch", "trivial", 0.20),
                AssumptionConflict("major_conflict", "column missing", 0.85),
            ],
            calibration_delta=-0.20,
            novelty_score=0.40,
            residual_uncertainty=["Q1", "Q2"],
        )
        s2 = UpwardErrorSignals(
            calibration_delta=0.10,
            novelty_score=0.75,
            residual_uncertainty=["Q2", "Q3", "Q4"],  # Q2 duplicate, Q4 exceeds cap of 3
        )
        merged = UpwardErrorSignals.coarse_grain([s1, s2], resolved_claims={"resolved_claim"})
        self.assertEqual([c.claim for c in merged.assumption_conflicts], ["major_conflict"])
        self.assertAlmostEqual(merged.calibration_delta, -0.05)
        self.assertAlmostEqual(merged.novelty_score, 0.75)
        self.assertEqual(merged.residual_uncertainty, ["Q1", "Q2", "Q3"])


class TestScratchpadIsolation(unittest.TestCase):
    def test_separate_runs_are_isolated(self) -> None:
        sb = Scratchpad()
        r1 = sb.create({"x": 1})
        r2 = sb.create({"x": 2})
        sb.write(r1, "draft", "A")
        self.assertEqual(sb.read(r1, "draft"), "A")
        self.assertIsNone(sb.read(r2, "draft"))
        self.assertEqual(sb.read(r2, "x"), 2)


class TestPlasticTrustAndCostRouting(unittest.TestCase):
    def test_trust_clamping_and_overconfidence_penalty(self) -> None:
        tm = PlasticTrustMatrix({"m1": 0.90}, lr=0.40)
        delta = tm.update("m1", reported_conf=0.95, verified_score=0.0)
        self.assertAlmostEqual(delta, -0.95)
        self.assertLess(tm.records["m1"].trust, 0.60)
        self.assertLess(tm.calibrate_confidence("m1", 0.95), 0.70)

        # Repeated failures clamp at 0.05; repeated successes clamp at 0.99
        for _ in range(50):
            tm.update("m1", 0.9, 0.0)
        self.assertGreaterEqual(tm.records["m1"].trust, 0.05)
        for _ in range(50):
            tm.update("m1", 0.9, 1.0)
        self.assertLessEqual(tm.records["m1"].trust, 0.99)

    def test_cost_aware_routing_switches_by_risk_posture(self) -> None:
        sb = Scratchpad()
        cheap = SwappableOrder1Module(
            "cheap", ["r"], sb,
            CallableBackend(BackendProfile("local", "3b", "lightweight", 100, 1.0),
                            lambda req, _: BackendResult({"ok": True}, 0.90, 50)),
        )
        expensive = SwappableOrder1Module(
            "expensive", ["r"], sb,
            CallableBackend(BackendProfile("cloud", "pro", "frontier", 2000, 25.0),
                            lambda req, _: BackendResult({"ok": True}, 0.98, 200)),
        )
        pool = {"cheap": cheap, "expensive": expensive}
        router = CostAwareTrustMatrix({"cheap": 0.90, "expensive": 0.98})

        self.assertEqual(
            router.select_cost_aware(pool, DownwardPriors(risk_posture="fast_approximate", exploration_temp=0.0)),
            "cheap",
        )
        self.assertEqual(
            router.select_cost_aware(pool, DownwardPriors(risk_posture="strict_verified", exploration_temp=0.0)),
            "expensive",
        )


class TestSwappableOrder1(unittest.TestCase):
    def test_order1_rejects_wrong_order(self) -> None:
        sb = Scratchpad()
        with self.assertRaises(AssertionError):
            Order1Module(Manifest("bad", 2, [], 10, 1.0), sb, lambda r, s: ({}, 0.5, 1, UpwardErrorSignals()))

    def test_runtime_hot_swap_updates_manifest(self) -> None:
        sb = Scratchpad()
        b_small = CallableBackend(BackendProfile("local", "1b", "lightweight", 50, 0.5),
                                  lambda r, s: BackendResult({"v": 1}, 0.85, 20))
        b_large = CallableBackend(BackendProfile("cloud", "pro", "frontier", 1800, 20.0),
                                  lambda r, s: BackendResult({"v": 2}, 0.97, 100))
        mod = SwappableOrder1Module("slot-1", ["math"], sb, b_small)
        self.assertEqual(mod.manifest.relative_cost, 0.5)
        mod.swap_backend(b_large)
        self.assertEqual(mod.manifest.id, "slot-1")
        self.assertEqual(mod.manifest.order, 1)
        self.assertEqual(mod.manifest.relative_cost, 20.0)
        res = mod.invoke(Request("2+2", {}, sb.create(), Budget(1, 2000, 100)))
        self.assertEqual(res.output["v"], 2)


class TestOrder2AndOrder3Behavior(unittest.TestCase):
    def test_order2_conflict_short_circuits_without_calling_verifier(self) -> None:
        sb = Scratchpad()
        verifier_calls = {"n": 0}

        def conflict_spec(req, s):
            return (
                {"sql": None}, 0.25, 30,
                UpwardErrorSignals(assumption_conflicts=[AssumptionConflict("bad_prior", "missing", 0.9)]),
            )

        def verifier_fn(req, s):
            verifier_calls["n"] += 1
            return ({"passed": True}, 0.99, 10, UpwardErrorSignals())

        m_spec = Order1Module(Manifest("spec", 1, ["sql"], 50, 1.0), sb, conflict_spec)
        m_ver = Order1Module(Manifest("ver", 1, ["verify"], 10, 0.2), sb, verifier_fn)
        o2 = Order2PlasticCascade(
            Manifest("o2", 2, ["sql"], 100, 1.5), sb, {"spec": m_spec}, m_ver, PlasticTrustMatrix({"spec": 0.9})
        )
        res = o2.invoke(Request("task", {}, sb.create(), Budget(2, 2000, 500)))
        self.assertEqual(res.status, "conflict")
        self.assertEqual(verifier_calls["n"], 0)

    def test_order3_terminates_cleanly_on_unresolvable_conflict(self) -> None:
        sb = Scratchpad()
        always_conflict = Order1Module(
            Manifest("stubborn", 1, ["sql"], 20, 1.0), sb,
            lambda r, s: ({}, 0.2, 10, UpwardErrorSignals(
                assumption_conflicts=[AssumptionConflict("impossible", "never exists", 0.95)]
            )),
        )
        lookup = Order1Module(
            Manifest("lookup", 1, ["schema"], 10, 0.1), sb,
            lambda r, s: ({"verified_rule": "still impossible"}, 0.9, 10, UpwardErrorSignals()),
        )
        o3 = Order3AdaptiveMetaAgent(Manifest("o3", 3, ["all"], 100, 2.0), sb, always_conflict, lookup)
        res = o3.invoke(Request("impossible task", {}, sb.create(), Budget(3, 2000, 500)))
        self.assertEqual(res.status, "budget_exhausted")


class TestUMMIGateway(unittest.TestCase):
    def setUp(self) -> None:
        self.sb = Scratchpad()
        leaf = SwappableOrder1Module(
            "leaf-3b", ["sql"], self.sb,
            CallableBackend(
                BackendProfile("local", "qwen2.5:3b", "lightweight", 100, 1.0),
                lambda r, s: BackendResult({"sql": "SELECT 1;"}, 0.93, 42),
            ),
        )
        ver = SwappableOrder1Module(
            "ver-1b", ["verify"], self.sb,
            CallableBackend(
                BackendProfile("tool", "check", "deterministic", 5, 0.01),
                lambda r, s: BackendResult({"passed": True}, 0.99, 0),
            ),
        )
        o2 = Order2PlasticCascade(
            Manifest("gw-o2", 2, ["sql"], 150, 1.2), self.sb, {"leaf-3b": leaf}, ver, PlasticTrustMatrix({"leaf-3b": 0.9})
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_gateway_handler(o2, self.sb))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_models_endpoint_and_404_handling(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(data["data"][0]["id"], "gw-o2")
        self.assertEqual(data["data"][0]["ummi_manifest"]["order"], 2)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/does-not-exist")
        self.assertEqual(ctx.exception.code, 404)

    def test_fractal_http_round_trip(self) -> None:
        remote = OpenAICompatibleBackend(
            BackendProfile("ummi-http", "gw-o2", "frontier", 150, 1.2),
            endpoint_url=f"http://127.0.0.1:{self.port}/v1/chat/completions",
            api_key="none",
            system_prompt="Return JSON.",
        )
        sb_outer = Scratchpad()
        outer = SwappableOrder1Module("remote-gw", ["sql"], sb_outer, remote)
        res = outer.invoke(Request("Run query", {}, sb_outer.create(), Budget(3, 5000, 500)))
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.output["sql"], "SELECT 1;")
        self.assertEqual(res.tokens_used, 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
