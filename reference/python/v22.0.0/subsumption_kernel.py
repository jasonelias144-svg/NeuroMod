from __future__ import annotations

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional

from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import Budget, DownwardPriors, Request, Response, UMMIModule, UpwardErrorSignals
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module
from order_promotion import TopologyKernel, promote_order


# =============================================================================
# 1. COOPERATIVE LATERAL CANCELLATION TOKEN (Cortical Lateral Inhibition)
# =============================================================================

class CancelToken:
    """Shared cancellation signal allowing a winning reflex/peer to abort slow peers."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


# =============================================================================
# 2. SUBSUMPTION KERNEL (Fast Reflex + Parallel Deliberative Override)
# =============================================================================

class SubsumptionKernel(TopologyKernel):
    """
    Rodney Brooks-style Subsumption TopologyKernel for promote_order():
      children = [fast_reflex, slow_deliberative]
      - Both run in parallel with a shared CancelToken in req.payload["cancel_token"].
      - If fast_reflex meets `reflex_threshold` (and optional `reflex_validator`), it
        triggers lateral cancellation on slow_deliberative and returns immediately.
      - Otherwise, slow_deliberative completes and subsumes (overrides) the reflex.
    """
    name = "subsumption"

    def __init__(
        self,
        reflex_threshold: float = 0.88,
        on_reflex_ready: Optional[Callable[[Response], None]] = None,
    ) -> None:
        self.reflex_threshold = reflex_threshold
        self.on_reflex_ready = on_reflex_ready

    def execute(
        self,
        children: List[UMMIModule],
        req: Request,
        scratchpad: ThreadSafeScratchpad,
    ) -> tuple[str, Dict, float, int, List[UpwardErrorSignals], str]:
        if len(children) != 2:
            raise ValueError("SubsumptionKernel requires exactly 2 children: [fast_reflex, slow_deliberative].")

        fast_reflex, slow_deliberative = children
        cancel_token = CancelToken()
        child_priors = req.priors.for_child()
        base_payload = {**req.payload, "cancel_token": cancel_token}

        pool = ThreadPoolExecutor(max_workers=2)
        try:
            f_reflex = pool.submit(
                fast_reflex.invoke,
                Request(req.task, base_payload, req.scratchpad_ref, req.budget.slice_for_child(0.35), child_priors),
            )
            f_delib = pool.submit(
                slow_deliberative.invoke,
                Request(req.task, base_payload, req.scratchpad_ref, req.budget.slice_for_child(0.75), child_priors),
            )

            # Wait for fast reflex first
            reflex_res = f_reflex.result(timeout=max(0.1, req.budget.max_latency_ms / 1000.0))
            if self.on_reflex_ready is not None:
                self.on_reflex_ready(reflex_res)

            gate = max(self.reflex_threshold, req.priors.min_confidence)
            if reflex_res.status == "ok" and reflex_res.confidence >= gate and req.priors.risk_posture != "strict_verified":
                # Lateral inhibition: abort slow deliberative layer immediately
                cancel_token.cancel()
                return (
                    "ok",
                    reflex_res.output,
                    reflex_res.confidence,
                    reflex_res.tokens_used,
                    [reflex_res.error_signals],
                    f"{reflex_res.trace_summary} [reflex_inhibited_delib]",
                )

            # Subsumption: deliberative layer overrides tentative reflex
            delib_res = f_delib.result(timeout=max(0.1, req.budget.max_latency_ms / 1000.0))
            total_tokens = reflex_res.tokens_used + delib_res.tokens_used
            return (
                delib_res.status,
                delib_res.output,
                delib_res.confidence,
                total_tokens,
                [reflex_res.error_signals, delib_res.error_signals],
                f"{reflex_res.trace_summary} ==subsumed_by==> {delib_res.trace_summary}",
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


# =============================================================================
# 3. UNIT TESTS: REFLEX LATERAL CANCELLATION & DELIBERATIVE OVERRIDE
# =============================================================================

class TestSubsumptionKernel(unittest.TestCase):
    def test_confident_reflex_aborts_slow_deliberative_via_lateral_cancel(self) -> None:
        sb = ThreadSafeScratchpad()
        delib_aborted = {"flag": False}

        def fast_fn(req: Request, _sb) -> BackendResult:
            time.sleep(0.02)
            return BackendResult({"answer": "FAST_REFLEX_OK"}, raw_confidence=0.95, tokens_used=30)

        def slow_fn(req: Request, _sb) -> BackendResult:
            token: CancelToken = req.payload["cancel_token"]
            for _ in range(25):
                if token.is_cancelled:
                    delib_aborted["flag"] = True
                    return BackendResult({"answer": "ABORTED"}, raw_confidence=0.0, tokens_used=5)
                time.sleep(0.01)
            return BackendResult({"answer": "SLOW_DELIB"}, raw_confidence=0.98, tokens_used=300)

        reflex = SwappableOrder1Module("reflex-0.5b", ["qa"], sb, CallableBackend(BackendProfile("local", "0.5b", "lightweight", 20, 0.2), fast_fn))
        delib = SwappableOrder1Module("delib-7b", ["qa"], sb, CallableBackend(BackendProfile("local", "7b", "lightweight", 250, 3.0), slow_fn))

        o2 = promote_order("subsumption-o2", [reflex, delib], SubsumptionKernel(reflex_threshold=0.88), sb)
        res = o2.invoke(Request("Simple greeting", {}, sb.create(), Budget(2, 2000, 500), DownwardPriors(min_confidence=0.80)))
        time.sleep(0.04)  # Give background thread one tick to observe cancel token

        self.assertEqual(res.status, "ok")
        self.assertEqual(res.output["answer"], "FAST_REFLEX_OK")
        self.assertLess(res.latency_ms, 120)
        self.assertTrue(delib_aborted["flag"])
        self.assertIn("reflex_inhibited_delib", res.trace_summary)

    def test_uncertain_reflex_is_subsumed_by_deliberative_layer(self) -> None:
        sb = ThreadSafeScratchpad()
        streamed: List[str] = []

        reflex = SwappableOrder1Module(
            "reflex-0.5b", ["qa"], sb,
            CallableBackend(BackendProfile("local", "0.5b", "lightweight", 20, 0.2),
                            lambda r, _: BackendResult({"answer": "TENTATIVE_GUESS"}, 0.55, 25)),
        )
        delib = SwappableOrder1Module(
            "delib-7b", ["qa"], sb,
            CallableBackend(BackendProfile("local", "7b", "lightweight", 80, 3.0),
                            lambda r, _: (time.sleep(0.06) or BackendResult({"answer": "VERIFIED_DEEP_ANSWER"}, 0.96, 180))),
        )

        kernel = SubsumptionKernel(reflex_threshold=0.88, on_reflex_ready=lambda r: streamed.append(r.output["answer"]))
        o2 = promote_order("subsumption-o2", [reflex, delib], kernel, sb)
        res = o2.invoke(Request("Tricky logic puzzle", {}, sb.create(), Budget(2, 2000, 500)))

        self.assertEqual(streamed, ["TENTATIVE_GUESS"])
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.output["answer"], "VERIFIED_DEEP_ANSWER")
        self.assertIn("==subsumed_by==>", res.trace_summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
