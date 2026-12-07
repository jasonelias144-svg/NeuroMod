from __future__ import annotations

import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from executable_emergence import DomainPlasticTrustMatrix
from fractal_hardened import ThreadSafeScratchpad
from fractal_ummi_v2 import (
    Budget,
    DownwardPriors,
    Manifest,
    Request,
    Response,
    UMMIModule,
    UpwardErrorSignals,
)
from order1_substrate import (
    BackendProfile,
    BackendResult,
    CallableBackend,
    SwappableOrder1Module,
)


class ParallelEnsembleOrder2(UMMIModule):
    """
    Concurrent Order-2 Speculative Cascade:
      - Fast path: single highest-trust specialist for the domain.
      - Escalated path: fans out to all remaining peers in parallel via ThreadPoolExecutor:
          * balanced / fast_approximate -> Race Mode (returns first verified winner)
          * strict_verified             -> Consensus Mode (gathers all verified peers & synthesizes)
    """

    def __init__(
        self,
        manifest: Manifest,
        scratchpad: ThreadSafeScratchpad,
        specialists: Dict[str, UMMIModule],
        verifier: UMMIModule,
        synthesizer: Optional[UMMIModule],
        trust: DomainPlasticTrustMatrix,
        max_workers: int = 4,
    ) -> None:
        super().__init__(manifest, scratchpad)
        self.specialists = specialists
        self.verifier = verifier
        self.synthesizer = synthesizer
        self.trust = trust
        self.max_workers = max_workers

    def _run_and_verify(
        self,
        spec_id: str,
        req: Request,
        domain: str,
        priors: DownwardPriors,
    ) -> Tuple[str, Response, bool, float]:
        res = self.specialists[spec_id].invoke(
            Request(req.task, req.payload, req.scratchpad_ref, req.budget.slice_for_child(0.45), priors)
        )
        # Isolated per-specialist scratchpad key prevents concurrent candidate clobbering
        cand_key = f"candidate:{spec_id}"
        self.scratchpad.write(req.scratchpad_ref, cand_key, res.output)
        v_res = self.verifier.invoke(
            Request("verify", {**req.payload, "candidate_key": cand_key}, req.scratchpad_ref, req.budget.slice_for_child(0.15), priors)
        )
        passed = bool(v_res.output.get("passed"))
        cal = self.trust.update(domain, spec_id, res.confidence, passed)
        return spec_id, res, passed, cal

    def invoke(self, req: Request) -> Response:
        t0 = time.perf_counter()
        domain = req.payload.get("domain", "general")
        priors = req.priors.for_child()
        primary_id = self.trust.select_primary(domain, priors.exploration_temp)

        # 1. Fast path on primary specialist
        _, p_res, p_ok, p_cal = self._run_and_verify(primary_id, req, domain, priors)
        total_tokens = p_res.tokens_used

        if p_ok and priors.risk_posture != "strict_verified":
            elapsed = max(1, int((time.perf_counter() - t0) * 1000))
            return Response(
                status="ok",
                output=p_res.output,
                confidence=round(self.trust.calibrate(domain, primary_id, p_res.confidence), 3),
                latency_ms=elapsed,
                tokens_used=total_tokens,
                trace_summary=f"[O2:fast:{primary_id}]",
                error_signals=UpwardErrorSignals(calibration_delta=p_cal),
            )

        # 2. Parallel fan-out across remaining peers
        peer_ids = [sid for sid in self.specialists if sid != primary_id]
        verified_drafts: List[Tuple[str, Response, float]] = [(primary_id, p_res, p_cal)] if p_ok else []
        deadline_s = max(0.05, (req.budget.max_latency_ms / 1000.0) - (time.perf_counter() - t0))

        pool = ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(peer_ids))))
        try:
            futures = {
                pool.submit(self._run_and_verify, pid, req, domain, priors): pid
                for pid in peer_ids
            }
            for fut in as_completed(futures, timeout=deadline_s):
                sid, res, ok, cal = fut.result()
                total_tokens += res.tokens_used
                if ok:
                    verified_drafts.append((sid, res, cal))
                    # Race Mode: return immediately on first verified winner
                    if priors.risk_posture != "strict_verified":
                        elapsed = max(1, int((time.perf_counter() - t0) * 1000))
                        return Response(
                            status="ok",
                            output=res.output,
                            confidence=round(self.trust.calibrate(domain, sid, res.confidence), 3),
                            latency_ms=elapsed,
                            tokens_used=total_tokens,
                            trace_summary=f"[O2:race_win:{primary_id}->{sid}]",
                            error_signals=UpwardErrorSignals(calibration_delta=cal),
                        )
        except TimeoutError:
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        # 3. Strict Consensus Mode: synthesize across all verified drafts
        if verified_drafts and self.synthesizer is not None and len(verified_drafts) > 1:
            synth_res = self.synthesizer.invoke(
                Request(
                    req.task,
                    {"drafts": [d[1].output for d in verified_drafts]},
                    req.scratchpad_ref,
                    req.budget.slice_for_child(0.25),
                    priors,
                )
            )
            total_tokens += synth_res.tokens_used
            elapsed = max(1, int((time.perf_counter() - t0) * 1000))
            winners = "+".join(d[0] for d in verified_drafts)
            return Response(
                status="ok",
                output=synth_res.output,
                confidence=synth_res.confidence,
                latency_ms=elapsed,
                tokens_used=total_tokens,
                trace_summary=f"[O2:consensus:{winners}]",
            )

        if verified_drafts:
            sid, res, cal = verified_drafts[0]
            elapsed = max(1, int((time.perf_counter() - t0) * 1000))
            return Response(
                status="ok",
                output=res.output,
                confidence=round(self.trust.calibrate(domain, sid, res.confidence), 3),
                latency_ms=elapsed,
                tokens_used=total_tokens,
                trace_summary=f"[O2:single_verified:{sid}]",
                error_signals=UpwardErrorSignals(calibration_delta=cal),
            )

        elapsed = max(1, int((time.perf_counter() - t0) * 1000))
        return Response("error", p_res.output, 0.0, elapsed, total_tokens, f"[O2:all_failed:{primary_id}]")


# =============================================================================
# UNIT TESTS: PARALLEL WALL-CLOCK SPEEDUP, RACE MODE & STRICT CONSENSUS
# =============================================================================

class TestParallelEnsembleOrder2(unittest.TestCase):
    def _make_delayed_spec(self, sb, name: str, delay_s: float, answer: str, ok_conf: float = 0.90):
        def fn(req: Request, _sb) -> BackendResult:
            time.sleep(delay_s)
            return BackendResult({"answer": answer}, ok_conf, 50)
        return SwappableOrder1Module(
            name, ["sql"], sb,
            CallableBackend(BackendProfile("local", name, "lightweight", int(delay_s * 1000), 1.0), fn),
        )

    def test_race_mode_beats_sequential_latency(self) -> None:
        sb = ThreadSafeScratchpad()
        # Primary fails quickly (20ms); 3 peers run in parallel (fast_peer=60ms, slow_a=250ms, slow_b=250ms)
        primary = self._make_delayed_spec(sb, "primary-bad", 0.02, "BAD")
        fast_peer = self._make_delayed_spec(sb, "peer-fast", 0.06, "GOOD_FAST")
        slow_a = self._make_delayed_spec(sb, "peer-slow-a", 0.25, "GOOD_SLOW_A")
        slow_b = self._make_delayed_spec(sb, "peer-slow-b", 0.25, "GOOD_SLOW_B")

        verifier = SwappableOrder1Module(
            "ver", ["verify"], sb,
            CallableBackend(
                BackendProfile("tool", "check", "deterministic", 1, 0.01),
                lambda r, s: BackendResult(
                    {"passed": str((s.read(r.scratchpad_ref, r.payload["candidate_key"]) or {}).get("answer", "")).startswith("GOOD")},
                    0.99, 0,
                ),
            ),
        )
        trust = DomainPlasticTrustMatrix(["primary-bad", "peer-fast", "peer-slow-a", "peer-slow-b"])
        trust.records[("sql", "primary-bad")] = trust._rec("sql", "primary-bad")
        trust.records[("sql", "primary-bad")].trust = 0.95  # Force primary-bad first

        o2 = ParallelEnsembleOrder2(
            Manifest("par-o2", 2, ["sql"], 150, 2.0),
            sb,
            {"primary-bad": primary, "peer-fast": fast_peer, "peer-slow-a": slow_a, "peer-slow-b": slow_b},
            verifier, None, trust,
        )

        res = o2.invoke(
            Request("task", {"domain": "sql"}, sb.create(), Budget(2, 2000, 500), DownwardPriors(risk_posture="balanced"))
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.output["answer"], "GOOD_FAST")
        self.assertIn("race_win:primary-bad->peer-fast", res.trace_summary)
        # Sequential would take 20 + 60 + 250 + 250 = 580ms; parallel race finishes well under 180ms!
        self.assertLess(res.latency_ms, 180)

    def test_strict_verified_runs_parallel_consensus_synthesis(self) -> None:
        sb = ThreadSafeScratchpad()
        m1 = self._make_delayed_spec(sb, "m1", 0.08, "GOOD_1")
        m2 = self._make_delayed_spec(sb, "m2", 0.08, "GOOD_2")
        m3 = self._make_delayed_spec(sb, "m3", 0.08, "GOOD_3")
        verifier = SwappableOrder1Module(
            "ver", ["verify"], sb,
            CallableBackend(
                BackendProfile("tool", "check", "deterministic", 1, 0.01),
                lambda r, s: BackendResult({"passed": True}, 0.99, 0),
            ),
        )
        synth = SwappableOrder1Module(
            "synth", ["aggregate"], sb,
            CallableBackend(
                BackendProfile("local", "synth-3b", "lightweight", 20, 0.5),
                lambda r, _: BackendResult({"answer": f"MERGED({len(r.payload['drafts'])})"}, 0.97, 40),
            ),
        )
        o2 = ParallelEnsembleOrder2(
            Manifest("cons-o2", 2, ["sql"], 200, 3.0),
            sb, {"m1": m1, "m2": m2, "m3": m3}, verifier, synth, DomainPlasticTrustMatrix(["m1", "m2", "m3"]),
        )
        res = o2.invoke(
            Request("task", {"domain": "sql"}, sb.create(), Budget(2, 2000, 500), DownwardPriors(risk_posture="strict_verified"))
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.output["answer"], "MERGED(3)")
        self.assertIn("consensus:", res.trace_summary)
        # m1 (80ms) + parallel(m2, m3) (80ms) ~ 160ms, beating 240ms sequential
        self.assertLess(res.latency_ms, 230)


if __name__ == "__main__":
    unittest.main(verbosity=2)
