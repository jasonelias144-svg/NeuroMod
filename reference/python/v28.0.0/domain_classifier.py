from __future__ import annotations

import math
import re
import unittest
from collections import Counter
from typing import Dict, List, Tuple

from executable_emergence import DomainPlasticTrustMatrix, EXEC_SUITE, Order2DomainCascade, _GOOD_ANSWERS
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


# =============================================================================
# 1. ZERO-DEPENDENCY TF-IDF DOMAIN CLASSIFIER BACKEND (Order-1 Socket)
# =============================================================================

_STOPWORDS = frozenset({
    "a", "an", "the", "to", "of", "in", "for", "on", "is", "are", "be",
    "by", "with", "about", "and", "or", "from", "into", "write", "build",
})

def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class TfidfDomainBackend:
    """
    Sub-millisecond TF-IDF cosine domain classifier implementing ModelBackend.
    Hot-swappable with a local 0.5B SLM via SwappableOrder1Module.swap_backend().
    """

    def __init__(self, domain_exemplars: Dict[str, List[str]], default_domain: str = "general") -> None:
        self.profile = BackendProfile("local-tfidf", "tfidf-domain-v1", "deterministic", median_ms=1, relative_cost=0.01)
        self.default_domain = default_domain
        self._idf: Dict[str, float] = {}
        self._centroids: Dict[str, Dict[str, float]] = {}
        self._fit(domain_exemplars)

    def _fit(self, exemplars: Dict[str, List[str]]) -> None:
        docs: Dict[str, Counter[str]] = {
            dom: Counter(tok for text in texts for tok in _tokenize(text))
            for dom, texts in exemplars.items()
        }
        n_docs = max(1, len(docs))
        df: Counter[str] = Counter()
        for counts in docs.values():
            for term in counts:
                df[term] += 1
        self._idf = {term: math.log((1 + n_docs) / (1 + freq)) + 1.0 for term, freq in df.items()}

        for dom, counts in docs.items():
            vec = {t: c * self._idf[t] for t, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._centroids[dom] = {t: v / norm for t, v in vec.items()}

    def _vectorize(self, text: str) -> Dict[str, float]:
        counts = Counter(_tokenize(text))
        vec = {t: c * self._idf[t] for t, c in counts.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def classify(self, text: str) -> Tuple[str, float, float]:
        q = self._vectorize(text)
        if not q:
            return (self.default_domain, 0.20, 1.0)
        scores = sorted(
            ((sum(q.get(t, 0.0) * w for t, w in c.items()), dom) for dom, c in self._centroids.items()),
            reverse=True,
        )
        top_sim, top_dom = scores[0]
        second_sim = scores[1][0] if len(scores) > 1 else 0.0
        if top_sim < 0.08:
            return (self.default_domain, 0.25, round(1.0 - top_sim, 3))
        margin = max(0.0, top_sim - second_sim)
        conf = min(0.98, 0.55 + 0.45 * min(1.0, top_sim + margin))
        novelty = round(max(0.0, 1.0 - min(1.0, top_sim * 1.8)), 3)
        return (top_dom, round(conf, 3), novelty)

    def generate(self, req: Request, scratchpad: ThreadSafeScratchpad) -> BackendResult:
        domain, conf, novelty = self.classify(req.task)
        err = UpwardErrorSignals(novelty_score=novelty)
        return BackendResult(output={"domain": domain}, raw_confidence=conf, tokens_used=0, error_signals=err)


# =============================================================================
# 2. AUTO-DOMAIN ORDER-2 CASCADE (No Manual Domain Tag Required)
# =============================================================================

class AutoDomainOrder2Cascade(Order2DomainCascade):
    """Infers task domain automatically via an Order-1 classifier before plastic routing."""

    def __init__(
        self,
        manifest: Manifest,
        scratchpad: ThreadSafeScratchpad,
        classifier: UMMIModule,
        specialists: Dict[str, UMMIModule],
        verifier: UMMIModule,
        trust: DomainPlasticTrustMatrix,
    ) -> None:
        super().__init__(manifest, scratchpad, specialists, verifier, trust)
        self.classifier = classifier

    def invoke(self, req: Request) -> Response:
        if "domain" not in req.payload:
            cls_res = self.classifier.invoke(
                Request(req.task, {}, req.scratchpad_ref, req.budget.slice_for_child(0.1), req.priors.for_child())
            )
            inferred_domain = cls_res.output["domain"]
            enriched = Request(
                task=req.task,
                payload={**req.payload, "domain": inferred_domain},
                scratchpad_ref=req.scratchpad_ref,
                budget=req.budget,
                priors=req.priors,
            )
            out = super().invoke(enriched)
            return Response(
                status=out.status,
                output={**out.output, "inferred_domain": inferred_domain},
                confidence=out.confidence,
                latency_ms=out.latency_ms + cls_res.latency_ms,
                tokens_used=out.tokens_used + cls_res.tokens_used,
                trace_summary=f"[cls:{inferred_domain}]->{out.trace_summary}",
                error_signals=out.error_signals,
            )
        return super().invoke(req)


# =============================================================================
# 3. UNIT TESTS: AUTOMATIC CLASSIFICATION, NOVELTY & ZERO-TAG SELF-ORGANIZATION
# =============================================================================

DEFAULT_EXEMPLARS: Dict[str, List[str]] = {
    "sql": [
        "select id from users table where status_code equals 1",
        "count rows in orders grouped by region sql query",
        "delete from sessions where expired is true join distinct limit",
    ],
    "python": [
        "list comprehension squaring even numbers in python",
        "invert a dictionary mapping values to keys items lambda sorted",
        "flatten a 2d list matrix into 1d python expression",
    ],
    "regex": [
        "regex regular expression matching iso date yyyy mm dd pattern",
        "regex matching 5 digit us zip code digits fullmatch",
    ],
}


class TestAutoDomainClassifier(unittest.TestCase):
    def test_tfidf_classifies_domains_and_flags_out_of_distribution(self) -> None:
        backend = TfidfDomainBackend(DEFAULT_EXEMPLARS)
        dom_sql, conf_sql, nov_sql = backend.classify("Select user id from table where status_code is 1")
        dom_py, _, _ = backend.classify("Write a Python list comprehension to invert a dictionary")
        dom_rx, _, _ = backend.classify("Build a regex pattern for a 5 digit zip code")
        dom_ood, conf_ood, nov_ood = backend.classify("Write a gentle haiku about monsoon clouds")

        self.assertEqual(dom_sql, "sql")
        self.assertGreater(conf_sql, 0.70)
        self.assertLess(nov_sql, 0.60)
        self.assertEqual(dom_py, "python")
        self.assertEqual(dom_rx, "regex")
        self.assertEqual(dom_ood, "general")
        self.assertLess(conf_ood, 0.30)
        self.assertGreater(nov_ood, 0.90)

    def test_auto_domain_cascade_self_organizes_from_raw_prompts(self) -> None:
        sb = ThreadSafeScratchpad()
        task_map = {t.id: t for t in EXEC_SUITE}

        classifier = SwappableOrder1Module("domain-cls-o1", ["classify"], sb, TfidfDomainBackend(DEFAULT_EXEMPLARS))
        spec_a = SwappableOrder1Module(
            "slm-sql-1.5b", ["sql"], sb,
            CallableBackend(
                BackendProfile("local", "sql-1.5b", "lightweight", 90, 1.0),
                lambda r, _: BackendResult(
                    {"answer": _GOOD_ANSWERS[r.payload["tid"]] if r.payload["domain"] == "sql" else "BAD"}, 0.90, 95
                ),
            ),
        )
        spec_b = SwappableOrder1Module(
            "slm-code-3b", ["python", "regex"], sb,
            CallableBackend(
                BackendProfile("local", "code-3b", "lightweight", 140, 1.5),
                lambda r, _: BackendResult(
                    {"answer": _GOOD_ANSWERS[r.payload["tid"]] if r.payload["domain"] != "sql" else "BAD"}, 0.90, 110
                ),
            ),
        )
        verifier = SwappableOrder1Module(
            "exec-verifier", ["verify"], sb,
            CallableBackend(
                BackendProfile("sandbox", "sqlite+ast+re", "deterministic", 8, 0.05),
                lambda r, s: (
                    lambda chk: BackendResult({"passed": chk[0]}, 0.99, 0)
                )(task_map[r.payload["tid"]].check_fn(str((s.read(r.scratchpad_ref, "candidate") or {}).get("answer", "")))),
            ),
        )

        trust = DomainPlasticTrustMatrix(["slm-sql-1.5b", "slm-code-3b"], initial_trust=0.80, lr=0.45)
        o2 = AutoDomainOrder2Cascade(
            Manifest("auto-domain-o2", 2, ["sql", "python", "regex"], 200, 1.5),
            sb, classifier, {"slm-sql-1.5b": spec_a, "slm-code-3b": spec_b}, verifier, trust,
        )

        raw_prompts = [
            ("S1", "Select active user id from users table where status_code is 1"),
            ("S2", "Count order rows grouped by region in sql"),
            ("P1", "Python list comprehension to square even numbers"),
            ("P2", "Invert dictionary d in python"),
            ("R1", "Regex pattern for ISO date YYYY-MM-DD"),
            ("R2", "Regex matching 5 digit US zip code"),
        ]

        # Epoch 1: Zero manual domain tags passed!
        for tid, prompt in raw_prompts:
            res = o2.invoke(Request(prompt, {"tid": tid}, sb.create(), Budget(2, 4000, 500), DownwardPriors(exploration_temp=0.05)))
            self.assertEqual(res.status, "ok")

        # Epoch 2: Should route 6/6 on the fast path with 0 escalations!
        e2_escalations = 0
        for tid, prompt in raw_prompts:
            res = o2.invoke(Request(prompt, {"tid": tid}, sb.create(), Budget(2, 4000, 500), DownwardPriors(exploration_temp=0.05)))
            self.assertEqual(res.status, "ok")
            e2_escalations += int("escalated" in res.trace_summary)
        self.assertEqual(e2_escalations, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
