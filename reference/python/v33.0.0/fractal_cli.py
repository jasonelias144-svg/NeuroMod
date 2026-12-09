from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import ThreadingHTTPServer
from typing import Dict

from bounded_memory import BoundedModuleMemoryDB
from cls_module_memory import LearningOrder1Module
from domain_classifier import AutoDomainOrder2Cascade, DEFAULT_EXEMPLARS, TfidfDomainBackend
from fractal_hardened import ResilientOpenAIBackend
from fractal_ummi_v2 import Budget, DownwardPriors, Manifest, Request
from order1_substrate import BackendProfile, BackendResult, CallableBackend, SwappableOrder1Module
from sqlite_memory import SQLiteScratchpad, SQLiteTrustMatrix
from ummi_gateway import make_gateway_handler


def build_stack(args: argparse.Namespace):
    os.makedirs(args.state_dir, exist_ok=True)
    sb = SQLiteScratchpad(os.path.join(args.state_dir, "scratchpad.db"))
    trust = SQLiteTrustMatrix(
        os.path.join(args.state_dir, "trust.db"),
        owner_id="fractal-cli-o2",
        module_ids=["slm-sql", "slm-code"],
        initial_trust=0.80,
        lr=0.40,
    )
    mem_sql = BoundedModuleMemoryDB(os.path.join(args.state_dir, "mem_sql.db"), max_episodes=200)
    mem_code = BoundedModuleMemoryDB(os.path.join(args.state_dir, "mem_code.db"), max_episodes=200)

    classifier = SwappableOrder1Module(
        "domain-cls-o1", ["classify"], sb, TfidfDomainBackend(DEFAULT_EXEMPLARS)
    )

    if args.live:
        sys_prompt = 'Return strictly JSON: {"answer": "<concise answer>", "confidence": 0.0_to_1.0}.'
        sql_backend = ResilientOpenAIBackend(
            BackendProfile("live", args.sql_model, "lightweight", 250, 1.0),
            args.endpoint, args.api_key, sys_prompt,
        )
        code_backend = ResilientOpenAIBackend(
            BackendProfile("live", args.code_model, "lightweight", 400, 1.5),
            args.endpoint, args.api_key, sys_prompt,
        )
    else:
        def demo_sql(req: Request, _sb) -> BackendResult:
            dom = req.payload.get("domain", "general")
            past = req.payload.get("module_memory", [])
            if dom == "sql":
                ans = f"-- SQL draft for: {req.task} (recalled {len(past)} prior episodes)"
                return BackendResult({"answer": ans}, raw_confidence=0.91, tokens_used=85)
            return BackendResult({"answer": "UNSUPPORTED_NON_SQL"}, raw_confidence=0.40, tokens_used=40)

        def demo_code(req: Request, _sb) -> BackendResult:
            dom = req.payload.get("domain", "general")
            past = req.payload.get("module_memory", [])
            if dom in ("python", "regex", "general"):
                ans = f"# {dom.upper()} draft for: {req.task} (recalled {len(past)} prior episodes)"
                return BackendResult({"answer": ans}, raw_confidence=0.90, tokens_used=95)
            return BackendResult({"answer": "UNSUPPORTED_SQL"}, raw_confidence=0.40, tokens_used=40)

        sql_backend = CallableBackend(BackendProfile("demo", "sql-1.5b", "lightweight", 60, 1.0), demo_sql)
        code_backend = CallableBackend(BackendProfile("demo", "code-3b", "lightweight", 90, 1.5), demo_code)

    mod_sql = LearningOrder1Module("slm-sql", ["sql"], sb, sql_backend, mem_sql)
    mod_code = LearningOrder1Module("slm-code", ["python", "regex", "general"], sb, code_backend, mem_code)

    # Boundary verifier checks non-empty, non-error output (swap for sqlite3/ast in domain tasks)
    verifier = SwappableOrder1Module(
        "boundary-verifier", ["verify"], sb,
        CallableBackend(
            BackendProfile("tool", "sanity-check", "deterministic", 3, 0.01),
            lambda r, s: (
                lambda cand: BackendResult(
                    {
                        "passed": bool(
                            cand and "answer" in cand and "UNSUPPORTED" not in str(cand["answer"]) and "error" not in cand
                        )
                    },
                    0.98, 0,
                )
            )(s.read(r.scratchpad_ref, "candidate") or {}),
        ),
    )

    o2 = AutoDomainOrder2Cascade(
        Manifest("fractal-cli-o2", 2, ["sql", "python", "regex", "general"], 200, 1.5),
        sb, classifier, {"slm-sql": mod_sql, "slm-code": mod_code}, verifier, trust,
    )
    return sb, trust, {"slm-sql": mod_sql, "slm-code": mod_code}, o2


def print_trust(trust: SQLiteTrustMatrix) -> None:
    if not trust.records:
        print("  (No trust updates yet — run a prompt first.)")
        return
    for (dom, mid), rec in sorted(trust.records.items()):
        print(f"  domain={dom:<8} module={mid:<10} trust={rec.trust:.2f} bias={rec.calibration_bias:+.2f} calls={rec.calls}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Fractal UMMI CLI + Optional OpenAI HTTP Gateway")
    parser.add_argument("--state-dir", default="./fractal_state", help="Directory for persistent SQLite DBs")
    parser.add_argument("--live", action="store_true", help="Use live OpenAI-compatible/Ollama server")
    parser.add_argument("--endpoint", default="http://localhost:11434/v1/chat/completions")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--sql-model", default="qwen2.5:1.5b")
    parser.add_argument("--code-model", default="qwen2.5:3b")
    parser.add_argument("--serve", action="store_true", help="Also launch OpenAI-compatible HTTP gateway")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    sb, trust, modules, o2 = build_stack(args)
    server = None
    if args.serve:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_gateway_handler(o2, sb))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"[Gateway] Serving OpenAI-compatible black box at http://127.0.0.1:{args.port}/v1/chat/completions")

    mode = f"LIVE ({args.sql_model} + {args.code_model})" if args.live else "DEMO (offline mock SLMs)"
    print(f"Fractal UMMI CLI ready [{mode}] | State: {args.state_dir}")
    print("Commands: /trust | /recall <query> | /quit\n")

    try:
        while True:
            try:
                line = input("ummi> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            if line == "/trust":
                print_trust(trust)
                continue
            if line.startswith("/recall "):
                q = line[len("/recall "):].strip()
                hits = sb.recall_similar(q, limit=3)
                print(json.dumps(hits, indent=2) if hits else "  (No matching episodes.)")
                continue

            ref = sb.create()
            res = o2.invoke(
                Request(
                    task=line,
                    payload={},
                    scratchpad_ref=ref,
                    budget=Budget(remaining_depth=2, max_latency_ms=10_000, max_tokens=512),
                    priors=DownwardPriors(risk_posture="balanced", min_confidence=0.80, exploration_temp=0.05),
                )
            )
            dom = res.output.get("inferred_domain", "general")
            print(f"\n  Answer: {res.output.get('answer')}")
            print(f"  Trace : {res.trace_summary} | conf={res.confidence:.2f} | tokens={res.tokens_used}\n")

            # Feed verified outcome into both shared FTS5 episodic log and winning module's bounded SQLite DB
            if res.status == "ok":
                sb.record_episode(line, dom, res.trace_summary, res.output, res.confidence)
                for mid, mod in modules.items():
                    if mid in res.trace_summary:
                        mod.learn_from_outcome(line, res.output, verified=True)
    finally:
        if server:
            server.shutdown()
        for mod in modules.values():
            mod.memory.close()
        sb.close()
        trust.close()


if __name__ == "__main__":
    main()
