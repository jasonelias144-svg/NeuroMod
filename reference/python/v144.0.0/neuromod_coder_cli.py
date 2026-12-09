#!/usr/bin/env python3
"""
NeuroMod v32.0.0 — Rung 175: Interactive Dual-Memory Coding Studio CLI & REPL
=============================================================================

A live, interactive developer CLI & REPL backed by NeuroMod's full stack:
  - `python3 neuromod_coder_cli.py status`          # Dual-memory & Dan telemetry
  - `python3 neuromod_coder_cli.py ask "<prompt>"`  # NL coding task -> Sandbox -> SQLite
  - `python3 neuromod_coder_cli.py verify <file>`   # Polyglot (.py/.sql/.c/.js) verification
  - `python3 neuromod_coder_cli.py audit [dir]`     # AST codebase health & cycle audit
  - `python3 neuromod_coder_cli.py query "<terms>"` # Search 4-tier SQLiteMemoryNetwork
  - `python3 neuromod_coder_cli.py repl`            # Interactive multi-turn terminal REPL
  - `python3 neuromod_coder_cli.py --self-test`     # Automated end-to-end CLI verification
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import unittest
from typing import Any, Dict, List

from live_session_orchestrator_sim import LiveSessionOrchestrator
from polyglot_grammar_logic_sim import PolyglotSandboxEngine
from self_codebase_auditor_sim import SelfCodebaseAuditor
from sqlite_memory_network import TIER_ORDER, SQLiteMemoryNetwork


def cmd_status(base_dir: str = ".") -> Dict[str, Any]:
    db_net = SQLiteMemoryNetwork(root_dir=os.path.join(base_dir, "db_network"))
    db_sum = db_net.summary()
    cfg_path = os.path.join(base_dir, "models", "neuromod-coder-neurogenic", "model_config.json")
    model_cfg: Dict[str, Any] = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            model_cfg = json.load(f)
    return {
        "studio": "NeuroMod v32.0.0 Interactive Dual-Memory Coding Studio",
        "rank": "Judan (10th Dan Blackbelt Coder)",
        "neural_hidden_dim": model_cfg.get("hidden_dim", 0),
        "neural_param_count": model_cfg.get("param_count", 0),
        "neural_weights_bytes": model_cfg.get("weights_bytes", 0),
        "sqlite_total_nodes": db_sum["total_nodes"],
        "sqlite_total_sync_edges": db_sum["total_sync_edges"],
        "sqlite_total_bytes": db_sum["total_bytes"],
        "docker_sandbox_ready": os.path.isfile(os.path.join(base_dir, "sandbox_env", "Dockerfile")),
    }


def cmd_ask(prompt: str, base_dir: str = ".") -> Dict[str, Any]:
    db_net = SQLiteMemoryNetwork(root_dir=os.path.join(base_dir, "db_network"))
    return LiveSessionOrchestrator(db_net, root_dir=base_dir).handle_prompt(prompt)


def cmd_verify(file_path: str) -> Dict[str, Any]:
    with open(file_path, "r", encoding="utf-8") as f:
        code = f.read()
    ext = os.path.splitext(file_path)[1].lower()
    eng = PolyglotSandboxEngine()
    if ext == ".sql":
        res = eng.check_sql(code)
    elif ext == ".c":
        res = eng.check_c(code)
    elif ext == ".js":
        res = eng.check_js(code)
    else:
        res = eng.check_python(code)
    return {
        "file": file_path,
        "language": res.language,
        "static_ok": res.static_ok,
        "live_executed": res.live_executed,
        "passed": res.passed,
        "errors": res.errors,
        "output": res.output,
    }


def cmd_query(terms: str, base_dir: str = ".") -> Dict[str, Any]:
    db_net = SQLiteMemoryNetwork(root_dir=os.path.join(base_dir, "db_network"))
    words = [w for w in terms.split() if w]
    hits: Dict[str, List[Dict[str, Any]]] = {}
    for tier in TIER_ORDER:
        hits[tier] = db_net.retrieve(tier, words, limit=3)
    return {"query": terms, "results_by_tier": hits}


def run_repl(base_dir: str = ".") -> None:
    db_net = SQLiteMemoryNetwork(root_dir=os.path.join(base_dir, "db_network"))
    orch = LiveSessionOrchestrator(db_net, root_dir=base_dir)
    print("NeuroMod v32.0.0 Coding Studio REPL (type 'exit' or 'quit' to leave)")
    while True:
        try:
            line = input("neuromod[Judan-10Dan]> ").strip()
        except EOFError:
            break
        if not line or line.lower() in ("exit", "quit"):
            break
        print(json.dumps(orch.handle_prompt(line), indent=2))


class TestNeuroModCoderCLI(unittest.TestCase):
    def test_cli_status_ask_verify_query(self) -> None:
        st = cmd_status(".")
        self.assertGreater(st["neural_param_count"], 2_000_000)
        self.assertGreater(st["sqlite_total_nodes"], 2000)
        self.assertTrue(st["docker_sandbox_ready"])

        ask_res = cmd_ask("Write a Python bounded cache", ".")
        self.assertTrue(ask_res["passed"])

        ver_sql = cmd_verify(os.path.join("polyglot_bridge", "schema.sql"))
        self.assertTrue(ver_sql["passed"])
        ver_js = cmd_verify(os.path.join("polyglot_bridge", "contract.js"))
        self.assertTrue(ver_js["passed"])

        q_res = cmd_query("salience bounded", ".")
        self.assertEqual(len(q_res["results_by_tier"]), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroMod v32.0.0 Interactive Dual-Memory Coding Studio")
    parser.add_argument("--self-test", action="store_true", help="Run automated CLI self-tests")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("status", help="Show neural weights, Dan rank, and SQLite DB telemetry")
    p_ask = sub.add_parser("ask", help="Run a natural-language coding task through NeuroMod")
    p_ask.add_argument("prompt", type=str)
    p_ver = sub.add_parser("verify", help="Verify a .py, .sql, .c, or .js file")
    p_ver.add_argument("file", type=str)
    p_aud = sub.add_parser("audit", help="Run static AST health & cycle audit on a directory")
    p_aud.add_argument("directory", nargs="?", default=".")
    p_q = sub.add_parser("query", help="Search the 4-tier SQLiteMemoryNetwork")
    p_q.add_argument("terms", type=str)
    sub.add_parser("repl", help="Launch interactive terminal REPL")

    args = parser.parse_args()
    if args.self_test or args.command is None:
        print(json.dumps({"rung": 175, "cli_status": cmd_status(".")}, indent=2))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestNeuroModCoderCLI)
        out = unittest.TextTestRunner(verbosity=2).run(suite)
        if not out.wasSuccessful():
            raise SystemExit(1)
        return

    if args.command == "status":
        print(json.dumps(cmd_status("."), indent=2))
    elif args.command == "ask":
        print(json.dumps(cmd_ask(args.prompt, "."), indent=2))
    elif args.command == "verify":
        print(json.dumps(cmd_verify(args.file), indent=2))
    elif args.command == "audit":
        db_net = SQLiteMemoryNetwork(root_dir="db_network")
        print(json.dumps(SelfCodebaseAuditor(db_net, root_dir=args.directory).audit_self(), indent=2))
    elif args.command == "query":
        print(json.dumps(cmd_query(args.terms, "."), indent=2))
    elif args.command == "repl":
        run_repl(".")


if __name__ == "__main__":
    main()
