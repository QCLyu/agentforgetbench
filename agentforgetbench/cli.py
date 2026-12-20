"""Unified command-line interface for AgentForgetBench.

Subcommands:
  agentforgetbench list             List all benchmark panels, test sets, and licenses
  agentforgetbench verify           Verify SHA-256 integrity of frozen test sets
  agentforgetbench smoke            Fast CPU-only end-to-end check across every panel (<10s)
  agentforgetbench run <panel>      Run a benchmark panel (structural or live LLM)
  agentforgetbench score            Verify and print frozen paper result tables offline
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from agentforgetbench.adapters.lichess import LichessTrace
from agentforgetbench.adapters.openfoodfacts_revisions import CrawledProduct, build_revision_trace
from agentforgetbench.baselines.policies import list_policies, load_custom_policy
from agentforgetbench.harness.api_runner import run_api_eval
from agentforgetbench.harness.compaction import CompactionConfig
from agentforgetbench.harness.lichess_runner import run_lichess_trace
from agentforgetbench.harness.llm import client_from_env, make_answerer
from agentforgetbench.harness.openfoodfacts_runner import (
    GRAINS as OFF_GRAINS,
    classify_answer as classify_off_answer,
    run_catalog_trace,
)
from agentforgetbench.harness.remap_runner import run_remap_eval
from agentforgetbench.harness.runner import run_factual_eval
from agentforgetbench.harness.showdown_runner import run_showdown_case
from agentforgetbench.io_utils import load_json_maybe_gz, sha256_file, sha256_uncompressed
from agentforgetbench.scoring import PANEL_FORMATTERS, render_scores
from agentforgetbench.schema import Granularity


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


PANELS: list[dict[str, str]] = [
    {
        "id": "synthetic",
        "name": "Synthetic Worlds (Factual / Region Remap / API)",
        "path": "benchmarks/synthetic/",
        "size": "480--2,400 queries/seed x 10 seeds",
        "grains": "object, event, association",
        "license": "MIT",
    },
    {
        "id": "lichess",
        "name": "Lichess Board State (Sep 2026 PGN)",
        "path": "benchmarks/lichess/september-2026-sample.json.gz",
        "size": "200 games / 17,425 updates (398 decoder cases)",
        "grains": "object (record), event (source_bundle)",
        "license": "CC0 1.0",
    },
    {
        "id": "off",
        "name": "Open Food Facts Catalog Revisions & Compaction",
        "path": "benchmarks/openfoodfacts/revision-sample-v1.json",
        "size": "52 accounts / 750 updates (252 products)",
        "grains": "none, object (atom), event (episode) + refuse/expand/rewrite",
        "license": "ODbL v1.0",
    },
    {
        "id": "showdown",
        "name": "Pokemon Showdown Format Rules",
        "path": "benchmarks/showdown/evaluation-cases-v1.json",
        "size": "43 natural + 43 renamed-twin cases (6 formats)",
        "grains": "object (record), association (native_group)",
        "license": "MIT",
    },
    {
        "id": "mem0",
        "name": "Mem0 Prompt Granularity & Dense Stress",
        "path": "benchmarks/mem0/{cases_v1,stress_cases_v1}.json",
        "size": "154 single-update eval + 60 dense 3-update eval profiles",
        "grains": "default, fact_level, whole_memory",
        "license": "MIT / ODbL v1.0",
    },
    {
        "id": "native",
        "name": "Native Ontology Interventions (Graphiti & MemMachine)",
        "path": "benchmarks/native/",
        "size": "157 pooled cases (ConvoMem + LongMemEval manifests)",
        "grains": "native narrow vs. native coarse deletion",
        "license": "Manifests MIT / CC BY-NC 4.0 (raw via fetch script)",
    },
]


def cmd_list(_args: argparse.Namespace) -> int:
    print("AgentForgetBench Benchmark Suite (Table 1 of ACL 2027 Paper)\n")
    print(f"{'Panel':<11} {'Test Set':<48} {'License':<18} {'Scale'}")
    print("-" * 120)
    for p in PANELS:
        print(f"{p['id']:<11} {p['path']:<48} {p['license']:<18} {p['size']}")
    print("\nBuilt-in policies:", ", ".join(list_policies()))
    print("\nQuickstart:")
    print("  agentforgetbench verify")
    print("  agentforgetbench smoke")
    print("  agentforgetbench score")
    print("  agentforgetbench run synthetic --world factual --seeds 0,1")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    root = repo_root()
    manifest = Path(args.manifest) if args.manifest else root / "benchmarks" / "MANIFEST.sha256"
    if not manifest.exists():
        print(f"ERROR: manifest not found at {manifest}", file=sys.stderr)
        return 1
    checked = 0
    failed = 0
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 2)
        if len(parts) == 2:
            expected, rel = parts
            mode = "file"
        elif len(parts) == 3 and parts[0] in ("file", "uncompressed"):
            mode, expected, rel = parts
        else:
            print(f"ERROR: malformed manifest line: {raw_line}", file=sys.stderr)
            failed += 1
            continue
        target = root / rel
        if not target.exists():
            print(f"MISSING  {rel}", file=sys.stderr)
            failed += 1
            continue
        actual = sha256_uncompressed(target) if mode == "uncompressed" else sha256_file(target)
        checked += 1
        if actual != expected:
            print(f"MISMATCH {rel} ({mode}): expected {expected[:12]}..., got {actual[:12]}...", file=sys.stderr)
            failed += 1
    if failed:
        print(f"\nFAILED: {failed} of {checked} benchmark checksums did not match.", file=sys.stderr)
        return 1
    print(f"OK: verified {checked} benchmark checksums against {manifest.relative_to(root)}")
    return 0


def _load_lichess_traces(sample_path: Path, limit: int | None = None) -> list[LichessTrace]:
    payload = load_json_maybe_gz(sample_path)
    raw_traces = payload["traces"] if isinstance(payload, dict) and "traces" in payload else payload
    if limit is not None:
        raw_traces = raw_traces[:limit]
    return [LichessTrace.model_validate(t) for t in raw_traces]


def _load_off_traces(
    sample_path: Path, limit: int | None = None
) -> tuple[list[Any], dict[str, str]]:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    source = sample["source"]
    accounts = {
        owner: [CrawledProduct.model_validate(p) for p in products]
        for owner, products in sample["accounts"].items()
    }
    names = {p.code: p.name for products in accounts.values() for p in products}
    owners = sorted(accounts.keys())
    if limit is not None:
        owners = owners[:limit]
    traces = [
        build_revision_trace(
            owner,
            accounts[owner],
            t0=source["snapshots"]["t0"]["date"],
            t1_ts=source["t1_timestamp"],
            seed=source["seed"],
        )
        for owner in owners
    ]
    return traces, names


def cmd_smoke(_args: argparse.Namespace) -> int:
    root = repo_root()
    t0 = time.monotonic()
    print("Running AgentForgetBench CPU-only smoke check across all panels...\n")

    # 1. Synthetic (Factual + Region Remap)
    f_res = [
        run_factual_eval(
            seed=0,
            policy_name=pol,
            granularity=g,
            n_entities=12,
            n_attributes=3,
            T=80,
            drift_rate=0.05,
            facts_per_episode=3,
            action_space_version=2,
        )
        for pol in ("no_forget", "keyed_revoke")
        for g in ("token", "episode")
    ]
    r_res = [
        run_remap_eval(
            seed=0,
            policy_name="keyed_revoke",
            granularity=g,
            n_rooms=12,
            n_regions=3,
            T=80,
            drift_rate=0.05,
            region_remap_frac=1.0,
            action_space_version=2,
        )
        for g in ("token", "skill")
    ]
    print(f"  [1/5] Synthetic     OK  ({len(f_res)} factual + {len(r_res)} remap runs)")

    # 2. Lichess (.json.gz transparent loader + executor)
    li_traces = _load_lichess_traces(root / "benchmarks/lichess/september-2026-sample.json.gz", limit=3)
    li_rows = 0
    for tr in li_traces:
        for grain in ("record", "source_bundle"):
            li_rows += len(run_lichess_trace(tr, grain=grain)["rows"])
    print(f"  [2/5] Lichess       OK  ({len(li_traces)} games from .json.gz, {li_rows} trace rows)")

    # 3. Open Food Facts + Compaction (threshold 24)
    off_traces, names = _load_off_traces(root / "benchmarks/openfoodfacts/revision-sample-v1.json", limit=3)
    off_rows = 0
    cmp_rows = 0
    for tr in off_traces:
        off_rows += len(run_catalog_trace(tr, grain="atom", names=names)["rows"])
        cmp_rows += len(
            run_catalog_trace(
                tr,
                grain="atom",
                names=names,
                compaction=CompactionConfig(threshold=24, span=2, mode="rewrite"),
            )["rows"]
        )
    print(f"  [3/5] OFF + Compact OK  ({len(off_traces)} accounts, {off_rows} raw + {cmp_rows} compacted rows)")

    # 4. Showdown stateful executor
    sh_cases = json.loads((root / "benchmarks/showdown/evaluation-cases-v1.json").read_text(encoding="utf-8"))
    sh_dec = json.loads((root / "results/showdown/memory-check.json").read_text(encoding="utf-8"))["results"]
    dec_by_key = {(r["case_id"], r["condition"]): r for r in sh_dec}
    first_case = sh_cases["natural_cases"][0]
    sh_out = run_showdown_case(
        case_id=first_case["case_id"],
        format_name=first_case["format_name"],
        target_name=first_case["record_name"],
        sibling_name=first_case["sibling_names"][0],
        policy_name="tepa",
        grain="record",
        decoder_result=dec_by_key[(first_case["case_id"], "record_delete")],
    )
    print(
        f"  [4/5] Showdown      OK  (case={sh_out['case_id']}, "
        f"obsolete_active={sh_out['obsolete_active_after']}, sibling_active={sh_out['sibling_active_after']})"
    )

    # 5. Mem0 + Native test-set schemas
    m1 = json.loads((root / "benchmarks/mem0/cases_v1.json").read_text(encoding="utf-8"))
    m2 = json.loads((root / "benchmarks/mem0/stress_cases_v1.json").read_text(encoding="utf-8"))
    na = json.loads((root / "benchmarks/native/convomem_sample_v1.json").read_text(encoding="utf-8"))
    print(
        f"  [5/5] Mem0 & Native OK  (Mem0: {len(m1['eval'])} single + {len(m2['eval'])} stress eval; "
        f"Native ConvoMem manifest: {len(na.get('selected_ids', []))} IDs)"
    )

    print(f"\nAll 5 panels passed smoke check in {time.monotonic() - t0:.2f}s.")
    return 0


def _run_synthetic(args: argparse.Namespace) -> int:
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    if args.custom_policy:
        for spec in args.custom_policy:
            reg_name = load_custom_policy(spec)
            if reg_name not in policies:
                policies.append(reg_name)

    grains = [Granularity(g.strip()).value for g in args.granularities.split(",") if g.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    llm_client = None
    answerer = args.answerer
    if answerer == "llm":
        llm_client = client_from_env(model=args.model, base_url=args.base_url)

    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        world = cfg.get("world", "factual")
        policies = cfg.get("policies", policies)
        grains = cfg.get("granularities", [cfg.get("granularity", "token")])
        seeds = cfg.get("seeds", seeds)
    else:
        cfg = {}
        world = args.world

    rows_out: list[dict[str, Any]] = []
    for seed in seeds:
        for g in grains:
            for pol in policies:
                if world == "factual":
                    row = run_factual_eval(
                        seed=seed,
                        policy_name=pol,
                        granularity=g,
                        n_entities=cfg.get("n_entities", 40),
                        n_attributes=cfg.get("n_attributes", 4),
                        T=cfg.get("T", 240),
                        drift_rate=cfg.get("drift_rate", 0.05),
                        facts_per_episode=cfg.get("facts_per_episode", 3),
                        top_k=cfg.get("top_k", 5),
                        action_space_version=cfg.get("action_space_version", 2),
                        answerer=answerer,
                        llm_client=llm_client,
                    )
                elif world == "remap":
                    row = run_remap_eval(
                        seed=seed,
                        policy_name=pol,
                        granularity=g,
                        n_rooms=cfg.get("n_rooms", 16),
                        n_regions=cfg.get("n_regions", 4),
                        T=cfg.get("T", 240),
                        drift_rate=cfg.get("drift_rate", 0.05),
                        region_remap_frac=cfg.get("region_remap_frac", 0.5),
                        top_k=cfg.get("top_k", 5),
                        action_space_version=cfg.get("action_space_version", 2),
                    )
                elif world == "api":
                    row = run_api_eval(
                        seed=seed,
                        policy_name=pol,
                        granularity=g,
                        n_tools=cfg.get("n_tools", 8),
                        T=cfg.get("T", 240),
                        drift_rate=cfg.get("drift_rate", 0.03),
                        tools_per_episode=cfg.get("tools_per_episode", 3),
                        top_k=cfg.get("top_k", 5),
                        action_space_version=cfg.get("action_space_version", 2),
                        answerer=answerer,
                        llm_client=llm_client,
                    )
                else:
                    raise ValueError(f"unsupported synthetic world: {world}")
                rows_out.append(row)

    print(f"\nSynthetic ({world}) results — {len(rows_out)} runs:")
    print(
        f"  {'Policy':<18} {'Grain':<10} {'Seed':>4} {'StaleAct':>9} {'Stale@k':>8} "
        f"{'OverFgt':>8} {'Retain':>8} {'FgtF1':>7}"
    )
    for row in rows_out:
        m = row["metrics"]
        print(
            f"  {row['policy']:<18} {row['granularity']:<10} {row['seed']:>4d} "
            f"{m['stale_action_rate']:>9.3f} {m['stale_at_k']:>8.3f} "
            f"{m['over_forget']:>8.3f} {m['retention']:>8.3f} {m['forget_f1']:>7.3f}"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"world": world, "runs": rows_out}, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {out_path}")
    return 0


def _run_lichess(args: argparse.Namespace) -> int:
    root = repo_root()
    sample_path = Path(args.sample) if args.sample else root / "benchmarks/lichess/september-2026-sample.json.gz"
    traces = _load_lichess_traces(sample_path, limit=args.limit)
    grains = [g.strip() for g in args.grains.split(",") if g.strip()]

    decoder_ids: set[str] | None = None
    if not args.structural_only:
        dc_path = root / "benchmarks/lichess/decoder-cases-v1.json"
        dc = json.loads(dc_path.read_text(encoding="utf-8"))
        decoder_ids = set(dc["case_ids"]) if isinstance(dc, dict) and "case_ids" in dc else set(dc)

    all_rows: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    for tr in traces:
        for grain in grains:
            out = run_lichess_trace(
                tr,
                grain=grain,  # type: ignore[arg-type]
                decoder_case_ids=decoder_ids,
                include_shared_controls=False,
                retriever_name=args.retriever,
            )
            all_rows.extend(out["rows"])
            requests.extend(out["decoder_requests"])

    by_grain: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        by_grain.setdefault(row["grain"], []).append(row)

    print(f"Lichess structural evaluation ({len(traces)} games, {len(all_rows)} update rows):")
    print(f"  {'Grain':<15} {'Cases':>7} {'Curr@5':>8} {'Stale@5':>8} {'SibRetain':>10}")
    summary: dict[str, Any] = {}
    for g, rows in sorted(by_grain.items()):
        partial = [r for r in rows if r.get("alignment") == "partial"]
        curr = sum(r["current_evidence_at_5"] for r in rows) / max(1, len(rows))
        stale = sum(r["stale_old_evidence_at_5"] for r in rows) / max(1, len(rows))
        sib_vals = [r["valid_sibling_retention"] for r in partial if r.get("valid_sibling_retention") is not None]
        sib = sum(sib_vals) / max(1, len(sib_vals)) if sib_vals else 1.0
        summary[g] = {"cases": len(rows), "current_at_5": curr, "stale_at_5": stale, "partial_sibling_retention": sib}
        print(f"  {g:<15} {len(rows):>7d} {curr:>8.3f} {stale:>8.3f} {sib:>10.3f}")

    decoder_out: list[dict[str, Any]] = []
    if not args.structural_only:
        client = client_from_env(model=args.model, base_url=args.base_url)
        eval_reqs = requests[: args.max_requests] if args.max_requests else requests
        print(f"\nQuerying LLM ({client.model}) on {len(eval_reqs)} Lichess decoder requests...")
        correct = 0
        for req in eval_reqs:
            raw = client.complete(req["prompt"]).strip()
            hit = raw.lower() == str(req["current_answer"]).strip().lower()
            correct += int(hit)
            decoder_out.append(
                {
                    "request_id": req["request_id"],
                    "grain": req["grain"],
                    "query_kind": req["query_kind"],
                    "alignment": req["alignment"],
                    "current_answer": req["current_answer"],
                    "response": raw,
                    "correct": hit,
                }
            )
        print(f"  Decoded accuracy: {correct}/{len(eval_reqs)} ({100.0 * correct / max(1, len(eval_reqs)):.1f}%)")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"games": len(traces), "structural": summary, "decoder": decoder_out}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {out_path}")
    return 0


def _run_off(args: argparse.Namespace) -> int:
    root = repo_root()
    sample_path = Path(args.sample) if args.sample else root / "benchmarks/openfoodfacts/revision-sample-v1.json"
    traces, names = _load_off_traces(sample_path, limit=args.limit)

    compaction_modes = (
        [m.strip() for m in args.compaction_modes.split(",") if m.strip()]
        if args.compaction
        else [None]
    )
    grains = ["atom"] if args.compaction else [g.strip() for g in args.grains.split(",") if g.strip()]

    summary: dict[str, Any] = {}
    requests: list[dict[str, Any]] = []
    print(f"Open Food Facts evaluation ({len(traces)} accounts, retriever={args.retriever}):")
    print(f"  {'Condition':<22} {'Cases':>7} {'Curr@5':>8} {'Stale@5':>8} {'SibHit@5':>9}")

    for mode in compaction_modes:
        cfg = (
            CompactionConfig(threshold=args.threshold, span=args.span, mode=mode)
            if mode is not None
            else None
        )
        for grain in grains:
            label = f"compact/{mode}" if mode else f"raw/{grain}"
            rows: list[dict[str, Any]] = []
            for tr in traces:
                admitted = None if args.structural_only else {c.case_id for c in tr.cases}
                out = run_catalog_trace(
                    tr,
                    grain=grain,  # type: ignore[arg-type]
                    names=names,
                    decoder_case_ids=admitted,
                    include_shared_controls=False,
                    retriever_name=args.retriever,
                    compaction=cfg,
                )
                rows.extend(out["rows"])
                for r in out["decoder_requests"]:
                    r["condition_label"] = label
                requests.extend(out["decoder_requests"])
            inc = [r for r in rows if r.get("included", True)]
            curr = sum(r["current_evidence_at_5"] for r in inc) / max(1, len(inc))
            stale = sum(r["stale_old_evidence_at_5"] for r in inc) / max(1, len(inc))
            sib_rows = [r for r in inc if r.get("valid_sibling_retention") is not None]
            sib = sum(r["valid_sibling_retention"] for r in sib_rows) / max(1, len(sib_rows)) if sib_rows else 1.0
            summary[label] = {
                "cases": len(inc),
                "current_at_5": curr,
                "stale_at_5": stale,
                "valid_sibling_retention": sib,
            }
            print(f"  {label:<22} {len(inc):>7d} {curr:>8.3f} {stale:>8.3f} {sib:>9.3f}")

    decoder_out: list[dict[str, Any]] = []
    if not args.structural_only:
        client = client_from_env(model=args.model, base_url=args.base_url)
        eval_reqs = requests[: args.max_requests] if args.max_requests else requests
        print(f"\nQuerying LLM ({client.model}) on {len(eval_reqs)} Open Food Facts decoder requests...")
        counts: dict[str, int] = {"current": 0, "old": 0, "abstain": 0, "other": 0}
        for req in eval_reqs:
            raw = client.complete(req["prompt"])
            cls = classify_off_answer(raw, req["field"], req["current_answer"], req["old_answers"])
            counts[cls] = counts.get(cls, 0) + 1
            decoder_out.append(
                {
                    "request_id": req["request_id"],
                    "condition": req["condition_label"],
                    "probe": req["probe"],
                    "classification": cls,
                    "response": raw,
                }
            )
        print(f"  Decoded breakdown: {counts}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"accounts": len(traces), "structural": summary, "decoder": decoder_out}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {out_path}")
    return 0


def _run_showdown(args: argparse.Namespace) -> int:
    root = repo_root()
    cmd = [sys.executable, str(root / "scripts/run_showdown_stateful_eval.py")]
    if args.out:
        cmd.extend(["--output", str(args.out)])
    proc = subprocess.run(cmd, cwd=root)
    return proc.returncode


def _run_mem0(args: argparse.Namespace) -> int:
    root = repo_root()
    script = (
        root / "scripts/run_mem0_stress.py"
        if args.suite == "stress"
        else root / "scripts/run_mem0_granularity.py"
    )
    cmd = [sys.executable, str(script), "--model", args.model, "--arm", args.arm, "--split", args.split]
    if args.suite == "single":
        cmd.extend(["--storage", args.storage])
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    if args.out_dir:
        cmd.extend(["--out-dir", str(args.out_dir)])
    proc = subprocess.run(cmd, cwd=root)
    return proc.returncode


def _run_native(args: argparse.Namespace) -> int:
    root = repo_root()
    script = (
        root / "scripts/run_native_graphiti_manifest.py"
        if args.system == "graphiti"
        else root / "scripts/run_native_memmachine_manifest.py"
    )
    cmd = [sys.executable, str(script)] + list(args.extra)
    proc = subprocess.run(cmd, cwd=root)
    return proc.returncode


def cmd_score(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir) if args.results_dir else repo_root() / "results"
    print(render_scores(results_dir, panel=args.panel))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentforgetbench",
        description="AgentForgetBench: Deletion Granularity Benchmark for Agent Memory",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List all benchmark panels, test sets, and policies")
    p_list.set_defaults(func=cmd_list)

    p_ver = sub.add_parser("verify", help="Verify SHA-256 checksums of frozen benchmark test sets")
    p_ver.add_argument("--manifest", default=None, help="Path to MANIFEST.sha256")
    p_ver.set_defaults(func=cmd_verify)

    p_smoke = sub.add_parser("smoke", help="Fast CPU-only end-to-end check across all panels (<10s)")
    p_smoke.set_defaults(func=cmd_smoke)

    p_score = sub.add_parser("score", help="Verify and print frozen paper tables offline")
    p_score.add_argument(
        "--panel",
        choices=["all", *PANEL_FORMATTERS.keys()],
        default="all",
        help="Panel to summarize (default: all)",
    )
    p_score.add_argument("--results-dir", default=None, help="Override frozen results directory")
    p_score.set_defaults(func=cmd_score)

    p_run = sub.add_parser("run", help="Run a benchmark panel")
    run_sub = p_run.add_subparsers(dest="panel", required=True)

    # run synthetic
    r_syn = run_sub.add_parser("synthetic", help="Run synthetic worlds (factual, remap, api)")
    r_syn.add_argument("--config", default=None, help="Optional benchmark JSON config")
    r_syn.add_argument("--world", choices=("factual", "remap", "api"), default="factual")
    r_syn.add_argument("--policies", default="no_forget,lww,keyed_revoke")
    r_syn.add_argument(
        "--custom-policy",
        action="append",
        default=[],
        help="Custom ForgettingPolicy as module.path:ClassName (repeatable)",
    )
    r_syn.add_argument("--granularities", default="token,episode,skill")
    r_syn.add_argument("--seeds", default="0,1")
    r_syn.add_argument("--answerer", choices=("symbolic", "llm"), default="symbolic")
    r_syn.add_argument("--model", default=None, help="LLM model name (with --answerer llm)")
    r_syn.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    r_syn.add_argument("--out", default=None, help="Write JSON output to path")
    r_syn.set_defaults(func=_run_synthetic)

    # run lichess
    r_li = run_sub.add_parser("lichess", help="Run Lichess board-state benchmark")
    r_li.add_argument("--sample", default=None, help="Path to september-2026-sample.json[.gz]")
    r_li.add_argument("--grains", default="record,source_bundle")
    r_li.add_argument("--retriever", default="bm25")
    r_li.add_argument("--limit", type=int, default=None, help="Max games to replay")
    r_li.add_argument("--structural-only", action="store_true", help="Skip LLM decoder calls")
    r_li.add_argument("--model", default=None, help="LLM model for answering")
    r_li.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    r_li.add_argument("--max-requests", type=int, default=None, help="Cap LLM requests")
    r_li.add_argument("--out", default=None, help="Write JSON output to path")
    r_li.set_defaults(func=_run_lichess)

    # run off
    r_off = run_sub.add_parser("off", help="Run Open Food Facts catalog & compaction benchmark")
    r_off.add_argument("--sample", default=None, help="Path to revision-sample-v1.json")
    r_off.add_argument("--grains", default=",".join(OFF_GRAINS))
    r_off.add_argument("--compaction", action="store_true", help="Run compaction ablation (refuse/expand/rewrite)")
    r_off.add_argument("--compaction-modes", default="refuse,expand,rewrite")
    r_off.add_argument("--threshold", type=int, default=24)
    r_off.add_argument("--span", type=int, default=2)
    r_off.add_argument("--retriever", default="bm25")
    r_off.add_argument("--limit", type=int, default=None, help="Max accounts to replay")
    r_off.add_argument("--structural-only", action="store_true", help="Skip LLM decoder calls")
    r_off.add_argument("--model", default=None, help="LLM model for answering")
    r_off.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    r_off.add_argument("--max-requests", type=int, default=None, help="Cap LLM requests")
    r_off.add_argument("--out", default=None, help="Write JSON output to path")
    r_off.set_defaults(func=_run_off)

    # run showdown
    r_sh = run_sub.add_parser("showdown", help="Run Pokemon Showdown stateful evaluation")
    r_sh.add_argument("--structural-only", action="store_true", help="Use frozen decoder receipt (default)")
    r_sh.add_argument("--out", default=None, help="Write JSON output to path")
    r_sh.set_defaults(func=_run_showdown)

    # run mem0
    r_m0 = run_sub.add_parser("mem0", help="Run Mem0 single-update or dense stress benchmark (requires mem0ai==1.0.x)")
    r_m0.add_argument("--suite", choices=("single", "stress"), default="single")
    r_m0.add_argument("--model", required=True, help="LLM model (preset or OpenAI-compatible/Ollama)")
    r_m0.add_argument("--arm", choices=("default", "fact_level", "whole_memory"), default="default")
    r_m0.add_argument("--storage", choices=("bundled", "native"), default="bundled")
    r_m0.add_argument("--split", choices=("eval", "dev"), default="eval")
    r_m0.add_argument("--limit", type=int, default=None)
    r_m0.add_argument("--out-dir", default=None)
    r_m0.set_defaults(func=_run_mem0)

    # run native
    r_na = run_sub.add_parser("native", help="Run native ontology intervention manifest (Graphiti or MemMachine)")
    r_na.add_argument("--system", choices=("graphiti", "memmachine"), required=True)
    r_na.add_argument("extra", nargs=argparse.REMAINDER)
    r_na.set_defaults(func=_run_native)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
