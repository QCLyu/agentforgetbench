#!/usr/bin/env python3
"""Run ForgetBench eval (factual, API, or remap world)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentforgetbench.harness.api_runner import run_api_eval
from agentforgetbench.harness.longmemeval_runner import run_longmemeval_eval
from agentforgetbench.harness.remap_runner import run_remap_eval
from agentforgetbench.harness.runner import run_factual_eval, write_json_schemas
from agentforgetbench.provenance import code_provenance, stamp


def _fmt(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ForgetBench eval")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "benchmarks" / "synthetic" / "factual_dev.json",
    )
    parser.add_argument("--export-schemas", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--answerer",
        choices=["symbolic", "llm"],
        default=None,
        help="Override config answerer (default: symbolic). llm needs OPENAI_API_KEY.",
    )
    parser.add_argument("--model", default=None, help="LLM model name (answerer=llm)")
    args = parser.parse_args(argv)

    if args.export_schemas:
        out = ROOT / "agentforgetbench" / "schema" / "jsonschema"
        write_json_schemas(out)
        print(f"Wrote JSON schemas to {out}")
        return 0

    cfg = json.loads(args.config.read_text())
    world = cfg.get("world", "factual")
    top_k = cfg.get("top_k", 5)
    oracle_costs = cfg.get("oracle_costs", {})
    action_kwargs = {
        "action_space_version": cfg.get("action_space_version", 1),
        "latency_min_support": cfg.get("latency_min_support"),
        "oracle_mode": cfg.get("oracle_mode", "conservative"),
        "oracle_tau": cfg.get("oracle_tau", 1.0),
        "oracle_obsolete_benefit": cfg.get(
            "oracle_obsolete_benefit", oracle_costs.get("obsolete_benefit", 1.0)
        ),
        "oracle_valid_cost": cfg.get(
            "oracle_valid_cost", oracle_costs.get("valid", 1.0)
        ),
        "oracle_unlabeled_cost": cfg.get(
            "oracle_unlabeled_cost", oracle_costs.get("unlabeled", 1.0)
        ),
        "oracle_action_cost": cfg.get(
            "oracle_action_cost", oracle_costs.get("action", 0.0)
        ),
    }
    answerer = args.answerer or cfg.get("answerer", "symbolic")
    llm_client = None
    if answerer == "llm":
        from agentforgetbench.harness.llm import client_from_env

        llm_client = client_from_env(model=args.model)
        print(f"answerer=llm model={llm_client.model}")
    default_out = {
        "api": "api_smoke.json",
        "longmemeval": "longmemeval_smoke.json",
        "remap": "remap_smoke.json",
    }.get(world, "factual_smoke.json")
    out_path = args.out or (ROOT / "results" / default_out)
    results = []
    for seed in cfg.get("seeds", [0, 1, 2]):
        for policy in cfg.get("policies", ["no_forget", "fifo", "oracle"]):
            if world == "longmemeval":
                raw_path = Path(cfg["raw_path"])
                manifest_path = Path(cfg["manifest_path"])
                if not raw_path.is_absolute():
                    raw_path = ROOT / raw_path
                if not manifest_path.is_absolute():
                    manifest_path = ROOT / manifest_path
                row = run_longmemeval_eval(
                    raw_path=raw_path,
                    manifest_path=manifest_path,
                    policy_name=policy,
                    granularity=cfg.get("granularity", "token"),
                    top_k=top_k,
                    capacity=cfg.get("capacity", 100_000),
                    limit=cfg.get("limit"),
                    include_statuses=set(cfg.get(
                        "include_statuses",
                        ["audited", "mechanically_unambiguous"],
                    )),
                    answerer=answerer,
                    llm_client=llm_client,
                    retriever=cfg.get("retriever"),
                    oracle_mode=cfg.get("oracle_mode", "conservative"),
                    oracle_tau=cfg.get("oracle_tau", 1.0),
                    oracle_action_cost=action_kwargs["oracle_action_cost"],
                    oracle_obsolete_benefit=action_kwargs["oracle_obsolete_benefit"],
                    oracle_valid_cost=action_kwargs["oracle_valid_cost"],
                    oracle_unlabeled_cost=action_kwargs["oracle_unlabeled_cost"],
                    action_space_version=action_kwargs["action_space_version"],
                )
            elif world == "api":
                row = run_api_eval(
                    seed=seed,
                    policy_name=policy,
                    granularity=cfg.get("granularity", "token"),
                    n_tools=cfg.get("n_tools", 8),
                    T=cfg.get("T", 500),
                    drift_rate=cfg.get("drift_rate", 0.03),
                    scheduled_frac=cfg.get("scheduled_frac", 0.7),
                    capacity=cfg.get("capacity", 48),
                    top_k=top_k,
                    relearn_delay=cfg.get("relearn_delay", 1),
                    n_protected=cfg.get("n_protected", 2),
                    tools_per_episode=cfg.get("tools_per_episode", 1),
                    answerer=answerer,
                    llm_client=llm_client,
                    retriever=cfg.get("retriever"),
                    mem0_budget=cfg.get("mem0_budget"),
                    working_frac=cfg.get("working_frac", 0.5),
                    probe_budget_frac=cfg.get("probe_budget_frac", 0.5),
                    **action_kwargs,
                )
            elif world == "remap":
                row = run_remap_eval(
                    seed=seed,
                    policy_name=policy,
                    granularity=cfg.get("granularity", "token"),
                    n_rooms=cfg.get("n_rooms", 16),
                    n_regions=cfg.get("n_regions", 4),
                    n_exits_per_room=cfg.get("n_exits_per_room", 2),
                    T=cfg.get("T", 500),
                    drift_rate=cfg.get("drift_rate", 0.05),
                    scheduled_frac=cfg.get("scheduled_frac", 0.7),
                    capacity=cfg.get("capacity", 64),
                    top_k=top_k,
                    relearn_delay=cfg.get("relearn_delay", 1),
                    n_protected_regions=cfg.get("n_protected_regions", 1),
                    edges_per_episode=cfg.get("edges_per_episode", 1),
                    region_remap_frac=cfg.get("region_remap_frac", 0.5),
                    working_frac=cfg.get("working_frac", 0.5),
                    mem0_budget=cfg.get("mem0_budget"),
                    probe_budget_frac=cfg.get("probe_budget_frac", 0.5),
                    **action_kwargs,
                )
            else:
                row = run_factual_eval(
                    seed=seed,
                    policy_name=policy,
                    granularity=cfg.get("granularity", "token"),
                    n_entities=cfg.get("n_entities", 100),
                    n_attributes=cfg.get("n_attributes", 5),
                    T=cfg.get("T", 500),
                    drift_rate=cfg.get("drift_rate", 0.05),
                    scheduled_frac=cfg.get("scheduled_frac", 0.7),
                    capacity=cfg.get("capacity", 256),
                    top_k=top_k,
                    relearn_delay=cfg.get("relearn_delay", 1),
                    facts_per_episode=cfg.get("facts_per_episode", 1),
                    conflict_mode=cfg.get("conflict_mode", "explicit"),
                    implicit_hard_extra=cfg.get("implicit_hard_extra"),
                    answerer=answerer,
                    llm_client=llm_client,
                    retriever=cfg.get("retriever"),
                    mem0_budget=cfg.get("mem0_budget"),
                    working_frac=cfg.get("working_frac", 0.5),
                    probe_budget_frac=cfg.get("probe_budget_frac", 0.5),
                    **action_kwargs,
                )
            stamp(row, config=args.config.name)
            results.append(row)
            m = row["metrics"]
            if world == "longmemeval":
                print(
                    f"policy={policy:13s} "
                    f"accuracy={_fmt(m['current_answer_accuracy'])} "
                    f"stale_answer={_fmt(m['stale_old_answer_assertion_rate'])} "
                    f"abstain={_fmt(m['abstention_rate'])} "
                    f"recall@5={_fmt(m['current_evidence_recall_at_5'])} "
                    f"stale@5={_fmt(m['stale_at_5'])} "
                    f"forget_f1={_fmt(m['forget_f1'])} "
                    f"vsr={_fmt(m['valid_sibling_retention'])}"
                )
            else:
                print(
                    f"seed={seed} policy={policy:10s} "
                    f"stale_action={_fmt(m['stale_action_rate'])} "
                    f"incorrect={_fmt(m.get('incorrect_action_rate'))} "
                    f"abstain={_fmt(m.get('abstain_rate'))} "
                    f"stale@{top_k}={_fmt(m['stale_at_k'])} "
                    f"retention={_fmt(m['retention'])} "
                    f"L_stale={_fmt(m['mean_adaptation_latency'], 1)} "
                    f"L_corr={_fmt(m.get('mean_correct_latency'), 1)} "
                    f"forget_f1={_fmt(m['forget_f1'])} "
                    f"over_forget={_fmt(m['over_forget'])} "
                    f"fama={_fmt(m.get('fama'))}"
                )

    print("\n=== Mean over seeds ===")
    by_policy: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        by_policy[row["policy"]].append(row["metrics"])
    for policy, ms in by_policy.items():

        def avg(key: str) -> float | None:
            vals = [m[key] for m in ms if m[key] is not None]
            return sum(vals) / len(vals) if vals else None

        if world == "longmemeval":
            print(
                f"{policy:13s} accuracy={_fmt(avg('current_answer_accuracy'))} "
                f"stale={_fmt(avg('stale_old_answer_assertion_rate'))} "
                f"recall@5={_fmt(avg('current_evidence_recall_at_5'))} "
                f"forget_f1={_fmt(avg('forget_f1'))}"
            )
        else:
            print(
                f"{policy:10s}  "
                f"stale={_fmt(avg('stale_action_rate')):>6}  "
                f"incorrect={_fmt(avg('incorrect_action_rate')):>6}  "
                f"abstain={_fmt(avg('abstain_rate')):>6}  "
                f"retention={_fmt(avg('retention')):>6}  "
                f"L_stale={_fmt(avg('mean_adaptation_latency'), 1):>6}  "
                f"L_corr={_fmt(avg('mean_correct_latency'), 1):>6}  "
                f"forget_f1={_fmt(avg('forget_f1')):>6}  "
                f"over_forget={_fmt(avg('over_forget')):>6}  "
                f"fama={_fmt(avg('fama')):>6}"
            )

    prov = code_provenance()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_path}")
    print(f"code: sha={prov['git_sha']} dirty={prov['git_dirty']} "
          f"metrics={prov['metrics_version']}")
    if prov["git_dirty"]:
        print("WARNING: working tree is dirty — these rows are not reproducible "
              "from any commit. Commit before freezing results for the paper.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
