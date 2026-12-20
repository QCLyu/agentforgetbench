#!/usr/bin/env python3
"""Run frozen Showdown cases through stateful ForgetBench memory policies."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from agentforgetbench.harness.showdown_runner import run_showdown_case

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "benchmarks/showdown/stateful_eval_v1.json"
DEFAULT_OUTPUT = REPO_ROOT / "results/showdown/stateful.json"

DECODER_CONDITION = {
    ("no_forget", "record"): "no_forget",
    ("lww", "record"): "record_delete",
    ("tepa", "record"): "record_delete",
    ("tepa", "native_group"): "native_group_delete",
}


def _case_rows(cases: dict, audit: dict) -> list[dict]:
    audit_by_id = {
        row["candidate"]["case_id"]: row["candidate"]
        for row in audit["receipts"]
        if row["status"] == "accepted"
    }
    natural_by_id = {row["case_id"]: row for row in cases["natural_cases"]}
    rows: list[dict] = []
    for case in cases["natural_cases"]:
        candidate = audit_by_id[case["case_id"]]
        rows.append(
            {
                "track": "natural",
                "case_id": case["case_id"],
                "source_case_id": case["case_id"],
                "format_id": case["format_id"],
                "format_name": case["format_name"],
                "target_name": case["record_name"],
                "sibling_name": case["sibling_names"][0],
                "new_sha": candidate["new_sha"],
            }
        )
    for twin in cases["renamed_twins"]:
        source = natural_by_id[twin["source_case_id"]]
        candidate = audit_by_id[twin["source_case_id"]]
        rows.append(
            {
                "track": "renamed_twin",
                "case_id": twin["case_id"],
                "source_case_id": twin["source_case_id"],
                "format_id": source["format_id"],
                "format_name": twin["format_alias"],
                "target_name": twin["record_alias"],
                "sibling_name": twin["sibling_aliases"][
                    source["sibling_names"][0]
                ],
                "new_sha": candidate["new_sha"],
            }
        )
    return rows


def _summarize(rows: list[dict], strata: dict[str, set[str]]) -> dict:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["policy"], row["grain"])
        if row["track"] == "renamed_twin":
            grouped[("renamed_twin", *key)].append(row)
        else:
            for stratum, ids in strata.items():
                if row["source_case_id"] in ids:
                    grouped[(stratum, *key)].append(row)
    output: dict[str, dict] = {}
    for (stratum, policy, grain), values in sorted(grouped.items()):
        n = len(values)
        output.setdefault(stratum, {})[f"{policy}:{grain}"] = {
            "n": n,
            "target_accuracy": sum(row["target_correct"] for row in values) / n,
            "sibling_accuracy": sum(row["sibling_correct"] for row in values) / n,
            "obsolete_removal_rate": sum(
                not row["obsolete_active_after"] for row in values
            )
            / n,
            "sibling_memory_retention": sum(
                row["sibling_active_after"] for row in values
            )
            / n,
            "current_memory_retention": sum(
                row["current_active_after"] for row in values
            )
            / n,
            "valid_collateral_mean": sum(
                len(
                    (row["forget_execution"] or {}).get(
                        "valid_collateral_ids", []
                    )
                )
                for row in values
            )
            / n,
        }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    cases = json.loads((REPO_ROOT / config["case_source"]).read_text())
    audit = json.loads((REPO_ROOT / config["audit_source"]).read_text())
    contamination = json.loads(
        (REPO_ROOT / config["contamination_source"]).read_text()
    )
    decoder = json.loads((REPO_ROOT / config["decoder_receipt"]).read_text())
    decoder_by_key = {
        (row["case_id"], row["condition"]): row for row in decoder["results"]
    }

    results: list[dict] = []
    for case in _case_rows(cases, audit):
        for condition in config["conditions"]:
            policy = condition["policy"]
            grain = condition["grain"]
            decoder_condition = DECODER_CONDITION[(policy, grain)]
            decoded = decoder_by_key[(case["case_id"], decoder_condition)]
            result = run_showdown_case(
                case_id=case["case_id"],
                format_name=case["format_name"],
                target_name=case["target_name"],
                sibling_name=case["sibling_name"],
                policy_name=policy,
                grain=grain,
                decoder_result=decoded,
                action_space_version=config["action_space_version"],
            )
            results.append({**case, **result})

    natural_ids = {row["case_id"] for row in cases["natural_cases"]}
    strata = {
        "all_natural": natural_ids,
        "no_memory_hard": set(contamination["no_memory_hard_case_ids"]),
        "contamination_reduced": set(
            contamination["contamination_reduced_case_ids"]
        ),
    }
    payload = {
        "schema_version": 1,
        "protocol": config["protocol"],
        "config": str(args.config.relative_to(REPO_ROOT)),
        "claim_boundary": config["claim_boundary"],
        "result_count": len(results),
        "summary": _summarize(results, strata),
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
