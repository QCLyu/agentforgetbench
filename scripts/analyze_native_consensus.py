#!/usr/bin/env python3
"""Post hoc sensitivity: the MemMachine comparison on cases whose mappings both annotators agreed on."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_native_ontology import (
    bootstrap_ci,
    clustered_answer_sensitivity,
    exact_mcnemar,
    source_cluster_id,
)

ROOT = Path(__file__).resolve().parents[1]
TRACK = ROOT / "results/v07-native-ontology"
SYSTEM = "memmachine"


def _annotations(name: str) -> dict[str, dict[str, Any]]:
    records = json.loads((TRACK / "annotations" / name).read_text())["records"]
    return {record["id"]: record["systems"][SYSTEM] for record in records}


def _same(a: dict[str, Any], b: dict[str, Any], key: str) -> bool:
    return sorted(a.get(key) or []) == sorted(b.get(key) or [])


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = [
        (
            float(row["conditions"]["narrow"]["answer_class"] == "current"),
            float(row["conditions"]["coarse"]["answer_class"] == "current"),
        )
        for row in rows
    ]
    n = len(rows)
    return {
        "n": n,
        "coarse_old_feature_kept": sum(not row["conditions"]["coarse"]["old_unit_removed"] for row in rows),
        "coarse_old_feature_top5": sum(bool(row["conditions"]["coarse"]["stale_old_unit_top5"]) for row in rows),
        "narrow_old_feature_removed": sum(bool(row["conditions"]["narrow"]["old_unit_removed"]) for row in rows),
        "coarse_correct": int(sum(coarse for _, coarse in pairs)),
        "narrow_correct": int(sum(narrow for narrow, _ in pairs)),
        "accuracy_gain": sum(narrow - coarse for narrow, coarse in pairs) / n,
        "accuracy_gain_ci95": bootstrap_ci(pairs, lambda s: sum(a - b for a, b in s) / len(s)),
        "cluster_sensitivity": clustered_answer_sensitivity(pairs, [source_cluster_id(row["id"]) for row in rows]),
        "exact_mcnemar_p": exact_mcnemar([a == 1 for a, _ in pairs], [b == 1 for _, b in pairs]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=TRACK / "consensus_sensitivity.json")
    args = parser.parse_args()

    first = _annotations("unit_annotator_a.json")
    second = _annotations("unit_annotator_b.json")
    outcomes = json.loads((TRACK / "outcomes.json").read_text())["records"]
    eligible = [row for row in outcomes if row["system"] == SYSTEM and row.get("primary_eligible") is True]

    def both_mapped(row: dict[str, Any]) -> bool:
        return all(m[row["id"]].get("mapping_status") == "mapped" for m in (first, second))

    def same_features(row: dict[str, Any]) -> bool:
        return both_mapped(row) and _same(first[row["id"]], second[row["id"]], "old_narrow_unit_ids")

    def full_consensus(row: dict[str, Any]) -> bool:
        return same_features(row) and _same(first[row["id"]], second[row["id"]], "old_episode_ids")

    subsets = {
        "all_adjudicated": eligible,
        "both_annotators_mapped": [row for row in eligible if both_mapped(row)],
        "identical_old_features": [row for row in eligible if same_features(row)],
        "full_consensus": [row for row in eligible if full_consensus(row)],
    }
    result = {
        "schema_version": 1,
        "status": "post_outcome_sensitivity_not_in_confirmatory_family",
        "system": SYSTEM,
        "definition": (
            "Subsets of the adjudicated eligible cases in which both isolated annotators, before "
            "adjudication, mapped the case and gave identical old-feature (narrow deletion) and, "
            "for full consensus, identical old-source (coarse deletion) unit sets."
        ),
        "subsets": {name: summarize(rows) for name, rows in subsets.items()},
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
