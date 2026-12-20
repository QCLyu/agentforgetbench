#!/usr/bin/env python3
"""Commit-clustered summaries for the frozen stateful Showdown evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "benchmarks/showdown/stateful_eval_v1.json"
DEFAULT_RESULTS = REPO_ROOT / "results/showdown/stateful.json"
DEFAULT_OUTPUT = REPO_ROOT / "results/v07-showdown-stateful-statistics.json"

CONTRASTS = [
    {
        "name": "tepa_record_minus_native_group",
        "left": ("tepa", "record"),
        "right": ("tepa", "native_group"),
        "metrics": [
            "target_correct",
            "sibling_correct",
            "sibling_active_after",
            "valid_collateral_count",
        ],
    },
    {
        "name": "tepa_record_minus_lww",
        "left": ("tepa", "record"),
        "right": ("lww", "record"),
        "metrics": [
            "target_correct",
            "sibling_correct",
            "obsolete_removed",
        ],
    },
    {
        "name": "tepa_record_minus_no_forget",
        "left": ("tepa", "record"),
        "right": ("no_forget", "record"),
        "metrics": [
            "target_correct",
            "sibling_correct",
            "obsolete_removed",
        ],
    },
]


def metric_value(row: dict, metric: str) -> float:
    if metric == "valid_collateral_count":
        return float(
            len(
                (row["forget_execution"] or {}).get(
                    "valid_collateral_ids", []
                )
            )
        )
    if metric == "obsolete_removed":
        return float(not row["obsolete_active_after"])
    return float(row[metric])


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def clustered_contrast(
    rows: list[dict],
    *,
    left: tuple[str, str],
    right: tuple[str, str],
    metric: str,
    replicates: int,
    seed: str,
) -> dict:
    by_case = {
        (row["source_case_id"], row["policy"], row["grain"]): row for row in rows
    }
    differences: list[tuple[str, float]] = []
    for case_id in sorted({row["source_case_id"] for row in rows}):
        left_row = by_case[(case_id, *left)]
        right_row = by_case[(case_id, *right)]
        differences.append(
            (
                left_row["new_sha"],
                metric_value(left_row, metric) - metric_value(right_row, metric),
            )
        )
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for cluster, difference in differences:
        by_cluster[cluster].append(difference)
    clusters = sorted(by_cluster)
    rng = random.Random(
        int(hashlib.sha256(f"{seed}|{metric}|{left}|{right}".encode()).hexdigest(), 16)
    )
    bootstrap: list[float] = []
    for _ in range(replicates):
        sampled = [rng.choice(clusters) for _ in clusters]
        values = [value for cluster in sampled for value in by_cluster[cluster]]
        bootstrap.append(mean(values))
    return {
        "n_cases": len(differences),
        "n_commit_clusters": len(clusters),
        "mean_difference": mean(value for _, value in differences),
        "ci95": [percentile(bootstrap, 0.025), percentile(bootstrap, 0.975)],
    }


def format_summary(rows: list[dict]) -> dict:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["format_id"], row["policy"], row["grain"])].append(row)
    output: dict[str, dict] = {}
    for (format_id, policy, grain), values in sorted(grouped.items()):
        output.setdefault(format_id, {})[f"{policy}:{grain}"] = {
            "n": len(values),
            "target_accuracy": mean(float(row["target_correct"]) for row in values),
            "sibling_accuracy": mean(float(row["sibling_correct"]) for row in values),
            "obsolete_removal_rate": mean(
                float(not row["obsolete_active_after"]) for row in values
            ),
            "sibling_memory_retention": mean(
                float(row["sibling_active_after"]) for row in values
            ),
        }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    results = json.loads(args.results.read_text(encoding="utf-8"))
    contamination = json.loads(
        (REPO_ROOT / config["contamination_source"]).read_text(encoding="utf-8")
    )
    natural = [row for row in results["results"] if row["track"] == "natural"]
    strata = {
        "all_natural": {row["source_case_id"] for row in natural},
        "no_memory_hard": set(contamination["no_memory_hard_case_ids"]),
        "contamination_reduced": set(
            contamination["contamination_reduced_case_ids"]
        ),
    }
    statistics = config["statistics"]
    output = {
        "schema_version": 1,
        "protocol": config["protocol"],
        "inference": statistics,
        "contrasts": {},
        "format_summary_all_natural": format_summary(natural),
    }
    for stratum, case_ids in strata.items():
        selected = [row for row in natural if row["source_case_id"] in case_ids]
        output["contrasts"][stratum] = {}
        for contrast in CONTRASTS:
            output["contrasts"][stratum][contrast["name"]] = {
                metric: clustered_contrast(
                    selected,
                    left=contrast["left"],
                    right=contrast["right"],
                    metric=metric,
                    replicates=statistics["cluster_bootstrap_replicates"],
                    seed=statistics["seed"],
                )
                for metric in contrast["metrics"]
            }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["contrasts"]["no_memory_hard"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
