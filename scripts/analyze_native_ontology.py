#!/usr/bin/env python3
"""Analyze frozen native-ontology paired outcomes under the preregistration."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Callable

SYSTEMS = ("graphiti", "memmachine")
CONDITIONS = ("narrow", "coarse")
ANSWER_CLASSES = ("current", "stale", "abstention", "other", "missing")
SEED = 20260924


def exact_mcnemar(left: list[bool], right: list[bool]) -> float:
    discordant_left = sum(a and not b for a, b in zip(left, right, strict=True))
    discordant_right = sum(b and not a for a, b in zip(left, right, strict=True))
    n = discordant_left + discordant_right
    if n == 0:
        return 1.0
    cutoff = min(discordant_left, discordant_right)
    lower = sum(math.comb(n, k) for k in range(cutoff + 1)) / (2**n)
    return min(1.0, 2 * lower)


def paired_permutation(differences: list[float], seed: int = SEED) -> float:
    observed = abs(sum(differences) / len(differences))
    tolerance = 1e-12
    if len(differences) <= 20:
        extreme = 0
        total = 0
        for signs in itertools.product((-1, 1), repeat=len(differences)):
            statistic = abs(
                sum(sign * difference for sign, difference in zip(signs, differences))
                / len(differences)
            )
            extreme += statistic + tolerance >= observed
            total += 1
        return extreme / total
    rng = random.Random(seed)
    repetitions = 100_000
    extreme = 0
    for _ in range(repetitions):
        statistic = abs(
            sum(
                difference if rng.getrandbits(1) else -difference
                for difference in differences
            )
            / len(differences)
        )
        extreme += statistic + tolerance >= observed
    return (extreme + 1) / (repetitions + 1)


def percentile(sorted_values: list[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def bootstrap_ci(
    pairs: list[tuple[float, float]],
    statistic: Callable[[list[tuple[float, float]]], float],
    seed: int = SEED,
) -> list[float]:
    rng = random.Random(seed)
    estimates = []
    for _ in range(10_000):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        estimates.append(statistic(sample))
    estimates.sort()
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def source_cluster_id(source_id: str) -> str:
    parts = source_id.split("::")
    if len(parts) >= 3 and parts[0] == "convomem":
        return f"convomem::{parts[1]}"
    return source_id


def clustered_answer_sensitivity(
    pairs: list[tuple[float, float]], cluster_ids: list[str]
) -> dict[str, Any]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    for pair, cluster_id in zip(pairs, cluster_ids, strict=True):
        grouped.setdefault(cluster_id, []).append(pair)
    cluster_differences = [
        sum(left - right for left, right in values) / len(values)
        for values in grouped.values()
    ]
    nonzero = [difference for difference in cluster_differences if difference]
    raw_p = paired_permutation(nonzero, SEED) if nonzero else 1.0
    rng = random.Random(SEED)
    keys = sorted(grouped)
    estimates = []
    for _ in range(10_000):
        sampled = [grouped[keys[rng.randrange(len(keys))]] for _ in keys]
        flattened = [pair for cluster in sampled for pair in cluster]
        estimates.append(
            sum(left - right for left, right in flattened) / len(flattened)
        )
    estimates.sort()
    return {
        "cluster_n": len(grouped),
        "repeated_cluster_n": sum(len(values) > 1 for values in grouped.values()),
        "nonzero_cluster_n": len(nonzero),
        "raw_sign_flip_p": raw_p,
        "cluster_bootstrap_ci95": [
            percentile(estimates, 0.025),
            percentile(estimates, 0.975),
        ],
        "status": "post_outcome_sensitivity_not_in_confirmatory_family",
    }


def holm_fixed_family(raw: dict[str, float | None]) -> dict[str, float | None]:
    available = sorted(
        ((name, value) for name, value in raw.items() if value is not None),
        key=lambda item: item[1],
    )
    adjusted: dict[str, float | None] = {name: None for name in raw}
    running = 0.0
    family_size = len(raw)
    for rank, (name, value) in enumerate(available):
        running = max(running, min(1.0, (family_size - rank) * value))
        adjusted[name] = running
    return adjusted


def validate_condition(
    condition: dict[str, Any], source_id: str, name: str
) -> tuple[bool | None, float | None]:
    answer_class = condition.get("answer_class")
    if answer_class not in ANSWER_CLASSES:
        raise ValueError(f"{source_id} {name}: invalid answer_class")
    total = condition.get("valid_sibling_total")
    retained = condition.get("valid_sibling_retained")
    if total is None or retained is None:
        if total is not None or retained is not None:
            raise ValueError(f"{source_id} {name}: sibling counts must both be null")
        sibling_fraction = None
    elif not isinstance(total, int) or not isinstance(retained, int):
        raise ValueError(f"{source_id} {name}: sibling counts must be integers or null")
    elif total < 0 or retained < 0 or retained > total:
        raise ValueError(f"{source_id} {name}: invalid sibling counts")
    else:
        sibling_fraction = retained / total if total else 1.0
    answer_correct = None if answer_class == "missing" else answer_class == "current"
    return answer_correct, sibling_fraction


def summarize_system(records: list[dict[str, Any]], system: str) -> dict[str, Any]:
    eligible = [
        record
        for record in records
        if record["system"] == system and record.get("primary_eligible") is True
    ]
    source_counts = Counter(record["source"] for record in eligible)
    answer_pairs: list[tuple[float, float]] = []
    answer_sources: list[str] = []
    answer_clusters: list[str] = []
    sibling_pairs: list[tuple[float, float]] = []
    sibling_sources: list[str] = []
    sibling_informative_n = 0
    sibling_unit_total = 0
    class_counts = {condition: Counter() for condition in CONDITIONS}
    for record in eligible:
        conditions = record.get("conditions")
        if not isinstance(conditions, dict) or set(conditions) != set(CONDITIONS):
            raise ValueError(f"{record['id']} {system}: requires narrow and coarse")
        values = {}
        for condition in CONDITIONS:
            answer, sibling = validate_condition(
                conditions[condition], record["id"], condition
            )
            values[condition] = (answer, sibling)
            class_counts[condition][conditions[condition]["answer_class"]] += 1
        if values["narrow"][0] is not None and values["coarse"][0] is not None:
            answer_pairs.append(
                (float(values["narrow"][0]), float(values["coarse"][0]))
            )
            answer_sources.append(record["source"])
            answer_clusters.append(source_cluster_id(record["id"]))
        if values["narrow"][1] is not None and values["coarse"][1] is not None:
            sibling_pairs.append((values["narrow"][1], values["coarse"][1]))
            sibling_sources.append(record["source"])
            narrow_total = conditions["narrow"]["valid_sibling_total"]
            coarse_total = conditions["coarse"]["valid_sibling_total"]
            if narrow_total > 0 or coarse_total > 0:
                sibling_informative_n += 1
                sibling_unit_total += max(narrow_total, coarse_total)

    if not eligible:
        return {
            "eligible_n": 0,
            "source_counts": {},
            "inferentially_powered": False,
            "answer_accuracy": None,
            "valid_sibling_retention": None,
        }

    def powered(sources: list[str]) -> bool:
        counts = Counter(sources)
        return (
            len(sources) >= 30
            and counts["convomem"] >= 10
            and counts["longmemeval"] >= 10
        )

    def contrast(pairs: list[tuple[float, float]]) -> float:
        return sum(left - right for left, right in pairs) / len(pairs)

    answer_raw = (
        exact_mcnemar(
            [bool(pair[0]) for pair in answer_pairs],
            [bool(pair[1]) for pair in answer_pairs],
        )
        if powered(answer_sources)
        else None
    )
    sibling_differences = [left - right for left, right in sibling_pairs]
    sibling_raw = (
        paired_permutation(sibling_differences)
        if powered(sibling_sources)
        else None
    )
    return {
        "eligible_n": len(eligible),
        "source_counts": dict(source_counts),
        "inferentially_powered": powered(answer_sources)
        and powered(sibling_sources),
        "answer_accuracy": {
            "paired_n": len(answer_pairs),
            "source_counts": dict(Counter(answer_sources)),
            "narrow": sum(left for left, _ in answer_pairs) / len(answer_pairs),
            "coarse": sum(right for _, right in answer_pairs) / len(answer_pairs),
            "contrast": contrast(answer_pairs),
            "ci95": bootstrap_ci(answer_pairs, contrast, SEED),
            "raw_p": answer_raw,
            "cluster_sensitivity": clustered_answer_sensitivity(
                answer_pairs, answer_clusters
            ),
        } if answer_pairs else None,
        "valid_sibling_retention": {
            "paired_n": len(sibling_pairs),
            "informative_n": sibling_informative_n,
            "informative_unit_total": sibling_unit_total,
            "source_counts": dict(Counter(sibling_sources)),
            "narrow": sum(left for left, _ in sibling_pairs) / len(sibling_pairs),
            "coarse": sum(right for _, right in sibling_pairs) / len(sibling_pairs),
            "contrast": contrast(sibling_pairs),
            "ci95": bootstrap_ci(sibling_pairs, contrast, SEED + 1),
            "raw_p": sibling_raw,
        } if sibling_pairs else None,
        "decoder_class_counts": {
            condition: dict(class_counts[condition]) for condition in CONDITIONS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    document = json.loads(args.outcomes.read_text())
    records = document["records"]
    keys = [(record["id"], record["system"]) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError("outcomes contain duplicate source/system rows")
    if any(record["system"] not in SYSTEMS for record in records):
        raise ValueError("outcomes contain an unknown system")

    systems = {system: summarize_system(records, system) for system in SYSTEMS}
    raw = {
        f"{system}.{outcome}": systems[system][outcome]["raw_p"]
        if systems[system][outcome]
        else None
        for system in SYSTEMS
        for outcome in ("answer_accuracy", "valid_sibling_retention")
    }
    adjusted = holm_fixed_family(raw)
    for name, value in adjusted.items():
        system, outcome = name.split(".")
        if systems[system][outcome]:
            systems[system][outcome]["holm_p"] = value

    powered = all(systems[system]["inferentially_powered"] for system in SYSTEMS)
    directions_agree = powered and all(
        systems["graphiti"][outcome]["contrast"]
        * systems["memmachine"][outcome]["contrast"]
        > 0
        for outcome in ("answer_accuracy", "valid_sibling_retention")
    )
    materially_important = powered and all(
        any(
            abs(systems[system][outcome]["contrast"]) >= 0.10
            for outcome in ("answer_accuracy", "valid_sibling_retention")
        )
        for system in SYSTEMS
    )
    result = {
        "schema_version": 1,
        "analysis": {
            "contrast": "narrow_minus_coarse",
            "bootstrap_resamples": 10_000,
            "paired_permutation_sign_flips": 100_000,
            "seed": SEED,
            "holm_family_size": 4,
            "materiality_threshold": 0.10,
        },
        "full_pool_size": document.get("full_pool_size", 157),
        "systems": systems,
        "interpretation_gate": {
            "both_systems_powered": powered,
            "primary_effect_directions_agree": directions_agree,
            "material_effect_in_each_system": materially_important,
            "passed": powered and directions_agree and materially_important,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
