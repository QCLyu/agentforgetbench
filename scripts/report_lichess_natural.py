#!/usr/bin/env python3
"""Validate and summarize the frozen Lichess natural evaluation."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
RUN_RECEIPT = ROOT / "docs" / "audits" / "v07-lichess-natural-run.json"
OUTPUT = ROOT / "docs" / "audits" / "v07-lichess-statistics.json"
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = "forgetbench-lichess-statistics-v1"
PRICING = {
    "glm-5.3-flash": {"input": 0.15, "output": 0.50},
    "muse-spark-1.3": {"input": 1.25, "output": 4.25},
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _clustered_ci(
    differences: list[tuple[str, float]], *, label: str
) -> dict[str, Any]:
    by_game: dict[str, list[float]] = defaultdict(list)
    for game_id, difference in differences:
        by_game[game_id].append(difference)
    games = sorted(by_game)
    rng = random.Random(
        int(
            hashlib.sha256(
                f"{BOOTSTRAP_SEED}|{label}".encode()
            ).hexdigest(),
            16,
        )
    )
    case_weighted_replicates = []
    equal_game_replicates = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = [rng.choice(games) for _ in games]
        values = [
            value for game_id in sampled for value in by_game[game_id]
        ]
        case_weighted_replicates.append(mean(values))
        equal_game_replicates.append(
            mean(mean(by_game[game_id]) for game_id in sampled)
        )
    estimate = mean(value for _, value in differences)
    equal_game_estimate = mean(mean(by_game[game_id]) for game_id in games)
    return {
        "n": len(differences),
        "game_clusters": len(games),
        "estimate": estimate,
        "ci95": [
            _percentile(case_weighted_replicates, 0.025),
            _percentile(case_weighted_replicates, 0.975),
        ],
        "equal_game_weighted_sensitivity": {
            "estimate": equal_game_estimate,
            "ci95": [
                _percentile(equal_game_replicates, 0.025),
                _percentile(equal_game_replicates, 0.975),
            ],
            "weighting": "each game contributes its within-game mean equally",
        },
    }


def _rate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {
        label: sum(row["answer_class"] == label for row in rows)
        for label in ("current", "old", "abstain", "other")
    }
    return {
        "n": len(rows),
        "counts": counts,
        "current_accuracy": counts["current"] / len(rows),
        "old_answer_rate": counts["old"] / len(rows),
        "abstain_rate": counts["abstain"] / len(rows),
        "other_rate": counts["other"] / len(rows),
    }


def _decoder_summaries(
    model_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for model_id, rows in sorted(model_rows.items()):
        grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = (
            defaultdict(list)
        )
        for row in rows:
            grouped[
                (
                    row["probe"],
                    row["condition"],
                    row["grain"] or "shared",
                    row["alignment"],
                )
            ].append(row)
        output[model_id] = {
            "|".join(key): _rate_summary(values)
            for key, values in sorted(grouped.items())
        }
    return output


def _matched_decoder_contrast(
    rows: list[dict[str, Any]],
    *,
    left_filter: Callable[[dict[str, Any]], bool],
    right_filter: Callable[[dict[str, Any]], bool],
    label: str,
) -> dict[str, Any]:
    left = {
        (row["case_id"], row["probe"]): row
        for row in rows
        if left_filter(row)
    }
    right = {
        (row["case_id"], row["probe"]): row
        for row in rows
        if right_filter(row)
    }
    if set(left) != set(right):
        raise RuntimeError(f"unmatched decoder contrast: {label}")
    differences = [
        (
            left[key]["game_id"],
            float(left[key]["answer_class"] == "current")
            - float(right[key]["answer_class"] == "current"),
        )
        for key in sorted(left)
    ]
    return _clustered_ci(differences, label=label)


def _decoder_contrasts(
    model_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for model_id, rows in sorted(model_rows.items()):
        model_output: dict[str, Any] = {
            "memory_minus_no_memory_target_accuracy": {},
            "record_minus_source_bundle_accuracy": {},
            "memory_minus_no_memory_sibling_accuracy": {},
        }
        for alignment in ("full", "partial"):
            for grain in ("record", "source_bundle"):
                label = (
                    f"{model_id}|memory-no-memory|target|"
                    f"{alignment}|{grain}"
                )
                model_output["memory_minus_no_memory_target_accuracy"][
                    f"{alignment}|{grain}"
                ] = _matched_decoder_contrast(
                    rows,
                    left_filter=lambda row, a=alignment, g=grain: (
                        row["probe"] == "target"
                        and row["alignment"] == a
                        and row["condition"] == "memory"
                        and row["grain"] == g
                    ),
                    right_filter=lambda row, a=alignment: (
                        row["probe"] == "target"
                        and row["alignment"] == a
                        and row["condition"] == "no_memory_control"
                    ),
                    label=label,
                )
            label = f"{model_id}|record-source_bundle|target|{alignment}"
            model_output["record_minus_source_bundle_accuracy"][
                f"target|{alignment}"
            ] = _matched_decoder_contrast(
                rows,
                left_filter=lambda row, a=alignment: (
                    row["probe"] == "target"
                    and row["alignment"] == a
                    and row["condition"] == "memory"
                    and row["grain"] == "record"
                ),
                right_filter=lambda row, a=alignment: (
                    row["probe"] == "target"
                    and row["alignment"] == a
                    and row["condition"] == "memory"
                    and row["grain"] == "source_bundle"
                ),
                label=label,
            )
        model_output["record_minus_source_bundle_accuracy"][
            "valid_sibling|partial"
        ] = _matched_decoder_contrast(
            rows,
            left_filter=lambda row: (
                row["probe"] == "valid_sibling"
                and row["condition"] == "memory"
                and row["grain"] == "record"
            ),
            right_filter=lambda row: (
                row["probe"] == "valid_sibling"
                and row["condition"] == "memory"
                and row["grain"] == "source_bundle"
            ),
            label=f"{model_id}|record-source_bundle|sibling|partial",
        )
        for grain in ("record", "source_bundle"):
            model_output["memory_minus_no_memory_sibling_accuracy"][
                grain
            ] = _matched_decoder_contrast(
                rows,
                left_filter=lambda row, g=grain: (
                    row["probe"] == "valid_sibling"
                    and row["condition"] == "memory"
                    and row["grain"] == g
                ),
                right_filter=lambda row: (
                    row["probe"] == "valid_sibling"
                    and row["condition"] == "no_memory_control"
                ),
                label=f"{model_id}|memory-no-memory|sibling|{grain}",
            )
        output[model_id] = model_output
    return output


def _mechanistic_summary(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    metrics = (
        "target_removed",
        "valid_sibling_retention",
        "stale_old_evidence_at_5",
        "current_evidence_at_5",
    )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["grain"], row["alignment"])].append(row)
    summary: dict[str, Any] = {}
    for key, values in sorted(grouped.items()):
        metric_summary = {}
        for metric in metrics:
            observed = [
                float(row[metric])
                for row in values
                if row[metric] is not None
            ]
            metric_summary[metric] = (
                {"n": len(observed), "mean": mean(observed)}
                if observed
                else None
            )
        summary["|".join(key)] = metric_summary

    by_case_grain = {
        (row["case_id"], row["grain"]): row for row in rows
    }
    contrasts: dict[str, Any] = {}
    for alignment in ("full", "partial"):
        case_ids = sorted(
            {
                row["case_id"]
                for row in rows
                if row["alignment"] == alignment
            }
        )
        for metric in metrics:
            differences = []
            for case_id in case_ids:
                record = by_case_grain[(case_id, "record")]
                bundle = by_case_grain[(case_id, "source_bundle")]
                if record[metric] is None or bundle[metric] is None:
                    continue
                differences.append(
                    (
                        record["game_id"],
                        float(bundle[metric]) - float(record[metric]),
                    )
                )
            if differences:
                label = f"source_bundle-record|{alignment}|{metric}"
                contrasts[label] = _clustered_ci(
                    differences, label=label
                )
    record_rows = [row for row in rows if row["grain"] == "record"]
    alignment_prevalence = _clustered_ci(
        [
            (row["game_id"], float(row["alignment"] == "partial"))
            for row in record_rows
        ],
        label="partial-alignment-prevalence",
    )
    alignment_prevalence["interpretation"] = (
        "partial alignment means that the target source bundle contains at "
        "least one still-valid sibling"
    )
    return summary, contrasts, alignment_prevalence


def _usage_summary(
    model_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    total_hosted = 0.0
    for model_id, rows in sorted(model_rows.items()):
        input_tokens = sum(
            int(row["usage"].get("prompt_tokens", 0)) for row in rows
        )
        output_tokens = sum(
            int(row["usage"].get("completion_tokens", 0)) for row in rows
        )
        estimated_cost = None
        if model_id in PRICING:
            price = PRICING[model_id]
            estimated_cost = (
                input_tokens * price["input"]
                + output_tokens * price["output"]
            ) / 1_000_000
            total_hosted += estimated_cost
        output[model_id] = {
            "input_tokens": input_tokens,
            "output_tokens_including_reasoning": output_tokens,
            "token_based_estimated_cost_usd": estimated_cost,
        }
    output["hosted_total_token_based_estimated_cost_usd"] = total_hosted
    return output


def main() -> int:
    receipt = json.loads(RUN_RECEIPT.read_text())
    if receipt["status"] != "complete":
        raise RuntimeError("natural run receipt is not complete")
    mechanistic_path = ROOT / receipt["mechanistic_file"]
    if _sha256(mechanistic_path) != receipt["mechanistic_file_sha256"]:
        raise RuntimeError("mechanistic result hash mismatch")
    mechanistic = _read_jsonl(mechanistic_path)
    if len(mechanistic) != receipt["mechanistic_rows"]:
        raise RuntimeError("mechanistic row count mismatch")

    model_rows: dict[str, list[dict[str, Any]]] = {}
    for model in receipt["models"]:
        path = ROOT / model["response_file"]
        if _sha256(path) != model["response_file_sha256"]:
            raise RuntimeError(f"{model['model_id']} response hash mismatch")
        rows = _read_jsonl(path)
        if len(rows) != model["response_count"]:
            raise RuntimeError(f"{model['model_id']} response count mismatch")
        model_rows[model["model_id"]] = rows

    (
        mechanistic_summary,
        mechanistic_contrasts,
        alignment_prevalence,
    ) = _mechanistic_summary(mechanistic)
    payload = {
        "schema_version": 1,
        "protocol": receipt["protocol"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_receipt": str(RUN_RECEIPT.relative_to(ROOT)),
        "run_receipt_sha256": _sha256(RUN_RECEIPT),
        "inference": {
            "cluster_unit": "game_id",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "interval": "percentile 95%",
        },
        "validation": {
            "mechanistic_rows": len(mechanistic),
            "models": {
                model_id: len(rows)
                for model_id, rows in sorted(model_rows.items())
            },
            "status": "pass",
        },
        "mechanistic_summary": mechanistic_summary,
        "alignment_prevalence": alignment_prevalence,
        "mechanistic_source_bundle_minus_record": mechanistic_contrasts,
        "decoder_summary": _decoder_summaries(model_rows),
        "decoder_contrasts": _decoder_contrasts(model_rows),
        "usage": _usage_summary(model_rows),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
