#!/usr/bin/env python3
"""Run the Open Food Facts catalogue evaluation from the frozen sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentforgetbench.adapters.openfoodfacts import CatalogTrace
from agentforgetbench.adapters.openfoodfacts_revisions import CrawledProduct, build_revision_trace
from agentforgetbench.harness.compaction import CompactionConfig
from agentforgetbench.harness.openfoodfacts_runner import GRAINS, run_catalog_trace

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "benchmarks" / "openfoodfacts" / "revision-sample-v1.json"
REPORTED_ARMS = ("producer", "other")
OUTPUT_DIR = ROOT / "results" / "v08-openfoodfacts"
MECHANISTIC = OUTPUT_DIR / "mechanistic-rows.jsonl"
REQUESTS = OUTPUT_DIR / "decoder-requests.jsonl"
SUMMARY = ROOT / "results" / "v08-openfoodfacts-mechanistic.json"
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261018


def load_traces(sample_path: Path = SAMPLE) -> tuple[list[CatalogTrace], dict[str, str], dict[str, Any]]:
    sample = json.loads(sample_path.read_text())
    source = sample["source"]
    accounts = {
        owner: [CrawledProduct.model_validate(p) for p in products]
        for owner, products in sample["accounts"].items()
    }
    names = {p.code: p.name for products in accounts.values() for p in products}
    traces = [
        build_revision_trace(
            owner, products, t0=source["snapshots"]["t0"]["date"],
            t1_ts=source["t1_timestamp"], seed=source["seed"],
        )
        for owner, products in sorted(accounts.items())
    ]
    return traces, names, sample


def by_arm(rows: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    return {
        arm: summarize([r for r in rows if r["included"] and r["arm"] == arm], **kwargs)
        for arm in REPORTED_ARMS
    }


def run_all(traces: list[CatalogTrace], names: dict[str, str]) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    admitted = {case.case_id for trace in traces for case in trace.cases}
    for trace in traces:
        for grain in GRAINS:
            out = run_catalog_trace(
                trace,
                grain=grain,
                names=names,
                decoder_case_ids=admitted,
                include_shared_controls=grain == "none",
            )
            rows.extend(out["rows"])
            requests.extend(out["decoder_requests"])
    ids = [r["request_id"] for r in requests]
    if len(ids) != len(set(ids)):
        raise RuntimeError("decoder request IDs are not unique")
    return rows, requests


METRICS = (
    "target_removed",
    "valid_sibling_retention",
    "not_world_changed_retention",
    "bystander_retention",
    "current_record_active",
    "stale_old_evidence_at_5",
    "current_evidence_at_5",
)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


COMPACTION_METRICS = METRICS + ("target_addressable", "mixed_span")
COMPACTION = {"threshold": 24, "span": 12}
COMPACTION_SUMMARY = ROOT / "results" / "v08-openfoodfacts-compaction.json"


def run_compaction(traces: list[CatalogTrace], names: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trace in traces:
        for grain in GRAINS:
            for mode in ("refuse", "expand", "rewrite") if grain != "none" else ("refuse",):
                config = CompactionConfig(mode=mode, **COMPACTION)  # type: ignore[arg-type]
                out = run_catalog_trace(trace, grain=grain, names=names, compaction=config)
                for row in out["rows"]:
                    row["compaction_arm"] = f"{grain}/{mode}" if grain != "none" else "none"
                rows.extend(out["rows"])
    return rows


def summarize(
    rows: list[dict[str, Any]],
    *,
    key: str = "grain",
    metrics: tuple[str, ...] = METRICS,
) -> dict[str, Any]:
    """Case means per arm with account-cluster bootstrap intervals."""
    by_grain_profile: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_grain_profile[row[key]][row["profile_id"]].append(row)
    profiles = sorted({row["profile_id"] for row in rows})
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [[rng.choice(profiles) for _ in profiles] for _ in range(BOOTSTRAP_DRAWS)]

    def metric_mean(grain: str, metric: str, sample: list[str]) -> float | None:
        values = [
            float(row[metric])
            for pid in sample
            for row in by_grain_profile[grain][pid]
            if row[metric] is not None
        ]
        return _mean(values)

    out: dict[str, Any] = {}
    for grain in sorted(by_grain_profile):
        cell: dict[str, Any] = {"cases": sum(len(v) for v in by_grain_profile[grain].values())}
        for metric in metrics:
            point = metric_mean(grain, metric, profiles)
            boot = sorted(
                v for v in (metric_mean(grain, metric, d) for d in draws) if v is not None
            )
            interval = (
                [boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]] if boot else None
            )
            cell[metric] = {"mean": point, "ci95": interval}
        out[grain] = cell
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument("--compaction", action="store_true")
    args = parser.parse_args()
    traces, names, sample = load_traces(args.sample)
    if args.compaction:
        rows = run_compaction(traces, names)
        summary = {
            "schema_version": 1,
            "sample": str(args.sample.relative_to(ROOT)),
            "sample_sha256": hashlib.sha256(args.sample.read_bytes()).hexdigest(),
            "compaction": {**COMPACTION, "summariser": "extractive, lossless"},
            "bootstrap": {"unit": "producer account", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
            "editor_arms": by_arm(rows, key="compaction_arm", metrics=COMPACTION_METRICS),
        }
        COMPACTION_SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(COMPACTION_SUMMARY)
        return 0
    rows, requests = run_all(traces, names)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with MECHANISTIC.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with REQUESTS.open("w") as handle:
        for row in requests:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "schema_version": 1,
        "sample": str(args.sample.relative_to(ROOT)),
        "sample_sha256": hashlib.sha256(args.sample.read_bytes()).hexdigest(),
        "accounts": len(traces),
        "cases": sum(len(t.cases) for t in traces),
        "records": sum(len(t.records) for t in traces),
        "stage_counts": sample["stage_counts"],
        "decoder_requests_per_model": len(requests),
        "bootstrap": {"unit": "producer account", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "editor_arms": by_arm(rows),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
