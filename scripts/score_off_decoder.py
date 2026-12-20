#!/usr/bin/env python3
"""Score Open Food Facts decoder responses per arm, condition and probe.

Reports answer rates (current, old, abstain, other) and the paired
atom-minus-episode contrast in current-answer rate. Cases are nested in
accounts, so naive intervals are reported only beside account-clustered
ones, and per-account rates are not reported. Every result is reported twice: on all cases, and
excluding the cases where the same model's forced closed-book guess matched
the new value exactly, so prior knowledge of the answer cannot drive the
grain comparison. Results are repeated on the cases the label audit found to
be world changes, in both arms; this subset is small and is a sensitivity
check, not an estimate.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentforgetbench.metrics.clustered import cluster_bootstrap, clustered_mean
from scripts.freeze_off_sample import check_frozen

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v08-openfoodfacts"
REQUESTS = RESULTS / "decoder-requests.jsonl"
AUDIT_LABELS = ROOT / "data" / "audits" / "openfoodfacts" / "label-audit-v2.json"
RELEASE = ROOT / "data" / "releases" / "openfoodfacts-v1"
CLASSES = ("current", "old", "abstain", "other")
CONTRAST = ("atom", "episode")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261018


def _lines(path: Path) -> list[str]:
    data = path.read_bytes()
    return (gzip.decompress(data) if path.suffix == ".gz" else data).decode("utf-8").splitlines()


def forced_new_hits(model_id: str, case_ids: set[str], directory: Path | None = None) -> set[str]:
    directory = directory or RESULTS
    name = f"forced-probe-{model_id.replace(':', '-')}.jsonl"
    path = next((p for p in (directory / name, directory / f"{name}.gz") if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"forced probe missing for {model_id} in {directory.relative_to(ROOT)}")
    rows = [json.loads(line) for line in _lines(path)]
    missing = case_ids - {row["case_id"] for row in rows}
    if missing:
        raise RuntimeError(f"forced probe for {model_id} lacks {len(missing)} cases")
    return {row["case_id"] for row in rows if row["class"] == "exact_new"}


def audited_world_changes(path: Path | None = None) -> set[str]:
    path = path or AUDIT_LABELS
    if not path.exists():
        raise FileNotFoundError(f"final audit labels missing: {path.relative_to(ROOT)}")
    items = json.loads(path.read_text())["items"]
    return {item["case_id"] for item in items if item["final_label"] == "world_change"}


def check_release(responses: Path, requests: Path) -> None:
    """Raise unless the released inputs match the release manifest and the freeze."""
    manifest = json.loads((RELEASE / "MANIFEST.json").read_text())["files"]
    freeze = json.loads((RELEASE / "revision-freeze-v1.json").read_text())

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    name = str(responses.relative_to(RELEASE))
    if name not in manifest or sha(responses) != manifest[name]["sha256"]:
        raise RuntimeError(f"{name} is not a released response file")
    if sha(RELEASE / "label-audit-v2.json") != manifest["label-audit-v2.json"]["sha256"]:
        raise RuntimeError("released audit labels changed")
    if sha(requests) != freeze["files"]["decoder_requests"]["sha256"]:
        raise RuntimeError(
            "decoder requests differ from the freeze; regenerate them with "
            "run_off_catalog_eval.py --sample data/releases/openfoodfacts-v1/revision-sample-v1.json"
        )


def cell_key(row: dict[str, Any]) -> tuple[str, str, str]:
    arm_of = row["condition"] if row["condition"] != "memory" else f"memory/{row['grain']}"
    return row["arm"], arm_of, row["probe"]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates per cell and paired atom-episode contrasts, clustered by account.

    The current-answer rate and every contrast carry naive and
    account-clustered intervals side by side, CR2, the ICC and effective n,
    and the leave-one-account-out sensitivities; contrasts add the exact
    account sign-flip test. Other answer classes carry the cluster bootstrap.
    """
    cells: dict[tuple, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    paired: dict[tuple, dict[str, dict[str, int]]] = defaultdict(dict)
    for row in rows:
        cells[cell_key(row)][row["profile_id"]].append(row)
        if row["condition"] == "memory" and row["grain"] in CONTRAST:
            paired[(row["arm"], row["probe"], row["profile_id"], row["case_id"])][row["grain"]] = int(
                row["answer_class"] == "current"
            )
    diffs: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (arm, probe, account, _), grains in paired.items():
        if len(grains) == 2:
            diffs[(arm, probe)][account].append(grains["atom"] - grains["episode"])

    out_cells = {}
    for key, by_account in sorted(cells.items()):
        indicator = {
            c: {a: [float(r["answer_class"] == c) for r in rs] for a, rs in by_account.items()}
            for c in CLASSES
        }
        out_cells[" | ".join(key)] = {
            "n": sum(len(rs) for rs in by_account.values()),
            **{
                c: {
                    "rate": sum(map(sum, indicator[c].values())) / sum(map(len, indicator[c].values())),
                    "ci95": cluster_bootstrap(indicator[c], draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED),
                }
                for c in CLASSES
            },
            "current_inference": clustered_mean(indicator["current"], seed=BOOTSTRAP_SEED),
        }
    contrasts = {}
    for key, groups in sorted(diffs.items()):
        stats = clustered_mean(groups, seed=BOOTSTRAP_SEED, paired=True)
        contrasts[" | ".join(key) + " | current(atom) - current(episode)"] = {
            "mean": stats["mean"],
            "ci95": stats["cluster_bootstrap_ci95"],
            "inference": stats,
        }
    accounts = {row["profile_id"] for row in rows}
    return {"accounts": len(accounts), "responses": len(rows), "cells": out_cells, "contrasts": contrasts}


def load(responses: Path, requests: Path) -> list[dict[str, Any]]:
    profile_of = {
        row["request_id"]: row["profile_id"]
        for row in map(json.loads, requests.read_text().splitlines())
    }
    rows = []
    for row in map(json.loads, _lines(responses)):
        if row["request_id"] in profile_of:
            rows.append({**row, "profile_id": profile_of[row["request_id"]]})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--requests", type=Path, default=REQUESTS)
    parser.add_argument(
        "--release", action="store_true",
        help="score responses from data/releases/openfoodfacts-v1/decoder/ against the released labels",
    )
    args = parser.parse_args()
    args.responses = args.responses.resolve()
    if args.requests != REQUESTS:
        raise RuntimeError("responses are scored only against the frozen requests")
    if args.release:
        check_release(args.responses, args.requests)
        inputs, labels = RELEASE / "decoder", RELEASE / "label-audit-v2.json"
    else:
        check_frozen()
        if not args.responses.name.endswith(".frozen.jsonl"):
            raise RuntimeError("only frozen response files are scored")
        inputs, labels = RESULTS, AUDIT_LABELS
    rows = load(args.responses, args.requests)
    models = {row["model_id"] for row in rows}
    if len(models) != 1:
        raise RuntimeError(f"expected one model per response file, got {sorted(models)}")
    model_id = models.pop()
    hits = forced_new_hits(model_id, {row["case_id"] for row in rows}, inputs)
    kept = [row for row in rows if row["case_id"] not in hits]
    audited = audited_world_changes(labels)
    audited_rows = [row for row in rows if row["case_id"] in audited]
    summary = {
        "schema_version": 1,
        "model_id": model_id,
        "responses_file": str(args.responses.relative_to(ROOT)),
        "bootstrap": {"unit": "owning account", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "all_cases": summarize(rows),
        "excluding_forced_new_hits": {
            "excluded_cases": len(hits & {row["case_id"] for row in rows}),
            **summarize(kept),
        },
        "audited_world_changes": {
            "cases": len({row["case_id"] for row in audited_rows}),
            **summarize(audited_rows),
        },
    }
    out = ROOT / "results" / f"v08-openfoodfacts-decoder-{model_id.replace(':', '-')}.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
