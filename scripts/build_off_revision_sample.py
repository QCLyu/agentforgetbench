#!/usr/bin/env python3
"""Assemble the frozen Open Food Facts revision sample from the crawl corpus.

Reads the editor-attributed revision events, re-applies Stage 1 eligibility
from the cached baseline revision, attaches display names from the t1 export,
and writes one input block per producer account plus the stage counts.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentforgetbench.adapters.openfoodfacts_revisions import (
    CrawledProduct,
    build_revision_trace,
    panel_from_product,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "openfoodfacts" / "sample_v1.json"
EVENTS = ROOT / "data" / "audits" / "openfoodfacts" / "revision-events-v1.jsonl"
CACHE = ROOT / "data" / "raw" / "openfoodfacts" / "revisions"
OUTPUT = ROOT / "data" / "audits" / "openfoodfacts" / "revision-sample-v1.json"
MIN_BASELINE_FIELDS = 5


def _timestamp(date: str) -> int:
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp())


def _names(config: dict[str, Any], codes: set[str]) -> dict[str, tuple[str, str]]:
    import duckdb

    revision = config["source"]["snapshots"]["t1"]["revision"]
    path = ROOT / "data" / "raw" / "openfoodfacts" / f"{revision}.parquet"
    rows = duckdb.connect().execute(
        f"SELECT code, lang, product_name, brands FROM read_parquet('{path}')"
        " WHERE code IN (SELECT unnest(?))",
        [sorted(codes)],
    ).fetchall()
    out = {}
    for code, lang, entries, brands in rows:
        by_lang = {e["lang"]: " ".join(str(e["text"]).split()) for e in entries or [] if e and e.get("text")}
        name = by_lang.get("main") or by_lang.get(lang or "") or next(iter(by_lang.values()), None)
        brand = " ".join(str(brands or "").split(",")[0].split())
        out[str(code)] = (name, brand)
    return out


def load_products(config: dict[str, Any]) -> tuple[dict[str, list[CrawledProduct]], collections.Counter]:
    rows = [json.loads(line) for line in EVENTS.read_text().splitlines()]
    names = _names(config, {r["code"] for r in rows})
    excluded: collections.Counter = collections.Counter()
    accounts: dict[str, list[CrawledProduct]] = collections.defaultdict(list)
    for row in rows:
        if row["status"] != "ok":
            excluded["unavailable_or_merged"] += 1
            continue
        baseline_json = json.loads((CACHE / row["code"] / f"{row['r0']}.json").read_text())["product"]
        baseline = panel_from_product(baseline_json)
        if len(baseline) < MIN_BASELINE_FIELDS:
            excluded["baseline_panel_below_5"] += 1
            continue
        name, brand = names.get(row["code"], (None, None))
        if not name or not brand:
            excluded["missing_name_or_brand"] += 1
            continue
        accounts[row["owner"]].append(
            CrawledProduct(
                code=row["code"], name=name, brand=brand, owner=row["owner"],
                r0=row["r0"], r1=row["r1"], baseline=baseline, events=row["events"],
            )
        )
    return accounts, excluded


def stage_counts(traces) -> dict[str, Any]:
    cases = [c for t in traces for c in t.cases]
    by_arm: dict[str, Any] = {}
    for arm in sorted({c.arm for c in cases}):
        arm_cases = [c for c in cases if c.arm == arm]
        included = [c for c in arm_cases if c.included]
        by_arm[arm] = {
            "cases": len(arm_cases),
            "included": len(included),
            "exclusions": dict(collections.Counter(c.exclusion for c in arm_cases if c.exclusion)),
            "mixed_share": (
                sum(c.alignment == "partial" for c in included) / len(included) if included else None
            ),
            "one_declared_step_share": (
                sum((c.magnitude or {}).get("declared_steps") == 1.0 for c in included) / len(included)
                if included else None
            ),
        }
    return {"cases": len(cases), "by_arm": by_arm}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    snapshots = config["source"]["snapshots"]
    seed = config["sampling"]["seed"]
    accounts, excluded = load_products(config)
    t1_ts = _timestamp(snapshots["t1"]["date"])
    traces = [
        build_revision_trace(owner, products, t0=snapshots["t0"]["date"], t1_ts=t1_ts, seed=seed)
        for owner, products in sorted(accounts.items())
    ]
    sample = {
        "schema_version": 1,
        "protocol": "0.8-openfoodfacts-revisions",
        "source": {
            "snapshots": snapshots,
            "events": str(EVENTS.relative_to(ROOT)),
            "events_sha256": hashlib.sha256(EVENTS.read_bytes()).hexdigest(),
            "seed": seed,
            "t1_timestamp": t1_ts,
        },
        "product_exclusions": dict(excluded),
        "accounts": {
            owner: [p.model_dump(mode="json") for p in products]
            for owner, products in sorted(accounts.items())
        },
        "stage_counts": stage_counts(traces),
    }
    OUTPUT.write_text(json.dumps(sample, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"product_exclusions": dict(excluded), **sample["stage_counts"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
