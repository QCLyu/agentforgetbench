#!/usr/bin/env python3
"""Attribute Open Food Facts nutrient-panel changes to revisions and editors.

For each eligible product the crawler bisects the revision history between the
t0 and t1 exports on the nutrient panel, recording every revision that changed
the panel: its editor, timestamp, and the panel before and after. A segment
whose end points have identical panels is not searched further, so an edit
that was reverted inside such a segment is not observed.

Eligibility applies no magnitude threshold: any change in a per-100 g value
qualifies. Products are visited round-robin across producer accounts in
seed-rank order; an account stops once it has yielded the configured number of
producer-made value changes. Responses are cached per revision so the crawl can
resume.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentforgetbench.adapters.openfoodfacts import rank
from agentforgetbench.adapters.openfoodfacts_revisions import PANEL
from agentforgetbench.adapters.openfoodfacts_revisions import panel_from_product as panel

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "openfoodfacts" / "sample_v1.json"
CACHE = ROOT / "data" / "raw" / "openfoodfacts" / "revisions"
EVENTS = ROOT / "data" / "audits" / "openfoodfacts" / "revision-events-v1.jsonl"
RECEIPT = ROOT / "data" / "audits" / "openfoodfacts" / "revision-crawl-v1.json"
ELIGIBILITY_NUTRIENTS = ("fat", "saturated-fat", "sugars", "salt", "proteins", "fiber")
FIELDS = "code,rev,last_modified_t,last_modified_by,owner,obsolete,nutriments"
USER_AGENT = "AgentForgetBench/1.0 (research benchmark; https://github.com/QCLyu/agentforgetbench)"
MIN_INTERVAL_SECONDS = 4.0
THROTTLED_PAUSE_SECONDS = 60
MAX_ATTEMPTS = 30

_last_request = [0.0]


class Unavailable(Exception):
    pass


def _throttle() -> None:
    wait = _last_request[0] + MIN_INTERVAL_SECONDS - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request[0] = time.monotonic()


def fetch_revision(code: str, rev: int) -> dict[str, Any]:
    path = CACHE / code / f"{rev}.json"
    if path.exists():
        payload = json.loads(path.read_text())
    else:
        url = (
            f"https://world.openfoodfacts.org/api/v2/product/{code}.json"
            f"?rev={rev}&fields={FIELDS}"
        )
        payload = None
        for _ in range(MAX_ATTEMPTS):
            _throttle()
            try:
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = json.loads(response.read().decode())
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 502, 503, 504):
                    time.sleep(THROTTLED_PAUSE_SECONDS)
                    continue
                if exc.code == 404:
                    payload = {"status": 0}
                    break
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(30)
        if payload is None:
            raise Unavailable(f"{code}@{rev}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
    product = payload.get("product")
    if payload.get("status") != 1 or not product or str(product.get("code")) != code:
        raise Unavailable(f"{code}@{rev}")
    return product


def _signature(p: dict[str, dict[str, Any]]) -> tuple:
    return tuple(sorted((k, v["value"], v["modifier"], v["unit"]) for k, v in p.items()))


def change_revisions(code: str, r0: int, r1: int) -> list[dict[str, Any]]:
    """Bisect [r0, r1] for every revision whose panel differs from its predecessor."""
    found: list[dict[str, Any]] = []
    cache: dict[int, dict[str, Any]] = {}

    def state(rev: int) -> dict[str, Any]:
        if rev not in cache:
            cache[rev] = fetch_revision(code, rev)
        return cache[rev]

    def search(lo: int, hi: int) -> None:
        if _signature(panel(state(lo))) == _signature(panel(state(hi))):
            return
        if hi - lo == 1:
            before, after = state(lo), state(hi)
            found.append(
                {
                    "rev": hi,
                    "t": after.get("last_modified_t"),
                    "editor": after.get("last_modified_by"),
                    "panel_before": panel(before),
                    "panel_after": panel(after),
                }
            )
            return
        mid = (lo + hi) // 2
        search(lo, mid)
        search(mid, hi)

    search(r0, r1)
    return sorted(found, key=lambda e: e["rev"])


def field_deltas(event: dict[str, Any]) -> dict[str, list[str]]:
    """Per-100 g values are already unit-canonical; only exact no-ops are dropped."""
    before, after = event["panel_before"], event["panel_after"]
    shared = set(before) & set(after)
    return {
        "changed": sorted(n for n in shared if before[n]["value"] != after[n]["value"]),
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "annotation_only": sorted(
            n for n in shared
            if before[n]["value"] == after[n]["value"]
            and (before[n]["modifier"], before[n]["unit"]) != (after[n]["modifier"], after[n]["unit"])
        ),
    }


def crawl_pool(config: dict[str, Any]) -> list[dict[str, Any]]:
    import duckdb

    snapshots = config["source"]["snapshots"]
    path = lambda key: ROOT / "data" / "raw" / "openfoodfacts" / f"{snapshots[key]['revision']}.parquet"
    names = ", ".join(f"'{n}'" for n in ELIGIBILITY_NUTRIENTS)

    def panel_sql(alias: str) -> str:
        return (
            f"map_from_entries(list_transform(list_filter({alias}.nutriments, "
            f"x -> list_contains([{names}], x.name) AND x.\"100g\" IS NOT NULL), "
            f"x -> struct_pack(k := x.name, v := round(x.\"100g\", 3))))"
        )

    rows = duckdb.connect().execute(
        f"""
        SELECT a.code, a.owner, a.rev, b.rev, {panel_sql('a')}, {panel_sql('b')}
        FROM read_parquet('{path('t0')}') a
        JOIN read_parquet('{path('stability')}') m USING (code)
        JOIN read_parquet('{path('t1')}') b USING (code)
        WHERE a.owner LIKE 'org-_%' AND m.owner = a.owner AND b.owner = a.owner
          AND NOT coalesce(b.obsolete, false) AND b.rev - a.rev >= 2
        """
    ).fetchall()
    pool = []
    for code, owner, r0, r1, p0, p1 in rows:
        p0, p1 = dict(p0 or {}), dict(p1 or {})
        if len(p0) < 5:
            continue
        if not any(n in p1 and p0[n] != p1[n] for n in p0):
            continue
        pool.append({"code": str(code), "owner": str(owner), "r0": int(r0), "r1": int(r1)})
    return pool


def crawl_product(item: dict[str, Any], position: int) -> dict[str, Any]:
    row = dict(item, rank_position=position, status="ok", events=[])
    try:
        events = change_revisions(item["code"], item["r0"], item["r1"])
    except Unavailable as exc:
        row["status"] = f"unavailable:{exc}"
        events = []
    for event in events:
        event.update(field_deltas(event))
    row["events"] = events
    return row


def producer_changes(row: dict[str, Any]) -> int:
    return sum(1 for e in row["events"] if e["editor"] == row["owner"] and e["changed"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--per-owner", type=int, default=8)
    parser.add_argument("--pool-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    seed = config["sampling"]["seed"]
    pool = crawl_pool(config)
    by_owner: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in pool:
        by_owner[item["owner"]].append(item)
    for owner in by_owner:
        by_owner[owner].sort(key=lambda p: (rank(seed, p["code"]), p["code"]))
    print(f"pool: {len(pool)} products, {len(by_owner)} producer accounts", flush=True)
    if args.pool_only:
        return 0

    done: dict[str, dict[str, Any]] = {}
    if EVENTS.exists():
        for line in EVENTS.read_text().splitlines():
            row = json.loads(line)
            done[row["code"]] = row
    found = collections.Counter()
    for row in done.values():
        found[row["owner"]] += producer_changes(row)
    EVENTS.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    depth = max(len(v) for v in by_owner.values())
    visited = 0
    with EVENTS.open("a") as handle:
        for position in range(depth):
            for owner in sorted(by_owner):
                if position >= len(by_owner[owner]) or found[owner] >= args.per_owner:
                    continue
                item = by_owner[owner][position]
                if item["code"] in done:
                    continue
                row = crawl_product(item, position)
                visited += 1
                found[row["owner"]] += producer_changes(row)
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                done[row["code"]] = row
                print(
                    f"[{visited}] {row['owner']} #{position} {row['code']}: "
                    f"{len(row['events'])} panel changes, producer changes {found[row['owner']]}",
                    flush=True,
                )
    RECEIPT.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "started_at": started,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "pool_products": len(pool),
                "pool_accounts": len(by_owner),
                "per_owner_stop": args.per_owner,
                "products_crawled": len(done),
                "unavailable": sum(r["status"] != "ok" for r in done.values()),
                "producer_changes_by_account": dict(found),
                "panel": list(PANEL),
                "limitation": "reverts inside a segment with identical end-point panels are not observed",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(RECEIPT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
