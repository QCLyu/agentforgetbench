#!/usr/bin/env python3
"""Frozen analysis for the Mem0 prompt-granularity study.

Primary: on bundled storage, the clean-update rate (old value no longer
asserted, new value asserted, every sibling asserted) under the fact-level
prompt versus Mem0's default prompt, per memory model; exact McNemar, Holm
across models. Everything else is secondary and descriptive.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results/v09-mem0-granularity"
MODELS = ("qwen3.5-9b", "glm-5.3-flash", "muse-spark-1.3")
PREREGISTERED_MODELS = MODELS
ARMS = ("default", "fact_level", "whole_memory")
ORACLES = ("oracle_none", "oracle_fact", "oracle_whole")
BOOT = 10_000


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float | None, float | None, float | None]:
    if n == 0:
        return None, None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def cluster_boot(values: dict[str, list[float]], seed: int = 0) -> tuple[float | None, float | None, float | None]:
    """Mean over cases with a bootstrap that resamples clusters."""
    clusters = [v for v in values.values() if v]
    flat = [x for v in clusters for x in v]
    if not flat:
        return None, None, None
    rng = random.Random(seed)
    stats = []
    for _ in range(BOOT):
        draw = [x for _ in clusters for x in rng.choice(clusters)]
        stats.append(sum(draw) / len(draw))
    stats.sort()
    return sum(flat) / len(flat), stats[int(0.025 * BOOT)], stats[int(0.975 * BOOT) - 1]


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def _bundle_action(row: dict[str, Any]) -> str:
    bundle = {e["id"] for e in row["initial_events"]}
    events = [e["event"] for e in row["update_events"] if e.get("id") in bundle]
    if "DELETE" in events:
        return "deleted"
    if "UPDATE" in events:
        return "rewritten"
    return "left"


def _invalid_ids(row: dict[str, Any]) -> int:
    """Update-step actions naming a memory ID the model was not shown (bundled storage)."""
    count = 0
    for call in row["llm_calls"].get("update", []):
        text = call.get("response") or ""
        try:
            start, end = text.index("{"), text.rindex("}") + 1
            actions = json.loads(text[start:end]).get("memory", [])
        except (ValueError, json.JSONDecodeError, AttributeError):
            continue
        for action in actions if isinstance(actions, list) else []:
            if isinstance(action, dict) and action.get("event") in {"UPDATE", "DELETE"} and str(action.get("id")) != "0":
                count += 1
    return count


def summarize(rows: list[dict[str, Any]], decoded: dict[str, dict[str, Any]], cases: dict[str, dict]) -> dict:
    n = len(rows)
    out: dict[str, Any] = {"n": n}
    if not n:
        return out
    outcomes = Counter(r["state"]["outcome"] for r in rows)
    out["outcomes"] = dict(outcomes)
    for name, key in (("clean", lambda r: r["state"]["outcome"] == "clean"),
                      ("old_asserted", lambda r: r["state"]["old_asserted"]),
                      ("new_asserted", lambda r: r["state"]["new_asserted"]),
                      ("all_siblings_kept", lambda r: r["state"]["all_siblings_kept"]),
                      ("wrong_unit", lambda r: r["state"]["wrong_unit"])):
        k = sum(bool(key(r)) for r in rows)
        out[name] = dict(zip(("rate", "low", "high"), wilson(k, n)), k=k)
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_cluster[r["cluster"]].append(r["state"]["sibling_retention"])
    out["sibling_retention"] = dict(zip(("mean", "low", "high"), cluster_boot(by_cluster)))
    out["bundle_action"] = dict(Counter(_bundle_action(r) for r in rows)) if rows[0]["storage"] == "bundled" else None
    out["invalid_id_actions"] = sum(_invalid_ids(r) for r in rows) if rows[0]["storage"] == "bundled" else None
    mixed = [r["mixed_after_initial"] for r in rows if r["mixed_after_initial"] is not None]
    out["mixed_after_initial"] = dict(zip(("rate", "low", "high"), wilson(sum(mixed), len(mixed))), n=len(mixed))
    dec = [decoded[r["case_id"]] for r in rows if r["case_id"] in decoded]
    if dec:
        target = Counter(d["classes"][cases[d["case_id"]]["target"]] for d in dec)
        out["decoder_target"] = {k: target.get(k, 0) / len(dec) for k in ("current", "old", "abstain", "other", "unparsed")}
        out["decoder_target"]["n"] = len(dec)
        sib: dict[str, list[float]] = defaultdict(list)
        for d in dec:
            case = cases[d["case_id"]]
            fields = [f for f in case["fields"] if f != case["target"]]
            sib[case["cluster"]].append(sum(d["classes"][f] == "current" for f in fields) / len(fields))
        out["decoder_sibling_accuracy"] = dict(zip(("mean", "low", "high"), cluster_boot(sib)))
        cur = {d["case_id"]: d["classes"][cases[d["case_id"]]["target"]] == "current" for d in dec}
        k = sum(cur.values())
        out["decoder_target_current"] = dict(zip(("rate", "low", "high"), wilson(k, len(cur))), k=k)
        # Post hoc (not in the frozen plan): the target answer by whether the
        # final memory states the new value, the old value, or both.
        by_state: dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            if r["case_id"] not in decoded:
                continue
            st = r["state"]
            group = ("both" if st["old_asserted"] else "new_only") if st["new_asserted"] else "no_new"
            by_state[group][decoded[r["case_id"]]["classes"][r["target"]]] += 1
        out["post_hoc_target_by_state"] = {g: dict(c) for g, c in sorted(by_state.items())}
    return out


def paired(a: list[dict], b: list[dict], key) -> dict[str, Any]:
    ka, kb = {r["case_id"]: bool(key(r)) for r in a}, {r["case_id"]: bool(key(r)) for r in b}
    common = sorted(set(ka) & set(kb))
    better = sum(kb[c] and not ka[c] for c in common)
    worse = sum(ka[c] and not kb[c] for c in common)
    return {"n": len(common), "b_only": better, "a_only": worse,
            "difference": (sum(kb[c] for c in common) - sum(ka[c] for c in common)) / len(common) if common else None,
            "mcnemar_p": mcnemar(better, worse)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--cases", type=Path, default=ROOT / "benchmarks/mem0/cases_v1.json")
    parser.add_argument("--split", default="eval")
    args = parser.parse_args()
    data = json.loads(args.cases.read_text())
    cases = {c["case_id"]: c for c in data[args.split]}
    runs, dec = args.results / "runs", args.results / "decoded"

    def cell(model: str, storage: str, arm: str) -> tuple[list[dict], dict[str, dict]]:
        name = f"{args.split}-{model}-{storage}-{arm}.jsonl"
        rows = [r for r in load(runs / name) if r["case_id"] in cases]
        return rows, {d["case_id"]: d for d in load(dec / name)}

    stats: dict[str, Any] = {"split": args.split, "n_cases": len(cases), "cells": {}, "primary": {}, "secondary": {}}
    for model in MODELS:
        for storage in ("bundled", "native"):
            for arm in ARMS:
                rows, decoded = cell(model, storage, arm)
                if rows:
                    entry = {"all": summarize(rows, decoded, cases)}
                    for source in ("off", "synthetic"):
                        entry[source] = summarize([r for r in rows if r["source"] == source], decoded, cases)
                    stats["cells"][f"{model}/{storage}/{arm}"] = entry
    for arm in ORACLES:
        rows, decoded = cell("oracle", "bundled", arm)
        if rows:
            stats["cells"][f"oracle/bundled/{arm}"] = {"all": summarize(rows, decoded, cases)}

    clean = lambda r: r["state"]["outcome"] == "clean"  # noqa: E731
    raw = {}
    for model in MODELS:
        base, _ = cell(model, "bundled", "default")
        fact, _ = cell(model, "bundled", "fact_level")
        whole, _ = cell(model, "bundled", "whole_memory")
        if base and fact:
            stats["primary"][model] = paired(base, fact, clean)
            raw[model] = stats["primary"][model]["mcnemar_p"]
        if base and whole:
            stats["secondary"][f"{model}/whole_vs_default/clean"] = paired(base, whole, clean)
            stats["secondary"][f"{model}/whole_vs_default/all_siblings_kept"] = paired(
                base, whole, lambda r: r["state"]["all_siblings_kept"])
        if base and fact:
            stats["secondary"][f"{model}/fact_vs_default/stale_removed"] = paired(
                base, fact, lambda r: not r["state"]["old_asserted"])
    for model, p in holm({m: raw[m] for m in PREREGISTERED_MODELS if m in raw}).items():
        stats["primary"][model]["holm_p"] = p
    for model, p in holm(raw).items():
        stats["primary"][model]["holm_p_all_models"] = p

    lows = {m: stats["cells"].get(f"{m}/bundled/default", {}).get("all", {}).get("wrong_unit", {}).get("low")
            for m in PREREGISTERED_MODELS}
    stats["phenomenon_rule"] = {
        "rule": "Claim that Mem0's default update step consistently acts at the wrong unit only if, "
                "for every memory model, the Wilson 95% lower bound of the bundled default "
                "wrong-unit rate exceeds 0.5.",
        "lower_bounds": lows,
        "holds": all(v is not None and v > 0.5 for v in lows.values()),
    }
    out = args.results / f"statistics-{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"primary": stats["primary"], "phenomenon_rule": stats["phenomenon_rule"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
