#!/usr/bin/env python3
"""Summarize Mem0 dense multi-update stress-test results."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_mem0_granularity import holm, mcnemar, wilson  # noqa: E402

RESULTS = ROOT / "results/v10-mem0-stress"
MODELS = ("qwen3.5-9b", "glm-5.3-flash", "muse-spark-1.3")
ARMS = ("default", "fact_level", "whole_memory")


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def summarize_cell(
    rows: list[dict[str, Any]],
    decoded_by_id: dict[str, dict[str, Any]] | None = None,
    cases_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    out: dict[str, Any] = {"n": n}
    out["outcomes"] = dict(Counter(r["state"]["outcome"] for r in rows))
    for name, fn in (
        ("clean", lambda r: r["state"]["outcome"] == "clean"),
        ("old_asserted", lambda r: r["state"]["old_asserted"]),
        ("new_asserted", lambda r: r["state"]["new_asserted"]),
        ("all_siblings_kept", lambda r: r["state"]["all_siblings_kept"]),
        ("wrong_unit", lambda r: r["state"]["wrong_unit"]),
    ):
        k = sum(bool(fn(r)) for r in rows)
        rate, low, high = wilson(k, n)
        out[name] = {"k": k, "rate": rate, "low": low, "high": high}

    out["mean_sibling_retention"] = sum(r["state"]["sibling_retention"] for r in rows) / n
    out["mean_old_asserted_count"] = sum(r["state"]["old_asserted_count"] for r in rows) / n
    out["mean_siblings_lost_count"] = sum(r["state"]["siblings_lost_count"] for r in rows) / n
    out["by_step"] = {}
    for step_idx in range(len(rows[0]["steps"])):
        step_num = step_idx + 1
        k_clean = sum(r["steps"][step_idx]["state"]["outcome"] == "clean" for r in rows)
        k_old = sum(r["steps"][step_idx]["state"]["old_asserted"] for r in rows)
        k_sib = sum(r["steps"][step_idx]["state"]["all_siblings_kept"] for r in rows)
        sib_ret = sum(r["steps"][step_idx]["state"]["sibling_retention"] for r in rows) / n
        out["by_step"][str(step_num)] = {
            "clean_k": k_clean,
            "clean_rate": k_clean / n,
            "old_rate": k_old / n,
            "all_siblings_kept_rate": k_sib / n,
            "mean_sibling_retention": sib_ret,
        }
    out["cost_usd"] = round(
        sum(c.get("cost_usd", 0.0) for r in rows for st in r["steps"] for c in st.get("llm_calls", [])),
        4,
    )
    out["llm_seconds"] = round(
        sum(c.get("seconds", 0.0) for r in rows for st in r["steps"] for c in st.get("llm_calls", [])),
        1,
    )
    if decoded_by_id and cases_by_id:
        dec_rows = [decoded_by_id[r["case_id"]] for r in rows if r["case_id"] in decoded_by_id]
        if dec_rows:
            t_cur = t_old = t_tot = 0
            s_cur = s_tot = 0
            all_t_ok = 0
            unparsed = 0
            for d in dec_rows:
                case = cases_by_id[d["case_id"]]
                targets = {u["target"] for u in case["updates"]}
                classes = d["classes"]
                case_t_ok = 0
                for f in case["fields"]:
                    cls = classes.get(f, "unparsed")
                    if cls == "unparsed":
                        unparsed += 1
                    if f in targets:
                        t_tot += 1
                        if cls == "current":
                            t_cur += 1
                            case_t_ok += 1
                        elif cls == "old":
                            t_old += 1
                    else:
                        s_tot += 1
                        if cls == "current":
                            s_cur += 1
                if case_t_ok == len(targets):
                    all_t_ok += 1
            out["decoded"] = {
                "n": len(dec_rows),
                "target_acc": t_cur / t_tot if t_tot else None,
                "target_old_rate": t_old / t_tot if t_tot else None,
                "all_targets_acc": all_t_ok / len(dec_rows),
                "all_targets_k": all_t_ok,
                "sibling_acc": s_cur / s_tot if s_tot else None,
                "unparsed": unparsed,
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="eval")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--cases", type=Path, default=ROOT / "benchmarks/mem0/stress_cases_v1.json")
    args = parser.parse_args()

    cases_data = json.loads(args.cases.read_text())
    cases_by_id = {c["case_id"]: c for split in ("eval", "dev") for c in cases_data[split]}

    runs_dir = args.results / "runs"
    dec_dir = args.results / "decoded"
    report: dict[str, Any] = {"split": args.split, "cells": {}, "primary_mcnemar": {}}
    pvals: dict[str, float] = {}

    for model in MODELS:
        report["cells"][model] = {}
        rows_by_arm: dict[str, list[dict[str, Any]]] = {}
        for arm in ARMS:
            tag = f"{args.split}-{model}-bundled-{arm}.jsonl"
            rows = load(runs_dir / tag)
            dec_by_id = {r["case_id"]: r for r in load(dec_dir / tag)}
            rows_by_arm[arm] = rows
            report["cells"][model][arm] = summarize_cell(rows, dec_by_id, cases_by_id)
        if rows_by_arm["default"] and rows_by_arm["fact_level"]:
            a = {r["case_id"]: r["state"]["outcome"] == "clean" for r in rows_by_arm["default"]}
            b = {r["case_id"]: r["state"]["outcome"] == "clean" for r in rows_by_arm["fact_level"]}
            common = sorted(set(a) & set(b))
            n_up = sum((not a[cid]) and b[cid] for cid in common)
            n_dn = sum(a[cid] and (not b[cid]) for cid in common)
            pv = mcnemar(n_up, n_dn)
            pvals[model] = pv
            report["primary_mcnemar"][model] = {
                "n_paired": len(common),
                "default_clean": sum(a[cid] for cid in common),
                "fact_level_clean": sum(b[cid] for cid in common),
                "gain_pp": round(100.0 * (sum(b[cid] for cid in common) - sum(a[cid] for cid in common)) / len(common), 1),
                "n_up": n_up,
                "n_down": n_dn,
                "p_exact": pv,
            }

    if pvals:
        adj = holm(pvals)
        for m, pv in adj.items():
            report["primary_mcnemar"][m]["p_holm"] = pv

    out_path = args.results / f"statistics-{args.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    for model in MODELS:
        print(f"\n=== {model} ({args.split}) ===")
        for arm in ARMS:
            c = report["cells"][model][arm]
            if not c["n"]:
                print(f"  {arm:14s}: (no rows)")
                continue
            s1 = c["by_step"]["1"]["clean_rate"] * 100
            s2 = c["by_step"]["2"]["clean_rate"] * 100
            s3 = c["by_step"]["3"]["clean_rate"] * 100
            dec = c.get("decoded")
            dec_str = ""
            if dec:
                dec_str = (
                    f" | tgt_ans={dec['target_acc']*100:5.1f}% (all3={dec['all_targets_acc']*100:4.1f}%) "
                    f"| sib_ans={dec['sibling_acc']*100:5.1f}%"
                )
            print(
                f"  {arm:14s} n={c['n']:2d} | clean={c['clean']['k']:2d} ({c['clean']['rate']*100:5.1f}%) "
                f"| old={c['old_asserted']['rate']*100:5.1f}% | all_sib={c['all_siblings_kept']['rate']*100:5.1f}% "
                f"| steps={s1:4.0f}%/{s2:4.0f}%/{s3:4.0f}%{dec_str}"
            )
        if model in report["primary_mcnemar"]:
            mc = report["primary_mcnemar"][model]
            print(
                f"  McNemar (fact_level vs default): {mc['gain_pp']:+.1f} pp "
                f"(+{mc['n_up']}/-{mc['n_down']}, p={mc['p_exact']:.4g}, p_holm={mc.get('p_holm', mc['p_exact']):.4g})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
