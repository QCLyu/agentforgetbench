"""Offline verification and formatted reporting of frozen AgentForgetBench paper results.

Reads the compact summary JSON files shipped under ``results/`` and reproduces
Tables 2--4 and Appendices C--E of:
  "AgentForgetBench: A Benchmark for Deletion Granularity in Agent Memory"
without requiring any API keys or LLM calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    return f"{100.0 * x:.{digits}f}%"


def _pp(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    sign = "+" if x > 0 else ""
    return f"{sign}{100.0 * x:.{digits}f}pp"


def _load(results_dir: Path, rel: str) -> dict[str, Any]:
    path = results_dir / rel
    if not path.exists():
        raise FileNotFoundError(f"missing frozen result file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def format_synthetic(results_dir: Path) -> str:
    data = _load(results_dir, "synthetic/statistics.json")
    lines = [
        "=== Panel 1: Synthetic Worlds (Table 2 / Appendix B) ===",
        f"Protocol v{data.get('protocol_version', '0.6')} — Primary Holm-adjusted contrasts (n={data['primary_contrasts'][0]['n']} seeds):",
        f"  {'Contrast':<52} {'Metric':<26} {'Delta':>10} {'95% CI':>22} {'Holm p':>8}",
    ]
    for row in data["primary_contrasts"]:
        ci = row["ci95"]
        metric = row["metric"]
        if metric in {"collateral_record_count", "latency_rmst"}:
            d_str = f"{row['mean_difference']:+.1f}"
            ci_str = f"[{ci[0]:+.1f}, {ci[1]:+.1f}]"
        else:
            d_str = _pp(row["mean_difference"])
            ci_str = f"[{_pp(ci[0])}, {_pp(ci[1])}]"
        lines.append(
            f"  {row['contrast']:<52} {metric:<26} {d_str:>10} {ci_str:>22} {row['p_value_holm']:>8.4f}"
        )
    return "\n".join(lines)


def format_lichess(results_dir: Path) -> str:
    data = _load(results_dir, "lichess/statistics.json")
    ap = data["alignment_prevalence"]
    lines = [
        "=== Panel 2: Lichess Board State (Table 3 / Appendix C) ===",
        f"  Natural partial-alignment prevalence: {_pct(ap['estimate'])} "
        f"(95% CI [{_pct(ap['ci95'][0])}, {_pct(ap['ci95'][1])}], n={ap['n']} cases, {ap['game_clusters']} games)",
        f"  {'Model':<18} {'Partial Target (Obj / Evt)':>28} {'Partial Sibling (Obj / Evt)':>29}",
    ]
    for model, cells in sorted(data["decoder_summary"].items()):
        t_obj = cells["target|memory|record|partial"]["current_accuracy"]
        t_evt = cells["target|memory|source_bundle|partial"]["current_accuracy"]
        s_obj = cells["valid_sibling|memory|record|partial"]["current_accuracy"]
        s_evt = cells["valid_sibling|memory|source_bundle|partial"]["current_accuracy"]
        lines.append(
            f"  {model:<18} {_pct(t_obj):>11} / {_pct(t_evt):<14} "
            f"{_pct(s_obj):>12} / {_pct(s_evt):<14}"
        )
    return "\n".join(lines)


def format_off(results_dir: Path) -> str:
    lines = ["=== Panel 3: Open Food Facts Catalog Revisions & Compaction (Tables 3-4 / Appendix D) ==="]
    lines.append("  3A. Uncompacted catalog revisions (other-editor arm, all_cases):")
    lines.append(
        f"  {'Model':<18} {'Target (None / Obj / Evt)':>28} {'Sibling (None / Obj / Evt)':>29}"
    )
    for fname, label in [
        ("decoder-qwen3.5-9b.json", "qwen3.5:9b"),
        ("decoder-glm-5.3-flash.json", "glm-5.3-flash"),
        ("decoder-muse-spark-1.3.json", "muse-spark-1.3"),
    ]:
        p = results_dir / "openfoodfacts" / fname
        if not p.exists():
            continue
        cells = json.loads(p.read_text(encoding="utf-8"))["all_cases"]["cells"]
        t_n = cells["other | memory/none | target"]["current"]["rate"]
        t_o = cells["other | memory/atom | target"]["current"]["rate"]
        t_e = cells["other | memory/episode | target"]["current"]["rate"]
        s_n = cells["other | memory/none | valid_sibling"]["current"]["rate"]
        s_o = cells["other | memory/atom | valid_sibling"]["current"]["rate"]
        s_e = cells["other | memory/episode | valid_sibling"]["current"]["rate"]
        lines.append(
            f"  {label:<18} {_pct(t_n):>7} / {_pct(t_o):>6} / {_pct(t_e):<7} "
            f"{_pct(s_n):>9} / {_pct(s_o):>6} / {_pct(s_e):<7}"
        )

    lines.append("  3B. Compaction policy ablation (threshold=24, span=2, other-editor arm):")
    lines.append(
        f"  {'Model':<18} {'Target (Refuse / Expand / Rewrite)':>36} {'Sibling (Refuse / Expand / Rewrite)':>37}"
    )
    for fname, label in [
        ("decoder-qwen3.5-9b.json", "qwen3.5:9b"),
        ("decoder-glm-5.3-flash.json", "glm-5.3-flash"),
        ("decoder-muse-spark-1.3.json", "muse-spark-1.3"),
    ]:
        p = results_dir / "off_compaction" / fname
        if not p.exists():
            continue
        cells = json.loads(p.read_text(encoding="utf-8"))["all_cases"]["cells"]
        tr = cells["other | refuse | target"]["current"]["rate"]
        te = cells["other | expand | target"]["current"]["rate"]
        tw = cells["other | rewrite | target"]["current"]["rate"]
        sr = cells["other | refuse | valid_sibling"]["current"]["rate"]
        se = cells["other | expand | valid_sibling"]["current"]["rate"]
        sw = cells["other | rewrite | valid_sibling"]["current"]["rate"]
        lines.append(
            f"  {label:<18} {_pct(tr):>9} / {_pct(te):>6} / {_pct(tw):<15} "
            f"{_pct(sr):>10} / {_pct(se):>6} / {_pct(sw):<15}"
        )

    ret_path = results_dir / "off_compaction" / "retriever_sensitivity.json"
    if ret_path.exists():
        ret = json.loads(ret_path.read_text(encoding="utf-8"))["retrievers"]
        lines.append("  3C. Compaction retriever sensitivity (mechanistic sibling hit@5 & stale@5):")
        lines.append(
            f"  {'Retriever':<18} {'Refuse (Sib / Stale)':>22} {'Expand (Sib / Stale)':>22} {'Rewrite (Sib / Stale)':>23}"
        )
        for rk in ("bm25", "tfidf", "nomic-embed-text"):
            if rk not in ret:
                continue
            m = ret[rk]["modes"]
            lines.append(
                f"  {rk:<18} "
                f"{_pct(m['refuse']['valid_sibling']['rate']):>8} / {_pct(m['refuse']['stale_at_5']['rate']):<9} "
                f"{_pct(m['expand']['valid_sibling']['rate']):>8} / {_pct(m['expand']['stale_at_5']['rate']):<9} "
                f"{_pct(m['rewrite']['valid_sibling']['rate']):>9} / {_pct(m['rewrite']['stale_at_5']['rate']):<9}"
            )
    return "\n".join(lines)


def format_showdown(results_dir: Path) -> str:
    data = _load(results_dir, "showdown/stateful-statistics.json")
    lines = ["=== Panel 4: Pokemon Showdown Stateful Rules (Table 3 / Appendix C) ==="]
    for sl in ("no_memory_hard", "all_natural"):
        if sl not in data["contrasts"]:
            continue
        c = data["contrasts"][sl]["tepa_record_minus_native_group"]
        lines.append(f"  Slice `{sl}` (TEPA object minus native-group):")
        for metric in ("target_correct", "sibling_correct", "valid_collateral_count"):
            if metric in c:
                row = c[metric]
                ci = row["ci95"]
                if metric == "valid_collateral_count":
                    lines.append(
                        f"    {metric:<26} delta={row['mean_difference']:>+8.3f} "
                        f"[{ci[0]:+.3f}, {ci[1]:+.3f}] (n={row['n_commit_clusters']} clusters)"
                    )
                else:
                    lines.append(
                        f"    {metric:<26} delta={_pp(row['mean_difference']):>8} "
                        f"[{_pp(ci[0])}, {_pp(ci[1])}] (n={row['n_commit_clusters']} clusters)"
                    )
    return "\n".join(lines)


def format_mem0(results_dir: Path) -> str:
    s1 = _load(results_dir, "mem0/single_update_statistics.json")
    s2 = _load(results_dir, "mem0/dense_stress_statistics.json")
    lines = [
        "=== Panel 5: Mem0 Prompt-Granularity & Dense Multi-Update Stress (Table 4 / Appendix E) ===",
        f"  5A. Single-update bundled store (n={s1['n_cases']} eval cases — Clean State / Sibling Kept):",
        f"  {'Model':<18} {'Default':>18} {'Fact-level':>18} {'Whole-memory':>18}",
    ]
    for model in ("qwen3.5-9b", "glm-5.3-flash", "muse-spark-1.3"):
        row_parts = []
        for arm in ("default", "fact_level", "whole_memory"):
            key = f"{model}/bundled/{arm}"
            if key in s1["cells"]:
                cell = s1["cells"][key]["all"]
                row_parts.append(
                    f"{_pct(cell['clean']['rate'])} / {_pct(cell['all_siblings_kept']['rate'])}"
                )
            else:
                row_parts.append("n/a")
        lines.append(
            f"  {model:<18} {row_parts[0]:>18} {row_parts[1]:>18} {row_parts[2]:>18}"
        )

    lines.append("  5B. Dense 3-update stress (n=60 eval profiles — Final Clean / Decoded Target / Sibling):")
    lines.append(f"  {'Model':<18} {'Arm':<14} {'Clean':>8} {'Target':>9} {'Sibling':>9}")
    for model in ("qwen3.5-9b", "glm-5.3-flash", "muse-spark-1.3"):
        if model not in s2["cells"]:
            continue
        for arm in ("default", "fact_level", "whole_memory"):
            c = s2["cells"][model][arm]
            dec = c.get("decoded") or {}
            lines.append(
                f"  {model:<18} {arm:<14} {_pct(c['clean']['rate']):>8} "
                f"{_pct(dec.get('target_acc')):>9} {_pct(dec.get('sibling_acc')):>9}"
            )
    return "\n".join(lines)


def format_native(results_dir: Path) -> str:
    data = _load(results_dir, "native/analysis.json")
    lines = [
        "=== Panel 6: Native Ontology Interventions — MemMachine & Graphiti (Table 4 / Appendix E) ===",
        f"  {'System':<14} {'Eligible n':>10} {'Narrow Acc':>11} {'Coarse Acc':>11} {'Delta':>9} {'Holm p':>9}",
    ]
    for sys_name in ("memmachine", "graphiti"):
        s = data["systems"][sys_name]
        aa = s.get("answer_accuracy")
        if aa is None:
            lines.append(
                f"  {sys_name:<14} {s['eligible_n']:>10d} {'(structural audit only; decoder not powered)':>43}"
            )
        else:
            lines.append(
                f"  {sys_name:<14} {s['eligible_n']:>10d} {_pct(aa['narrow']):>11} "
                f"{_pct(aa['coarse']):>11} {_pp(aa['contrast']):>9} {aa['holm_p']:>9.4f}"
            )
    mix_path = results_dir / "native" / "graphiti_episode_mixing.json"
    if mix_path.exists():
        mix = json.loads(mix_path.read_text(encoding="utf-8"))
        adj = mix["labelings"]["adjudicated"]
        mixed_cases = sum(1 for row in adj if row.get("valid_siblings_from_old_episodes", 0) > 0)
        total_sibs = sum(row.get("valid_siblings_from_old_episodes", 0) for row in adj)
        lines.append(
            f"  Graphiti adjudicated episode-mixing audit: "
            f"{mixed_cases}/{len(adj)} cases ({_pct(mixed_cases / max(1, len(adj)))}) contain "
            f"valid siblings solely supported by obsolete episodes ({total_sibs} facts total)"
        )
    return "\n".join(lines)


PANEL_FORMATTERS = {
    "synthetic": format_synthetic,
    "lichess": format_lichess,
    "off": format_off,
    "showdown": format_showdown,
    "mem0": format_mem0,
    "native": format_native,
}


def render_scores(results_dir: Path, panel: str = "all") -> str:
    if panel == "all":
        panels = list(PANEL_FORMATTERS.keys())
    elif panel in PANEL_FORMATTERS:
        panels = [panel]
    else:
        raise ValueError(f"unknown panel: {panel!r} (expected all or {', '.join(PANEL_FORMATTERS)})")
    return "\n\n".join(PANEL_FORMATTERS[p](results_dir) for p in panels)
