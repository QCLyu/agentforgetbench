#!/usr/bin/env python3
"""Run one (model, arm) cell of the Mem0 dense multi-update stress test.

Uses the exact Mem0 1.0.11 stack (``.venv-mem0-v1/bin/python``), exact arms
(``default``, ``fact_level``, ``whole_memory``), and exact prompts from
``run_mem0_granularity.py``. Records memory state after every sequential
update step (1, 2, 3) plus top-5 retrieval at the end of the case.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentforgetbench.mem0_granularity import ARMS  # noqa: E402
from agentforgetbench.mem0_stress import score_stress_step  # noqa: E402
from scripts.run_mem0_granularity import (  # noqa: E402
    MODELS,
    TOP_K,
    BudgetExceeded,
    LoggedLLM,
    _digest,
    _events,
    _items,
    build_memory,
    resolve_model_spec,
)


def run_stress_case(memory, llm: LoggedLLM, case: dict[str, Any], *, arm: str, run_id: str) -> dict[str, Any]:
    user_id = f"{run_id}-{case['case_id']}"
    llm.calls = []
    initial = memory.add(
        [{"role": "user", "content": case["initial_text"]}],
        user_id=user_id,
        metadata={"phase": "initial"},
        infer=False,
    )
    after_initial = [i["memory"] for i in _items(memory.get_all(user_id=user_id, limit=100))]

    steps_out: list[dict[str, Any]] = []
    for upd in case["updates"]:
        llm.calls = []
        step_num = int(upd["step"])
        res = memory.add(
            [{"role": "user", "content": upd["update_text"]}],
            user_id=user_id,
            metadata={"phase": f"update_{step_num}"},
            infer=True,
        )
        mems = [i["memory"] for i in _items(memory.get_all(user_id=user_id, limit=100))]
        steps_out.append({
            "step": step_num,
            "target": upd["target"],
            "old": upd["old"],
            "new": upd["new"],
            "update_events": _events(res),
            "memories": mems,
            "state": score_stress_step(case, mems, step=step_num),
            "llm_calls": list(llm.calls),
        })

    final_mems = steps_out[-1]["memories"]
    final_state = steps_out[-1]["state"]
    retrieved = {
        f: [i["memory"] for i in _items(memory.search(q, user_id=user_id, limit=TOP_K))]
        for f, q in case["questions"].items()
    }
    return {
        "case_id": case["case_id"],
        "source": case["source"],
        "cluster": case["cluster"],
        "storage": "bundled",
        "arm": arm,
        "initial_events": _events(initial),
        "memories_after_initial": after_initial,
        "steps": steps_out,
        "memories_final": final_mems,
        "state": final_state,
        "retrieved": retrieved,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="memory-manager model (paper presets or any OpenAI-compatible/Ollama model)",
    )
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--split", choices=("eval", "dev"), default="eval")
    parser.add_argument("--cases", type=Path, default=ROOT / "benchmarks/mem0/stress_cases_v1.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/v10-mem0-stress/runs")
    parser.add_argument("--state-root", type=Path, default=Path("/tmp/forgetbench-mem0-stress"))
    parser.add_argument("--cap-usd", type=float, default=5.0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    os.environ.setdefault("MEM0_TELEMETRY", "false")
    version = importlib.metadata.version("mem0ai")
    if not version.startswith("1."):
        raise SystemExit(f"needs Mem0 1.0.x (found {version}); use .venv-mem0-v1")

    cases = json.loads(args.cases.read_text())[args.split][: args.limit]
    tag = f"{args.split}-{args.model.replace(':', '-')}-bundled-{args.arm}"
    out = args.out_dir / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    done = {json.loads(line)["case_id"] for line in out.read_text().splitlines()} if out.exists() else set()
    spent = 0.0
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            spent += sum(c.get("cost_usd", 0.0) for st in row["steps"] for c in st.get("llm_calls", []))

    state_dir = args.state_root / tag
    memory = build_memory(args.model, args.arm, state_dir, collection=tag.replace(".", "_"))
    llm = LoggedLLM(args.model, cap_usd=args.cap_usd, spent_usd=spent)
    memory.llm = llm

    manifest = out.with_suffix(".manifest.json")
    if not manifest.exists():
        manifest.write_text(json.dumps({
            "mem0ai": version,
            "model": args.model,
            "storage": "bundled",
            "arm": args.arm,
            "split": args.split,
            "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
            "model_digest": _digest(args.model) if resolve_model_spec(args.model)["api_key_env"] is None else None,
            "embedder": "nomic-embed-text",
            "embedder_digest": _digest("nomic-embed-text"),
            "top_k": TOP_K,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }, indent=1) + "\n")

    started = time.monotonic()
    with out.open("a") as handle:
        for n, case in enumerate(cases, 1):
            if case["case_id"] in done:
                continue
            try:
                row = run_stress_case(memory, llm, case, arm=args.arm, run_id=tag)
            except BudgetExceeded as exc:
                print(f"stopping: {exc}", flush=True)
                return 2
            row["model"] = args.model
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            st_outcomes = "/".join(s["state"]["outcome"] for s in row["steps"])
            print(
                f"[{tag}] {n}/{len(cases)} {case['case_id']} [{st_outcomes}] "
                f"({time.monotonic() - started:.0f}s, ${llm.spent_usd:.3f})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
