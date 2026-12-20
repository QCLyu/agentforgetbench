#!/usr/bin/env python3
"""Answer all 16 stress-test questions from each run's retrieved top-5 memories.

Matches ``scripts/decode_mem0_granularity.py``: fixed local Qwen 3.5 9B
(temperature 0, seed 0, reasoning_effort=none) returning JSON answers for all
questions of a case in one call, with per-case JSONL resume support.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentforgetbench.mem0_stress import parse_stress_decoder, stress_decoder_prompt  # noqa: E402

DECODER = "qwen3.5:9b"
BASE_URL = "http://localhost:11434/v1"


def complete(prompt: str) -> tuple[str, float]:
    body = {
        "model": DECODER,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 500,
        "seed": 0,
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(body).encode()
    started = time.monotonic()
    for attempt in range(5):
        req = urllib.request.Request(
            BASE_URL + "/chat/completions",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": "Bearer ollama"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                text = json.loads(resp.read())["choices"][0]["message"].get("content") or ""
                return text, round(time.monotonic() - started, 2)
        except OSError:
            time.sleep(2.0 ** attempt)
    raise RuntimeError("decoder unavailable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/v10-mem0-stress/runs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/v10-mem0-stress/decoded")
    parser.add_argument("--cases", type=Path, default=ROOT / "benchmarks/mem0/stress_cases_v1.json")
    parser.add_argument("--glob", default="eval-*.jsonl")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    data = json.loads(args.cases.read_text())
    cases = {c["case_id"]: c for split in ("eval", "dev") for c in data[split]}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    run_files = sorted(args.runs.glob(args.glob))
    for run in run_files:
        out = args.out_dir / run.name
        done = (
            {json.loads(l)["case_id"] for l in out.read_text().splitlines() if l.strip()}
            if out.exists()
            else set()
        )
        rows = [json.loads(l) for l in run.read_text().splitlines() if l.strip()][: args.limit]
        started = time.monotonic()
        with out.open("a") as handle:
            for idx, row in enumerate(rows, 1):
                if row["case_id"] in done:
                    continue
                case = cases[row["case_id"]]
                prompt = stress_decoder_prompt(case, row["retrieved"])
                raw, secs = complete(prompt)
                classes = parse_stress_decoder(case, raw)
                targets = {u["target"] for u in case["updates"]}
                t_ok = sum(classes[f] == "current" for f in targets)
                s_ok = sum(classes[f] == "current" for f in case["fields"] if f not in targets)
                handle.write(
                    json.dumps(
                        {
                            "case_id": row["case_id"],
                            "decoder": DECODER,
                            "seconds": secs,
                            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                            "raw": raw,
                            "classes": classes,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                handle.flush()
                print(
                    f"[decode {run.stem}] {idx}/{len(rows)} {row['case_id']} "
                    f"target={t_ok}/3 sib={s_ok}/13 ({secs:.1f}s, total {time.monotonic()-started:.0f}s)",
                    flush=True,
                )
        print(f"finished {run.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
