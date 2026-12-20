#!/usr/bin/env python3
"""Answer every case question from the memories each run retrieved.

One fixed local decoder (Qwen 3.5 9B, temperature 0) answers all questions of
a case in one call; each question lists its own top-k retrieved memories.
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

from agentforgetbench.mem0_granularity import decoder_prompt, parse_decoder  # noqa: E402

DECODER = "qwen3.5:9b"
BASE_URL = "http://localhost:11434/v1"


def complete(prompt: str) -> str:
    body = {"model": DECODER, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 300, "seed": 0, "reasoning_effort": "none",
            "response_format": {"type": "json_object"}}
    req = urllib.request.Request(BASE_URL + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer ollama"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read())["choices"][0]["message"].get("content") or ""
        except OSError:
            time.sleep(2.0 ** attempt)
    raise RuntimeError("decoder unavailable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/v09-mem0-granularity/runs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/v09-mem0-granularity/decoded")
    parser.add_argument("--cases", type=Path, default=ROOT / "benchmarks/mem0/cases_v1.json")
    parser.add_argument("--glob", default="eval-*.jsonl")
    args = parser.parse_args()
    data = json.loads(args.cases.read_text())
    cases = {c["case_id"]: c for split in ("eval", "dev") for c in data[split]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for run in sorted(args.runs.glob(args.glob)):
        out = args.out_dir / run.name
        done = {json.loads(l)["case_id"] for l in out.read_text().splitlines()} if out.exists() else set()
        rows = [json.loads(l) for l in run.read_text().splitlines()]
        with out.open("a") as handle:
            for row in rows:
                if row["case_id"] in done:
                    continue
                case = cases[row["case_id"]]
                prompt = decoder_prompt(case, row["retrieved"])
                raw = complete(prompt)
                handle.write(json.dumps({
                    "case_id": row["case_id"], "decoder": DECODER,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                    "raw": raw, "classes": parse_decoder(case, raw),
                }, sort_keys=True) + "\n")
                handle.flush()
        print(f"decoded {run.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
