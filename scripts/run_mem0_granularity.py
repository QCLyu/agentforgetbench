#!/usr/bin/env python3
"""Run one (memory model, storage, arm) cell of the Mem0 prompt-granularity study.

Run with the Mem0 1.0.x environment (``.venv-mem0-v1/bin/python``). Each case
gets its own Mem0 user; rows are appended to a JSONL file so a run resumes
where it stopped. Language-model calls inside Mem0 go through a logging
wrapper so every extraction and update decision is kept with the row.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentforgetbench.mem0_granularity import (  # noqa: E402
    ARMS,
    ORACLE_ARMS,
    asserts,
    fact_text,
    mixed_holder,
    score_state,
    update_prompt,
)

MODELS: dict[str, dict[str, Any]] = {
    "qwen3.5:9b": {"base_url": "http://localhost:11434/v1", "api_key_env": None, "max_tokens": 1500,
                   "reasoning_effort": "none"},
    "glm-5.3-flash": {"base_url": "https://api.z.ai/api/paas/v4", "api_key_env": "ZAI_API_KEY",
                      "max_tokens": 4096, "reasoning_effort": "low", "thinking": {"type": "enabled"},
                      "input_usd_per_million": 0.15, "output_usd_per_million": 0.50},
    "muse-spark-1.3": {"base_url": "https://api.meta.ai/v1", "api_key_env": "MODEL_API_KEY",
                       "max_tokens": 4096, "reasoning_effort": "minimal", "send_seed": False,
                       "input_usd_per_million": 1.25, "output_usd_per_million": 4.25},
}
TOP_K = 5


class BudgetExceeded(RuntimeError):
    pass


def resolve_model_spec(model: str) -> dict[str, Any]:
    """Return preset spec for paper models or an OpenAI-compatible/Ollama spec for custom models."""
    if model in MODELS:
        return dict(MODELS[model])
    base_url = (
        os.environ.get("AGENTFORGETBENCH_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "http://localhost:11434/v1"
    )
    is_local = "localhost" in base_url or "127.0.0.1" in base_url
    api_key_env = None if is_local else (
        "AGENTFORGETBENCH_API_KEY" if os.environ.get("AGENTFORGETBENCH_API_KEY") else "OPENAI_API_KEY"
    )
    return {
        "base_url": base_url,
        "api_key_env": api_key_env,
        "max_tokens": int(os.environ.get("AGENTFORGETBENCH_MAX_TOKENS", "2048")),
    }


class LoggedLLM:
    """OpenAI-compatible chat client with the interface Mem0's LLM base expects."""

    def __init__(self, model: str, *, cap_usd: float, spent_usd: float = 0.0) -> None:
        self.model = model
        self.spec = resolve_model_spec(model)
        env = self.spec["api_key_env"]
        self.api_key = os.environ.get(env, "") if env else "ollama"
        if env and not self.api_key:
            raise RuntimeError(f"{env} is not set")
        self.cap_usd = cap_usd
        self.spent_usd = spent_usd
        self.calls: list[dict[str, Any]] = []

    def _cost(self, usage: dict[str, Any]) -> float:
        rate_in = self.spec.get("input_usd_per_million", 0.0)
        rate_out = self.spec.get("output_usd_per_million", 0.0)
        return (usage.get("prompt_tokens", 0) * rate_in + usage.get("completion_tokens", 0) * rate_out) / 1e6

    def generate_response(self, messages, response_format=None, tools=None, tool_choice="auto", **_: Any) -> str:
        if self.spent_usd >= self.cap_usd:
            raise BudgetExceeded(f"spent {self.spent_usd:.4f} USD >= cap {self.cap_usd}")
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0,
                                "max_tokens": self.spec["max_tokens"]}
        if self.spec.get("send_seed", True):
            body["seed"] = 0
        if response_format:
            body["response_format"] = response_format
        for key in ("reasoning_effort", "thinking"):
            if key in self.spec:
                body[key] = self.spec[key]
        data = json.dumps(body).encode()
        started = time.monotonic()
        last: Exception | None = None
        payload: dict[str, Any] | None = None
        for attempt in range(15):
            req = urllib.request.Request(
                self.spec["base_url"] + "/chat/completions", data=data, method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    payload = json.loads(resp.read().decode())
                break
            except urllib.error.HTTPError as exc:
                last = RuntimeError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}")
                if exc.code not in (408, 409, 429, 500, 502, 503, 504):
                    break
            except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError, OSError) as exc:
                last = exc
            time.sleep(min(60.0, 2.0 * (1.6 ** attempt)) + random.uniform(0.0, 1.5))
        record: dict[str, Any] = {
            "system_sha256": hashlib.sha256(json.dumps(messages[0]).encode()).hexdigest()[:16],
            "prompt_sha256": hashlib.sha256(data).hexdigest()[:16],
            "seconds": round(time.monotonic() - started, 2),
        }
        if payload is None:
            record["error"] = str(last)
            self.calls.append(record)
            raise RuntimeError(f"LLM call failed after retries: {last}")
        message = payload["choices"][0].get("message") or {}
        text = message.get("content") or ""
        usage = payload.get("usage") or {}
        cost = self._cost(usage)
        self.spent_usd += cost
        record.update({"response": text, "finish_reason": payload["choices"][0].get("finish_reason"),
                       "usage": {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")},
                       "cost_usd": round(cost, 6)})
        self.calls.append(record)
        return text


def _digest(model: str) -> str | None:
    try:
        done = subprocess.run(["ollama", "show", model, "--modelfile"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in done.stdout.splitlines():
        if line.startswith("FROM ") and "sha256-" in line:
            return line.rsplit("sha256-", 1)[1].strip()
    return None


def _items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("results", [])
    return [i for i in payload or [] if isinstance(i, dict)]


def _events(payload: Any) -> list[dict[str, Any]]:
    keep = ("id", "event", "memory", "previous_memory")
    return [{k: i.get(k) for k in keep if k in i} for i in _items(payload)]


def build_memory(model: str, arm: str, state_dir: Path, collection: str):
    from mem0 import Memory
    from mem0.configs.prompts import DEFAULT_UPDATE_MEMORY_PROMPT

    config: dict[str, Any] = {
        "vector_store": {"provider": "qdrant", "config": {
            "collection_name": collection, "path": str((state_dir / "qdrant").resolve()),
            "embedding_model_dims": 768}},
        "llm": {"provider": "ollama", "config": {"model": "qwen3.5:9b", "temperature": 0,
                                                 "ollama_base_url": "http://localhost:11434"}},
        "embedder": {"provider": "ollama", "config": {"model": "nomic-embed-text", "embedding_dims": 768,
                                                      "ollama_base_url": "http://localhost:11434"}},
        "history_db_path": str((state_dir / "history.db").resolve()),
        "version": "v1.1",
    }
    if arm in ARMS:
        prompt = update_prompt(arm, DEFAULT_UPDATE_MEMORY_PROMPT)
        if prompt is not None:
            config["custom_update_memory_prompt"] = prompt
    return Memory.from_config(config)


def run_case(memory, llm: LoggedLLM | None, case: dict[str, Any], *, storage: str, arm: str, run_id: str) -> dict:
    user_id = f"{run_id}-{case['case_id']}"
    if llm is not None:
        llm.calls = []
    messages = [{"role": "user", "content": case["initial_text"]}]
    initial = memory.add(messages, user_id=user_id, metadata={"phase": "initial"}, infer=(storage == "native"))
    after_initial = [i["memory"] for i in _items(memory.get_all(user_id=user_id, limit=100))]
    initial_calls = list(llm.calls) if llm is not None else []
    if llm is not None:
        llm.calls = []

    update_msg = [{"role": "user", "content": case["update_text"]}]
    holders = [i for i in _items(memory.get_all(user_id=user_id, limit=100))
               if asserts(case, i["memory"], case["target"], case["old"])]
    if arm in ARMS:
        update = memory.add(update_msg, user_id=user_id, metadata={"phase": "update"}, infer=True)
    elif arm == "oracle_none":
        update = memory.add(update_msg, user_id=user_id, metadata={"phase": "update"}, infer=False)
    elif arm == "oracle_whole":
        for item in holders:
            memory.delete(item["id"])
        update = memory.add(update_msg, user_id=user_id, metadata={"phase": "update"}, infer=False)
        update = {"results": [{"id": i["id"], "event": "DELETE", "memory": i["memory"]} for i in holders]
                  + _items(update)}
    elif arm == "oracle_fact":
        rewritten = fact_text(case, {case["target"]: case["new"]})
        for item in holders:
            memory.update(item["id"], data=rewritten)
        update = {"results": [{"id": i["id"], "event": "UPDATE", "memory": rewritten,
                               "previous_memory": i["memory"]} for i in holders]}
    else:
        raise ValueError(arm)
    final = [i["memory"] for i in _items(memory.get_all(user_id=user_id, limit=100))]
    retrieved = {f: [i["memory"] for i in _items(memory.search(q, user_id=user_id, limit=TOP_K))]
                 for f, q in case["questions"].items()}
    return {
        "case_id": case["case_id"], "source": case["source"], "cluster": case["cluster"],
        "target": case["target"], "storage": storage, "arm": arm,
        "initial_events": _events(initial), "update_events": _events(update),
        "memories_after_initial": after_initial,
        "mixed_after_initial": mixed_holder(case, after_initial),
        "memories_final": final,
        "state": score_state(case, final),
        "retrieved": retrieved,
        "llm_calls": {"initial": initial_calls, "update": list(llm.calls) if llm is not None else []},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        help="memory-manager model (paper presets: qwen3.5:9b, glm-5.3-flash, muse-spark-1.3; or any OpenAI-compatible/Ollama model)",
    )
    parser.add_argument("--storage", choices=("bundled", "native"), required=True)
    parser.add_argument("--arm", choices=ARMS + ORACLE_ARMS, required=True)
    parser.add_argument("--split", choices=("eval", "dev"), default="eval")
    parser.add_argument("--cases", type=Path, default=ROOT / "benchmarks/mem0/cases_v1.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/v09-mem0-granularity/runs")
    parser.add_argument("--state-root", type=Path, default=Path("/tmp/forgetbench-mem0-granularity"))
    parser.add_argument("--cap-usd", type=float, default=5.0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.arm in ARMS and not args.model:
        parser.error("--model is required for prompt arms")
    if args.arm in ORACLE_ARMS and args.storage != "bundled":
        parser.error("oracle arms run on bundled storage")

    os.environ.setdefault("MEM0_TELEMETRY", "false")
    version = importlib.metadata.version("mem0ai")
    if not version.startswith("1."):
        raise SystemExit(f"needs Mem0 1.0.x (found {version}); use .venv-mem0-v1")

    cases = json.loads(args.cases.read_text())[args.split][: args.limit]
    model = args.model if args.arm in ARMS else "oracle"
    tag = f"{args.split}-{model.replace(':', '-')}-{args.storage}-{args.arm}"
    out = args.out_dir / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["case_id"] for line in out.read_text().splitlines()} if out.exists() else set()
    spent = 0.0
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            spent += sum(c.get("cost_usd", 0) for calls in row["llm_calls"].values() for c in calls)

    state_dir = args.state_root / tag
    memory = build_memory(args.model or "qwen3.5:9b", args.arm, state_dir, collection=tag.replace(".", "_"))
    llm = None
    if args.arm in ARMS:
        llm = LoggedLLM(args.model, cap_usd=args.cap_usd, spent_usd=spent)
        memory.llm = llm

    manifest = out.with_suffix(".manifest.json")
    if not manifest.exists():
        manifest.write_text(json.dumps({
            "mem0ai": version, "model": model, "storage": args.storage, "arm": args.arm, "split": args.split,
            "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
            "model_digest": _digest(args.model) if args.model and resolve_model_spec(args.model)["api_key_env"] is None else None,
            "embedder": "nomic-embed-text", "embedder_digest": _digest("nomic-embed-text"),
            "top_k": TOP_K, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }, indent=1) + "\n")

    started = time.monotonic()
    with out.open("a") as handle:
        for n, case in enumerate(cases, 1):
            if case["case_id"] in done:
                continue
            try:
                row = run_case(memory, llm, case, storage=args.storage, arm=args.arm, run_id=tag)
            except BudgetExceeded as exc:
                print(f"stopping: {exc}", flush=True)
                return 2
            row["model"] = model
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            print(f"[{tag}] {n}/{len(cases)} {case['case_id']} {row['state']['outcome']} "
                  f"({time.monotonic() - started:.0f}s, ${llm.spent_usd if llm else 0:.3f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
