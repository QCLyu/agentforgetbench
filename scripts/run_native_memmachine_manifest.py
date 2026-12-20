#!/usr/bin/env python3
"""Ingest frozen evidence and enumerate MemMachine-created native units."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def project_id(source_id: str) -> str:
    return "fb_native_" + hashlib.sha256(source_id.encode()).hexdigest()[:20]


def normalize_timestamp(value: str) -> str:
    if len(value) > 10 and value[10] == "T":
        return value
    parsed = datetime.strptime(value, "%Y/%m/%d (%a) %H:%M")
    return parsed.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def post_json(base_url: str, path: str, payload: dict[str, Any]) -> tuple[int, Any]:
    request = urllib.request.Request(
        base_url + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        detail = json.loads(raw) if raw else None
        return exc.code, detail


async def post(
    base_url: str, path: str, payload: dict[str, Any]
) -> tuple[int, Any]:
    return await asyncio.to_thread(post_json, base_url, path, payload)


async def list_units(
    base_url: str, *, org_id: str, project: str, memory_type: str
) -> list[dict[str, Any]]:
    status, result = await post(
        base_url,
        "/api/v2/memories/list",
        {
            "org_id": org_id,
            "project_id": project,
            "type": memory_type,
            "page_size": 100,
            "page_num": 0,
        },
    )
    if status != 200:
        raise RuntimeError(f"list {memory_type} returned HTTP {status}: {result}")
    return result["content"][f"{memory_type}_memory"]


def pending_history_count(container: str, project: str) -> int:
    query = (
        "SELECT count(*) FROM set_ingested_history "
        f"WHERE NOT ingested AND set_id LIKE '%{project}%';"
    )
    completed = subprocess.run(
        [
            "docker",
            "exec",
            container,
            "psql",
            "-U",
            "memmachine",
            "-d",
            "memmachine",
            "-Atc",
            query,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(completed.stdout.strip())


async def ingest_entry(
    base_url: str, org_id: str, entry: dict[str, Any]
) -> tuple[str, list[dict[str, Any]]]:
    project = project_id(entry["id"])
    status, result = await post(
        base_url,
        "/api/v2/projects",
        {
            "org_id": org_id,
            "project_id": project,
            "description": "frozen prospective native-ontology source",
            "config": {
                "backend": "declarative",
                "vector_graph_store": "my_storage_id",
                "embedder": "ollama_embedder",
                "reranker": "my_reranker_id",
            },
        },
    )
    if status not in (201, 409):
        raise RuntimeError(f"project create returned HTTP {status}: {result}")

    messages = []
    for evidence in entry["evidence"]:
        message: dict[str, Any] = {
            "content": evidence["text"],
            "producer": evidence["role"] or "source",
            "role": evidence["role"].lower() if evidence["role"] else "",
            "metadata": {
                "source_id": entry["id"],
                "evidence_sequence": str(evidence["sequence"]),
            },
        }
        if evidence.get("timestamp"):
            message["timestamp"] = normalize_timestamp(evidence["timestamp"])
        messages.append(message)
    if status == 409:
        episodes = await list_units(
            base_url, org_id=org_id, project=project, memory_type="episodic"
        )
        if len(episodes) == len(messages):
            return project, episodes
        if episodes:
            raise RuntimeError(
                f"existing project has {len(episodes)} episodes; "
                f"expected zero or {len(messages)}"
            )
    status, result = await post(
        base_url,
        "/api/v2/memories",
        {
            "org_id": org_id,
            "project_id": project,
            "types": ["episodic", "semantic"],
            "messages": messages,
        },
    )
    if status != 200:
        raise RuntimeError(f"memory add returned HTTP {status}: {result}")
    episodes = await list_units(
        base_url, org_id=org_id, project=project, memory_type="episodic"
    )
    if len(episodes) != len(messages):
        raise RuntimeError(
            f"expected {len(messages)} episodes after add, observed {len(episodes)}"
        )
    return project, episodes


async def main_async(args: argparse.Namespace) -> None:
    packet = json.loads(args.packet.read_text())
    existing: set[str] = set()
    if args.output.exists():
        existing = {
            json.loads(line)["id"]
            for line in args.output.read_text().splitlines()
            if line.strip()
        }
    entries = [entry for entry in packet["entries"] if entry["id"] not in existing]
    semaphore = asyncio.Semaphore(args.concurrency)
    output_lock = asyncio.Lock()
    async def collect_one(
        entry: dict[str, Any], project: str, episodes: list[dict[str, Any]]
    ) -> None:
        deadline = asyncio.get_running_loop().time() + args.timeout_seconds
        status = "complete"
        while asyncio.get_running_loop().time() < deadline:
            pending = await asyncio.to_thread(
                pending_history_count, args.postgres_container, project
            )
            if pending == 0:
                break
            await asyncio.sleep(args.poll_seconds)
        else:
            status = "ingestion_timeout"
        semantics = await list_units(
            args.url,
            org_id=args.org_id,
            project=project,
            memory_type="semantic",
        )
        record = {
            "id": entry["id"],
            "system": "memmachine",
            "project_id": project,
            "status": status,
            "episodes": episodes,
            "semantic_features": semantics,
        }
        async with output_lock:
            with args.output.open("a") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            existing.add(entry["id"])
            print(
                f"{len(existing)}/{packet['entry_count']} "
                f"{entry['id']} {record['status']}",
                flush=True,
            )

    for start in range(0, len(entries), args.batch_size):
        batch = entries[start : start + args.batch_size]
        ingested: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []

        async def ingest_one(entry: dict[str, Any]) -> None:
            async with semaphore:
                project, episodes = await ingest_entry(args.url, args.org_id, entry)
                ingested.append((entry, project, episodes))
                print(f"ingested {entry['id']}", flush=True)

        await asyncio.gather(*(ingest_one(entry) for entry in batch))
        await asyncio.gather(
            *(
                collect_one(entry, project, episodes)
                for entry, project, episodes in ingested
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--org-id", default="forgetbench-native")
    parser.add_argument("--postgres-container", default="memmachine-postgres")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
