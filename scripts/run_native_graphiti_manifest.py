#!/usr/bin/env python3
"""Ingest frozen source evidence and enumerate Graphiti-created native units.

Run this script in an environment containing the MCP Python client. It records
unit manifests only; it never performs benchmark deletion or answer scoring.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp import ClientSession


def group_id(source_id: str) -> str:
    return "fb_native_" + hashlib.sha256(source_id.encode()).hexdigest()[:20]


def manifest_matches_entry(
    record: dict[str, Any], entry: dict[str, Any]
) -> bool:
    """Reject partial or duplicate-name manifests before resume skips them."""
    episodes = record.get("episodes", [])
    expected_names = {
        f"source-{evidence['sequence']:03d}" for evidence in entry["evidence"]
    }
    return (
        record.get("status") == "complete"
        and len(episodes) == len(entry["evidence"])
        and {episode.get("name") for episode in episodes} == expected_names
    )


def parse_tool_json(result: Any) -> dict[str, Any]:
    texts = [item.text for item in result.content if item.type == "text"]
    if len(texts) != 1:
        raise ValueError(f"expected one text result, received {len(texts)}")
    return json.loads(texts[0])


async def wait_for_episodes(
    session: ClientSession,
    *,
    group: str,
    expected_names: set[str],
    timeout_seconds: int,
) -> list[dict[str, Any]]:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while True:
        result = await session.call_tool(
            "get_episodes", {"group_ids": group, "max_episodes": 100}
        )
        episodes = parse_tool_json(result).get("episodes", [])
        by_name: dict[str, list[dict[str, Any]]] = {}
        for episode in episodes:
            by_name.setdefault(episode["name"], []).append(episode)
        for candidates in by_name.values():
            candidates.sort(key=lambda item: (item.get("created_at", ""), item["uuid"]))
        duplicate_uuids = [
            episode["uuid"]
            for candidates in by_name.values()
            for episode in candidates[1:]
        ]
        for uuid in duplicate_uuids:
            deleted = await session.call_tool("delete_episode", {"uuid": uuid})
            payload = parse_tool_json(deleted)
            if payload.get("success") is False:
                raise RuntimeError(f"{group}: failed to delete duplicate episode {uuid}")
        if duplicate_uuids:
            continue
        if expected_names <= set(by_name):
            return [by_name[name][0] for name in sorted(expected_names)]
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"{group}: expected episode names {sorted(expected_names)}, "
                f"observed {sorted(by_name)}"
            )
        await asyncio.sleep(5)


async def process_entry(
    session: ClientSession,
    entry: dict[str, Any],
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    group = group_id(entry["id"])
    expected_names = {
        f"source-{evidence['sequence']:03d}" for evidence in entry["evidence"]
    }
    initial_result = await session.call_tool(
        "get_episodes",
        {"group_ids": group, "max_episodes": 100},
    )
    initial_episodes = parse_tool_json(initial_result).get("episodes", [])
    existing_names = {episode["name"] for episode in initial_episodes}
    for evidence in entry["evidence"]:
        name = f"source-{evidence['sequence']:03d}"
        if name in existing_names:
            continue
        args: dict[str, Any] = {
            "name": name,
            "episode_body": f"{evidence['role']}: {evidence['text']}",
            "source": "text",
            "source_description": "frozen prospective source evidence",
            "group_id": group,
        }
        if evidence.get("timestamp"):
            args["reference_time"] = evidence["timestamp"]
        await session.call_tool("add_memory", args)

    episodes = await wait_for_episodes(
        session,
        group=group,
        expected_names=expected_names,
        timeout_seconds=timeout_seconds,
    )
    facts_result = await session.call_tool(
        "search_memory_facts",
        {"query": entry["question"], "group_ids": group, "max_facts": 50},
    )
    facts = parse_tool_json(facts_result).get("facts", [])
    return {
        "id": entry["id"],
        "system": "graphiti",
        "group_id": group,
        "status": "complete",
        "episodes": episodes,
        "facts": facts,
    }


async def process_entry_with_retries(
    session: ClientSession,
    entry: dict[str, Any],
    *,
    timeout_seconds: int,
    max_attempts: int,
    retry_delay_seconds: int,
) -> dict[str, Any]:
    """Retry partial asynchronous ingestion without accepting partial state."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    for attempt in range(1, max_attempts + 1):
        try:
            return await process_entry(
                session,
                entry,
                timeout_seconds=timeout_seconds,
            )
        except Exception:
            if attempt == max_attempts:
                raise
            await asyncio.sleep(retry_delay_seconds)
    raise AssertionError("unreachable")


async def main_async(args: argparse.Namespace) -> None:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    packet = json.loads(args.packet.read_text())
    entries_by_id = {entry["id"]: entry for entry in packet["entries"]}
    existing: set[str] = set()
    if args.output.exists():
        records = [
            json.loads(line)
            for line in args.output.read_text().splitlines()
            if line.strip()
        ]
        complete_by_id = {
            record["id"]: record
            for record in records
            if record["id"] in entries_by_id
            and manifest_matches_entry(record, entries_by_id[record["id"]])
        }
        existing = set(complete_by_id)
        args.output.write_text(
            "".join(
                json.dumps(complete_by_id[source_id], sort_keys=True) + "\n"
                for source_id in sorted(complete_by_id)
            )
        )
    pending = [entry for entry in packet["entries"] if entry["id"] not in existing]

    lock = asyncio.Lock()
    semaphore = asyncio.Semaphore(args.concurrency)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    async with streamablehttp_client(args.url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()

            async def run_one(entry: dict[str, Any]) -> None:
                async with semaphore:
                    try:
                        record = await process_entry_with_retries(
                            session,
                            entry,
                            timeout_seconds=args.timeout_seconds,
                            max_attempts=args.max_attempts,
                            retry_delay_seconds=args.retry_delay_seconds,
                        )
                    except Exception as exc:
                        record = {
                            "id": entry["id"],
                            "system": "graphiti",
                            "group_id": group_id(entry["id"]),
                            "status": "error",
                            "attempts": args.max_attempts,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    async with lock:
                        with args.output.open("a") as handle:
                            handle.write(json.dumps(record, sort_keys=True) + "\n")
                        print(
                            f"{len(existing) + 1}/{packet['entry_count']} "
                            f"{entry['id']} {record['status']}",
                            flush=True,
                        )
                        existing.add(entry["id"])

            await asyncio.gather(*(run_one(entry) for entry in pending))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp/")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-delay-seconds", type=int, default=10)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
