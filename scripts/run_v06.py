#!/usr/bin/env python3
"""Run the restartable, manifest-driven v0.6 symbolic experiment matrix."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v06_pipeline import (
    atomic_write_json,
    expand_manifest,
    find_cell_output,
    read_cell_rows,
    run_cell,
    slim_result_row,
    validate_cell_rows,
)


def _run_worker(cell, output_root: Path):
    return cell.cell_id, run_cell(cell, output_root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "benchmarks" / "synthetic" / "v06_symbolic_panels.json",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Override manifest output_root"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--panel", action="append", help="Run one panel (repeatable)"
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    selected = set(args.panel or [])
    manifest, cells = expand_manifest(args.manifest, selected or None)
    output_root = args.out or ROOT / manifest["output_root"]
    plan = {
        "protocol_version": "0.6",
        "manifest": str(args.manifest),
        "panels": sorted({cell.panel_id for cell in cells}),
        "cells": len(cells),
        "rows": sum(len(cell.seeds) for cell in cells),
        "omissions": [
            {"panel": panel["id"], **omission}
            for panel in manifest["panels"]
            if not selected or panel["id"] in selected
            for omission in panel.get("omissions", [])
        ],
        "matrix": [cell.plan_dict() for cell in cells],
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    pending = []
    completed: dict[str, list[dict]] = {}
    for cell in cells:
        existing = find_cell_output(output_root, cell) if args.resume else None
        if existing is not None:
            rows = read_cell_rows(existing)
            errors = validate_cell_rows(cell, rows)
            if errors:
                raise ValueError(
                    "invalid resume cell; remove or repair it:\n"
                    + "\n".join(errors)
                )
            completed[cell.cell_id] = [slim_result_row(row) for row in rows]
        else:
            pending.append(cell)

    if args.workers == 1:
        for index, cell in enumerate(pending, start=1):
            print(f"[{index}/{len(pending)}] {cell.cell_id}", flush=True)
            completed[cell.cell_id] = [
                slim_result_row(row) for row in run_cell(cell, output_root)
            ]
    elif pending:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_run_worker, cell, output_root): cell
                for cell in pending
            }
            for index, future in enumerate(as_completed(futures), start=1):
                cell_id, rows = future.result()
                completed[cell_id] = [slim_result_row(row) for row in rows]
                print(f"[{index}/{len(pending)}] {cell_id}", flush=True)

    combined = [
        slim_result_row(row)
        for cell in cells
        for row in completed.get(cell.cell_id, [])
    ]
    expected_rows = sum(len(cell.seeds) for cell in cells)
    if len(combined) != expected_rows:
        raise RuntimeError(f"combined rows {len(combined)} != expected {expected_rows}")
    atomic_write_json(output_root / "combined.json", combined)
    atomic_write_json(output_root / "run_plan.json", plan)
    print(
        f"Wrote {len(combined)} rows in {len(cells)} cells to {output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
