"""Shared manifest expansion, execution, and validation helpers for v0.6."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

POLICY_ALIASES = {
    "keyed_revoke": "tepa",
    "durable_fifo": "dual_buffer",
    "utility_prune": "mem0_lite",
}


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    """Durably replace one JSON file without exposing a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(temporary)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Cell:
    panel_id: str
    config_path: str
    policy: str
    granularity: str
    oracle_id: str
    oracle: dict[str, float | str]
    seeds: tuple[int, ...]
    config_hash: str
    effective_config: dict[str, Any]

    @property
    def cell_id(self) -> str:
        return (
            f"{self.panel_id}__{self.policy}__{self.granularity}"
            f"__{self.oracle_id}"
        )

    def plan_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "panel": self.panel_id,
            "policy": self.policy,
            "implementation_policy": POLICY_ALIASES.get(self.policy, self.policy),
            "granularity": self.granularity,
            "oracle_variant": self.oracle_id,
            "oracle": self.oracle,
            "seeds": list(self.seeds),
            "expected_rows": len(self.seeds),
            "config_hash": self.config_hash,
        }


def _resolve(root: Path, relative: str) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else root / path


def load_manifest(path: Path) -> tuple[dict[str, Any], Path]:
    manifest = json.loads(path.read_text())
    if manifest.get("protocol_version") != "0.6":
        raise ValueError("manifest protocol_version must be 0.6")
    return manifest, ROOT


def _oracle_variants(
    design: dict[str, Any], granularities: list[str]
) -> list[tuple[str, dict[str, float | str]]]:
    variants: list[tuple[str, dict[str, float | str]]] = []
    for granularity in granularities:
        for item in design["core"]:
            variants.append((granularity, dict(item)))
        if granularity in design["tau_sweep"]["granularities"]:
            for tau in design["tau_sweep"]["values"]:
                variants.append(
                    (
                        granularity,
                        {
                            "id": f"conservative_tau{tau:g}",
                            "mode": "conservative",
                            "tau": float(tau),
                        },
                    )
                )
        if granularity in design["utility_grid"]["granularities"]:
            grid = design["utility_grid"]
            for ratio in grid["valid_cost_ratios"]:
                for action_cost in grid["action_costs"]:
                    variants.append(
                        (
                            granularity,
                            {
                                "id": f"utility_v{ratio:g}_a{action_cost:g}",
                                "mode": "utility",
                                "tau": 1.0,
                                "obsolete_benefit": float(grid["obsolete_benefit"]),
                                "valid_cost": float(ratio)
                                * float(grid["obsolete_benefit"]),
                                "unlabeled_cost": float(grid["unlabeled_cost"]),
                                "action_cost": float(action_cost),
                            },
                        )
                    )
    # A named core point can also occur in a sweep/grid. Keep one coordinate.
    unique: dict[tuple[str, str], tuple[str, dict[str, float | str]]] = {}
    for granularity, item in variants:
        semantic = {
            key: value for key, value in item.items() if key != "id"
        }
        unique.setdefault(
            (granularity, canonical_hash(semantic)), (granularity, item)
        )
    return list(unique.values())


def expand_manifest(
    manifest_path: Path, selected_panels: set[str] | None = None
) -> tuple[dict[str, Any], list[Cell]]:
    manifest, root = load_manifest(manifest_path)
    required = manifest["required"]
    synthetic_seeds = tuple(manifest["required_synthetic_seeds"])
    cells: list[Cell] = []
    panel_ids = {panel["id"] for panel in manifest["panels"]}
    unknown = (selected_panels or set()) - panel_ids
    if unknown:
        raise ValueError(f"unknown panel(s): {', '.join(sorted(unknown))}")

    for panel in manifest["panels"]:
        if selected_panels and panel["id"] not in selected_panels:
            continue
        config_path = _resolve(root, panel["config"])
        config = json.loads(config_path.read_text())
        config.update(panel.get("overrides", {}))
        for key, expected in required.items():
            if config.get(key) != expected:
                raise ValueError(
                    f"{panel['id']}: {key}={config.get(key)!r}, expected {expected!r}"
                )
        seeds = tuple(int(seed) for seed in config["seeds"])
        if config["world"] != "longmemeval" and seeds != synthetic_seeds:
            raise ValueError(
                f"{panel['id']}: synthetic seeds must match "
                f"{list(synthetic_seeds)}"
            )

        specs: list[tuple[str, str, str, dict[str, float | str]]] = []
        defaults = config["oracle_defaults"]
        for policy, granularities in panel["policy_granularities"].items():
            for granularity in granularities:
                specs.append(
                    (policy, granularity, "not_applicable", dict(defaults))
                )
        for granularity, oracle in _oracle_variants(
            manifest["oracle_design"], panel["granularities"]
        ):
            specs.append(("oracle", granularity, str(oracle["id"]), oracle))

        seen: set[tuple[str, str, str]] = set()
        for policy, granularity, oracle_id, oracle_raw in specs:
            oracle = dict(defaults)
            oracle.update({k: v for k, v in oracle_raw.items() if k != "id"})
            coordinate = (policy, granularity, canonical_hash(oracle))
            if coordinate in seen:
                continue
            seen.add(coordinate)
            effective = {
                **config,
                "policy": policy,
                "granularity": granularity,
                "oracle": oracle,
                "panel_id": panel["id"],
            }
            cells.append(
                Cell(
                    panel_id=panel["id"],
                    config_path=(
                        str(config_path.relative_to(root))
                        if config_path.is_relative_to(root)
                        else str(config_path)
                    ),
                    policy=policy,
                    granularity=granularity,
                    oracle_id=oracle_id,
                    oracle=oracle,
                    seeds=seeds,
                    config_hash=canonical_hash(effective),
                    effective_config=effective,
                )
            )

    ids = [cell.cell_id for cell in cells]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate cell_id after manifest expansion")
    return manifest, cells


def cell_output_path(output_root: Path, cell: Cell) -> Path:
    return output_root / "cells" / cell.panel_id / f"{cell.cell_id}.json"


def read_cell_rows(path: Path) -> Any:
    """Cell outputs keep per-timestep traces and may be stored gzipped."""
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def find_cell_output(output_root: Path, cell: Cell) -> Path | None:
    path = cell_output_path(output_root, cell)
    if path.exists():
        return path
    gzipped = path.parent / f"{path.name}.gz"
    return gzipped if gzipped.exists() else None


BULKY_ROW_KEYS = ("timestep_logs",)


def slim_result_row(row: dict[str, Any]) -> dict[str, Any]:
    """Drop per-timestep traces. Cell files keep them; combined.json must not."""
    return {key: value for key, value in row.items() if key not in BULKY_ROW_KEYS}


def validate_cell_rows(cell: Cell, rows: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(rows, list):
        return [f"{cell.cell_id}: output is not a row list"]
    if len(rows) != len(cell.seeds):
        errors.append(
            f"{cell.cell_id}: {len(rows)} rows, expected {len(cell.seeds)}"
        )
    seeds = [row.get("seed") for row in rows if isinstance(row, dict)]
    if sorted(seeds) != sorted(cell.seeds):
        errors.append(f"{cell.cell_id}: seeds {seeds}, expected {list(cell.seeds)}")
    for row in rows:
        if not isinstance(row, dict):
            errors.append(f"{cell.cell_id}: non-object row")
            continue
        if row.get("config_hash") != cell.config_hash:
            errors.append(f"{cell.cell_id}: config hash mismatch")
        if row.get("cell_id") != cell.cell_id:
            errors.append(f"{cell.cell_id}: cell_id mismatch")
        if row.get("policy") != cell.policy:
            errors.append(f"{cell.cell_id}: output policy is not neutral alias")
    return errors


def _runner_kwargs(cell: Cell, seed: int) -> tuple[str, dict[str, Any]]:
    cfg = cell.effective_config
    world = cfg["world"]
    ignored = {
        "world",
        "seeds",
        "oracle_defaults",
        "semantics",
        "policy",
        "granularity",
        "oracle",
        "panel_id",
    }
    kwargs = {key: value for key, value in cfg.items() if key not in ignored}
    oracle = cell.oracle
    kwargs.update(
        {
            "policy_name": cell.policy,
            "granularity": cell.granularity,
            "oracle_mode": oracle["mode"],
            "oracle_tau": oracle["tau"],
            "oracle_obsolete_benefit": oracle["obsolete_benefit"],
            "oracle_valid_cost": oracle["valid_cost"],
            "oracle_unlabeled_cost": oracle["unlabeled_cost"],
            "oracle_action_cost": oracle["action_cost"],
        }
    )
    if world == "longmemeval":
        kwargs.pop("latency_min_support", None)
        kwargs["raw_path"] = _resolve(ROOT, kwargs["raw_path"])
        kwargs["manifest_path"] = _resolve(ROOT, kwargs["manifest_path"])
        kwargs["include_statuses"] = set(kwargs["include_statuses"])
    else:
        kwargs["seed"] = seed
        if world == "remap":
            kwargs.pop("answerer", None)
    return world, kwargs


def run_cell(cell: Cell, output_root: Path) -> list[dict[str, Any]]:
    from agentforgetbench.harness.api_runner import run_api_eval
    from agentforgetbench.harness.longmemeval_runner import run_longmemeval_eval
    from agentforgetbench.harness.remap_runner import run_remap_eval
    from agentforgetbench.harness.runner import run_factual_eval
    from agentforgetbench.provenance import stamp

    runners = {
        "factual": run_factual_eval,
        "api": run_api_eval,
        "remap": run_remap_eval,
        "longmemeval": run_longmemeval_eval,
    }
    rows: list[dict[str, Any]] = []
    for seed in cell.seeds:
        world, kwargs = _runner_kwargs(cell, seed)
        row = runners[world](**kwargs)
        row["seed"] = seed
        row["policy_implementation"] = POLICY_ALIASES.get(cell.policy, cell.policy)
        row["policy"] = cell.policy
        row["panel"] = cell.panel_id
        row["cell_id"] = cell.cell_id
        row["config_hash"] = cell.config_hash
        row["oracle_variant"] = (
            cell.oracle_id if cell.policy == "oracle" else None
        )
        row["config_semantics"] = cell.effective_config["semantics"]
        stamp(row, config=cell.config_path)
        rows.append(row)
    atomic_write_json(cell_output_path(output_root, cell), rows)
    return rows
