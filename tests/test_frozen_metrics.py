"""Golden-value test: a committed config must keep reproducing its metrics.

The paper's frozen results were produced by uncommitted, since-lost code states
and silently stopped reproducing (TEPA factual forget_f1 drifted 0.618 -> 0.104
before anyone noticed). This test is the tripwire: it re-runs small factual and
API configs and compares every metric against `tests/golden/*.json`.

When a change intentionally moves metrics, regenerate with:

    python tests/test_frozen_metrics.py --update

and bump `agentforgetbench.provenance.METRICS_VERSION` in the same commit, so the
freeze verifier can tell stale result files from current ones.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentforgetbench.harness.api_runner import run_api_eval
from agentforgetbench.harness.runner import run_factual_eval

GOLDEN_DIR = Path(__file__).parent / "golden"

# Deliberately small so the test stays a few seconds, but drift-dense enough
# that every metric is exercised (non-null P/R, latency, censoring, stale@k).
CASES = {
    "factual_small": dict(
        runner="factual",
        kwargs=dict(
            n_entities=60, n_attributes=3, T=200, drift_rate=0.05,
            capacity=120, top_k=5, relearn_delay=2, probe_budget_frac=0.5,
        ),
        policies=["no_forget", "fifo", "lww", "tepa", "mem0_lite", "dual_buffer", "oracle"],
        seeds=[0, 1],
    ),
    "api_small": dict(
        runner="api",
        kwargs=dict(
            n_tools=8, T=200, drift_rate=0.05, capacity=48, top_k=5,
            relearn_delay=2, n_protected=2, probe_budget_frac=0.5,
        ),
        policies=["no_forget", "fifo", "lww", "tepa", "mem0_lite", "dual_buffer", "oracle"],
        seeds=[0, 1],
    ),
}

# Metrics only; run-level fields like git_sha must not enter a golden file.
_SKIP = {"recovery", "by_change_kind"}


def _run_case(name: str) -> dict:
    case = CASES[name]
    runner = run_factual_eval if case["runner"] == "factual" else run_api_eval
    out: dict = {}
    for seed in case["seeds"]:
        for policy in case["policies"]:
            row = runner(seed=seed, policy_name=policy, **case["kwargs"])
            metrics = {
                k: v for k, v in row["metrics"].items()
                if k not in _SKIP and not isinstance(v, (dict, list))
            }
            out[f"seed{seed}/{policy}"] = metrics
    return out


@pytest.mark.parametrize("name", sorted(CASES))
def test_frozen_metrics(name: str) -> None:
    path = GOLDEN_DIR / f"{name}.json"
    assert path.exists(), (
        f"missing golden file {path}; create it with "
        f"`python tests/test_frozen_metrics.py --update`"
    )
    golden = json.loads(path.read_text())
    current = _run_case(name)

    assert set(current) == set(golden), (
        "run keys changed: "
        f"added={sorted(set(current) - set(golden))} "
        f"removed={sorted(set(golden) - set(current))}"
    )

    drifted: list[str] = []
    for run_key, exp in golden.items():
        got = current[run_key]
        for metric, want in exp.items():
            assert metric in got, f"{run_key}: metric {metric} disappeared"
            have = got[metric]
            if want is None or have is None:
                if want != have:
                    drifted.append(f"{run_key}.{metric}: {want} -> {have}")
                continue
            if isinstance(want, bool) or isinstance(have, bool):
                if want != have:
                    drifted.append(f"{run_key}.{metric}: {want} -> {have}")
                continue
            if abs(float(have) - float(want)) > 1e-9:
                drifted.append(f"{run_key}.{metric}: {want} -> {have}")
        for metric in set(got) - set(exp):
            drifted.append(f"{run_key}.{metric}: (new) -> {got[metric]}")

    assert not drifted, (
        f"{len(drifted)} metric(s) moved for {name}. If intended, rerun with "
        "`python tests/test_frozen_metrics.py --update` and bump "
        "METRICS_VERSION.\n  " + "\n  ".join(drifted[:25])
    )


def _update() -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for name in sorted(CASES):
        data = _run_case(name)
        (GOLDEN_DIR / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        print(f"wrote {GOLDEN_DIR / f'{name}.json'} ({len(data)} runs)")


if __name__ == "__main__":
    if "--update" in sys.argv:
        _update()
    else:
        print(__doc__)
