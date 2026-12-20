from __future__ import annotations

import pytest

from agentforgetbench.harness.compaction import CompactionConfig, Compactor, is_summary
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.openfoodfacts_runner import run_catalog_trace
from agentforgetbench.schema import MemoryRecord, Provenance, RecordStatus, RecordType
from tests.test_openfoodfacts_revisions import _trace

NAMES = {"111": "Oat biscuits", "222": "Rye crackers"}


def _record(rid: str, t: int) -> MemoryRecord:
    return MemoryRecord(
        record_id=rid,
        episode_id=f"ep-{rid}",
        skill_ids=["org"],
        action_skill_id="org",
        type=RecordType.FACT,
        content={},
        embedding_text=f"fact {rid}",
        t_created=t,
        t_last_use=t,
        provenance=Provenance(world_version=t),
    )


def test_compactor_summarises_oldest_span_and_keeps_assertions_available():
    store = MemoryStore()
    for i in range(5):
        store.add(_record(f"r{i}", i))
    compactor = Compactor(store, CompactionConfig(threshold=2, span=3), cluster_of=lambda r: "org")
    created = compactor.maybe_compact(step=5)
    assert len(created) == 1
    summary = store.get(created[0])
    assert summary is not None and is_summary(summary)
    assert summary.provenance.compacted_from == ["r0", "r1", "r2"]
    assert summary.action_skill_id == "org"
    assert "fact r1" in summary.embedding_text
    assert store.get("r0").status == RecordStatus.COMPACTED
    assert compactor.holds("r0") and compactor.holds("r4")
    assert compactor.resolve(["r0", "r4"]) == ["r0", "r4"]


def test_lossy_summary_drops_assertions():
    store = MemoryStore()
    for i in range(4):
        store.add(_record(f"r{i}", i))
    compactor = Compactor(store, CompactionConfig(threshold=0, span=4, max_assertions=2))
    compactor.maybe_compact(step=4)
    assert compactor.holds("r1") and not compactor.holds("r3")


def test_config_rejects_empty_span():
    with pytest.raises(ValueError):
        CompactionConfig(threshold=1, span=0)


def _row(mode: str, grain: str = "atom"):
    config = CompactionConfig(threshold=0, span=100, mode=mode)  # type: ignore[arg-type]
    return run_catalog_trace(_trace(), grain=grain, names=NAMES, compaction=config)["rows"][0]


def test_refusal_leaves_stale_assertion_in_summary():
    row = _row("refuse")
    assert row["target_addressable"] is False
    assert row["mixed_span"] is True
    assert row["target_removed"] is False
    assert row["valid_sibling_retention"] == 1.0
    assert row["current_record_active"] is True


def test_expansion_deletes_summary_and_its_valid_assertions():
    row = _row("expand")
    assert row["target_removed"] is True
    assert row["valid_sibling_retention"] == 0.0
    # Each product's first observation is a separate write, so with a zero
    # threshold the bystander sits in its own summary.
    assert row["bystander_retention"] == 1.0


def test_rewrite_removes_only_the_stale_assertion():
    row = _row("rewrite")
    assert row["target_removed"] is True
    assert row["valid_sibling_retention"] == 1.0
    assert row["bystander_retention"] == 1.0


def test_no_forgetting_under_compaction_keeps_stale_evidence():
    row = _row("refuse", grain="none")
    assert row["target_removed"] is False
    assert row["stale_old_evidence_at_5"] is True
