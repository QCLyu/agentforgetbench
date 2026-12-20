"""In-memory store for MemoryRecord objects."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentforgetbench.schema import ForgetProposal, MemoryRecord, RecordStatus

if TYPE_CHECKING:
    from agentforgetbench.harness.action_space import ForgetActionSpace


class MemoryStore:
    def __init__(self) -> None:
        self._records: dict[str, MemoryRecord] = {}
        self._next_id = 0
        self.revision: int = 0
        self.action_space: ForgetActionSpace | None = None

    def active(self) -> list[MemoryRecord]:
        return [r for r in self._records.values() if r.status == RecordStatus.ACTIVE]

    def all_records(self) -> list[MemoryRecord]:
        return list(self._records.values())

    def get(self, record_id: str) -> MemoryRecord | None:
        return self._records.get(record_id)

    def add(self, record: MemoryRecord) -> MemoryRecord:
        if record.record_id in self._records:
            raise ValueError(f"duplicate record_id: {record.record_id}")
        self._records[record.record_id] = record
        self.revision += 1
        return record

    def new_id(self, prefix: str = "rec") -> str:
        while True:
            self._next_id += 1
            candidate = f"{prefix}_{self._next_id:06d}"
            if candidate not in self._records:
                return candidate

    def configure_action_space(self, action_space: ForgetActionSpace) -> None:
        if action_space.store is not self:
            raise ValueError("action space belongs to a different MemoryStore")
        self.action_space = action_space

    def propose_forget(
        self, ids: list[str], *, policy: str, reason: str
    ) -> list[str]:
        """Execute policy intent through the configured action space."""
        if self.action_space is None:
            return self._forget_atomic(ids)
        proposal = ForgetProposal(
            proposed_record_ids=list(dict.fromkeys(ids)),
            policy=policy,
            reason=reason,
        )
        # Return a copy: agents commonly accumulate multiple policy calls with
        # ``forgotten += ...``. Returning the execution-owned list would mutate
        # the audit snapshot retroactively.
        return list(self.action_space.execute(proposal).forgotten_ids)

    def forget(self, ids: list[str]) -> list[str]:
        """Legacy direct deletion API; normal harness policies use proposals."""
        return self._forget_atomic(ids)

    def _forget_atomic(self, ids: list[str]) -> list[str]:
        """Apply one projected record-id union as a single store revision."""
        forgotten: list[str] = []
        for rid in ids:
            rec = self._records.get(rid)
            if rec is None or rec.status != RecordStatus.ACTIVE:
                continue
            rec.status = RecordStatus.FORGOTTEN
            forgotten.append(rid)
        if forgotten:
            self.revision += 1
        return forgotten

    def compact(self, ids: list[str]) -> list[str]:
        """Remove records from the addressable set after a summary replaces them."""
        compacted: list[str] = []
        for rid in ids:
            rec = self._records.get(rid)
            if rec is None or rec.status != RecordStatus.ACTIVE:
                continue
            rec.status = RecordStatus.COMPACTED
            compacted.append(rid)
        if compacted:
            self.revision += 1
        return compacted

    def mark_used(self, ids: list[str], t: int, success: bool = False) -> None:
        for rid in ids:
            rec = self._records.get(rid)
            if rec is None or rec.status != RecordStatus.ACTIVE:
                continue
            rec.t_last_use = t
            rec.use_count += 1
            if success:
                rec.t_last_success = t

    def size_active(self) -> int:
        return len(self.active())
