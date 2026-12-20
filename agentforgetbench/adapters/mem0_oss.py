"""Thin, optional adapter for an auditable local Mem0 OSS stack."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any


def result_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return [item for item in payload["results"] if isinstance(item, dict)]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    return []


def event_counts(payloads: list[Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for payload in payloads:
        for item in result_items(payload):
            counts[str(item.get("event", "UNKNOWN")).upper()] += 1
    return dict(sorted(counts.items()))


class Mem0OSSAdapter:
    """Run Mem0's native inference/update path with local pinned providers."""

    def __init__(
        self,
        state_dir: Path,
        *,
        collection_name: str,
        llm_model: str = "llama3.1:8b",
        embedding_model: str = "nomic-embed-text",
        embedding_dims: int = 768,
        ollama_base_url: str = "http://localhost:11434",
    ) -> None:
        try:
            import mem0
            from mem0 import Memory
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Mem0 OSS baseline requires the `mem0` optional dependency"
            ) from exc

        self.mem0_version = str(getattr(mem0, "__version__", "unknown"))
        try:
            self.mem0_major = int(self.mem0_version.split(".", 1)[0])
        except ValueError:
            self.mem0_major = 2
        state_dir.mkdir(parents=True, exist_ok=True)
        self.config = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": collection_name,
                    "path": str((state_dir / "qdrant").resolve()),
                    "embedding_model_dims": int(embedding_dims),
                },
            },
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": llm_model,
                    "temperature": 0,
                    "max_tokens": 500,
                    "ollama_base_url": ollama_base_url,
                },
            },
            "embedder": {
                "provider": "ollama",
                "config": {
                    "model": embedding_model,
                    "embedding_dims": int(embedding_dims),
                    "ollama_base_url": ollama_base_url,
                },
            },
            "history_db_path": str((state_dir / "history.db").resolve()),
            "version": "v1.1",
        }
        self.memory = Memory.from_config(self.config)

    def preload(
        self, text: str, *, user_id: str, key: str, value: str
    ) -> dict[str, Any]:
        """Load benchmark initial state without LLM extraction."""
        return self.memory.add(
            text,
            user_id=user_id,
            metadata={"key": key, "value": value, "phase": "preload"},
            infer=False,
        )

    def update(
        self, text: str, *, user_id: str, key: str, value: str
    ) -> dict[str, Any]:
        """Apply new evidence through Mem0's version-specific native add path."""
        return self.memory.add(
            [{"role": "user", "content": text}],
            user_id=user_id,
            metadata={"key": key, "value": value, "phase": "update"},
            infer=True,
        )

    def native_add(
        self, text: str, *, user_id: str, key: str, value: str, phase: str
    ) -> dict[str, Any]:
        return self.memory.add(
            [{"role": "user", "content": text}],
            user_id=user_id,
            metadata={"key": key, "value": value, "phase": phase},
            infer=True,
        )

    def explicit_update(
        self,
        memory_id: str,
        text: str,
        *,
        key: str,
        value: str,
    ) -> dict[str, Any]:
        metadata = {"key": key, "value": value, "phase": "explicit_update"}
        if self.mem0_major >= 2:
            result = self.memory.update(memory_id, text=text, metadata=metadata)
        else:
            result = self.memory.update(memory_id, data=text, metadata=metadata)
        return {
            "results": [
                {
                    "id": memory_id,
                    "memory": text,
                    "event": "UPDATE",
                    "raw_result": result,
                }
            ]
        }

    def get_all(self, *, user_id: str, top_k: int = 1000) -> list[dict[str, Any]]:
        if self.mem0_major >= 2:
            payload = self.memory.get_all(
                filters={"user_id": user_id}, top_k=top_k
            )
        else:
            payload = self.memory.get_all(user_id=user_id, limit=top_k)
        return result_items(payload)

    def search(
        self,
        query: str,
        *,
        user_id: str,
        top_k: int,
        explain: bool = False,
    ) -> list[dict[str, Any]]:
        if self.mem0_major >= 2:
            payload = self.memory.search(
                query,
                filters={"user_id": user_id},
                top_k=top_k,
                rerank=False,
                explain=explain,
            )
        else:
            payload = self.memory.search(
                query,
                user_id=user_id,
                limit=top_k,
                rerank=False,
            )
        return result_items(payload)
