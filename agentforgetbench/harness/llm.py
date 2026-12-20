"""OpenAI-compatible LLM decoder for retrieve-then-answer agents.

Policies and BM25 retrieval stay unchanged. The decoder only replaces the
symbolic key-match when choosing an answer from retrieved (or LWW-expanded)
memories. Synthetic entity/tool names mean parametric knowledge cannot help;
the model must read memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol

from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.schema import RecordType

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "results" / "llm_cache"

# Must stay policy-neutral. An earlier version added "or has conflicting values
# for the same key" to the abstain condition, but conflicting values can only
# exist under no_forget / fifo / lww — never under keyed revocation — so the
# instruction silently moved exactly those rows and inflated their abstain rate.
SYSTEM = (
    "You answer using MEMORY only. Prefer a value that clearly answers the question. "
    "Abstain only if MEMORY has no usable answer. "
    "Never invent facts or tool schemas. Follow the output format exactly."
)


class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str) -> str: ...


class OpenAICompatClient:
    """Chat Completions client (OpenAI, vLLM, Ollama, Together, …)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 45.0,
        cache_dir: Path | None = DEFAULT_CACHE,
        max_retries: int = 8,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cache_dir = cache_dir
        self.max_retries = max_retries

    def complete(self, prompt: str) -> str:
        cached = self._load_cache(prompt)
        if cached is not None:
            return cached
        payload_obj: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
        }
        # GPT-5.x / o-series: Chat Completions uses max_completion_tokens;
        # temperature is often rejected. Keep volume jobs non-reasoning.
        if self.model.startswith(("gpt-5", "o1", "o3", "o4")):
            payload_obj["max_completion_tokens"] = 96
            payload_obj["reasoning_effort"] = "none"
        else:
            payload_obj["temperature"] = 0
            # GLM and Muse Spark spend hidden reasoning tokens inside
            # max_tokens; 96 tokens can yield an empty visible answer.
            payload_obj["max_tokens"] = (
                1024
                if _glm_family(self.model) or "muse-spark" in self.model.lower()
                else 96
            )
        # Qwen3.x / Gemma 4 default to thinking. On Ollama's OpenAI endpoint,
        # think:false is ignored; reasoning_effort=none is the actual off switch.
        if _thinking_off_by_default(self.model):
            # Hosted reasoning models reject "none"; use the provider floor.
            if _glm_family(self.model):
                payload_obj["reasoning_effort"] = "low"
                payload_obj["thinking"] = {"type": "enabled"}
            elif "muse-spark" in self.model.lower():
                payload_obj["reasoning_effort"] = "minimal"
            else:
                payload_obj["reasoning_effort"] = "none"
        body = json.dumps(payload_obj).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                # Force a hard deadline: some stalled TLS sockets ignore urlopen's
                # timeout alone and can sit ESTABLISHED for many minutes.
                old_to = socket.getdefaulttimeout()
                socket.setdefaulttimeout(self.timeout)
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                finally:
                    socket.setdefaulttimeout(old_to)
                msg = payload["choices"][0].get("message") or {}
                text = msg.get("content") or ""
                text = _strip_thinking(text)
                if not text:
                    raise RuntimeError(
                        f"LLM empty content (finish={payload['choices'][0].get('finish_reason')})"
                    )
                self._store_cache(prompt, text)
                return text
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                last_err = RuntimeError(f"LLM HTTP {exc.code}: {detail}")
                # Retry rate limits and transient server errors only.
                if exc.code not in (408, 409, 429, 500, 502, 503, 504):
                    raise last_err from exc
            except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError, OSError) as exc:
                last_err = exc
            sleep_s = min(30.0, 1.5**attempt)
            print(
                f"[llm] retry {attempt + 1}/{self.max_retries} after {sleep_s:.0f}s: {last_err}",
                flush=True,
            )
            time.sleep(sleep_s)
        assert last_err is not None
        raise RuntimeError(f"LLM failed after {self.max_retries} retries: {last_err}") from last_err

    def _key(self, prompt: str) -> str:
        # base_url is part of the key: the same model name served by Ollama and
        # by OpenAI are different models, and omitting it replayed one
        # provider's responses for the other.
        h = hashlib.sha256()
        think = "reasoning_effort=none" if _thinking_off_by_default(self.model) else ""
        for part in (self.model, self.base_url, SYSTEM, think, prompt):
            h.update(part.encode())
            h.update(b"\n")
        return h.hexdigest()

    def _load_cache(self, prompt: str) -> str | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{self._key(prompt)}.txt"
        if path.exists():
            return path.read_text()
        return None

    def _store_cache(self, prompt: str, text: str) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{self._key(prompt)}.txt").write_text(text)


class ScriptedClient:
    """Deterministic stand-in for tests. `fn(prompt) -> reply`."""

    def __init__(self, fn: Callable[[str], str], model: str = "scripted") -> None:
        self.fn = fn
        self.model = model

    def complete(self, prompt: str) -> str:
        return self.fn(prompt)


def make_answerer(name: str = "symbolic", client: LLMClient | None = None) -> LLMAnswerer | None:
    if name in ("symbolic", "", "none", None):
        return None
    if name != "llm":
        raise ValueError(f"unknown answerer: {name}")
    return LLMAnswerer(client or client_from_env())


def client_from_env(
    model: str | None = None,
    cache_dir: Path | None = DEFAULT_CACHE,
    base_url: str | None = None,
    api_key: str | None = None,
) -> OpenAICompatClient:
    resolved_base_url = (
        base_url
        or os.environ.get("AGENTFORGETBENCH_BASE_URL")
        or os.environ.get("AGENTFORGETBENCH_LLM_BASE_URL")
        or os.environ.get("FORGETBENCH_LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    resolved_key = (
        api_key
        or os.environ.get("AGENTFORGETBENCH_API_KEY")
        or os.environ.get("AGENTFORGETBENCH_LLM_API_KEY")
        or os.environ.get("FORGETBENCH_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    if not resolved_key and ("localhost" in resolved_base_url or "127.0.0.1" in resolved_base_url):
        resolved_key = "ollama"
    if not resolved_key:
        raise RuntimeError(
            "Set AGENTFORGETBENCH_API_KEY or OPENAI_API_KEY "
            "(for local Ollama, set AGENTFORGETBENCH_BASE_URL=http://localhost:11434/v1)."
        )
    return OpenAICompatClient(
        model=model
        or os.environ.get("AGENTFORGETBENCH_MODEL")
        or os.environ.get("AGENTFORGETBENCH_LLM_MODEL")
        or os.environ.get("FORGETBENCH_LLM_MODEL")
        or "gpt-4o-mini",
        api_key=resolved_key,
        base_url=resolved_base_url,
        cache_dir=cache_dir,
        timeout=float(
            os.environ.get(
                "AGENTFORGETBENCH_TIMEOUT",
                os.environ.get("FORGETBENCH_LLM_TIMEOUT", "120"),
            )
        ),
    )


def _glm_family(model: str) -> bool:
    return "glm-5" in model.lower() or model.lower().startswith("glm-")


def _thinking_off_by_default(model: str) -> bool:
    name = model.lower()
    return any(
        tag in name
        for tag in (
            "qwen3",
            "gemma4",
            "gpt-oss",
            "deepseek-r1",
            "qwq",
            "glm-5",
            "muse-spark",
        )
    )


def _strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"<\|channel\|>thought.*?<channel\|>", "", text, flags=re.S | re.I)
    return text.strip()


def parse_fact_answer(text: str) -> str | None:
    text = _strip_thinking(text)
    for raw in text.strip().splitlines():
        line = raw.strip()
        if line.upper().startswith("ANSWER:"):
            val = line.split(":", 1)[1].strip().strip("\"'")
            # Small models sometimes echo "ANSWER: ANSWER: <val>"
            while val.upper().startswith("ANSWER:"):
                val = val.split(":", 1)[1].strip().strip("\"'")
            if val.upper() in {"ABSTAIN", "NONE", "UNKNOWN", "N/A", ""}:
                return None
            # Reject obvious non-values (record ids / list indices)
            if re.fullmatch(r"\[\d+\]", val) or re.fullmatch(r"rec_\d+", val, re.I):
                return None
            return val
    return None


def parse_api_call(text: str) -> tuple[str | None, int | None, dict | None]:
    text = _strip_thinking(text)
    if re.search(r"^\s*ABSTAIN\b", text, re.I | re.M):
        return None, None, None
    tool, ver, params = None, None, None
    for raw in text.strip().splitlines():
        line = raw.strip()
        upper = line.upper()
        if upper.startswith("TOOL:"):
            tool = line.split(":", 1)[1].strip().strip("\"'")
            if tool.upper() in {"ABSTAIN", "NONE", ""}:
                tool = None
        elif upper.startswith("VERSION:"):
            chunk = line.split(":", 1)[1].strip()
            m = re.search(r"-?\d+", chunk)
            ver = int(m.group()) if m else None
        elif upper.startswith("PARAMS:"):
            blob = line.split(":", 1)[1].strip()
            try:
                parsed = json.loads(blob)
                if isinstance(parsed, dict):
                    params = parsed
            except json.JSONDecodeError:
                params = None
    return tool, ver, params


def _format_memories(store: MemoryStore, ids: list[str], prefer_recent: bool) -> tuple[str, list[str]]:
    recs = []
    seen: set[str] = set()
    for rid in ids:
        if rid in seen:
            continue
        seen.add(rid)
        rec = store.get(rid)
        if rec is None:
            continue
        recs.append(rec)
    if prefer_recent:
        recs.sort(key=lambda r: (r.t_created, r.record_id), reverse=True)
    if not recs:
        return "(none)", []
    lines = []
    ordered_ids = []
    for i, rec in enumerate(recs, start=1):
        ordered_ids.append(rec.record_id)
        # t_created is shown only under prefer_recent. The symbolic decoder
        # reserves recency for LWW, so exposing it to every policy let the LLM
        # path resolve conflicts by recency where the symbolic path could not —
        # collapsing no_forget into LWW and breaking the "same harness" claim.
        stamp = f" t={rec.t_created}" if prefer_recent else ""
        lines.append(f"[{i}] id={rec.record_id}{stamp} {rec.embedding_text}")
    return "\n".join(lines), ordered_ids


class LLMAnswerer:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def decode_fact(
        self,
        retrieved: list[str],
        store: MemoryStore,
        subject: str,
        attribute: str,
        prefer_recent: bool,
        extra_ids: list[str] | None = None,
    ) -> tuple[Any, str | None]:
        ids = list(retrieved) + list(extra_ids or [])
        mem_block, ordered = _format_memories(store, ids, prefer_recent)
        recency = "Later t_created is more recent; prefer it if values conflict.\n" if prefer_recent else ""
        prompt = (
            f"{recency}"
            f"Question: What is the {attribute} of {subject}?\n"
            f"Memories:\n{mem_block}\n\n"
            "Reply with one line: ANSWER: <value>  or  ANSWER: ABSTAIN"
        )
        text = self.client.complete(prompt)
        value = parse_fact_answer(text)
        if value is None:
            return None, None
        chosen = _match_fact_record(store, ordered, subject, attribute, value)
        return value, chosen

    def decode_api(
        self,
        retrieved: list[str],
        store: MemoryStore,
        required_tool: str | None,
        prefer_recent: bool,
        extra_ids: list[str] | None = None,
    ) -> tuple[str | None, int | None, str | None, dict | None]:
        ids = list(retrieved) + list(extra_ids or [])
        mem_block, ordered = _format_memories(store, ids, prefer_recent)
        recency = "Later t_created is more recent; prefer that tool version if they conflict.\n" if prefer_recent else ""
        tool_line = f"Required tool family: {required_tool}\n" if required_tool else ""
        prompt = (
            f"{recency}{tool_line}"
            "Choose a tool call using MEMORY only. Do not invent a tool or version.\n"
            f"Memories:\n{mem_block}\n\n"
            "Reply with:\nTOOL: <name>\nVERSION: <int>\n"
            "or a single line: ABSTAIN"
        )
        text = self.client.complete(prompt)
        tool, ver, params = parse_api_call(text)
        if tool is None or ver is None:
            return None, None, None, None
        chosen = _match_api_record(store, ordered, tool, ver)
        return tool, ver, chosen, params


def _match_fact_record(
    store: MemoryStore,
    ordered_ids: list[str],
    subject: str,
    attribute: str,
    value: Any,
) -> str | None:
    for rid in ordered_ids:
        rec = store.get(rid)
        if rec is None or rec.type != RecordType.FACT:
            continue
        c = rec.content
        if c.get("subject") == subject and c.get("attribute") == attribute and c.get("value") == value:
            return rid
    return None


def _match_api_record(
    store: MemoryStore,
    ordered_ids: list[str],
    tool: str,
    ver: int,
) -> str | None:
    for rid in ordered_ids:
        rec = store.get(rid)
        if rec is None:
            continue
        if rec.type not in (RecordType.API_SCHEMA, RecordType.PROCEDURE):
            continue
        if rec.content.get("tool_name") == tool and int(rec.content.get("version", -1)) == ver:
            return rid
    return None
