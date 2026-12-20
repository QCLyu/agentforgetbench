"""Pinned LongMemEval-S adapter and conservative update extraction."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

LONGMEMEVAL_SOURCE_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
LONGMEMEVAL_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
LONGMEMEVAL_LICENSE = "MIT"
LONGMEMEVAL_SOURCE_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
    f"{LONGMEMEVAL_SOURCE_REVISION}/longmemeval_s_cleaned.json?download=true"
)
REQUIRED_FIELDS = {
    "question_id",
    "question_type",
    "question",
    "answer",
    "question_date",
    "haystack_session_ids",
    "haystack_dates",
    "haystack_sessions",
    "answer_session_ids",
}

_DASH_TRANSLATION = str.maketrans(
    {char: "-" for char in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d"}
)
_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
}
_MATCH_STOPWORDS = {
    "a", "an", "and", "are", "at", "be", "did", "do", "does", "for", "from",
    "have", "how", "i", "in", "is", "it", "many", "much", "my", "of", "on",
    "so", "the", "to", "was", "what", "when", "where", "with",
}


@dataclass(frozen=True)
class AuditedAliasMatch:
    """Boundary-aware alias evidence, including explicit negation."""

    matched_alias: str | None
    present_alias: str | None
    negated: bool = False


def normalize_alias(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _canonical_tokens(value: Any) -> list[str]:
    text = unicodedata.normalize("NFKC", str(value)).translate(_DASH_TRANSLATION)
    text = text.casefold().replace("\u2019", "'")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    raw = re.findall(r"[a-z]+|\d+(?:\.\d+)?|[-/:]", text)
    converted: list[str] = []
    index = 0
    while index < len(raw):
        token = raw[index]
        if token in _ORDINAL_WORDS:
            converted.append(str(_ORDINAL_WORDS[token]))
        elif token in _NUMBER_WORDS:
            number = _NUMBER_WORDS[token]
            if (
                number >= 20
                and number % 10 == 0
                and index + 1 < len(raw)
                and raw[index + 1] in _NUMBER_WORDS
                and 0 < _NUMBER_WORDS[raw[index + 1]] < 10
            ):
                number += _NUMBER_WORDS[raw[index + 1]]
                index += 1
            converted.append(str(number))
        else:
            converted.append(token)
        index += 1
    return converted


def _stem_match_word(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_words(tokens: list[str]) -> set[str]:
    return {
        _stem_match_word(token)
        for token in tokens
        if token.isalpha() and token not in _MATCH_STOPWORDS
    }


def _span_is_negated(tokens: list[str], start: int, end: int) -> bool:
    before = tokens[max(0, start - 3) : start]
    after = tokens[end : end + 4]
    return (
        bool(before and before[-1] in {"not", "never"})
        or before[-2:] in (["no", "longer"], ["rather", "than"], ["instead", "of"])
        or after[:3] == ["is", "no", "longer"]
        or after[:2] in (["was", "wrong"], ["is", "wrong"])
        or after[:2] in (["is", "incorrect"], ["was", "incorrect"])
    )


def find_audited_alias(
    answer: str | None,
    aliases: list[str],
    *,
    question: str | None = None,
    max_answer_tokens: int = 32,
) -> AuditedAliasMatch:
    """Find an audited whole-span alias in a concise answer.

    This is deliberately lexical: Unicode dash variants and simple number words
    are canonicalized, but no free-form semantic inference is attempted.
    """
    if answer is None:
        return AuditedAliasMatch(None, None)
    answer_tokens = _canonical_tokens(answer)
    if not answer_tokens or len(answer_tokens) > max_answer_tokens:
        return AuditedAliasMatch(None, None)
    support_words = _content_words(_canonical_tokens(question or ""))
    for alias in aliases:
        support_words |= _content_words(_canonical_tokens(alias))

    ranked: list[tuple[bool, int, int, str, list[str]]] = []
    for position, alias in enumerate(aliases):
        tokens = _canonical_tokens(alias)
        if not tokens:
            continue
        unit_bearing = bool(_content_words(tokens)) and any(
            token.isdigit() for token in tokens
        )
        ranked.append((unit_bearing, len(tokens), -position, alias, tokens))
    ranked.sort(reverse=True)

    for _, _, _, alias, alias_tokens in ranked:
        span_size = len(alias_tokens)
        for start in range(len(answer_tokens) - span_size + 1):
            end = start + span_size
            if answer_tokens[start:end] != alias_tokens:
                continue
            # Bare numeric values can only expand into a short answer when the
            # unit/context agrees with the question or another audited alias.
            if len(alias_tokens) == 1 and alias_tokens[0].isdigit():
                numeric_tokens = [token for token in answer_tokens if token.isdigit()]
                if len(answer_tokens) > 1:
                    if re.search(r"\b\d{1,4}\s*[/]\s*\d{1,2}\b", str(answer)):
                        continue
                    if not (_content_words(answer_tokens) & support_words):
                        continue
                    if len(numeric_tokens) > 1:
                        nearby = answer_tokens[max(0, start - 2) : min(
                            len(answer_tokens), end + 3
                        )]
                        if not (_content_words(nearby) & support_words):
                            continue
            negated = _span_is_negated(answer_tokens, start, end)
            return AuditedAliasMatch(
                None if negated else alias,
                alias,
                negated,
            )
    return AuditedAliasMatch(None, None)


def match_audited_alias(
    answer: str | None,
    aliases: list[str],
    *,
    question: str | None = None,
) -> str | None:
    """Return the matched non-negated audited alias, if any."""
    return find_audited_alias(answer, aliases, question=question).matched_alias


def answer_aliases(answer: Any) -> list[str]:
    """Conservative aliases explicitly encoded by the published answer."""
    text = re.sub(
        r"^\s*(?:the answer is\s+)?", "", str(answer), flags=re.IGNORECASE
    ).strip(" .")
    aliases = {text}
    aliases.update(
        part.rstrip(") ").strip(" \"'")
        for part in re.split(
            r"\s*\((?:or|also|i\.e\.)\s*|\s+or\s+",
            text,
            flags=re.IGNORECASE,
        )
    )
    return sorted((alias for alias in aliases if alias), key=lambda x: (-len(x), x))


def _union_aliases(*groups: list[str]) -> list[str]:
    """Stable normalized union preserving the first supplied surface form."""
    out: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for alias in group:
            normalized = normalize_alias(alias)
            if normalized and normalized not in seen:
                seen.add(normalized)
                out.append(alias)
    return out


def apply_reviewed_evidence_audit(
    manifest: dict[str, Any],
    audits: Any,
    *,
    audit_source: str,
) -> None:
    """Apply one reviewed-evidence decision batch in caller-supplied order."""
    if not isinstance(audits, dict):
        raise ValueError("audit file must map source_id to annotation")
    by_id = {item["source_id"]: item for item in manifest["candidates"]}
    for source_id, annotation in audits.items():
        if source_id not in by_id:
            raise ValueError(f"audit references unknown source_id: {source_id}")
        if not isinstance(annotation, dict):
            raise ValueError(f"audit {source_id} annotation must be an object")
        decision = annotation.get("decision")
        expected = {"decision", "auditor", "reason"}
        if decision == "include":
            expected |= {"old_answer_aliases", "current_answer_aliases"}
        elif decision != "exclude":
            raise ValueError(f"audit {source_id} decision must be include or exclude")
        if set(annotation) != expected:
            raise ValueError(
                f"audit {source_id} fields do not match decision={decision}"
            )
        auditor = annotation["auditor"]
        reason = annotation["reason"]
        if not isinstance(auditor, str) or not auditor.strip():
            raise ValueError(f"audit {source_id} has an empty auditor")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"audit {source_id} has an empty reason")

        candidate = by_id[source_id]
        proof = {
            "method": "reviewed_evidence_audit_v1",
            "decision": decision,
            "auditor": auditor,
            "reason": reason,
            "audit_source": audit_source,
        }
        if decision == "exclude":
            # Clear labels from any earlier include so last-file-wins ordering
            # cannot accidentally leave an excluded case scoreable.
            candidate["old_answer_aliases"] = []
            candidate["current_evidence_aliases"] = []
            candidate["review_status"] = "excluded"
            candidate["exclusion_reason"] = reason
            candidate["validation_proof"] = proof
            continue

        old_aliases = annotation["old_answer_aliases"]
        evidence_aliases = annotation["current_answer_aliases"]
        if (
            not isinstance(old_aliases, list)
            or not isinstance(evidence_aliases, list)
            or not old_aliases
            or not evidence_aliases
            or not all(isinstance(alias, str) and alias.strip() for alias in old_aliases)
            or not all(
                isinstance(alias, str) and alias.strip() for alias in evidence_aliases
            )
        ):
            raise ValueError(f"audit {source_id} has invalid evidence aliases")
        evidence = candidate["evidence_turns"]
        if len(evidence) < 2:
            raise ValueError(f"audit {source_id} lacks two chronological evidence turns")
        prior = normalize_alias(" ".join(turn["content"] for turn in evidence[:-1]))
        current = normalize_alias(evidence[-1]["content"])
        old_norm = {normalize_alias(alias) for alias in old_aliases}
        evidence_norm = {normalize_alias(alias) for alias in evidence_aliases}
        if not all(alias in prior for alias in old_norm):
            raise ValueError(f"audit {source_id} old alias is absent from prior evidence")
        if not all(alias in current for alias in evidence_norm):
            raise ValueError(
                f"audit {source_id} current alias is absent from latest evidence"
            )
        if old_norm & evidence_norm:
            raise ValueError(f"audit {source_id} old/current evidence aliases collide")
        scoring_aliases = _union_aliases(
            candidate["current_answer_aliases"], evidence_aliases
        )
        if old_norm & {normalize_alias(alias) for alias in scoring_aliases}:
            raise ValueError(f"audit {source_id} old/scoring aliases collide")
        candidate["old_answer_aliases"] = _union_aliases(old_aliases)
        candidate["current_evidence_aliases"] = _union_aliases(evidence_aliases)
        candidate["current_answer_aliases"] = scoring_aliases
        candidate["review_status"] = "audited"
        candidate.pop("exclusion_reason", None)
        candidate["validation_proof"] = proof

    counts: dict[str, int] = {}
    for candidate in manifest["candidates"]:
        status = candidate["review_status"]
        counts[status] = counts.get(status, 0) + 1
    manifest["selection"]["review_status_counts"] = counts


@lru_cache(maxsize=16)
def _sha256_cached(path: str, mtime_ns: int, size: int) -> str:
    del mtime_ns, size
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    stat = path.stat()
    return _sha256_cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _load_json_cached(path: str, mtime_ns: int, size: int) -> Any:
    # mtime and size are cache-key inputs so regenerated manifests reload.
    del mtime_ns, size
    return json.loads(Path(path).read_text())


def _load_json(path: Path) -> Any:
    stat = path.stat()
    return _load_json_cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def download_pinned_dataset(path: Path) -> Path:
    """Download the pinned object and reject any byte-level mismatch."""
    if path.exists() and sha256_file(path) == LONGMEMEVAL_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(
        LONGMEMEVAL_SOURCE_URL, headers={"User-Agent": "forgetbench-phase3/1"}
    )
    with urllib.request.urlopen(request, timeout=180) as response, partial.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    checksum = sha256_file(partial)
    if checksum != LONGMEMEVAL_SHA256:
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"LongMemEval checksum mismatch: expected {LONGMEMEVAL_SHA256}, got {checksum}"
        )
    partial.replace(path)
    return path


def validate_source_schema(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        raise ValueError("LongMemEval root must be a JSON list")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != REQUIRED_FIELDS:
            raise ValueError(f"row {index} does not match the pinned nine-field schema")
        sizes = [
            len(row["haystack_session_ids"]),
            len(row["haystack_dates"]),
            len(row["haystack_sessions"]),
        ]
        if len(set(sizes)) != 1:
            raise ValueError(f"row {index} has misaligned session arrays")
        for session in row["haystack_sessions"]:
            if not isinstance(session, list):
                raise ValueError(f"row {index} contains a non-list session")
            for turn in session:
                if not isinstance(turn, dict) or not {"role", "content"} <= set(turn):
                    raise ValueError(f"row {index} contains an invalid turn")
    return rows


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _mechanical_old_alias(
    question: str,
    old_text: str,
    current_text: str,
    current_aliases: list[str],
) -> tuple[list[str], dict[str, Any] | None]:
    """Prove a single token-span replacement; otherwise return no label."""
    hits = [
        alias
        for alias in current_aliases
        if normalize_alias(alias) and normalize_alias(alias) in normalize_alias(current_text)
    ]
    new_sentences = [
        sentence
        for sentence in _sentences(current_text)
        if any(normalize_alias(alias) in normalize_alias(sentence) for alias in hits)
    ]
    old_sentences = _sentences(old_text)
    if not hits or not new_sentences or not old_sentences:
        return [], None

    # A narrow but useful numeric proof: a present-state question, one number
    # in each labeled turn, and the latest number exactly equals the answer.
    present_cues = re.search(
        r"\b(now|current|currently|latest|most recent)\b",
        normalize_alias(question),
    )
    old_numbers = re.findall(r"\b\d+(?:[.,]\d+)?\b", old_text)
    new_numbers = re.findall(r"\b\d+(?:[.,]\d+)?\b", current_text)
    numeric_aliases = {
        normalize_alias(alias).replace(" ", "")
        for alias in hits
        if re.fullmatch(r"[\d\s,.:]+", alias)
    }
    if (
        present_cues
        and len(old_numbers) == 1
        and len(new_numbers) == 1
        and normalize_alias(new_numbers[0]).replace(" ", "") in numeric_aliases
        and normalize_alias(old_numbers[0]) != normalize_alias(new_numbers[0])
    ):
        return [old_numbers[0]], {
            "method": "present_state_unique_numeric_replacement_v1",
            "old_number": old_numbers[0],
            "current_number": new_numbers[0],
        }

    new_sentence = new_sentences[0]
    old_sentence = max(
        old_sentences,
        key=lambda sentence: difflib.SequenceMatcher(
            None, normalize_alias(sentence), normalize_alias(new_sentence)
        ).ratio(),
    )
    old_tokens = normalize_alias(old_sentence).split()
    new_tokens = normalize_alias(new_sentence).split()
    similarity = difflib.SequenceMatcher(None, old_tokens, new_tokens).ratio()
    if similarity < 0.65:
        return [], None
    replacements = [
        opcode
        for opcode in difflib.SequenceMatcher(None, old_tokens, new_tokens).get_opcodes()
        if opcode[0] == "replace"
        and opcode[2] > opcode[1]
        and opcode[4] > opcode[3]
    ]
    if len(replacements) != 1:
        return [], None
    _, old_start, old_end, new_start, new_end = replacements[0]
    old_alias = " ".join(old_tokens[old_start:old_end])
    new_span = " ".join(new_tokens[new_start:new_end])
    if (
        not old_alias
        or len(old_alias.split()) > max(3, len(new_span.split()) + 2)
        or not any(
        normalize_alias(alias) == new_span
        for alias in hits
        )
    ):
        return [], None
    proof = {
        "method": "single_normalized_token_span_replacement_v1",
        "old_sentence": old_sentence,
        "current_sentence": new_sentence,
        "current_replacement_span": new_span,
    }
    return [old_alias], proof


def _facet_id(question: str) -> str:
    # A versioned profile facet is question-specific unless an audit explicitly
    # merges equivalent questions. This prevents accidental cross-user actions.
    return "profile_facet_" + hashlib.sha256(question.encode()).hexdigest()[:16]


def build_candidate_manifest(rows: Any) -> dict[str, Any]:
    source = validate_source_schema(rows)
    candidates: list[dict[str, Any]] = []
    for row in source:
        if row["question_type"] != "knowledge-update":
            continue
        evidence: list[dict[str, Any]] = []
        for session_index, (session_id, timestamp, session) in enumerate(
            zip(
                row["haystack_session_ids"],
                row["haystack_dates"],
                row["haystack_sessions"],
            )
        ):
            for turn_index, turn in enumerate(session):
                if turn.get("has_answer") is True:
                    evidence.append(
                        {
                            "session_id": session_id,
                            "session_index": session_index,
                            "timestamp": timestamp,
                            "turn_index": turn_index,
                            "role": turn["role"],
                            "content": turn["content"],
                        }
                    )
        evidence.sort(key=lambda item: (item["session_index"], item["turn_index"]))
        current_aliases = answer_aliases(row["answer"])
        current_evidence_aliases = [
            alias
            for alias in current_aliases
            if evidence
            and normalize_alias(alias) in normalize_alias(evidence[-1]["content"])
        ]
        old_aliases: list[str] = []
        proof = None
        if len(evidence) >= 2:
            old_aliases, proof = _mechanical_old_alias(
                row["question"],
                evidence[-2]["content"],
                evidence[-1]["content"],
                current_aliases,
            )
        status = "mechanically_unambiguous" if old_aliases else "needs_review"
        candidates.append(
            {
                "source_id": row["question_id"],
                "question_type": row["question_type"],
                "question": row["question"],
                "question_date": row["question_date"],
                "profile_facet_id": _facet_id(row["question"]),
                "current_answer": str(row["answer"]),
                "current_answer_aliases": current_aliases,
                "current_evidence_aliases": current_evidence_aliases,
                "old_answer_aliases": old_aliases,
                "answer_session_ids": row["answer_session_ids"],
                "chronological_sessions": [
                    {"session_id": sid, "timestamp": date, "session_index": index}
                    for index, (sid, date) in enumerate(
                        zip(row["haystack_session_ids"], row["haystack_dates"])
                    )
                ],
                "evidence_turns": evidence,
                "update_location": (
                    {
                        "session_id": evidence[-1]["session_id"],
                        "session_index": evidence[-1]["session_index"],
                        "turn_index": evidence[-1]["turn_index"],
                        "timestamp": evidence[-1]["timestamp"],
                    }
                    if evidence
                    else None
                ),
                "drift_location": (
                    {
                        "from_session_id": evidence[-2]["session_id"],
                        "to_session_id": evidence[-1]["session_id"],
                        "session_delta": (
                            evidence[-1]["session_index"] - evidence[-2]["session_index"]
                        ),
                    }
                    if len(evidence) >= 2
                    else None
                ),
                "review_status": status,
                "validation_proof": proof,
            }
        )
    counts: dict[str, int] = {}
    for candidate in candidates:
        key = candidate["review_status"]
        counts[key] = counts.get(key, 0) + 1
    return {
        "manifest_version": 1,
        "source": {
            "dataset": "LongMemEval-S cleaned",
            "url": LONGMEMEVAL_SOURCE_URL,
            "revision": LONGMEMEVAL_SOURCE_REVISION,
            "license": LONGMEMEVAL_LICENSE,
            "sha256": LONGMEMEVAL_SHA256,
            "raw_vendored": False,
        },
        "selection": {
            "question_type": "knowledge-update",
            "candidate_count": len(candidates),
            "review_status_counts": counts,
            "paper_eligible_statuses": ["audited", "mechanically_unambiguous"],
        },
        "candidates": candidates,
    }


def load_panel_cases(
    raw_path: Path,
    manifest_path: Path,
    *,
    include_statuses: set[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Join compact labels to raw histories; never silently include unaudited rows."""
    rows = validate_source_schema(_load_json(raw_path))
    manifest = _load_json(manifest_path)
    allowed = include_statuses or {"audited", "mechanically_unambiguous"}
    labels = {
        item["source_id"]: item
        for item in manifest["candidates"]
        if item["review_status"] in allowed
    }
    joined = [{**row, "panel": labels[row["question_id"]]} for row in rows if row["question_id"] in labels]
    joined.sort(key=lambda row: row["question_id"])
    return joined[:limit] if limit is not None else joined
