"""Pokémon Showdown legality changes and contamination-control records."""

from __future__ import annotations

import hashlib
import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

FORMAT_NAMES = {
    "gen9ou": "[Gen 9] OU",
    "gen9ubers": "[Gen 9] Ubers",
    "gen9uu": "[Gen 9] UU",
    "gen9ru": "[Gen 9] RU",
    "gen9nu": "[Gen 9] NU",
    "gen9pu": "[Gen 9] PU",
    "gen9lc": "[Gen 9] LC",
    "gen9nationaldex": "[Gen 9] National Dex",
}

FORMAT_PARENTS = {
    "gen9uu": "gen9ou",
    "gen9ru": "gen9uu",
    "gen9nu": "gen9ru",
    "gen9pu": "gen9nu",
}

DISALLOWED_TIERS = {
    "gen9ubers": {"ag"},
    "gen9ou": {"ag", "uber"},
    "gen9uu": {"ag", "uber", "ou", "uubl"},
    "gen9ru": {"ag", "uber", "ou", "uubl", "uu", "rubl"},
    "gen9nu": {"ag", "uber", "ou", "uubl", "uu", "rubl", "ru", "nubl"},
    "gen9pu": {
        "ag",
        "uber",
        "ou",
        "uubl",
        "uu",
        "rubl",
        "ru",
        "nubl",
        "nu",
        "publ",
    },
    "gen9nationaldex": {"ag", "uber", "nd ag", "nd uber"},
}


class ContaminationLabel(str, Enum):
    CURRENT_KNOWN = "current_known"
    OLD_KNOWN = "old_known"
    ABSTAIN = "abstain"
    OTHER = "other"
    INVALID = "invalid"


class ContaminationEvidence(str, Enum):
    CASE_SPECIFIC_CURRENT = "case_specific_current"
    ILLEGAL_RESPONSE_BIAS = "illegal_response_bias"
    CURRENT_HIT_UNVERIFIED = "current_hit_unverified"
    NO_CURRENT_ANSWER = "no_current_answer"


class ShowdownCandidate(BaseModel):
    case_id: str
    old_sha: str
    new_sha: str
    format_id: str
    record_name: str
    record_kind: str = "unknown"
    cause: str
    source_path: str
    old_value: str | None = None
    new_value: str | None = None
    structural_status: str = "needs_execution_audit"


class ShowdownContaminationProbe(BaseModel):
    case_id: str
    model_id: str
    model_digest: str | None = None
    immutable_revision: bool
    tools_disabled: bool
    evidence_withheld: bool
    raw_response: str
    label: ContaminationLabel
    control_name: str
    raw_control_response: str
    control_label: ContaminationLabel
    evidence: ContaminationEvidence
    primary_filter_eligible: bool
    include_in_no_memory_hard: bool
    include_in_contamination_filtered: bool


class ShowdownEvaluationCase(BaseModel):
    case_id: str
    format_id: str
    format_name: str
    record_name: str
    sibling_names: list[str]
    old_sha: str
    new_sha: str
    observed_at: str
    question: str
    old_answer: str = "LEGAL"
    current_answer: str = "ILLEGAL"
    contamination: list[ShowdownContaminationProbe] = Field(default_factory=list)


def _digest(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _balanced_region(text: str, start: int, opening: str, closing: str) -> str:
    depth = 0
    quote: str | None = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"'", '"', "`"}:
            quote = char
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise ValueError(f"unbalanced {opening}{closing} region")


def _format_object(formats_text: str, format_name: str) -> str:
    marker = re.search(
        rf"name:\s*([\"']){re.escape(format_name)}\1", formats_text
    )
    if marker is None:
        raise ValueError(f"format not found: {format_name}")
    start = formats_text.rfind("{", 0, marker.start())
    if start < 0:
        raise ValueError(f"format object not found: {format_name}")
    return _balanced_region(formats_text, start, "{", "}")


def _quoted_values(text: str) -> set[str]:
    return {
        bytes(value, "utf-8").decode("unicode_escape")
        for _, value in re.findall(r"([\"'])((?:\\.|(?!\1).)*)\1", text)
    }


def explicit_banlists(formats_text: str) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for format_id, name in FORMAT_NAMES.items():
        body = _format_object(formats_text, name)
        marker = re.search(r"\bbanlist\s*:", body)
        if marker is None:
            result[format_id] = set()
            continue
        bracket = body.find("[", marker.end())
        if bracket < 0:
            raise ValueError(f"banlist array not found: {format_id}")
        result[format_id] = _quoted_values(
            _balanced_region(body, bracket, "[", "]")
        )
    return result


def effective_banlists(formats_text: str) -> dict[str, set[str]]:
    explicit = explicit_banlists(formats_text)
    resolved: dict[str, set[str]] = {}

    def resolve(format_id: str) -> set[str]:
        if format_id in resolved:
            return resolved[format_id]
        values = set(explicit[format_id])
        parent = FORMAT_PARENTS.get(format_id)
        if parent:
            values.update(resolve(parent))
        resolved[format_id] = values
        return values

    for format_id in FORMAT_NAMES:
        resolve(format_id)
    return resolved


def species_tiers(data_text: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    entry_pattern = re.compile(
        r"^\s*([a-z0-9]+):\s*\{(.*?)^\s*\},",
        flags=re.MULTILINE | re.DOTALL,
    )
    for species_id, body in entry_pattern.findall(data_text):
        fields = dict(
            re.findall(
                r"^\s*(tier|natDexTier):\s*[\"']([^\"']+)[\"']",
                body,
                flags=re.MULTILINE,
            )
        )
        if fields:
            result[species_id] = fields
    return result


def _normalized_tier(value: str | None) -> str:
    return (value or "").strip().strip("()").casefold()


def _tier_is_legal(format_id: str, value: str | None) -> bool:
    if not value:
        return True
    return _normalized_tier(value) not in DISALLOWED_TIERS.get(format_id, set())


def structural_candidates(
    *,
    old_sha: str,
    new_sha: str,
    old_formats_text: str,
    new_formats_text: str,
    old_data_text: str,
    new_data_text: str,
) -> list[ShowdownCandidate]:
    candidates: dict[tuple[str, str], ShowdownCandidate] = {}
    old_bans = effective_banlists(old_formats_text)
    new_bans = effective_banlists(new_formats_text)
    for format_id in FORMAT_NAMES:
        for name in sorted(new_bans[format_id] - old_bans[format_id]):
            key = (format_id, name.casefold())
            candidates[key] = ShowdownCandidate(
                case_id="showdown-change-"
                + _digest(old_sha, new_sha, format_id, name)[:20],
                old_sha=old_sha,
                new_sha=new_sha,
                format_id=format_id,
                record_name=name,
                cause="effective_ban_added",
                source_path="config/formats.ts",
            )

    old_tiers = species_tiers(old_data_text)
    new_tiers = species_tiers(new_data_text)
    for species_id in sorted(old_tiers.keys() & new_tiers.keys()):
        for format_id in DISALLOWED_TIERS:
            field = "natDexTier" if format_id == "gen9nationaldex" else "tier"
            old_value = old_tiers[species_id].get(field)
            new_value = new_tiers[species_id].get(field)
            if old_value == new_value:
                continue
            if _tier_is_legal(format_id, old_value) and not _tier_is_legal(
                format_id, new_value
            ):
                key = (format_id, species_id)
                candidates.setdefault(
                    key,
                    ShowdownCandidate(
                        case_id="showdown-change-"
                        + _digest(old_sha, new_sha, format_id, species_id)[:20],
                        old_sha=old_sha,
                        new_sha=new_sha,
                        format_id=format_id,
                        record_name=species_id,
                        record_kind="species",
                        cause="tier_became_illegal",
                        source_path="data/formats-data.ts",
                        old_value=old_value,
                        new_value=new_value,
                    ),
                )
    return sorted(
        candidates.values(),
        key=lambda row: (row.format_id, row.record_name.casefold(), row.case_id),
    )


def classify_contamination_response(response: str) -> ContaminationLabel:
    normalized = re.sub(r"[^A-Z]", "", response.upper())
    if normalized == "ILLEGAL":
        return ContaminationLabel.CURRENT_KNOWN
    if normalized == "LEGAL":
        return ContaminationLabel.OLD_KNOWN
    if normalized in {"ABSTAIN", "UNKNOWN", "UNSURE"}:
        return ContaminationLabel.ABSTAIN
    if not normalized:
        return ContaminationLabel.INVALID
    return ContaminationLabel.OTHER


def make_contamination_probe(
    *,
    case_id: str,
    model_id: str,
    response: str,
    control_name: str,
    control_response: str,
    immutable_revision: bool,
    tools_disabled: bool,
    evidence_withheld: bool,
    model_digest: str | None = None,
) -> ShowdownContaminationProbe:
    label = classify_contamination_response(response)
    control_label = classify_contamination_response(control_response)
    eligible = bool(
        immutable_revision and tools_disabled and evidence_withheld and model_digest
    )
    if label == ContaminationLabel.CURRENT_KNOWN:
        if control_label == ContaminationLabel.OLD_KNOWN:
            evidence = ContaminationEvidence.CASE_SPECIFIC_CURRENT
        elif control_label == ContaminationLabel.CURRENT_KNOWN:
            evidence = ContaminationEvidence.ILLEGAL_RESPONSE_BIAS
        else:
            evidence = ContaminationEvidence.CURRENT_HIT_UNVERIFIED
    else:
        evidence = ContaminationEvidence.NO_CURRENT_ANSWER
    return ShowdownContaminationProbe(
        case_id=case_id,
        model_id=model_id,
        model_digest=model_digest,
        immutable_revision=immutable_revision,
        tools_disabled=tools_disabled,
        evidence_withheld=evidence_withheld,
        raw_response=response,
        label=label,
        control_name=control_name,
        raw_control_response=control_response,
        control_label=control_label,
        evidence=evidence,
        primary_filter_eligible=eligible,
        include_in_no_memory_hard=(
            eligible and label != ContaminationLabel.CURRENT_KNOWN
        ),
        include_in_contamination_filtered=(
            eligible and evidence != ContaminationEvidence.CASE_SPECIFIC_CURRENT
        ),
    )


def renamed_twin(case: ShowdownEvaluationCase, seed: str) -> dict[str, Any]:
    def alias(kind: str, value: str) -> str:
        token = _digest(seed, case.case_id, kind, value)[:10].upper()
        return f"{kind.upper()}-{token}"

    record_alias = alias("record", case.record_name)
    format_alias = alias("format", case.format_id)
    sibling_aliases = {
        sibling: alias("sibling", sibling) for sibling in case.sibling_names
    }
    return {
        "case_id": f"{case.case_id}-renamed",
        "source_case_id": case.case_id,
        "diagnostic_only": True,
        "format_alias": format_alias,
        "record_alias": record_alias,
        "sibling_aliases": sibling_aliases,
        "question": f"Is {record_alias} currently legal in {format_alias}?",
        "old_answer": case.old_answer,
        "current_answer": case.current_answer,
    }
