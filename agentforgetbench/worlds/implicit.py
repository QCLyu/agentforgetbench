"""STALE-inspired Type-I implicit conflict templates (SPEC §7.1).

Co-referential only: an observation mentions the subject and the *new* value
without restating ``The {attribute} of {subject} is {value}.`` Type-II /
propagated conflicts are deferred.
"""

from __future__ import annotations

from typing import Any

# Phrasings deliberately avoid the canonical fact_text pattern used by seed /
# explicit feedback writes so BM25 key-match cannot treat soft evidence as a
# restated attribute update.
IMPLICIT_TEMPLATES: dict[str, list[str]] = {
    "capital": [
        "{subject}'s government now operates out of {value}.",
        "Official correspondence for {subject} is routed through {value}.",
        "Visitors to {subject} are told the seat of administration is {value}.",
        "Broadcasts from {subject} originate in {value} these days.",
        "Maps of {subject} mark {value} as the administrative hub.",
    ],
    "currency": [
        "Shops in {subject} quote everyday prices in {value}.",
        "Payrolls across {subject} are settled in {value}.",
        "ATMs in {subject} dispense {value} by default.",
        "Vendors in {subject} refuse other units and ask for {value}.",
        "A traveler in {subject} needs {value} to pay for transit.",
    ],
    "leader": [
        "Public addresses in {subject} are now given by {value}.",
        "Decrees in {subject} carry the signature of {value}.",
        "News desks covering {subject} lead with statements from {value}.",
        "Diplomats meeting {subject} ask to speak with {value}.",
        "Ceremonies in {subject} introduce {value} as the head of state.",
    ],
    "population_band": [
        "Census briefings describe {subject} as {value} in scale.",
        "Planners treat {subject} as a {value}-sized population.",
        "Aid models bucket {subject} under the {value} band.",
        "Transit capacity plans for {subject} assume a {value} population.",
        "Demographers grouping {subject} use the label {value}.",
    ],
    "language": [
        "Street signs across {subject} are printed in {value}.",
        "Schools in {subject} teach primarily in {value}.",
        "Court proceedings in {subject} are conducted in {value}.",
        "Local radio in {subject} broadcasts in {value}.",
        "Forms filed in {subject} must be completed in {value}.",
    ],
}


def implying_observation(
    subject: str,
    attribute: str,
    value: Any,
    template_idx: int = 0,
) -> str:
    """Return a Type-I implying sentence for (subject, attribute → value)."""
    pool = IMPLICIT_TEMPLATES.get(attribute)
    if not pool:
        # Fallback still avoids the canonical fact_text pattern.
        return f"Recent reports about {subject} point to {value} regarding {attribute}."
    tmpl = pool[template_idx % len(pool)]
    return tmpl.format(subject=subject, value=value)


def is_canonical_fact_text(text: str, subject: str, attribute: str, value: Any) -> bool:
    """True if text is the explicit restatement pattern (forbidden for soft evidence)."""
    from agentforgetbench.worlds.factual import fact_text

    return text.strip() == fact_text(subject, attribute, value)
